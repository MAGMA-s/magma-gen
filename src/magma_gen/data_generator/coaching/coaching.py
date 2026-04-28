# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from magma_core.workers import LMWorker, LMWorkerPool
from magma_gen.data_generator.data_graph import FixedAnswer
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_bad_call import BadCallCoaching
from .coach_suboptimal import SuboptimalCoaching
from .coach_failure import FailureCoaching
from .coach_format import FormatCoaching
from .coach_recovery import RecoveryCoaching
from .coach_base import BaseCoach, CoachingBuildContext, SharedCoachingState
from .coach_structure import CoachingRequest, CoachingTerminalEvent, require_coach_name
from .router import CoachingRouter

from typing import Dict, List, Optional, Union
import threading, logging


COACH_REGISTRY: Dict[str, type[BaseCoach]] = {
    "bad_call": BadCallCoaching,
    "suboptimal": SuboptimalCoaching,
    "format": FormatCoaching,
    "failure": FailureCoaching,
    "recovery": RecoveryCoaching,
}


def _resolve_parallel_capacity(worker: object) -> int:
    if worker is None:
        return 1
    get_capacity = getattr(worker, "get_capacity", None)
    if callable(get_capacity):
        return max(1, int(get_capacity()))
    if isinstance(worker, LMWorkerPool):
        return max(1, len(getattr(worker, "_workers", [])))
    return 1


class CoachingManager():

    shared_state : SharedCoachingState

    _current_task_description : Dict
    _tools : List
    router: CoachingRouter
    active : bool

    def __init__(self, ollama_worker : Union[LMWorker, LMWorkerPool]) -> None:
        self.shared_state = SharedCoachingState(ollama_worker)
        self.router = CoachingRouter()
        self.reset()
        self.logger = logging.getLogger("COACHING")
        self.max_parallel_requests = _resolve_parallel_capacity(ollama_worker)

        self.thread_running = False
        self._thread_started = False
        self.thread = threading.Thread(target=self._periodic_coaching, daemon=True)
        self.thread_exception = None
        self.exception_lock = threading.Lock()

    def reset(self):
        self.active = True

    def set_descriptions(self, desc : Dict, tools : List):
        self._current_task_description = desc
        self._tools = tools
        self.router.set_descriptions(desc)

    def _build_coach_session(self, coach_name: str) -> BaseCoach:
        try:
            coach_cls = COACH_REGISTRY[coach_name]
        except KeyError as exc:
            raise RuntimeError(f"Unknown coach '{coach_name}'") from exc
        return coach_cls(self.shared_state)
    
    def dispatch_request(self, request: CoachingRequest) -> None:
        try:
            coach_name = require_coach_name(request.terminal_event, request.focus)
            coach_session = self._build_coach_session(coach_name)

            # Building context
            stages_description = self._current_task_description["stages_description"]
            goal_description = stages_description[request.stage_id].get("goal_description")
            task_description = self._current_task_description.get("task_description")

            if stages_description is None or goal_description is None or task_description is None:
                raise RuntimeError("Error accessing stages / task data from coaching Manager")

            context = CoachingBuildContext(
                task_description=task_description,
                goal_description=goal_description,
                tools=self._tools,
                stages_description=stages_description,
            )

            coach_session.build_payload(
                request,
                context,
            )
            
        except Exception:
            self.shared_state.discard_request(request)
            raise

    def _wait_for_next_request(self) -> Optional[CoachingRequest]:
        with self.shared_state.dispatch_condition:
            while self.thread_running:
                if self.active:
                    request = self.shared_state.get_waiting_request(
                        self.max_parallel_requests
                    )
                    if request is not None:
                        return request
                self.shared_state.dispatch_condition.wait()
        return None

    def _periodic_coaching(self):
        self.thread_running = True
        try:
            while self.thread_running:
                request = self._wait_for_next_request()
                if request is None:
                    break

                self.logger.info(
                    "Start coaching type=%s request_id=%d node=%d target=%d stage=%d traj=%s",
                    request.coaching_type,
                    request.request_id,
                    request.terminal_node.get_id(),
                    request.target_node.get_id(),
                    request.stage_id,
                    request.traj_id
                )
                self.dispatch_request(request)
        except Exception as e:
            with self.exception_lock:
                self.thread_exception = e
        
        self.thread_running = False

    def _ensure_dispatcher_thread_started(self) -> None:
        if self.thread_exception is not None:
            raise self.thread_exception
        if self.thread_running or self._thread_started:
            return
        self.thread.start()
        self._thread_started = True


    def enqueue_terminal_node(
        self,
        terminal_node: Union[CommanderNode, AgentNode],
        terminal_event: CoachingTerminalEvent,
        status_dict: Optional[Dict] = None,
        error_descriptions: Optional[List[str]] = None,
    ) -> int:
        requests = self.router.build_requests(
            terminal_node,
            terminal_event,
            status_dict=status_dict,
            error_descriptions=error_descriptions,
        )
        if len(requests) == 0:
            self.logger.info(
                "No coaching request queued for node=%d stage=%d because no eligible request was produced for %s",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
                terminal_event.value
            )
            return 0
        return self._add_requests(requests)

    def enqueue_format_node(
        self,
        terminal_node: Union[CommanderNode, AgentNode],
    ) -> int:
        requests = self.router.build_format_requests(terminal_node)
        if len(requests) == 0:
            self.logger.info(
                "No format coaching request queued for node=%d stage=%d because no eligible request was produced",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
            )
            return 0
        return self._add_requests(requests)

    def _add_requests(self, requests: List[CoachingRequest]) -> int:
        for request in requests:
            require_coach_name(request.terminal_event, request.focus)
        for request in requests:
            self.shared_state.add_novel_trajectory(request)
        waiting_count, running_count, _ = self.shared_state.get_pending_summary()
        for idx, request in enumerate(requests, start=1):
            self.logger.info(
                "Queued coaching %d/%d type=%s request_id=%d node=%d target=%d stage=%d waiting=%d running=%d/%d",
                idx,
                len(requests),
                request.coaching_type,
                request.request_id,
                request.terminal_node.get_id(),
                request.target_node.get_id(),
                request.stage_id,
                waiting_count,
                running_count,
                self.max_parallel_requests,
            )
        self._ensure_dispatcher_thread_started()

        return len(requests)

    def is_coaching(self) -> bool:
        """
        Return True if a coaching is still in generation.
        """
        return self.shared_state.keep_alive()

    def format_debug_snapshot(self) -> str:
        return self.shared_state.format_debug_snapshot()

    def get_recent_coaching(self) -> List[FixedAnswer]:
        """
        Return a list of recent fixed nodes
        """
        answers = self.shared_state.get_waiting_answer()
        if answers:
            waiting_count, running_count, _ = self.shared_state.get_pending_summary()
            self.logger.info(
                "Retrieved %d completed coaching answers for reinjection (waiting=%d running=%d/%d)",
                len(answers),
                waiting_count,
                running_count,
                self.max_parallel_requests,
            )
        return answers
    
    def has_pending_answer(self) -> bool:
        return self.shared_state.has_waiting_answer()
    
