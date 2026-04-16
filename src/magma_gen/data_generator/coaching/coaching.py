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
from .coach_base import SharedCoachingState
from .coach_structure import CoachingRequest, CoachingTerminalEvent, require_coach_name
from .router import CoachingRouter

from typing import Dict, List, Optional, Union
import threading, logging, time

class CoachingManager():

    shared_state : SharedCoachingState

    _current_task_description : Dict
    _tools : List
    router: CoachingRouter

    # Coaches
    bad_call_coach : BadCallCoaching
    suboptimal_coach : SuboptimalCoaching
    failure_coach : FailureCoaching
    recovery_coach : RecoveryCoaching
    format_coach : FormatCoaching
    active : bool

    def __init__(self, ollama_worker : LMWorker | LMWorkerPool) -> None:
        self.shared_state = SharedCoachingState(ollama_worker)
        self.bad_call_coach = BadCallCoaching(self.shared_state)
        self.suboptimal_coach = SuboptimalCoaching(self.shared_state)
        self.failure_coach = FailureCoaching(self.shared_state)
        self.recovery_coach = RecoveryCoaching(self.shared_state)
        self.format_coach = FormatCoaching(self.shared_state)
        self.router = CoachingRouter()
        self.reset()
        self.logger = logging.getLogger("COACHING")

        self.thread_running = False
        self.thread = threading.Thread(target=self._periodic_coaching, args=(5,), daemon=True)
        self.thread_exception = None
        self.exception_lock = threading.Lock()

    def reset(self):
        self.active = True

    def set_descriptions(self, desc : Dict, tools : List):
        self._current_task_description = desc
        self._tools = tools
        self.router.set_descriptions(desc)

    def dispatch_request(self, request: CoachingRequest) -> None:
        if not self.shared_state.someone_coaching():
            self.shared_state.set_active_request(request)
        else:
            active_request = self.shared_state.get_active_request()
            if active_request is not request:
                raise RuntimeError("Trying to dispatch a coaching request while another one is active")

        try:
            coach_name = require_coach_name(request.terminal_event, request.focus)
            stages_description = self._current_task_description["stages_description"]
            goal_description = stages_description[request.stage_id]["goal_description"]
            if coach_name == "bad_call":
                self.bad_call_coach.build_payload(
                    request,
                    goal_description,
                    self._tools,
                    stages_description,
                )
            elif coach_name == "suboptimal":
                self.suboptimal_coach.build_payload(
                    request,
                    self._current_task_description["task_description"],
                )
            elif coach_name == "format":
                self.format_coach.build_payload(
                    request,
                    goal_description,
                    self._tools,
                )
            elif coach_name == "failure":
                self.failure_coach.build_payload(
                    request,
                    goal_description,
                    self._tools,
                    stages_description,
                )
            elif coach_name == "recovery":
                self.recovery_coach.build_payload(
                    request,
                    goal_description,
                    self._tools,
                )
            else:
                raise RuntimeError(f"Unknown coach '{coach_name}'")
        except Exception:
            active_request = None
            if self.shared_state.someone_coaching():
                active_request = self.shared_state.get_active_request()
            if active_request is request:
                self.shared_state.clear_active_request()
            raise

    def _periodic_coaching(self, interval : float):
        self.thread_running = True
        try:
            while self.thread_running:
                start_time = time.time()
                if self.active:
                    if not self.shared_state.someone_coaching():
                        request = self.shared_state.get_for_coaching()
                        if request is not None:
                            waiting_count, _, waiting_answer_count = self.shared_state.get_pending_summary()
                            self.logger.info(
                                "Start coaching type=%s node=%d target=%d stage=%d traj=%s waiting=%d buffered_results=%d",
                                request.coaching_type,
                                request.terminal_node.get_id(),
                                request.target_node.get_id(),
                                request.stage_id,
                                request.traj_id,
                                waiting_count,
                                waiting_answer_count,
                            )
                            self.dispatch_request(request)

                elapsed = time.time() - start_time
                sleep_time = max(0, interval - elapsed)
                time.sleep(sleep_time)
        except Exception as e:
            with self.exception_lock:
                self.thread_exception = e
        
        self.thread_running = False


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
        waiting_count, is_running, waiting_answer_count = self.shared_state.get_pending_summary()
        for idx, request in enumerate(requests, start=1):
            self.logger.info(
                "Queued coaching %d/%d type=%s node=%d target=%d stage=%d waiting=%d running=%s buffered_results=%d",
                idx,
                len(requests),
                request.coaching_type,
                request.terminal_node.get_id(),
                request.target_node.get_id(),
                request.stage_id,
                waiting_count,
                is_running,
                waiting_answer_count,
            )
        if not self.thread_running:
            if self.thread_exception is not None:
                raise self.thread_exception
            self.thread.start()

        return len(requests)

    def is_coaching(self) -> bool:
        """
        Return True if a coaching is still in generation.
        """
        return self.shared_state.keep_alive()

    def get_recent_coaching(self) -> List[FixedAnswer]:
        """
        Return a list of recent fixed nodes
        """
        answers = self.shared_state.get_waiting_answer()
        if answers:
            waiting_count, is_running, _ = self.shared_state.get_pending_summary()
            self.logger.info(
                "Retrieved %d completed coaching answers for reinjection (waiting=%d running=%s)",
                len(answers),
                waiting_count,
                is_running,
            )
        return answers
    
    def has_pending_answer(self) -> bool:
        return self.shared_state.has_waiting_answer()
    
