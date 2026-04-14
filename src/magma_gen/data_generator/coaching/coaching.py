# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from magma_core.workers import LMWorker
from magma_gen.data_generator.data_graph import FixedAnswer
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_bad_call import BadCallCoaching
from .coach_suboptimal import SuboptimalCoaching
from .coach_failure import FailureCoaching
from .coach_format import FormatCoaching
from .coach_recovery import RecoveryCoaching
from .coach_base import SharedCoachingState
from .coach_structure import CoachingRequest, CoachingTerminalEvent, RepairFocus
from .router import CoachingRouter

from typing import Dict, List, Optional, Union
import threading, logging, time

class CoachingManager():

    shared_state : SharedCoachingState

    _current_task_des_current_task_descriptioncription : Dict
    _tools : List
    router: CoachingRouter

    # Coachs
    bad_call_coach : BadCallCoaching
    suboptimal_coach : SuboptimalCoaching
    failure_coach : FailureCoaching
    recovery_coach : RecoveryCoaching
    format_coach : FormatCoaching
    active : bool

    def __init__(self, ollama_worker : LMWorker) -> None:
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

    def _describe_coaching_type(self, request: CoachingRequest) -> str:
        return f"{request.terminal_event.value}:{request.focus.value}"

    def _resolve_coach_name(self, request: CoachingRequest) -> str:
        if request.focus in {
            RepairFocus.BAD_CALL_FIX,
            RepairFocus.BAD_CALL_FIX_WITH_RECOVERY,
        }:
            return "bad_call"

        if request.focus in {
            RepairFocus.INJECTION_DIVERGENCE,
            RepairFocus.RECOVER_PLANNER_ERROR,
            RepairFocus.INFORM_PLANNER_ERROR,
        }:
            if request.terminal_event not in {
                CoachingTerminalEvent.FAILURE,
                CoachingTerminalEvent.NO_ACTION,
                CoachingTerminalEvent.EXCEEDED,
            }:
                raise RuntimeError(
                    f"Unexpected event {request.terminal_event} for recovery focus {request.focus}"
                )
            return "recovery"

        if request.focus == RepairFocus.MISSING_ACTION_FIX:
            if request.terminal_event != CoachingTerminalEvent.NO_ACTION:
                raise RuntimeError(
                    f"Unexpected event {request.terminal_event} for missing-action focus {request.focus}"
                )
            return "failure"

        if request.terminal_event == CoachingTerminalEvent.FORMAT_ERROR:
            if request.focus != RepairFocus.FORMAT_FIX:
                raise RuntimeError(
                    f"Unexpected focus {request.focus} for format event {request.terminal_event}"
                )
            return "format"

        if request.terminal_event == CoachingTerminalEvent.FINISH_SUBOPTIMAL:
            if request.focus != RepairFocus.GENERIC_DIVERGENCE:
                raise RuntimeError(
                    f"Unexpected focus {request.focus} for suboptimal event {request.terminal_event}"
                )
            return "suboptimal"

        if request.terminal_event == CoachingTerminalEvent.FAILURE:
            if request.focus in {
                RepairFocus.GENERIC_DIVERGENCE,
                RepairFocus.TEXT_ONLY_REWRITE,
            }:
                return "failure"

        raise RuntimeError(
            f"No coach associated with terminal_event={request.terminal_event.value} focus={request.focus.value}"
        )

    def dispatch_request(self, request: CoachingRequest) -> None:
        if not self.shared_state.someone_coaching():
            self.shared_state.set_active_request(request)
        else:
            active_request = self.shared_state.get_sended_view()
            if active_request is not request:
                raise RuntimeError("Trying to dispatch a coaching request while another one is active")

        try:
            coach_name = self._resolve_coach_name(request)
            if coach_name == "bad_call":
                self.bad_call_coach.build_payload(
                    request,
                    self._current_task_description["stages_description"][request.stage_id]["goal_description"],
                    self._tools,
                    self._current_task_description["stages_description"],
                )
            elif coach_name == "suboptimal":
                self.suboptimal_coach.build_payload(
                    request,
                    self._current_task_description["task_description"],
                )
            elif coach_name == "format":
                self.format_coach.build_payload(
                    request,
                    self._current_task_description["stages_description"][request.stage_id]["goal_description"],
                    self._tools,
                )
            elif coach_name == "failure":
                self.failure_coach.build_payload(
                    request,
                    self._current_task_description["stages_description"][request.stage_id]["goal_description"],
                    self._tools,
                    self._current_task_description["stages_description"],
                )
            elif coach_name == "recovery":
                self.recovery_coach.build_payload(
                    request,
                    self._current_task_description["stages_description"][request.stage_id]["goal_description"],
                    self._tools,
                    self._current_task_description["stages_description"],
                )
            else:
                raise RuntimeError(f"Unknown coach '{coach_name}'")
        except Exception:
            active_request = None
            if self.shared_state.someone_coaching():
                active_request = self.shared_state.get_sended_view()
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
                                self._describe_coaching_type(request),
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
            self._resolve_coach_name(request)
        for request in requests:
            self.shared_state.add_novel_trajectory(request)
        waiting_count, is_running, waiting_answer_count = self.shared_state.get_pending_summary()
        for idx, request in enumerate(requests, start=1):
            self.logger.info(
                "Queued coaching %d/%d type=%s node=%d target=%d stage=%d waiting=%d running=%s buffered_results=%d",
                idx,
                len(requests),
                self._describe_coaching_type(request),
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
    
