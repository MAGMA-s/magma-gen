# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from magma_core.workers import LMWorker
from magma_gen.data_generator.data_graph import FixedAnswer
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_suboptimal import SuboptimalCoaching
from .coach_failure import FailureCoaching
from .coach_recovery import RecoveryCoaching
from .coach_base import SharedCoachingState
from .coach_structure import CoachingFamily, CoachingRequest, CoachingTerminalEvent
from .router import CoachingRouter

from typing import Dict, List, Optional, Union
import threading, logging, time

class CoachingManager():

    shared_state : SharedCoachingState

    _current_task_des_current_task_descriptioncription : Dict
    _tools : List
    router: CoachingRouter

    # Coachs
    suboptimal_coach : SuboptimalCoaching
    failure_coach : FailureCoaching
    recovery_coach : RecoveryCoaching

    active : bool

    def __init__(self, ollama_worker : LMWorker) -> None:
        self.shared_state = SharedCoachingState(ollama_worker)
        self.suboptimal_coach = SuboptimalCoaching(self.shared_state)
        self.failure_coach = FailureCoaching(self.shared_state)
        self.recovery_coach = RecoveryCoaching(self.shared_state)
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
        return f"{request.family.value}:{request.focus.value}"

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
                            if request.family == CoachingFamily.SUBOPTIMAL:
                                self.suboptimal_coach.build_payload(
                                    request,
                                    self._current_task_description["task_description"],
                                )
                            else:
                                self.failure_coach.build_payload(
                                    request,
                                    self._current_task_description["stages_description"][request.stage_id]["goal_description"],
                                    self._tools,
                                    self._current_task_description["stages_description"],
                                    recovery_helper=self.recovery_coach,
                                )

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
    ) -> bool:
        request = self.router.build_request(
            terminal_node,
            terminal_event,
            status_dict=status_dict,
            error_descriptions=error_descriptions,
        )
        if request is None:
            self.logger.info(
                "Coaching request not queued for node=%d stage=%d because no eligible request was produced",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
            )
            return False
        return self._add(request)

    def _add(self, request : CoachingRequest) -> bool:
        self.shared_state.add_novel_trajectory(request)
        waiting_count, is_running, waiting_answer_count = self.shared_state.get_pending_summary()
        self.logger.info(
            "Queued coaching type=%s node=%d target=%d stage=%d waiting=%d running=%s buffered_results=%d",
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

        return True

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
    
