# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from magma_core.workers import LMWorker
from magma_gen.data_generator.data_graph import WaitingTrajectory, FixedAnswer, FailedTrajectory, CoachingTrajectory, RecoverTrajectory
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_suboptimal import SuboptimalCoaching
from .coach_failure import FailureCoaching
from .coach_recovery import RecoveryCoaching
from .coach_base import SharedCoachingState

from typing import Dict, List, Optional, Union
import threading, logging, time

class CoachingManager():

    shared_state : SharedCoachingState

    _current_task_des_current_task_descriptioncription : Dict
    _tools : List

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

    def _is_composite_stage(self, stage_id: int) -> bool:
        stages_description = self._current_task_description.get("stages_description", [])
        if stage_id < 0 or stage_id >= len(stages_description):
            return False
        return len(stages_description[stage_id].get("composite", [])) > 0

    def _describe_coaching_type(self, waiting_traj: CoachingTrajectory) -> str:
        if isinstance(waiting_traj, WaitingTrajectory):
            return "suboptimal"
        if isinstance(waiting_traj, FailedTrajectory):
            return "failure"
        if isinstance(waiting_traj, RecoverTrajectory):
            return "recovery"
        return waiting_traj.__class__.__name__

    def _periodic_coaching(self, interval : float):
        self.thread_running = True
        try:
            while self.thread_running:
                start_time = time.time()
                if self.active:
                    if not self.shared_state.someone_coaching():
                        waiting_traj = self.shared_state.get_for_coaching()
                        if not waiting_traj is None:
                            waiting_count, _, waiting_answer_count = self.shared_state.get_pending_summary()
                            self.logger.info(
                                "Start coaching type=%s node=%d stage=%d traj=%s waiting=%d buffered_results=%d",
                                self._describe_coaching_type(waiting_traj),
                                waiting_traj.node.id,
                                waiting_traj.node.get_stage_id(),
                                waiting_traj.traj_id,
                                waiting_count,
                                waiting_answer_count,
                            )
                            if isinstance(waiting_traj, WaitingTrajectory):
                                self.suboptimal_coach.build_payload(waiting_traj, self._current_task_description["task_description"])
                            elif isinstance(waiting_traj, FailedTrajectory):
                                self.failure_coach.build_payload(
                                    waiting_traj,
                                    self._current_task_description["stages_description"][waiting_traj.stage_id]["goal_description"],
                                    self._tools
                                )
                            elif isinstance(waiting_traj, RecoverTrajectory):
                                self.recovery_coach.build_payload(waiting_traj)
                            else:
                                raise RuntimeError(f"[COACHING] Unknown traj type {type(waiting_traj)}")

                elapsed = time.time() - start_time
                sleep_time = max(0, interval - elapsed)
                time.sleep(sleep_time)
        except Exception as e:
            with self.exception_lock:
                self.thread_exception = e
        
        self.thread_running = False


    ################ STARTING COACHING FUNCTION ######################

    def add_non_optimal_trajectory(
            self,
            terminal_node : Union[CommanderNode, AgentNode],
            error_descriptions: Optional[List[str]] = None,
        ) -> bool:
        """
        Allows to pass a terminal node which end a trajectory in a non-optimal state.
        Return True if the trjaectory was added to the waiting list.
        False means that we already solve a node which is present in the trajectory you tried to optimize.
        """
        if self._is_composite_stage(terminal_node.get_stage_id()):
            # TODO: support StageComposite in coaching.
            self.logger.info(
                "Skipping non-optimal coaching for composite stage %d",
                terminal_node.get_stage_id(),
            )
            return False
        element = self.suboptimal_coach.add_non_optimal_trajectory(
            terminal_node,
            self._current_task_description["stages_description"],
            error_descriptions=error_descriptions,
        )
        if element is None:
            self.logger.info(
                "Non-optimal coaching request not queued for node=%d stage=%d because no eligible trajectory was produced",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
            )
            return False
        return self._add(element)

    def add_failed_trajectory(
            self,
            terminal_node : Union[CommanderNode, AgentNode],
            stage_id : int,
            exceeds : bool,
            error_descriptions: Optional[List[str]] = None,
        ) -> bool:
        """
        Launch a coaching for a failed trajectory node. 
        Currently supporting only 1-length traj on text-only stage.
        """
        if self._is_composite_stage(stage_id):
            # TODO: support StageComposite in coaching.
            self.logger.info(
                "Skipping failure coaching for composite stage %d",
                stage_id,
            )
            return False
        element = self.failure_coach.add_failed_trajectory(
            terminal_node,
            stage_id,
            self._current_task_description["stages_description"],
            exceeds,
            error_descriptions=error_descriptions,
        )
        if element is None:
            self.logger.info(
                "Failure coaching request not queued for node=%d stage=%d exceeds=%s because no eligible trajectory was produced",
                terminal_node.get_id(),
                stage_id,
                exceeds,
            )
            return False
        return self._add(element)
    
    def add_planning_error_trajectory(
            self,
            terminal_node : Union[CommanderNode, AgentNode],
            status_dict : Dict,
            error_descriptions: Optional[List[str]] = None,
        ):
        """
        Send a trajectory to the recovery coaching system.
        Allows to generate alternative path to make the model recover from this bad state.
        """
        if self._is_composite_stage(terminal_node.get_stage_id()):
            # TODO: support StageComposite in coaching.
            self.logger.info(
                "Skipping recovery coaching for composite stage %d",
                terminal_node.get_stage_id(),
            )
            return False
        element = self.recovery_coach.add_planner_error_trajectory(
            terminal_node,
            status_dict,
            error_descriptions=error_descriptions,
        )
        if element is None:
            self.logger.info(
                "Recovery coaching request not queued for node=%d stage=%d because no eligible trajectory was produced",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
            )
            return False
        return self._add(element)
        
    ######################

    def _add(self, element : Optional[CoachingTrajectory]) -> bool:
        if element is None:
            self.logger.info("Coaching request produced no trajectory and was not queued")
            return False

        self.shared_state.add_novel_trajectory(element)
        waiting_count, is_running, waiting_answer_count = self.shared_state.get_pending_summary()
        self.logger.info(
            "Queued coaching type=%s node=%d stage=%d waiting=%d running=%s buffered_results=%d",
            self._describe_coaching_type(element),
            element.node.get_id(),
            element.node.get_stage_id(),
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
    
