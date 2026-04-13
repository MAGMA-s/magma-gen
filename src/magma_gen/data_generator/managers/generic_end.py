# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Any, Tuple, Optional, Union
from concurrent.futures import Future
from abc import ABC, abstractmethod
import logging
from dataclasses import dataclass

from ..data_graph import FixedAnswer
from ..coaching import CoachingManager
from ..coaching.coach_structure import CoachingTerminalEvent, StepStatusSummary
from .generic_graph import BaseGraphManager
from .counter import CounterManager, FinishedTrajectory

from magma_core.base.data_structures import (
     ToolStatus, StageSuccess, StageState, ToolErrorFlag,
      UserInstruction,  StatusReturn, EmptyInstruction
)
from magma_core.workers import LMWorker
from magma_core.protocol.payload.user_sim_payload import SimulateUserPayload

# Hardcoded V1 limits until the coaching budget is promoted to the public
# generation config. The stage budget is intentionally conservative: if a stage
# keeps consuming coaching without later successes, we stop feeding it more.
MAX_PENDING_COACHING_PER_STAGE = 20
MAX_UNPROVEN_COACHING_PER_STAGE = 20


@dataclass(frozen=True)
class CompletionEvent:
    node_id: int
    stage_id: int
    route: str

class BaseNodeEndManager(ABC):

    worker : LMWorker
    coaching_manager : Optional[CoachingManager]
    graph_manager : BaseGraphManager
    counter_manager : CounterManager
    deactivate_coaching : bool
    progress_logger : logging.Logger
    completion_events : List[CompletionEvent]

    def __init__(self, graph_manager : BaseGraphManager, coaching_manager : Optional[CoachingManager], ollama_worker : LMWorker, counter_manager : CounterManager) -> None:
        self.worker = ollama_worker
        self.coaching_manager = coaching_manager
        self.graph_manager = graph_manager
        self.counter_manager = counter_manager
        self.deactivate_coaching = False
        self.logger = logging.getLogger("FLOW")
        self.progress_logger = logging.getLogger("PROGRESS")
        # Completion events are buffered so the runner can emit a single grouped
        # terminal line per batch instead of one `DONE` line per node.
        self.completion_events = []

    def _record_completion_route(
        self,
        node_id: int,
        stage_id: int,
        route: str,
    ) -> None:
        self.completion_events.append(CompletionEvent(
            node_id=node_id,
            stage_id=stage_id,
            route=route,
        ))

    def pop_completion_events(self) -> List[CompletionEvent]:
        out = self.completion_events.copy()
        self.completion_events.clear()
        return out

    def _can_send_to_coaching(self, commander_node: Any, stage_id: int) -> bool:
        if self.coaching_manager is None or self.deactivate_coaching:
            return False

        # A coached node is already the output of a previous coaching attempt.
        # Re-coaching it again makes loops much more likely and quickly burns
        # the per-stage budget we are trying to protect here.
        if commander_node.coached_node:
            self.logger.info(
                "Skipping coaching for node %d at stage %d because it already comes from coaching",
                commander_node.id,
                stage_id,
            )
            return False

        budget = self.counter_manager.get_coaching_budget(stage_id)
        if (
            budget.pending >= MAX_PENDING_COACHING_PER_STAGE
            or budget.unproven >= MAX_UNPROVEN_COACHING_PER_STAGE
        ):
            self.logger.info(
                (
                    "Skipping coaching for node %d at stage %d because the stage budget is exhausted "
                    "(pending=%d/%d, completed=%d, success=%d, unproven=%d/%d)"
                ),
                commander_node.id,
                stage_id,
                budget.pending,
                MAX_PENDING_COACHING_PER_STAGE,
                budget.completed,
                budget.success,
                budget.unproven,
                MAX_UNPROVEN_COACHING_PER_STAGE,
            )
            return False

        return True

    def _mark_node_sent_to_coaching(self, commander_node: Any, stage_id: int, nb_requests: int):
        # The counter update is kept here so every coaching entry point shares
        # the same logging and the pending budget reported in the logs matches
        # the exact state seen by the rest of the pipeline.
        self.counter_manager.count_coaching_per_stage(stage_id, nb_requests)
        budget = self.counter_manager.get_coaching_budget(stage_id)
        self.logger.info(
            (
                "Node %d sent %d coaching request(s) for stage %d (node stage %d). "
                "Pending coaching=%d, completed=%d, success=%d, unproven=%d"
            ),
            commander_node.id,
            nb_requests,
            stage_id,
            commander_node.get_stage_id(),
            budget.pending,
            budget.completed,
            budget.success,
            budget.unproven,
        )

    def _attach_step_summary(self, commander_node: Any, status: ToolStatus) -> None:
        commander_node.set_step_summary(
            StepStatusSummary(
                error_flags=status.error_flags.copy(),
                results=status.result.copy(),
                stage_success=status.stage_success,
                stage_state=status.stage_state,
            )
        )

    def _has_single_bad_call_summary(self, commander_node: Any) -> bool:
        step_summary = getattr(commander_node, "step_summary", None)
        if step_summary is None or not step_summary.is_single_tool():
            return False
        return step_summary.get_single_error_flag() == ToolErrorFlag.BAD_CALL

    def _has_single_planner_error_summary(self, commander_node: Any) -> bool:
        step_summary = getattr(commander_node, "step_summary", None)
        if step_summary is None or not step_summary.is_single_tool():
            return False
        return step_summary.get_single_error_flag() == ToolErrorFlag.PLANNER_ERROR

    def _prune_consecutive_bad_calls(
        self,
        commander_node: Any,
        status: ToolStatus,
    ) -> None:
        """
        Force the exceed of a trajectory in case of two consecutively bad call.
        It will be handled by the bad-call coach as one fix-with-recovery request.
        """
        if not status.has_single_error_flag(ToolErrorFlag.BAD_CALL):
            return

        parent_running_node = commander_node.get_last_commander_parent()
        if parent_running_node is None:
            return

        if parent_running_node.get_stage_id() != commander_node.get_stage_id():
            return

        if not self._has_single_bad_call_summary(parent_running_node):
            return

        self.logger.info(
            (
                "Force exceeded pruning on node %d stage %d because it repeats a consecutive "
                "single-tool bad_call after parent node %d"
            ),
            commander_node.get_id(),
            commander_node.get_stage_id(),
            parent_running_node.get_id(),
        )
        status.stage_success = StageSuccess.ONGOING
        status.stage_state = StageState.EXCEEDED

    def _prune_consecutive_planner_errors(
        self,
        commander_node: Any,
        status: ToolStatus,
    ) -> None:
        """
        Force the exceed of a trajectory in case of two consecutive planner
        errors so the recovery router can handle them through the same terminal
        event path as other pruned trajectories.
        """
        if not status.has_single_error_flag(ToolErrorFlag.PLANNER_ERROR):
            return

        parent_running_node = commander_node.get_last_commander_parent()
        if parent_running_node is None:
            return

        if parent_running_node.get_stage_id() != commander_node.get_stage_id():
            return

        if not self._has_single_planner_error_summary(parent_running_node):
            return

        self.logger.info(
            (
                "Force exceeded pruning on node %d stage %d because it repeats a consecutive "
                "single-tool planner_error after parent node %d"
            ),
            commander_node.get_id(),
            commander_node.get_stage_id(),
            parent_running_node.get_id(),
        )
        status.stage_success = StageSuccess.ONGOING
        status.stage_state = StageState.EXCEEDED

    def _try_enqueue_terminal_coaching(
        self,
        commander_node: Any,
        terminal_event: Optional[CoachingTerminalEvent],
        stage_id: int,
        status_dict: Optional[Dict],
        error_descriptions: Optional[List[str]],
    ) -> int:
        if terminal_event is None or not self._can_send_to_coaching(commander_node, stage_id):
            return 0

        added = self.coaching_manager.enqueue_terminal_node(  # type: ignore[union-attr]
            commander_node,
            terminal_event,
            status_dict=status_dict,
            error_descriptions=error_descriptions,
        )
        if added > 0:
            self._mark_node_sent_to_coaching(commander_node, stage_id, added)
        return added

    def try_enqueue_format_coaching(self, commander_node: Any) -> int:
        stage_id = commander_node.get_stage_id()
        if not self._can_send_to_coaching(commander_node, stage_id):
            return 0

        added = self.coaching_manager.enqueue_format_node(  # type: ignore[union-attr]
            commander_node,
        )
        if added > 0:
            self._mark_node_sent_to_coaching(commander_node, stage_id, added)
        return added

    def _is_valid_coaching_proposal(self, proposed_answer: Optional[Dict[str, Any]]) -> bool:
        if proposed_answer is None:
            return False
        if proposed_answer.get("think") is None or proposed_answer.get("say") is None:
            return False
        return isinstance(proposed_answer.get("action"), dict)

    @abstractmethod
    def has_coaching_pending(self) -> bool:
        raise NotImplementedError("This is not supported for this type of end manager")
    
    @abstractmethod
    def extract_coaching_pending_nodes(self, max_update_size : int) -> List:
        raise NotImplementedError("This is not supported for this type of end manager")
    

    ######## HANDLING END OF NODE FROM MANISKILL #############

    def node_ended(self, node_id : int, status : ToolStatus) -> bool:
        """
        Mark the node as ended and compute pending updates.
        """

        commander_node = self.graph_manager.node_ended(node_id)
        self._prune_consecutive_bad_calls(commander_node, status)
        self._prune_consecutive_planner_errors(commander_node, status)

        status_dict: Optional[Dict]
        if status.mess is None:
            status_dict = None
        else:
            status_dict = self.graph_manager._build_status(status, commander_node)

        self._attach_step_summary(commander_node, status)

        if status.has_single_planner_error():
            commander_node.mark_a_planning_error()
 
        # print(commander_node.answer.to_dict())
        # print(commander_node.to_string())

        ######### SUCCESS ###############
        if status.stage_success == StageSuccess.FINISH:
            precedent_situation = commander_node.get_situation()
            next_situation = status.get_mixed_next_situation(precedent_situation)
            if next_situation:
                #We have some attributes modification to apply
                next_situation.apply_attributes_modif(status.attributes_modif)

            override_status = None
            trajectory_has_planning_error = commander_node.got_a_planning_error() is not None

            # 1 - Verify Optimality

            if status.stage_state == StageState.ACCEPTABLE or status.stage_state == StageState.EXCEEDED:
                if trajectory_has_planning_error:
                    self.logger.info(
                        (
                            "Node %d completed stage %d after a planner error earlier in the trajectory; "
                            "keeping it optimal and skipping suboptimal coaching"
                        ),
                        node_id,
                        status.stage_id,
                    )
                    commander_node.mark_as_optimal()
                else:
                    #This means that the current agent steps has took more steps than targetted
                    self._try_enqueue_terminal_coaching(
                        commander_node,
                        CoachingTerminalEvent.FINISH_SUBOPTIMAL,
                        status.stage_id,
                        status_dict,
                        status.error_descriptions,
                    )
                    commander_node.mark_as_non_optimal()
            else:
                commander_node.mark_as_optimal()

            # 2 - Pass to the next stage

            if next_situation is None:
                self.logger.info("Node %d has completed the full task", node_id)
            else:
                self.logger.info("Node %d has completed stage %d", node_id, status.stage_id)


            if next_situation is not None and isinstance(next_situation.instruction, EmptyInstruction): #automatic instruction building from return
                if status.mess == None:
                    raise RuntimeError(f"[RUNNER] Use of automatic instruction building but no return message was found")
                
                override_status=status_dict
            
            if precedent_situation.flag_answer_to_user: #Generate an additional step for the model to answer to the user that's it have finished.
                # We need to indicates to the counting manager that we have some additionals in compute
                
                self.counter_manager.mark_an_additional_node(status.stage_id, node_id)
                
                self.graph_manager.create_alt_situation_node(
                    next_situation = next_situation,
                    parent = commander_node,
                    return_status=status_dict or {},
                    attributes_modification=status.attributes_modif
                )
                self._record_completion_route(
                    node_id=node_id,
                    stage_id=status.stage_id,
                    route="success->additional_answer",
                )
                
            else:
                self.counter_manager.add_finished_node(FinishedTrajectory(
                    next_situation=next_situation, # could be none to mark as the final stage
                    terminal_node=commander_node,
                    override_instruction=StatusReturn(override_status) if override_status else None,
                    optimal= commander_node.stage_end == 2
                ), add=False)
                route = "success->task_complete" if next_situation is None else f"success->stage_{status.stage_id+1}"
                if commander_node.stage_end == 1:
                    route = f"success->acceptable::{route}"
                self._record_completion_route(
                    node_id=node_id,
                    stage_id=status.stage_id,
                    route=route,
                )
            return True
            
        ############ FAILURE (Catastrophic) ###########
        elif status.stage_success == StageSuccess.FAILED:
            queued_coaching_requests = self._try_enqueue_terminal_coaching(
                commander_node,
                CoachingTerminalEvent.FAILURE,
                status.stage_id,
                status_dict,
                status.error_descriptions,
            )
            commander_node.mark_as_error()
            self._record_completion_route(
                node_id=node_id,
                stage_id=status.stage_id,
                route="failure->coaching" if queued_coaching_requests > 0 else "failure",
            )
            return True

        ########### ONGOING (Stage not done) ###########
        else : #step is ongoing
            
            # 1 - Verify if exceeded
            if status.stage_state == StageState.EXCEEDED or status.stage_state == StageState.EXCEEDED_OPTIMAL:
                #no success and step exceed
                queued_coaching_requests = self._try_enqueue_terminal_coaching(
                    commander_node,
                    CoachingTerminalEvent.EXCEEDED,
                    status.stage_id,
                    status_dict,
                    status.error_descriptions,
                )
                commander_node.mark_as_error()
                self._record_completion_route(
                    node_id=node_id,
                    stage_id=status.stage_id,
                    route="exceeded->coaching" if queued_coaching_requests > 0 else "exceeded",
                )
                return True
            
            # 2 - If not exceeded, We verify if the node had an action.
            action = commander_node.get_data()['action']
            if action == {}: #No tool called - need for user answer
                task_scenario = commander_node.get_situation().user_scenario
                
                if task_scenario != "none": # Depreciated.
                    raise NotImplementedError("We are working to un-use this")
                    payload = SimulateUserPayload(
                        user_scenario=task_scenario,
                        model_answer=commander_node.get_data()['say'],
                        id=node_id
                    )

                    self.graph_manager.add_new_running_nodes([commander_node])
                    self.logger.info(
                        "Node %d on stage %d waits for simulated user answer (scenario=%s)",
                        node_id,
                        status.stage_id,
                        task_scenario,
                    )
                    self.worker.submit(payload, callback=self._on_user_answer_done)

                # The agent does not call an action whereas it need to complete a goal.
                self.logger.info(
                    "Node %d on stage %d returned an empty action without user scenario and is marked as error",
                    node_id,
                    status.stage_id,
                )
                queued_coaching_requests = self._try_enqueue_terminal_coaching(
                    commander_node,
                    CoachingTerminalEvent.NO_ACTION,
                    status.stage_id,
                    status_dict,
                    status.error_descriptions,
                )
                commander_node.mark_as_error()
                self._record_completion_route(
                    node_id=node_id,
                    stage_id=status.stage_id,
                    route="empty-action->coaching" if queued_coaching_requests > 0 else "empty-action",
                )
                return True
                
                
            else:
                # a tool was executed, step is not finish so we continue
                situation = commander_node.get_situation()
                situation.apply_attributes_modif(status.attributes_modif)
                # print("- continue")
                self.logger.info(
                    "Node %d on stage %d continues to the next step after executor feedback",
                    node_id,
                    status.stage_id,
                )
                self.graph_manager.create_situation_node(
                    situation,
                    parent_node=commander_node,
                    override_instruction=StatusReturn(status_dict) if status_dict is not None else None,
                    reset_step=False,
                )
            # print(f"The env {env_id} prending update : ", status_dict)
        return True


    def _on_user_answer_done(self, fut : Future[Tuple[int,str]]):
        """
        Callback function to handle asynchron return from the LMWorker when the request is for a simulated user answer
        """
        node_id, user_answer = fut.result()
        commander_node = self.graph_manager.node_ended(node_id)
        if not "STOP" in user_answer:
            self.graph_manager.create_situation_node(
                commander_node.get_situation(),
                parent_node=commander_node,
                override_instruction=UserInstruction(user_answer),
                reset_step=False,
            )

    @abstractmethod
    def add_coaching_nodes(self, coaching_answers : List[FixedAnswer]):
        """
        Create node from the coaching answers and add them to the graph.
        """
        raise NotImplementedError
