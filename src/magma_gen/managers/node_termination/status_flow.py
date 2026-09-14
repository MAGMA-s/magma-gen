# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from concurrent.futures import Future
from typing import Dict, Optional, Tuple, List

from magma_core.simulation.data_structures import (
    EmptyInstruction,
    StageState,
    StageSuccess,
    StatusReturn,
    ToolErrorFlag,
    ToolStatus,
    UserInstruction,
)
from magma_core.simulation.skills import DeferredInputTransition, SkillStateRef, SkillStatusEvent
from magma_gen.graph import (
    AgentNode,
    StageContinuation,
    StageEndStatus,
    StepStatusSummary,
)
from magma_gen.managers.counter import FinishedTrajectory
from magma_gen.coaching.coach_structure import CoachingTerminalEvent

from .mixin_base import NodeEndManagerMixin

# Hardcoded V1 limits until the coaching budget is promoted to generation
# config. The stage budget is conservative: if coaching does not later create
# successes, we stop feeding more nodes into that stage.
MAX_PENDING_COACHING_PER_STAGE = 20
MAX_UNPROVEN_COACHING_PER_STAGE = 20


class NodeEndStatusFlowMixin(NodeEndManagerMixin):
    """
    Interprets executor ToolStatus and mutates graph/counter state.

    This is the normal non-coaching execution path: success, catastrophic
    failure, ongoing continuation, and terminal pruning.
    """

    def node_ended(self, node_id: int, event: SkillStatusEvent) -> bool:
        """
        Mark one executed AgentNode as completed and route its ToolStatus.
        """
        status = event.status
        agent_node = self.graph_manager.node_ended(node_id)
        agent_node.set_executed_answer(event.executed_answer)
        agent_node.set_output_skill_state_ref(event.state_ref)
        self._prune_consecutive(agent_node, status, ToolErrorFlag.BAD_CALL)

        status_dict = status.build_dict_return(agent_node.get_executed_answer())

        if status.failure_reason:
            if status_dict is None:
                status_dict = {}
            status_dict["failure_reason"] = status.failure_reason

        #Store a compact ToolStatus summary on the node for pruning decisions.
        agent_node.set_step_summary(
            StepStatusSummary(
                per_robot_status=status.robots_status,
                stage_success=status.stage_success,
                stage_state=status.stage_state,
                tool_calls=status.tool_calls,
                forgiven_tool_calls=status.forgiven_tool_calls,
                failure_reason=status.failure_reason,
                failure_diagnostics=status.failure_diagnostics,
                reward=status.reward,
            )
        )
        if status.stage_success == StageSuccess.FINISH:
            return self._handle_stage_success(
                node_id,
                agent_node,
                status,
                status_dict,
                event.state_ref,
                event.has_suspended_work,
            )

        if status.stage_success == StageSuccess.FAILED:
            return self._handle_stage_failure(node_id, agent_node, status, status_dict)

        return self._handle_ongoing_stage(node_id, agent_node, status, status_dict)

    def publish_deferred_input(
        self,
        node_id: int,
        transition: DeferredInputTransition,
    ) -> bool:
        """Append a captured answer, then expose its delayed stage instruction."""

        running_node = self.graph_manager.get_running_node(node_id)
        stage_id = running_node.get_stage_id()
        self.counter_manager.count_pending_per_stage(stage_id)
        reservation_handed_off = False
        try:
            agent_node = self.graph_manager.node_ended(node_id)
            agent_node.set_output_skill_state_ref(transition.state_ref)
            agent_node.set_step_summary(
                StepStatusSummary(
                    per_robot_status=[],
                    stage_success=StageSuccess.ONGOING,
                    stage_state=StageState.OPTIMAL,
                    tool_calls=transition.tool_calls,
                    forgiven_tool_calls=transition.forgiven_tool_calls,
                )
            )
            situation = agent_node.get_input_situation().copy_with(
                attributes=transition.attributes,
                flag_answer_to_user=transition.stage_input.flag_answer_to_user,
                instruction=transition.stage_input.instruction,
            )
            trajectory = FinishedTrajectory(
                continuation=StageContinuation(
                    situation=situation,
                    override_instruction=None,
                    reset_step=False,
                    skill_state_ref=transition.state_ref,
                ),
                terminal_node=agent_node,
                optimal=True,
                reserved_pending_stage_id=stage_id,
            )
            reservation_handed_off = True
            self.graph_manager.release_deferred_input(trajectory)
            return True
        finally:
            if not reservation_handed_off:
                self.counter_manager.del_pending_per_stage(stage_id)

    def _handle_stage_success(
        self,
        node_id: int,
        agent_node: AgentNode,
        status: ToolStatus,
        status_dict: Optional[Dict],
        state_ref: SkillStateRef,
        has_suspended_work: bool,
    ) -> bool:
        """
        Route a node that completed its current stage.
        """
        precedent_situation = agent_node.get_input_situation()

        next_situation = None
        next_input = status.next_input
        if next_input is not None:
            next_situation = precedent_situation.copy_with(
                attributes=status.attributes, #override with new attributes (in case of modification)
                instruction=next_input.instruction,
                flag_answer_to_user=next_input.flag_answer_to_user,
            )

        override_status = None
        if status.stage_state == StageState.ACCEPTABLE:
            self._try_enqueue_terminal_coaching(
                agent_node,
                CoachingTerminalEvent.FINISH_SUBOPTIMAL,
                status.stage_id,
                status_dict,
                status.error_descriptions,
            )
            agent_node.mark_as_non_optimal()
        elif status.stage_state == StageState.UNASSESSED:
            agent_node.mark_as_unassessed()
        else:
            agent_node.mark_as_optimal()

        if (
            agent_node.stage_end == StageEndStatus.OPTIMAL
            and self.coaching_manager is not None
        ):
            self.coaching_manager.register_optimal_trajectory(agent_node)

        if next_situation is None:
            self.logger.info("Node %d has completed the full task", node_id)
        else:
            self.logger.info("Node %d has completed stage %d", node_id, status.stage_id)

        if next_situation is not None and isinstance(next_situation.instruction, EmptyInstruction):
            if status_dict is None and not has_suspended_work:
                raise RuntimeError(
                    "[RUNNER] Use of automatic instruction building but no return message was found"
                )
            if not has_suspended_work:
                override_status = status_dict

        continuation = None
        if next_situation is not None:
            continuation = StageContinuation(
                situation=next_situation,
                override_instruction=(
                    StatusReturn(override_status) if override_status else None
                ),
                reset_step=True,
                skill_state_ref=state_ref,
                resume_suspended=(
                    has_suspended_work
                    and isinstance(next_situation.instruction, EmptyInstruction)
                ),
            )

        self.counter_manager.add_finished_node(
            FinishedTrajectory(
                continuation=continuation,
                terminal_node=agent_node,
                optimal=agent_node.stage_end == StageEndStatus.OPTIMAL,
            ),
        )
        route = (
            "success->task_complete"
            if next_situation is None
            else f"success->stage_{status.stage_id + 1}"
        )
        if agent_node.stage_end == StageEndStatus.SUBOPTIMAL:
            route = f"success->acceptable::{route}"
        self._record_completion_route(
            node_id=node_id,
            stage_id=status.stage_id,
            route=route,
        )
        return True

    def _handle_stage_failure(
        self,
        node_id: int,
        agent_node: AgentNode,
        status: ToolStatus,
        status_dict: Optional[Dict],
    ) -> bool:
        """Route a catastrophic stage failure."""
        queued_coaching_requests = self._try_enqueue_terminal_coaching(
            agent_node,
            CoachingTerminalEvent.FAILURE,
            status.stage_id,
            status_dict,
            status.error_descriptions,
        )
        agent_node.mark_as_error()
        self._record_completion_route(
            node_id=node_id,
            stage_id=status.stage_id,
            route="failure->coaching" if queued_coaching_requests > 0 else "failure",
        )
        return True

    def _handle_ongoing_stage(
        self,
        node_id: int,
        agent_node: AgentNode,
        status: ToolStatus,
        status_dict: Optional[Dict],
    ) -> bool:
        """
        Continue or prune a node whose stage is not finished yet.
        """
        action_calls = agent_node.get_executed_answer().get_action()
        has_effective_robot_status = any(
            robot_status.robot_name
            for robot_status in status.robots_status
        )
        if len(action_calls) == 0 and not has_effective_robot_status:
            queued_coaching_requests = self._try_enqueue_terminal_coaching(
                agent_node,
                CoachingTerminalEvent.NO_ACTION,
                status.stage_id,
                status_dict,
                status.error_descriptions,
            )
            agent_node.mark_as_error()
            self._record_completion_route(
                node_id=node_id,
                stage_id=status.stage_id,
                route="empty-action->coaching"
                if queued_coaching_requests > 0
                else "empty-action",
            )
            return True

        if status.stage_state == StageState.EXCEEDED:
            queued_coaching_requests = self._try_enqueue_terminal_coaching(
                agent_node,
                CoachingTerminalEvent.EXCEEDED,
                status.stage_id,
                status_dict,
                status.error_descriptions,
            )
            agent_node.mark_as_error()
            self._record_completion_route(
                node_id=node_id,
                stage_id=status.stage_id,
                route="exceeded->coaching"
                if queued_coaching_requests > 0
                else "exceeded",
            )
            return True

        situation = agent_node.get_input_situation().copy_with(
            attributes=status.attributes
        )
        self.logger.info(
            "Node %d on stage %d continues to the next step after executor feedback",
            node_id,
            status.stage_id,
        )
        self.graph_manager.create_situation_node(
            StageContinuation(
                situation=situation,
                override_instruction=(
                    StatusReturn(status_dict) if status_dict is not None else None
                ),
                reset_step=False,
                skill_state_ref=agent_node.get_output_skill_state_ref(),
            ),
            agent_node,
        )
        return True

    def _on_user_answer_done(self, fut: Future[Tuple[int, str]]) -> None:
        """
        Callback for simulated user answers, currently kept for compatibility.
        """
        node_id, user_answer = fut.result()
        agent_node = self.graph_manager.node_ended(node_id)
        if "STOP" not in user_answer:
            self.graph_manager.create_situation_node(
                StageContinuation(
                    situation=agent_node.get_input_situation(),
                    override_instruction=UserInstruction(user_answer),
                    reset_step=False,
                    skill_state_ref=agent_node.get_output_skill_state_ref(),
                ),
                agent_node,
            )

    def _mark_node_sent_to_coaching(
        self,
        agent_node: AgentNode,
        stage_id: int,
        nb_requests: int,
    ) -> None:
        """
        Update coaching counters exactly when requests are enqueued.
        """
        self.counter_manager.count_coaching_per_stage(stage_id, nb_requests)
        budget = self.counter_manager.get_coaching_budget(stage_id)
        self.logger.info(
            (
                "Node %d sent %d coaching request(s) for stage %d (node stage %d). "
                "Pending coaching=%d, completed=%d, success=%d, unproven=%d"
            ),
            agent_node.id,
            nb_requests,
            stage_id,
            agent_node.get_stage_id(),
            budget.pending,
            budget.completed,
            budget.success,
            budget.unproven,
        )

    def _can_send_to_coaching(self, agent_node: AgentNode, stage_id: int) -> bool:
        """
        Check whether coaching is enabled and the stage still has budget.
        """
        if self.coaching_manager is None or self.deactivate_coaching:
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
                agent_node.id,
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

    #### Queing functions 

    def _try_enqueue_terminal_coaching(
        self,
        agent_node: AgentNode,
        terminal_event: Optional[CoachingTerminalEvent],
        stage_id: int,
        status_dict: Optional[Dict],
        error_descriptions: List[str],
    ) -> int:
        """
        Enqueue terminal coaching requests and update stage budget counters.
        """
        if terminal_event is None or not self._can_send_to_coaching(agent_node, stage_id):
            return 0

        added = self.coaching_manager.enqueue_terminal_node(  #type: ignore Coaching activated if this line is reached
            agent_node,
            terminal_event,
            status_dict=status_dict,
            error_descriptions=error_descriptions,
        )
        if added > 0:
            self._mark_node_sent_to_coaching(agent_node, stage_id, added)
        return added
    
    def try_enqueue_format_coaching(self, agent_node: AgentNode) -> int:
        """
        Public entry point used by agents when a model answer is malformed.
        """
        stage_id = agent_node.get_stage_id()
        if not self._can_send_to_coaching(agent_node, stage_id):
            return 0

        added = self.coaching_manager.enqueue_format_node(  # type: ignore coaching manager is activated if this function is called
            agent_node,
        )
        if added > 0:
            self._mark_node_sent_to_coaching(agent_node, stage_id, added)
        return added
