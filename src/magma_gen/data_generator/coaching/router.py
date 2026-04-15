# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import logging

from magma_core.base.data_structures import ToolErrorFlag
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.node import Node

from .coach_structure import (
    CoachingRequest,
    CoachingTerminalEvent,
    RepairFocus,
    TrajectoryStep,
    coaching_type_has_any_focus,
    is_trajectory_diagnostic_focus,
    resolve_coach_name,
)

@dataclass
class RoutingContext:
    terminal_node: Union[CommanderNode, AgentNode]
    terminal_event: CoachingTerminalEvent
    stage_id: int
    steps: List[TrajectoryStep]
    diagnosable_steps: List[TrajectoryStep]
    status_dict: Optional[Dict]
    error_descriptions: List[str]

    @property
    def traj_id(self) -> List[int]:
        return [step.node.get_id() for step in self.diagnosable_steps if step.in_current_stage]


class CoachingRouter:
    _BAD_CALL_FOCI = (
        RepairFocus.BAD_CALL_FIX,
        RepairFocus.BAD_CALL_FIX_WITH_RECOVERY,
    )
    _PLANNER_FOCI = (
        RepairFocus.RECOVER_PLANNER_ERROR,
        RepairFocus.INFORM_PLANNER_ERROR,
    )
    _NON_GENERIC_SUBOPTIMAL_FOCI = _BAD_CALL_FOCI + _PLANNER_FOCI

    def __init__(self) -> None:
        self._current_task_description: Dict = {}
        self.logger = logging.getLogger("COACHING.ROUTER")

    def set_descriptions(self, desc: Dict) -> None:
        self._current_task_description = desc

    def build_requests(
        self,
        terminal_node: Union[CommanderNode, AgentNode],
        terminal_event: CoachingTerminalEvent,
        status_dict: Optional[Dict],
        error_descriptions: Optional[List[str]] = None,
    ) -> List[CoachingRequest]:
        
        context = self._build_routing_context(
            terminal_node=terminal_node,
            terminal_event=terminal_event,
            status_dict=status_dict,
            error_descriptions=error_descriptions,
        )
        if context is None:
            return []

        requests: List[CoachingRequest] = []
        for focus, target_node in self._select_candidates(context):
            if not self._allows_candidate(context, focus):
                continue

            requests.append(
                CoachingRequest(
                    focus=focus,
                    terminal_event=context.terminal_event,
                    terminal_node=context.terminal_node,
                    target_node=target_node,
                    stage_id=context.stage_id,
                    traj_id=context.traj_id,
                    steps=context.steps,
                    status_dict=context.status_dict,
                    error_descriptions=context.error_descriptions,
                )
            )

        return requests

    def build_format_requests(
        self,
        terminal_node: Union[CommanderNode, AgentNode],
    ) -> List[CoachingRequest]:
        stage_id = terminal_node.get_stage_id()
        invalid_answer = terminal_node.get_data().get("bad_answer")
        if invalid_answer is None:
            self.logger.info(
                "Skipping format coaching request for node=%d stage=%d because no malformed answer was found",
                terminal_node.get_id(),
                stage_id,
            )
            return []

        traj_id = self._build_format_traj_id(terminal_node)
        if terminal_node.is_generated_by_coaching() and len(traj_id) <= 1:
            self.logger.info(
                (
                    "Skipping format coaching request for node=%d stage=%d because the malformed terminal "
                    "node already comes from coaching and no earlier same-stage step remains"
                ),
                terminal_node.get_id(),
                stage_id,
            )
            return []

        return [
            CoachingRequest(
                focus=RepairFocus.FORMAT_FIX,
                terminal_event=CoachingTerminalEvent.FORMAT_ERROR,
                terminal_node=terminal_node,
                target_node=terminal_node,
                stage_id=stage_id,
                traj_id=traj_id,
                steps=[],
                status_dict=None,
                error_descriptions=[],
                invalid_answer=invalid_answer,
            )
        ]

    def _is_composite_stage(self, stage_id: int) -> bool:
        return len(self._get_stage_description(stage_id).get("composite", [])) > 0

    def _get_stage_description(self, stage_id: int) -> Dict:
        stages_description = self._current_task_description.get("stages_description", [])
        if stage_id < 0 or stage_id >= len(stages_description):
            return {}
        return stages_description[stage_id]

    def _build_routing_context(
        self,
        terminal_node: Union[CommanderNode, AgentNode],
        terminal_event: CoachingTerminalEvent,
        status_dict: Optional[Dict],
        error_descriptions: Optional[List[str]],
    ) -> Optional[RoutingContext]:
        stage_id = terminal_node.get_stage_id()
        if self._is_composite_stage(stage_id):
            self.logger.info(
                "Skipping coaching request for node=%d stage=%d because composite stages are not supported yet",
                terminal_node.get_id(),
                stage_id,
            )
            return None

        steps = self._extract_steps(terminal_node)
        if steps is None or len(steps) == 0:
            self.logger.info(
                "Skipping coaching request for node=%d stage=%d because no eligible trajectory could be extracted",
                terminal_node.get_id(),
                stage_id,
            )
            return None

        if not self._is_single_tool_trajectory(steps):
            self.logger.info(
                "Skipping coaching request for node=%d stage=%d because trajectory is not strictly single-tool",
                terminal_node.get_id(),
                stage_id,
            )
            return None

        diagnosable_steps = [step for step in steps if step.diagnosable]
        if len(diagnosable_steps) == 0:
            self.logger.info(
                (
                    "Skipping coaching request for node=%d stage=%d because the remaining current-stage "
                    "trajectory is empty after applying previous diagnostic boundaries"
                ),
                terminal_node.get_id(),
                stage_id,
            )
            return None

        sanitized_errors = [
            desc.strip() for desc in (error_descriptions or []) if desc and desc.strip()
        ]
        return RoutingContext(
            terminal_node=terminal_node,
            terminal_event=terminal_event,
            stage_id=stage_id,
            steps=steps,
            diagnosable_steps=diagnosable_steps,
            status_dict=status_dict,
            error_descriptions=sanitized_errors,
        )

    def _is_linked_to_prev(self, stage_id: int) -> bool:
        return self._get_stage_description(stage_id).get("linked_to_prev", False)

    def _extract_steps(
        self,
        terminal_node: Union[CommanderNode, AgentNode],
    ) -> Optional[List[TrajectoryStep]]:
        if isinstance(terminal_node, CommanderNode):
            return self._extract_commander_steps(terminal_node)
        return self._extract_agent_steps(terminal_node)

    # The goal is to extract the trajectory from the last user instruction.
    # Meaning that we can sometimes go up on multiple stages to recover the
    # full interaction slice that led to the current terminal node.

    def _extract_agent_steps(
        self,
        terminal_node: AgentNode
    ) -> Optional[List[TrajectoryStep]]:
        steps: List[TrajectoryStep] = []
        current_stage = True
        diagnosable = True
        current: Optional[AgentNode] = terminal_node
        while current is not None:
            situ_parent = current.get_parent()

            if current.step_summary is None:
                return None
            
            if current.has_trajectory_diagnostic_applied():
                diagnosable = False

            steps.insert(
                0,
                TrajectoryStep(
                    node=current,
                    query=situ_parent.get_situation().instruction.content,
                    answer=current.get_data(),
                    memory=situ_parent.get_situation().memory.copy(),
                    memory_update=None,
                    diagnosable=diagnosable,
                    in_current_stage=current_stage,
                ),
            )

            parent = situ_parent.get_parent()
            if parent is None:
                break

            if parent.stage_end != 0:
                if not self._is_linked_to_prev(current.get_stage_id()):
                    break
                current_stage = False
                diagnosable = False
            current = parent

        return steps

    def _extract_commander_steps(
        self,
        terminal_node: CommanderNode
    ) -> Optional[List[TrajectoryStep]]:
        # The dual-agent reinjection runtime is still intentionally disabled.
        raise NotImplementedError()

    def _build_format_traj_id(
        self,
        terminal_node: Union[CommanderNode, AgentNode],
    ) -> List[int]:
        if isinstance(terminal_node, CommanderNode):
            return self._build_commander_format_traj_id(terminal_node)
        return self._build_agent_format_traj_id(terminal_node)

    def _build_agent_format_traj_id(
        self,
        terminal_node: AgentNode,
    ) -> List[int]:
        traj_id: List[int] = []
        current: Optional[AgentNode] = terminal_node
        stage_id = terminal_node.get_stage_id()
        while current is not None and current.get_stage_id() == stage_id:
            traj_id.insert(0, current.get_id())
            parent_situation = current.get_parent()
            parent = parent_situation.get_parent()
            if parent is None:
                break
            current = parent
        return traj_id if len(traj_id) > 0 else [terminal_node.get_id()]

    def _build_commander_format_traj_id(
        self,
        terminal_node: CommanderNode,
    ) -> List[int]:
        traj_id: List[int] = []
        current: Optional[CommanderNode] = terminal_node
        stage_id = terminal_node.get_stage_id()
        while current is not None and current.get_stage_id() == stage_id:
            traj_id.insert(0, current.get_id())
            situation_parent = current.get_parent()
            memorizer_parent = situation_parent.get_parent()
            if memorizer_parent is None:
                break
            current = memorizer_parent.get_parent()
        return traj_id if len(traj_id) > 0 else [terminal_node.get_id()]

    def _is_single_tool_trajectory(self, steps: List[TrajectoryStep]) -> bool:
        return all(step.get_step_summary().is_single_tool() for step in steps)

    def _node_has_any_coaching_focus(
        self,
        node: Node,
        focuses: tuple[RepairFocus, ...],
    ) -> bool:
        coaching_info = node.get_coaching_info()
        if (
            coaching_info.type_coaching is not None
            and coaching_type_has_any_focus(coaching_info.type_coaching, focuses)
        ):
            return True

        return any(
            coaching_type_has_any_focus(diagnostic_type, focuses)
            for diagnostic_type in coaching_info.diagnostic_types
        )

    def _step_has_any_coaching_focus(
        self,
        step: TrajectoryStep,
        focuses: tuple[RepairFocus, ...],
    ) -> bool:
        return self._node_has_any_coaching_focus(step.node, focuses)

    def _trajectory_contains_any_coaching_focus(
        self,
        steps: List[TrajectoryStep],
        focuses: tuple[RepairFocus, ...],
    ) -> bool:
        return any(self._step_has_any_coaching_focus(step, focuses) for step in steps)

    def _select_candidates(
        self,
        context: RoutingContext,
    ) -> List[Tuple[RepairFocus, Node]]:
        """
        Build the ordered coaching candidates for the remaining diagnosable
        suffix. All generic gating happens afterwards in a single pass so the
        selection order remains easy to read here.
        """
        steps = context.diagnosable_steps
        terminal_event = context.terminal_event
        if len(steps) == 0:
            return []

        terminal_step = steps[-1]
        stage_description = self._get_stage_description(context.stage_id)

        if terminal_event == CoachingTerminalEvent.FAILURE and stage_description.get("text_only", False):
            return [(RepairFocus.TEXT_ONLY_REWRITE, terminal_step.node)]
        
        planner_focus, planner_target = self._get_planner_error_focus(steps, terminal_event)
        if planner_focus is not None and planner_target is not None:
            return [(planner_focus, planner_target)]
        
        if terminal_event == CoachingTerminalEvent.FAILURE and len(steps) == 1:
            if (
                terminal_step.get_step_summary().get_single_error_flag() == ToolErrorFlag.BAD_CALL
                and not self._step_has_any_coaching_focus(terminal_step, self._BAD_CALL_FOCI)
            ):
                return [(RepairFocus.BAD_CALL_FIX, steps[0].node)]
        
        bad_call_focus, bad_call_target = self._get_bad_call_focus(steps, terminal_event)
        if bad_call_focus is not None and bad_call_target is not None:
            return [(bad_call_focus, bad_call_target)]

        if terminal_event == CoachingTerminalEvent.NO_ACTION:
            return [(RepairFocus.MISSING_ACTION_FIX, terminal_step.node)]

        injection_focus, injection_target = self._get_injection_focus(steps)
        if injection_focus is not None and injection_target is not None:
            return [(injection_focus, injection_target)]

        if terminal_event == CoachingTerminalEvent.EXCEEDED:
            return []

        if (
            terminal_event == CoachingTerminalEvent.FINISH_SUBOPTIMAL
            and self._trajectory_contains_any_coaching_focus(
                context.steps,
                self._NON_GENERIC_SUBOPTIMAL_FOCI,
            )
        ):
            self.logger.info(
                (
                    "Skipping generic divergence for node=%d stage=%d because the trajectory already "
                    "contains handled planner/bad-call coaching markers"
                ),
                context.terminal_node.get_id(),
                context.stage_id,
            )
            return []

        return [(RepairFocus.GENERIC_DIVERGENCE, terminal_step.node)]

    def _allows_candidate(
        self,
        context: RoutingContext,
        focus: RepairFocus,
    ) -> bool:
        if resolve_coach_name(context.terminal_event, focus) is None:
            self.logger.info(
                "Skipping coaching request for node=%d stage=%d because event=%s focus=%s is not yet supported",
                context.terminal_node.get_id(),
                context.stage_id,
                context.terminal_event.value,
                focus.value,
            )
            return False

        effective_size = len(context.diagnosable_steps)
        if effective_size <= 1 and context.terminal_node.is_generated_by_coaching():
            self.logger.info(
                (
                    "Skipping coaching request for node=%d stage=%d because the terminal node already "
                    "comes from coaching and only %d effective step remains"
                ),
                context.terminal_node.get_id(),
                context.stage_id,
                effective_size,
            )
            return False

        if (effective_size <= 1
            and is_trajectory_diagnostic_focus(context.terminal_event, focus)
        ):
            self.logger.info(
                (
                    "Skipping coaching request for node=%d stage=%d because a previous trajectory "
                    "diagnostic already consumed the prefix and only %d diagnosable step remains"
                ),
                context.terminal_node.get_id(),
                context.stage_id,
                effective_size,
            )
            return False

        return True

    def _get_bad_call_focus(
        self,
        current_stage_steps: List[TrajectoryStep],
        terminal_event: CoachingTerminalEvent,
    ) -> Tuple[Optional[RepairFocus], Optional[Node]]:
        error_node, _ = self._get_immediate_bad_call_target(current_stage_steps)

        if error_node is not None:
            if terminal_event != CoachingTerminalEvent.FINISH_SUBOPTIMAL:
                return RepairFocus.BAD_CALL_FIX_WITH_RECOVERY, error_node
            return RepairFocus.BAD_CALL_FIX, error_node

        return None, None

    def _get_immediate_bad_call_target(
        self,
        current_stage_steps: List[TrajectoryStep],
    ) -> Tuple[Optional[Node], Optional[Node]]:
        error_step: Optional[Node] = None
        recover_step: Optional[Node] = None
        next_loop_break = False
        for step in current_stage_steps:
            step_flag = step.get_step_summary().get_single_error_flag()
            if step_flag == ToolErrorFlag.BAD_CALL:
                if self._step_has_any_coaching_focus(step, self._BAD_CALL_FOCI):
                    if next_loop_break:
                        break
                    continue
                if next_loop_break:
                    recover_step = step.node
                else:
                    next_loop_break = True
                    error_step = step.node
                    continue
            if next_loop_break: break
        
        return (error_step,recover_step)

    def _get_planner_error_focus(
        self,
        current_stage_steps: List[TrajectoryStep],
        terminal_event: CoachingTerminalEvent,
    ) -> Tuple[Optional[RepairFocus], Optional[Node]]:
        if terminal_event not in {
            CoachingTerminalEvent.FAILURE,
            CoachingTerminalEvent.NO_ACTION,
            CoachingTerminalEvent.EXCEEDED,
        }:
            return None, None

        first_planner_error: Optional[Node] = None
        planner_error_already_coached = False
        previous_was_planner_error = False

        for step in current_stage_steps:
            if step.get_step_summary().get_single_error_flag() == ToolErrorFlag.PLANNER_ERROR:
                if self._step_has_any_coaching_focus(step, self._PLANNER_FOCI):
                    planner_error_already_coached = True
                    previous_was_planner_error = False
                    continue
                if planner_error_already_coached:
                    return RepairFocus.INFORM_PLANNER_ERROR, step.node
                if first_planner_error is None:
                    first_planner_error = step.node
                elif previous_was_planner_error:
                    return RepairFocus.INFORM_PLANNER_ERROR, step.node
                previous_was_planner_error = True
                continue

            previous_was_planner_error = False

        if first_planner_error is not None:
            return RepairFocus.RECOVER_PLANNER_ERROR, first_planner_error

        return None, None

    def _get_injection_focus(
        self,
        current_stage_steps: List[TrajectoryStep],
    ) -> Tuple[Optional[RepairFocus], Optional[Node]]:
        
        for step in current_stage_steps:
            if step.get_step_summary().get_single_error_flag() == ToolErrorFlag.INJECTION_ERROR:
                return RepairFocus.INJECTION_DIVERGENCE, current_stage_steps[-1].node

        return None, None
