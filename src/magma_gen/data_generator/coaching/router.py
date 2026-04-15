# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from typing import Dict, List, Optional, Tuple, Union
import logging

from magma_core.base.data_structures import ToolErrorFlag
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode, MemorizerNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.node import Node, RunningNode

from .coach_structure import (
    CoachingRequest,
    CoachingTerminalEvent,
    RepairFocus,
    TrajectoryStep,
    is_trajectory_diagnostic_focus,
)

class CoachingRouter:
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
        stage_id = terminal_node.get_stage_id()

        ## Trajectory Building and safety

        if self._is_composite_stage(stage_id):
            self.logger.info(
                "Skipping coaching request for node=%d stage=%d because composite stages are not supported yet",
                terminal_node.get_id(),
                stage_id,
            )
            return []

        steps = self._extract_steps(terminal_node)
        if steps is None or len(steps) == 0:
            self.logger.info(
                "Skipping coaching request for node=%d stage=%d because no eligible trajectory could be extracted",
                terminal_node.get_id(),
                stage_id,
            )
            return []

        if not self._is_single_tool_trajectory(steps):
            self.logger.info(
                "Skipping coaching request for node=%d stage=%d because trajectory is not strictly single-tool",
                terminal_node.get_id(),
                stage_id,
            )
            return []

        steps = self._get_diagnosable_steps(steps)
        if len(steps) == 0:
            self.logger.info(
                (
                    "Skipping coaching request for node=%d stage=%d because the remaining current-stage "
                    "trajectory is empty after applying previous diagnostic boundaries"
                ),
                terminal_node.get_id(),
                stage_id,
            )
            return []
        
        ## Determining the request type

        requests: List[CoachingRequest] = []
        sanitized_errors = [
            desc.strip() for desc in (error_descriptions or []) if desc and desc.strip()
        ]
        traj_id = self._build_request_traj_id(steps)
        for focus, target_node in self._select_candidates(steps, terminal_event):
            if not self._should_keep_request_candidate(
                terminal_node=terminal_node,
                diagnosable_steps=steps,
                terminal_event=terminal_event,
                focus=focus
            ):
                continue

            requests.append(
                CoachingRequest(
                    focus=focus,
                    terminal_event=terminal_event,
                    terminal_node=terminal_node,
                    target_node=target_node,
                    stage_id=stage_id,
                    traj_id=traj_id,
                    steps=steps,
                    status_dict=status_dict,
                    error_descriptions=sanitized_errors,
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

        return [
            CoachingRequest(
                focus=RepairFocus.FORMAT_FIX,
                terminal_event=CoachingTerminalEvent.FORMAT_ERROR,
                terminal_node=terminal_node,
                target_node=terminal_node,
                stage_id=stage_id,
                traj_id=[terminal_node.get_id()],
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

    def _is_linked_to_prev(self, stage_id: int) -> bool:
        return self._get_stage_description(stage_id).get("linked_to_prev", False)

    def _extract_steps(
        self,
        terminal_node: Union[CommanderNode, AgentNode],
    ) -> Optional[List[TrajectoryStep]]:
        # stages_description = self._current_task_description.get("stages_description", [])
        if isinstance(terminal_node, CommanderNode):
            return self._extract_commander_steps(terminal_node)
        return self._extract_agent_steps(terminal_node)

    def _get_diagnosable_steps(self, steps: List[TrajectoryStep]) -> List[TrajectoryStep]:
        return [step for step in steps if step.diagnosable]

    def _build_request_traj_id(self, steps: List[TrajectoryStep]) -> List[int]:
        return [step.node.get_id() for step in steps if step.in_current_stage]

    def _compute_effective_traj_size_from_nodes(self, traj_nodes: List[RunningNode]) -> int:
        if len(traj_nodes) == 0:
            return 0

        boundary_idx: Optional[int] = None
        for idx, node in enumerate(traj_nodes):
            if node.has_trajectory_diagnostic_applied():
                boundary_idx = idx

        if boundary_idx is None:
            return len(traj_nodes)
        return len(traj_nodes[boundary_idx + 1 :])

    def _should_keep_request_candidate(
        self,
        *,
        terminal_node: Union[CommanderNode, AgentNode],
        diagnosable_steps: List[TrajectoryStep],
        terminal_event: CoachingTerminalEvent,
        focus: RepairFocus
    ) -> bool:
        diagnosable_nb = len(diagnosable_steps)
        if diagnosable_nb <= 1:
            # Terminal node already coached
            if terminal_node.is_generated_by_coaching():
                self.logger.info(
                    (
                        "Skipping coaching request for node=%d stage=%d because the terminal node already "
                        "comes from coaching and only %d effective step remains"
                    ),
                    terminal_node.get_id(),
                    terminal_node.get_stage_id(),
                    diagnosable_nb,
                )
                return False
            
            # Want to do a diagnostic on a 1-lenght trajectory
            if is_trajectory_diagnostic_focus(terminal_event, focus):
                self.logger.info(
                    (
                        "Skipping coaching request for node=%d stage=%d because a previous trajectory "
                        "diagnostic already consumed the prefix and only %d diagnosticable step remains"
                    ),
                    terminal_node.get_id(),
                    terminal_node.get_stage_id(),
                    diagnosable_nb,
                )
                return False

        # Safety guard
        if not self._is_supported(terminal_event, focus):
            self.logger.info(
                "Skipping coaching request for node=%d stage=%d because event=%s focus=%s is not yet supported",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
                terminal_event.value,
                focus.value,
            )
            return False

        return True
    
    ## Extract TrajectorySteps

    # The goal is to extract the trajectory from the last user instruction.
    # Meaning that we can sometimes goes up on multiple stage to get all informations.
    # Ideally we should be able to retrieve more 
    # (exemple: user ask x but agent ask for y to do x , user answer and agent start later )
    # (exemple : Interruption)

    def _extract_agent_steps(
        self,
        terminal_node: AgentNode
    ) -> Optional[List[TrajectoryStep]]:
        steps: List[TrajectoryStep] = []
        diagnosable = True
        current_stage = True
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
                    in_current_stage=current_stage
                ),
            )

            parent = situ_parent.get_parent()
            if parent is None:
                break

            if parent.stage_end != 0:
                if not self._is_linked_to_prev(current.get_stage_id()):
                    break
                diagnosable = False
                current_stage = False
            current = parent

        return steps

    def _extract_commander_steps(
        self,
        terminal_node: CommanderNode
    ) -> Optional[List[TrajectoryStep]]:
        steps: List[TrajectoryStep] = []
        cur_stage = True
        raise NotImplementedError()
        current: Optional[CommanderNode] = terminal_node
        while current is not None:
            situ_parent = current.get_parent()
            if current.step_summary is None:
                return None
            
            memorizer_parent = situ_parent.get_parent()
            steps.insert(
                0,
                TrajectoryStep(
                    node=current,
                    query=situ_parent.get_situation().instruction.content,
                    answer=current.get_data(),
                    memory_update=memorizer_parent.get_data() if memorizer_parent is not None else None,
                    memory=situ_parent.get_situation().memory.copy(),
                    in_current_stage=cur_stage,
                ),
            )

            if memorizer_parent is None:
                break

            commander_parent = memorizer_parent.get_parent()
            if commander_parent.stage_end != 0:
                if not self._is_linked_to_prev(current.get_stage_id()):
                    break
                cur_stage = False
            current = commander_parent

        return steps

    def _is_single_tool_trajectory(self, steps: List[TrajectoryStep]) -> bool:
        return all(step.get_step_summary().is_single_tool() for step in steps)

    def _select_candidates(
        self,
        steps: List[TrajectoryStep],
        terminal_event: CoachingTerminalEvent,
    ) -> List[Tuple[RepairFocus, Node]]:
        """
        Build the ordered coaching candidates for the remaining current-stage
        suffix. Candidate selection stays here so the rest of the router can
        apply a single centralized policy on top of it.
        """
        if len(steps) == 0:
            return []

        terminal_step = steps[-1]
        stage_description = self._get_stage_description(terminal_step.node.get_stage_id())

        if terminal_event == CoachingTerminalEvent.FAILURE and stage_description.get("text_only", False):
            # If we fail on a text-only stage
            return [(RepairFocus.TEXT_ONLY_REWRITE, terminal_step.node)]
        
        planner_focus, planner_target = self._get_planner_error_focus(steps, terminal_event)
        if planner_focus is not None and planner_target is not None:
            return [(planner_focus, planner_target)] # Est-ce qu'une fois corrigé on fait la suite quand meme?
        
        if terminal_event == CoachingTerminalEvent.FAILURE and len(steps) == 1:
            if terminal_step.get_step_summary().get_single_error_flag() == ToolErrorFlag.BAD_CALL:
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
            return [] # We do not do generic divergence on exceeded without any detected error.

        return [(RepairFocus.GENERIC_DIVERGENCE, terminal_step.node)]

    def _get_bad_call_focus(
        self,
        current_stage_steps: List[TrajectoryStep],
        terminal_event: CoachingTerminalEvent,
    ) -> Tuple[Optional[RepairFocus], Optional[RunningNode]]:
        error_node, recovery_node = self._get_immediate_bad_call_target(current_stage_steps)

        if error_node is not None:
            if terminal_event != CoachingTerminalEvent.FINISH_SUBOPTIMAL:
                return RepairFocus.BAD_CALL_FIX_WITH_RECOVERY, error_node
            return RepairFocus.BAD_CALL_FIX, error_node

        return None, None

    def _get_immediate_bad_call_target(
        self,
        current_stage_steps: List[TrajectoryStep],
    ) -> Tuple[Optional[RunningNode], Optional[RunningNode]]:
        error_step = None
        recover_step = None
        next_loop_break = False
        for step in current_stage_steps:
            step_flag = step.get_step_summary().get_single_error_flag()
            if step_flag == ToolErrorFlag.BAD_CALL:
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
    ) -> Tuple[Optional[RepairFocus], Optional[RunningNode]]:
        if terminal_event not in {
            CoachingTerminalEvent.FAILURE,
            CoachingTerminalEvent.NO_ACTION,
            CoachingTerminalEvent.EXCEEDED,
        }:
            return None, None

        first_planner_error: Optional[RunningNode] = None
        previous_was_planner_error = False

        for step in current_stage_steps:
            if step.get_step_summary().get_single_error_flag() == ToolErrorFlag.PLANNER_ERROR:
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
    ) -> Tuple[Optional[RepairFocus], Optional[RunningNode]]:
        
        for step in current_stage_steps:
            if step.get_step_summary().get_single_error_flag() == ToolErrorFlag.INJECTION_ERROR:
                return RepairFocus.INJECTION_DIVERGENCE, current_stage_steps[-1].node

        return None, None

    def _is_supported(
        self,
        terminal_event: CoachingTerminalEvent,
        focus: RepairFocus,
    ) -> bool:
        if terminal_event == CoachingTerminalEvent.FORMAT_ERROR:
            return focus == RepairFocus.FORMAT_FIX

        if focus in {
            RepairFocus.INJECTION_DIVERGENCE,
            RepairFocus.RECOVER_PLANNER_ERROR,
            RepairFocus.INFORM_PLANNER_ERROR,
        }:
            return terminal_event in {
                CoachingTerminalEvent.FAILURE,
                CoachingTerminalEvent.NO_ACTION,
                CoachingTerminalEvent.EXCEEDED,
            }
        
        if terminal_event == CoachingTerminalEvent.EXCEEDED:
            return focus in {
                RepairFocus.BAD_CALL_FIX,
                RepairFocus.BAD_CALL_FIX_WITH_RECOVERY,
            }

        return True
