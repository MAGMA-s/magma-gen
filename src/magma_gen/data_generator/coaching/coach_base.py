# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence
import logging
import json

from magma_gen.data_generator.data_graph import NodeInjection
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode

from .coach_structure import CoachingRequest, TrajectoryStep
from .coach_shared_state import SharedCoachingState, RequestFinalization

CoachTarget = AgentNode | CommanderNode


@dataclass(frozen=True)
class CoachingBuildContext:
    task_description: Optional[str] = None
    goal_description: Optional[str] = None
    tools: Optional[List[Any]] = None
    stages_description: Optional[List[Dict[str, Any]]] = None


class BaseCoach(ABC):
    shared_state : SharedCoachingState

    logger : logging.Logger
    request: Optional[CoachingRequest]

    def __init__(self, shared_state : SharedCoachingState) -> None:
        self.shared_state = shared_state
        self.request = None

    @abstractmethod
    def build_payload(
        self,
        request: CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        raise NotImplementedError()

    def _set_request(self, request: CoachingRequest) -> None:
        self.request = request

    def _require_goal_description(self, context: CoachingBuildContext) -> str:
        if context.goal_description is None:
            raise RuntimeError(f"{self.__class__.__name__} requires a goal_description")
        return context.goal_description

    def _require_task_description(self, context: CoachingBuildContext) -> str:
        if context.task_description is None:
            raise RuntimeError(f"{self.__class__.__name__} requires a task_description")
        return context.task_description

    def _require_tools(self, context: CoachingBuildContext) -> List[Dict]:
        if context.tools is None:
            raise RuntimeError(f"{self.__class__.__name__} requires a tools list")
        return context.tools

    def _require_stages_description(
        self,
        context: CoachingBuildContext,
    ) -> List[Dict[str, Any]]:
        if context.stages_description is None:
            raise RuntimeError(f"{self.__class__.__name__} requires stages_description")
        return context.stages_description

    def _require_coach_target(
        self,
        node: object,
        error_message: str,
    ) -> CoachTarget:
        if not isinstance(node, (AgentNode, CommanderNode)):
            raise RuntimeError(error_message)
        return node

    def _normalize_error_descriptions(self, error_descriptions: Optional[List[str]]) -> List[str]:
        if error_descriptions is None:
            return []
        return [desc.strip() for desc in error_descriptions if desc]

    def _enrich_stage_description(self, stage_description: str, error_descriptions: Optional[List[str]]) -> str:
        runtime_errors = self._normalize_error_descriptions(error_descriptions)
        if len(runtime_errors) == 0:
            return stage_description

        bullet_list = "\n".join(f"- {desc}" for desc in runtime_errors)
        return (
            f"{stage_description}\n\n"
            "Active environment errors (Not known by the agent):\n"
            f"{bullet_list}"
        )
    
    def _get_text_constraints_before_stage(self, stage_id: int, stages_description: List) -> List[str]:
        # Constraints are carried by text-only stages completed before the current one.
        # We keep this legacy context because the existing failure prompts expect it.
        constraints: List[str] = []
        for idx, stage_description in enumerate(stages_description):
            if idx >= stage_id:
                break
            if stage_description.get("has_constraints", False):
                constraints.append(stage_description["instruction"])
        return constraints

    def _get_diagnosable_steps(self, request: CoachingRequest) -> List[TrajectoryStep]:
        return [step for step in request.steps if step.diagnosable]
    
    def _get_current_stage_steps(self, request: CoachingRequest) -> List[TrajectoryStep]:
        return [step for step in request.steps if step.in_current_stage]

    def _find_running_step(
        self,
        request: CoachingRequest,
        node_id: int,
    ) -> Optional[TrajectoryStep]:
        for step in request.steps:
            if step.node.get_id() == node_id:
                return step
        return None

    def _require_selected_fixed_node(
        self,
        request: CoachingRequest,
        selected_node : Optional[CoachTarget],
    ) -> CoachTarget:
        if selected_node is None:
            raise RuntimeError(
                (
                    f"{self.__class__.__name__} lost track of the selected fixed node "
                    f"for terminal={request.terminal_node.get_id()} target={request.target_node.get_id()}"
                )
            )
        return selected_node

    def _build_stage_interaction_history(
        self,
        request: CoachingRequest,
        stop_at_node_id: int,
    ) -> str:
        """
        Build the interaction history for the extracted trajectory slice up to
        the selected node.

        This follows:
        - include each query as `USER i: ...` or `SYSTEM i: ...`
        - include the corresponding robot answer only for steps *before* the
          target node
        - stop as soon as the target step is reached
        """
        lines: List[str] = []
        for idx, step in enumerate(request.steps, start=1):
            r, v = self._get_query_for_interaction(step.query)
            lines.append(f"{r} {idx}: {v}")
            if step.node.get_id() == stop_at_node_id:
                return "\n".join(lines)

            answer = step.answer if isinstance(step.answer, dict) else {}
            action = answer.get("action")
            if isinstance(action, dict) and action != {}:
                lines.append(f"ROBOT {idx} ACTION: {action}")
            else:
                lines.append(f"ROBOT {idx} SAY: {answer.get('say', '')}")

        raise RuntimeError(
            "Unable to build stage interaction history: target node is missing from request steps"
        )
    
    def _get_query_for_interaction(self, query : str) -> tuple[str,str]:
        try:
            query_dict : Dict = json.loads(query)
            if "previous_tool_call" in query_dict:
                query_dict.pop("previous_tool_call")
            return "SYSTEM", json.dumps(query_dict)
        except:
            return "USER", query

    def _build_action_trajectory(
        self,
        request: CoachingRequest,
    ) -> List[tuple[str, str, bool]]:
        """
        Serialize a trajectory in the format expected by the trajectory-level
        diagnostic prompts.
        Only diagnosable node are set to True
        """
        trajectory: List[tuple[str, str, bool]] = []
        for step in request.steps:
            answer = step.answer if isinstance(step.answer, dict) else {}
            r, v = self._get_query_for_interaction(step.query)
            trajectory.append((r, v, step.diagnosable))
            trajectory.append(("ACTION", str(answer.get("action", {})), step.diagnosable))
            if step.diagnosable and step.memory_update is not None:
                trajectory.append(("MEMORY UPDATE", str(step.memory_update), step.diagnosable))
        return trajectory

    def _parse_json_answer(
        self,
        raw_output: str,
        *,
        require_action_key: bool = True,
        require_non_empty_action: bool = False,
    ) -> Optional[Dict[str, Any]]:
        try:
            out_dict = json.loads(raw_output)
        except Exception:
            return None

        think = out_dict.get("think")
        say = out_dict.get("say")
        if think is None or say is None:
            return None

        if "action" not in out_dict:
            if require_action_key:
                return None
            action: Any = {}
        else:
            action = out_dict["action"]
            if isinstance(action, list):
                action = action[0] if len(action) > 0 else {}

        if not isinstance(action, dict):
            return None
        if require_non_empty_action and action == {}:
            return None

        return {
            "think": think,
            "say": say,
            "action": action,
        }

    def _abort_request(
        self,
        request: CoachingRequest,
        *,
        fixed_node : Optional[CoachTarget] = None,
    ) -> RequestFinalization:
        outcome = self.shared_state.abort_request(
            request,
            fixed_node=self._require_coach_target(
                request.target_node,
                "Coaching abort expects an agent or commander target",
            ) if fixed_node is None else fixed_node,
        )
        return outcome

    def _complete_request(
        self,
        request: CoachingRequest,
        *,
        fixed_node: CoachTarget,
        main: Optional[NodeInjection],
        extras: Optional[List[NodeInjection]] = None
    ) -> RequestFinalization:
        outcome = self.shared_state.complete_request(
            request,
            fixed_node=fixed_node,
            main=main,
            extras=extras,
        )
        return outcome
