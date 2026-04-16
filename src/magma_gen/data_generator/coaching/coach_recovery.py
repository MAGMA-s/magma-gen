# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from concurrent.futures import Future
import copy
import json
import logging
from typing import Any, Dict, List, Optional

from magma_core.protocol.payload.recover_coaching import (
    PlannerRecoveryPayload,
    InformUserPayload,
    RecoveryDiagnosticPayload,
    RecoveryFixPayload,
)
from magma_gen.data_generator.data_graph import NodeInjection, ReinjectionAnchor
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_base import BaseCoach, CoachTarget, CoachingBuildContext, SharedCoachingState
from .coach_structure import CoachingRequest, CoachingTerminalEvent, RepairFocus


class RecoveryCoaching(BaseCoach):
    current_payload: Optional[Any]
    fixed_node: Optional[CoachTarget]
    recovery_status_dict: Optional[Dict[str, Any]]

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.current_payload = None
        self.fixed_node = None
        self.recovery_status_dict = None
        self.logger = logging.getLogger("COACHING.RECOVERY")

    def build_payload(
        self,
        request: CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        if request.terminal_event not in {
            CoachingTerminalEvent.FAILURE,
            CoachingTerminalEvent.NO_ACTION,
            CoachingTerminalEvent.EXCEEDED,
        }:
            raise RuntimeError(
                f"Unexpected request family {request.terminal_event} for recovery coach"
            )
        if request.focus not in {
            RepairFocus.INJECTION_DIVERGENCE,
            RepairFocus.RECOVER_PLANNER_ERROR,
            RepairFocus.INFORM_PLANNER_ERROR,
        }:
            raise RuntimeError(f"Unexpected focus {request.focus} for recovery coach")
        target_node = self._require_coach_target(
            request.target_node,
            "Recovery coaching expects an agent or commander target",
        )

        if self._find_running_step(request, target_node.get_id()) is None:
            raise RuntimeError("Unable to recover target step for recovery coaching")

        goal_description = self._require_goal_description(context)
        tools = self._require_tools(context)
        stage_description = self._enrich_stage_description(
            goal_description,
            request.error_descriptions,
        )
        if self.current_payload is not None:
            raise RuntimeError("Trying to set a new recovery payload while one is still active")
        self._set_request(request)

        if request.focus == RepairFocus.INJECTION_DIVERGENCE:
            payload = RecoveryDiagnosticPayload(
                task_description=stage_description,
                instruction=request.steps[0].query,
                memory=request.steps[0].memory,
                trajectory=self._build_action_trajectory(request),
                id=0,
            )
            callback = self._on_injection_diagnostic
            self.fixed_node = None
            self.recovery_status_dict = None
        else:
            status_return = self._get_recovery_status(request)
            if request.focus == RepairFocus.RECOVER_PLANNER_ERROR:
                payload = PlannerRecoveryPayload(
                    stage_description=stage_description,
                    interaction_history=self._build_stage_interaction_history(
                        request,
                        target_node.get_id(),
                    ),
                    tools=tools,
                    status_return=status_return,
                    error_descriptions=request.error_descriptions,
                    id=0,
                )
                callback = self._on_recovery_generation
            else:
                payload = InformUserPayload(
                    status_return=status_return,
                    is_dual_agent=isinstance(target_node, CommanderNode),
                    error_descriptions=request.error_descriptions,
                    id=0,
                )
                callback = self._on_recovery_inform

            self.fixed_node = target_node
            self.recovery_status_dict = copy.deepcopy(status_return)

        self.current_payload = payload
        self.shared_state.submit(payload, callback=callback)
        return True

    def _get_injection_target_step(
        self,
        list_messages: List[Dict[str, Any]],
        request: CoachingRequest,
    ) -> Optional[tuple[CoachTarget, str]]:
        stage_steps = self._get_diagnosable_steps(request)

        try:
            out_dict = json.loads(list_messages[-1]["content"])
            root_cause_step = int(out_dict["root_cause_step"])
            problem_type = str(out_dict["error_type"]).strip().upper()
            if problem_type not in {"DECISION_ERROR", "PLANNING_ERROR", "RECOVERY_ERROR"}:
                raise RuntimeError(f"Unsupported recovery problem type '{problem_type}'")
            step_index = root_cause_step - 1
            if step_index < 0 or step_index >= len(stage_steps):
                raise RuntimeError("Recovery diagnosis selected an out-of-range step")
            target_node = stage_steps[step_index].node
            if not isinstance(target_node, (AgentNode, CommanderNode)):
                raise RuntimeError("Recovery diagnosis selected an unsupported node type")
            return target_node, problem_type
        except Exception as exc:
            self.logger.warning(
                "Recovery diagnostic for node %d did not yield a valid causal step/type; aborting correction: %s",
                request.terminal_node.get_id(),
                exc,
            )
            return None

    def _build_target_interaction_history(
        self,
        request: CoachingRequest,
        fixed_node: CoachTarget,
    ) -> str:
        return self._build_stage_interaction_history(
            request,
            fixed_node.get_id(),
        )

    def _build_target_memory(
        self,
        request: CoachingRequest,
        fixed_node: CoachTarget,
    ) -> List[str]:
        target_step = self._find_running_step(request, fixed_node.get_id())
        if target_step is None:
            raise RuntimeError("Unable to recover the selected target step for recovery correction")
        return target_step.memory

    def _build_target_answer(
        self,
        fixed_node: CoachTarget,
    ) -> Dict[str, Any]:
        answer = fixed_node.get_data()
        if not isinstance(answer, dict):
            raise RuntimeError("Recovery correction expects the selected fixed node answer to be a dict")
        return answer

    def _on_injection_diagnostic(self, fut: Future) -> None:
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a recovery diagnostic but current payload is None")
        if self.request is None:
            raise RuntimeError("Recovery diagnostic callback lost track of its request")
        request = self.request
        target = self._get_injection_target_step(list_messages, request)
        if target is None:
            self._reset_recovery_state()
            self._abort_request(request)
            return

        fixed_node, problem_type = target
        self.fixed_node = fixed_node
        payload = RecoveryFixPayload(
            old_messages=list_messages,
            original_query=request.steps[0].query,
            interaction_history=self._build_target_interaction_history(request, fixed_node),
            current_memory=self._build_target_memory(request, fixed_node),
            model_answer=self._build_target_answer(fixed_node),
            problem_type=problem_type,
            id=0,
        )
        self.current_payload = payload
        self.shared_state.submit(payload, callback=self._on_injection_fix)

    def _on_injection_fix(self, fut: Future) -> None:
        _, out = fut.result()
        self._finalize_recovery_output(
            out,
            require_action=True,
            anchor=ReinjectionAnchor.FIXED_NODE,
            send_to_execution=True,
        )

    def _on_recovery_generation(self, fut: Future) -> None:
        _, out = fut.result()
        self._finalize_recovery_output(
            out,
            require_action=True,
            anchor=ReinjectionAnchor.RECOVERY_NODE,
            send_to_execution=True,
        )

    def _on_recovery_inform(self, fut: Future) -> None:
        _, out = fut.result()
        self._finalize_recovery_output(
            out,
            require_action=False,
            anchor=ReinjectionAnchor.RECOVERY_NODE,
            send_to_execution=False,
        )

    def _finalize_recovery_output(
        self,
        raw_output: str,
        *,
        require_action: bool,
        anchor: ReinjectionAnchor,
        send_to_execution: bool,
    ) -> None:
        if self.request is None:
            raise RuntimeError("Recovery callback lost track of its request")
        request = self.request
        parsed_answer = self._parse_json_answer(
            raw_output,
            require_action_key=require_action,
            require_non_empty_action=require_action,
        )
        if parsed_answer is None:
            self.logger.warning(
                "Recovery coaching of node %d failed because the corrected answer is invalid for focus=%s",
                request.target_node.get_id(),
                request.focus.value,
            )
            selected_fixed_node = self.fixed_node
            self._reset_recovery_state()
            self._abort_request(request, fixed_node=selected_fixed_node)
            return

        fixed_node = self._require_selected_fixed_node(request, self.fixed_node)
        status_dict: Optional[Dict[str, Any]] = None
        if anchor == ReinjectionAnchor.RECOVERY_NODE:
            if self.recovery_status_dict is None:
                raise RuntimeError(
                    "Recovery coaching lost track of the status dict associated with the selected fixed node"
                )
            status_dict = copy.deepcopy(self.recovery_status_dict)

        self._reset_recovery_state()
        main = NodeInjection(
            answer=parsed_answer,
            anchor=anchor,
            status_dict=status_dict,
            send_to_execution=send_to_execution,
        )
        outcome = self._complete_request(
            request,
            fixed_node=fixed_node,
            main=main,
        )
        self.logger.info(
            "Completed recovery coaching for node=%d stage=%d focus=%s traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            request.stage_id,
            request.focus.value,
            outcome.traj_solved,
            outcome.pruned_waiting,
            outcome.waiting_before,
        )

    def _get_recovery_status(self, request: CoachingRequest) -> Dict[str, Any]:
        current_stage_steps = self._get_current_stage_steps(request)
        for idx, step in enumerate(current_stage_steps):
            if step.node.get_id() != request.target_node.get_id():
                continue
            if idx + 1 < len(current_stage_steps):
                try:
                    status_dict = json.loads(current_stage_steps[idx + 1].query)
                except Exception as exc:
                    raise RuntimeError(
                        "Unable to recover the status dict of the selected fixed node from the following step"
                    ) from exc
                if not isinstance(status_dict, dict):
                    raise RuntimeError(
                        "The step following the selected fixed node does not expose a dict status return"
                    )
                return status_dict
            break

        if request.status_dict is not None:
            return request.status_dict

        raise RuntimeError("Unable to recover the status dict for the selected recovery request")

    def _reset_recovery_state(self) -> None:
        self.current_payload = None
        self.fixed_node = None
        self.recovery_status_dict = None
        self.request = None
