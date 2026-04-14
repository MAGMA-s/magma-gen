# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from concurrent.futures import Future
import copy
import json
import logging
from typing import Any, Dict, List, Optional, Union

from magma_core.protocol.payload.recover_coaching import (
    PlannerRecoveryPayload,
    InformUserPayload,
    RecoveryDiagnosticPayload,
    RecoveryFixPayload,
)
from magma_gen.data_generator.data_graph import FixedAnswer, NodeInjection, ReinjectionAnchor
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_base import BaseCoach, SharedCoachingState
from .coach_structure import CoachingRequest, CoachingTerminalEvent, RepairFocus


RecoveryTarget = Union[AgentNode, CommanderNode]


class RecoveryCoaching(BaseCoach):
    current_payload: Optional[Any]
    fixed_node: Optional[RecoveryTarget]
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
        goal_description: str,
        tools: List[Dict[str, Any]],
        stages_description: List[Dict[str, Any]],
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
        if not isinstance(request.target_node, (AgentNode, CommanderNode)):
            raise RuntimeError("Recovery coaching expects an agent or commander target")

        target_step = self._find_running_step(request, request.target_node.get_id())
        if target_step is None:
            raise RuntimeError("Unable to recover target step for recovery coaching")

        stage_description = self._enrich_stage_description(
            goal_description,
            request.error_descriptions,
        )
        if self.current_payload is not None:
            raise RuntimeError("Trying to set a new recovery payload while one is still active")

        if request.focus == RepairFocus.INJECTION_DIVERGENCE:
            payload = RecoveryDiagnosticPayload(
                task_description=stage_description,
                instruction=request.steps[0].query,
                memory=request.steps[0].memory,
                trajectory=self._build_recovery_trajectory(request),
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
                        request.target_node.get_id(),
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
                    is_dual_agent=isinstance(request.target_node, CommanderNode),
                    error_descriptions=request.error_descriptions,
                    id=0,
                )
                callback = self._on_recovery_inform

            self.fixed_node = request.target_node
            self.recovery_status_dict = copy.deepcopy(status_return)

        self.current_payload = payload
        self.shared_state.submit(payload, callback=callback)
        return True

    def _build_recovery_trajectory(
        self,
        request: CoachingRequest,
    ) -> List[tuple[str, str, bool]]:
        trajectory: List[tuple[str, str, bool]] = []

        for step in request.steps:
            trajectory.append(("QUERY", step.query, step.in_current_stage))
            trajectory.append(("ACTION", str(step.answer["action"]), step.in_current_stage))
            if step.in_current_stage and step.memory_update is not None:
                trajectory.append(("MEMORY UPDATE", str(step.memory_update), step.in_current_stage))

        return trajectory

    def _get_injection_target_step(
        self,
        list_messages: List[Dict[str, Any]],
        request: CoachingRequest,
    ) -> tuple[RecoveryTarget, str]:
        current_stage_steps = self._get_current_stage_steps(request)
        fallback_step = current_stage_steps[-1]

        try:
            out_dict = json.loads(list_messages[-1]["content"])
            root_cause_step = int(out_dict["root_cause_step"])
            problem_type = str(out_dict["error_type"]).strip().upper()
            if problem_type not in {"DECISION_ERROR", "PLANNING_ERROR", "RECOVERY_ERROR"}:
                raise RuntimeError(f"Unsupported recovery problem type '{problem_type}'")
            step_index = root_cause_step - 1
            if step_index < 0 or step_index >= len(current_stage_steps):
                raise RuntimeError("Recovery diagnosis selected an out-of-range step")
            target_node = current_stage_steps[step_index].node
            if not isinstance(target_node, (AgentNode, CommanderNode)):
                raise RuntimeError("Recovery diagnosis selected an unsupported node type")
            return target_node, problem_type
        except Exception as exc:
            self.logger.warning(
                "Recovery diagnostic for node %d did not yield a valid causal step/type, falling back to terminal step: %s",
                request.terminal_node.get_id(),
                exc,
            )
            fallback_node = fallback_step.node
            if not isinstance(fallback_node, (AgentNode, CommanderNode)):
                raise RuntimeError("Recovery fallback selected an unsupported node type")
            return fallback_node, "DECISION_ERROR"

    def _build_target_interaction_history(
        self,
        request: CoachingRequest,
        fixed_node: RecoveryTarget,
    ) -> str:
        return self._build_stage_interaction_history(
            request,
            fixed_node.get_id(),
        )

    def _build_target_memory(
        self,
        request: CoachingRequest,
        fixed_node: RecoveryTarget,
    ) -> List[str]:
        target_step = self._find_running_step(request, fixed_node.get_id())
        if target_step is None:
            raise RuntimeError("Unable to recover the selected target step for recovery correction")
        return target_step.memory

    def _build_target_answer(
        self,
        fixed_node: RecoveryTarget,
    ) -> Dict[str, Any]:
        answer = fixed_node.get_data()
        if not isinstance(answer, dict):
            raise RuntimeError("Recovery correction expects the selected fixed node answer to be a dict")
        return answer

    def _on_injection_diagnostic(self, fut: Future) -> None:
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a recovery diagnostic but current payload is None")

        request = self.shared_state.get_sended_view()
        fixed_node, problem_type = self._get_injection_target_step(list_messages, request)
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
        request = self.shared_state.get_sended_view()
        parsed_answer = self._parse_corrected_answer(raw_output, require_action=require_action)
        if parsed_answer is None:
            self.logger.warning(
                "Recovery coaching of node %d failed because the corrected answer is invalid for focus=%s",
                request.target_node.get_id(),
                request.focus.value,
            )
            self._reset_recovery_state()
            self.shared_state.force_stop_coaching()
            return

        to_remove: List[CoachingRequest] = []
        waitings = self.shared_state.get_waiting_ids_view()
        for waiting in waitings:
            if (
                waiting.terminal_node.get_id() == request.terminal_node.get_id()
                and waiting.target_node.get_id() == request.target_node.get_id()
                and waiting.focus == request.focus
                and waiting.terminal_event == request.terminal_event
            ):
                to_remove.append(waiting)

        fixed_node = self._require_selected_fixed_node(request, self.fixed_node)
        status_dict: Optional[Dict[str, Any]] = None
        if anchor == ReinjectionAnchor.RECOVERY_NODE:
            if self.recovery_status_dict is None:
                raise RuntimeError(
                    "Recovery coaching lost track of the status dict associated with the selected fixed node"
                )
            status_dict = copy.deepcopy(self.recovery_status_dict)

        self.logger.info(
            "Completed recovery coaching for node=%d stage=%d focus=%s traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            request.stage_id,
            request.focus.value,
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )
        self._reset_recovery_state()
        main = NodeInjection(
            answer=parsed_answer,
            anchor=anchor,
            status_dict=status_dict,
            send_to_execution=send_to_execution,
        )

        self.shared_state.add_fixed_answer(
            FixedAnswer(
                fixed_node=fixed_node,
                traj_solved=len(to_remove) + 1,
                main=main,
            ),
            to_remove,
        )
        self.historic.append(request.terminal_node.get_id())

    def _get_recovery_status(self, request: CoachingRequest) -> Dict[str, Any]:
        current_stage_steps = self._get_current_stage_steps(request)
        target_found = False
        for idx, step in enumerate(current_stage_steps):
            if step.node.get_id() != request.target_node.get_id():
                continue
            target_found = True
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

        if target_found and request.status_dict is not None:
            return request.status_dict

        raise RuntimeError("Unable to recover the status dict for the selected recovery request")

    def _parse_corrected_answer(
        self,
        raw_output: str,
        *,
        require_action: bool,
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
            if require_action:
                return None
            action: Any = {}
        else:
            action = out_dict["action"]
            if isinstance(action, list):
                if len(action) == 0:
                    action = {}
                else:
                    action = action[0]

        if not isinstance(action, dict):
            return None
        if require_action and action == {}:
            return None

        return {
            "think": think,
            "say": say,
            "action": action,
        }

    def _reset_recovery_state(self) -> None:
        self.current_payload = None
        self.fixed_node = None
        self.recovery_status_dict = None
