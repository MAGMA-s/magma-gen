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
        status_return = self._get_recovery_status(request)
        if self.current_payload is not None:
            raise RuntimeError("Trying to set a new recovery payload while one is still active")

        if request.focus in {
            RepairFocus.RECOVER_PLANNER_ERROR,
        }:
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

        self.current_payload = payload
        self.fixed_node = request.target_node
        self.recovery_status_dict = copy.deepcopy(status_return)
        self.shared_state.submit(payload, callback=callback)
        return True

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

    def _on_recovery_generation(self, fut: Future) -> None:
        _, out = fut.result()
        self._finalize_recovery_output(out, require_action=True)

    def _on_recovery_inform(self, fut: Future) -> None:
        _, out = fut.result()
        self._finalize_recovery_output(out, require_action=False)

    def _finalize_recovery_output(
        self,
        raw_output: str,
        *,
        require_action: bool,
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
        if self.recovery_status_dict is None:
            raise RuntimeError(
                "Recovery coaching lost track of the status dict associated with the selected fixed node"
            )
        recovery_status_dict = copy.deepcopy(self.recovery_status_dict)
        self.logger.info(
            "Completed recovery coaching for node=%d stage=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            request.stage_id,
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )
        self._reset_recovery_state()
        main = NodeInjection(
            answer=parsed_answer,
            anchor=ReinjectionAnchor.RECOVERY_NODE,
            status_dict=recovery_status_dict,
            send_to_execution=request.focus == RepairFocus.RECOVER_PLANNER_ERROR,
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
