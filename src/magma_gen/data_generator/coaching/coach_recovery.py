# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations

from concurrent.futures import Future
import json
import logging
from typing import Any, Dict, List, Optional, Union

from magma_core.protocol.payload.recover_coaching import (
    DiagnosticRecoveryPayload,
    FixRecoveryActionPayload,
)
from magma_gen.data_generator.data_graph import FixedAnswer
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_base import BaseCoach, SharedCoachingState
from .coach_structure import CoachingRequest, CoachingTerminalEvent, RepairFocus


RecoveryTarget = Union[AgentNode, CommanderNode]


class RecoveryCoaching(BaseCoach):
    current_payload: Optional[DiagnosticRecoveryPayload]
    fixed_node: Optional[RecoveryTarget]

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.current_payload = None
        self.fixed_node = None
        self._current_tools: Optional[List[Dict[str, Any]]] = None
        self.logger = logging.getLogger("COACHING.RECOVERY")

    def build_payload(
        self,
        request: CoachingRequest,
        goal_description: str,
        tools: List[Dict[str, Any]],
        stages_description: List[Dict[str, Any]],
    ) -> bool:
        if request.terminal_event != CoachingTerminalEvent.FAILURE:
            raise RuntimeError(
                f"Unexpected request family {request.terminal_event} for recovery coach"
            )
        if request.focus != RepairFocus.EXPLICIT_RECOVER:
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

        payload = DiagnosticRecoveryPayload(
            stage_description=stage_description,
            model_answer=request.target_node.get_data(),
            user_instruction=target_step.query,
            memory=target_step.memory,
            tools=tools,
            attributes=request.target_node.get_situation().attributes,
            status_return=status_return,
            error_descriptions=request.error_descriptions,
            id=0,
        )
        if self.current_payload is not None:
            raise RuntimeError("Trying to set a new recovery payload while one is still active")

        self.current_payload = payload
        self.fixed_node = request.target_node
        self._current_tools = tools
        self.shared_state.submit(payload, callback=self._on_recovery_diagnostic)
        return True

    def _get_recovery_status(self, request: CoachingRequest) -> Dict[str, Any]:
        current_stage_steps = self._get_current_stage_steps(request)
        for idx, step in enumerate(current_stage_steps):
            if step.node.get_id() != request.target_node.get_id():
                continue
            if idx + 1 < len(current_stage_steps):
                try:
                    status_dict = json.loads(current_stage_steps[idx + 1].query)
                except Exception:
                    status_dict = None
                if isinstance(status_dict, dict):
                    return status_dict
            break

        if request.status_dict is not None:
            return request.status_dict

        raise RuntimeError("Unable to recover the status dict for the selected recovery request")

    def _on_recovery_diagnostic(self, fut: Future) -> None:
        _, list_messages = fut.result()
        if self.current_payload is None or self._current_tools is None:
            raise RuntimeError("Getting a recovery diagnostic but current state is incomplete")

        payload = FixRecoveryActionPayload(
            old_messages=list_messages,
            attributes=self.current_payload.attributes,
            tools=self._current_tools,
            id=0,
        )
        self.shared_state.submit(payload, callback=self._on_recovery_fix)

    def _on_recovery_fix(self, fut: Future) -> None:
        _, out = fut.result()
        request = self.shared_state.get_sended_view()
        parsed_answer = self._parse_corrected_answer(out)
        if parsed_answer is None:
            self.logger.warning(
                "Recovery coaching of node %d failed because the corrected answer is invalid",
                request.target_node.get_id(),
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

        fixed_node = self.fixed_node if self.fixed_node is not None else request.target_node
        self.logger.info(
            "Completed recovery coaching for node=%d stage=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            request.stage_id,
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )
        self._reset_recovery_state()
        self.shared_state.add_fixed_answer(
            FixedAnswer(
                fixed_node=fixed_node,
                proposed_answer=parsed_answer,
                traj_solved=len(to_remove) + 1,
            ),
            to_remove,
        )
        self.historic.append(request.terminal_node.get_id())

    def _parse_corrected_answer(self, raw_output: str) -> Optional[Dict[str, Any]]:
        try:
            out_dict = json.loads(raw_output)
        except Exception:
            return None

        think = out_dict.get("think")
        say = out_dict.get("say")
        if think is None or say is None or "action" not in out_dict:
            return None

        action = out_dict["action"]
        if isinstance(action, list):
            if len(action) == 0:
                action = {}
            else:
                action = action[0]

        if not isinstance(action, dict):
            return None

        return {
            "think": think,
            "say": say,
            "action": action,
        }

    def _reset_recovery_state(self) -> None:
        self.current_payload = None
        self.fixed_node = None
        self._current_tools = None
