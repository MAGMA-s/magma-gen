# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations

from concurrent.futures import Future
import json
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

from magma_core.protocol.payload.bad_call_coaching import (
    BadCallDiagnosticPayload,
    BadCallFixPayload,
    BadCallRecoveryPayload,
)
from magma_gen.data_generator.data_graph import FixedAnswer
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.node import RunningNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_base import BaseCoach, SharedCoachingState
from .coach_structure import CoachingRequest, RepairFocus, TrajectoryStep


BadCallTarget = Union[AgentNode, CommanderNode]


class BadCallCoaching(BaseCoach):
    current_payload: Optional[BadCallDiagnosticPayload]
    fixed_node: Optional[BadCallTarget]

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.current_payload = None
        self.fixed_node = None
        self.logger = logging.getLogger("COACHING.BAD_CALL")
        self._branch_lock = threading.Lock()
        self._branch_outputs: Dict[str, Optional[Dict[str, Any]]] = {}
        self._recovery_status_dict: Optional[Dict[str, Any]] = None

    def build_payload(
        self,
        request: CoachingRequest,
        goal_description: str,
        tools: List,
        stages_description: List,
    ) -> bool:
        if request.focus not in {
            RepairFocus.BAD_CALL_FIX,
            RepairFocus.BAD_CALL_FIX_WITH_RECOVERY,
        }:
            raise RuntimeError(f"Unexpected focus {request.focus} for bad-call coach")

        if not isinstance(request.target_node, (AgentNode, CommanderNode)):
            raise RuntimeError("Bad-call coaching expects an agent or commander target")

        stage_description = self._enrich_stage_description(
            goal_description,
            request.error_descriptions,
        )
        set_of_constraints = self._get_text_constraints_before_stage(request.stage_id, stages_description)
        payload = BadCallDiagnosticPayload(
            stage_description=stage_description,
            model_answer=request.target_node.get_data(),
            interaction_history=self._build_interaction_history(request),
            memory=set_of_constraints,
            tools=tools,
            attributes=request.target_node.get_situation().attributes,
            id=0,
        )
        if self.current_payload is not None:
            raise RuntimeError("Trying to set a new bad-call payload while one is still active")

        self.current_payload = payload
        self.fixed_node = request.target_node
        self._reset_recovery_state()
        self.shared_state.submit(payload, callback=self._on_bad_call_diagnostic)
        return True

    def _build_interaction_history(self, request: CoachingRequest) -> str:
        lines: List[str] = []
        target_node_id = request.target_node.get_id()
        target_found = False
        for idx, step in enumerate(request.steps, start=1):
            lines.append(f"USER {idx}: {step.query}")
            if step.node.get_id() == target_node_id:
                target_found = True
                break
            action = step.answer.get("action")
            if action not in ({}, None):
                lines.append(f"ROBOT {idx} ACTION: {action}")
            else:
                lines.append(f"ROBOT {idx} SAY: {step.answer.get('say', '')}")
        if not target_found:
            raise RuntimeError("Unable to build bad-call interaction history: target node is missing from request steps")
        return "\n".join(lines)

    def _on_bad_call_diagnostic(self, fut: Future) -> None:
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a bad-call diagnostic but current payload is None")

        request = self.shared_state.get_sended_view()
        fix_payload = BadCallFixPayload(
            old_messages=list_messages,
            attributes=self.current_payload.attributes,
            tools=self.current_payload.tools,
            id=0,
        )

        if request.focus == RepairFocus.BAD_CALL_FIX:
            self.shared_state.submit(fix_payload, callback=self._on_bad_call_fix)
            return

        if request.focus != RepairFocus.BAD_CALL_FIX_WITH_RECOVERY:
            raise RuntimeError(f"Unexpected focus {request.focus} after bad-call diagnostic")

        recovery_message, recovery_status_dict = self._get_recovery_context(request)
        self._recovery_status_dict = recovery_status_dict
        recovery_payload = BadCallRecoveryPayload(
            old_messages=list_messages,
            attributes=self.current_payload.attributes,
            tools=self.current_payload.tools,
            failed_call=request.target_node.get_data()["action"],
            failure_message=recovery_message,
            id=0,
        )
        self.shared_state.submit(fix_payload, callback=self._on_bad_call_fix_with_recovery_fix)
        self.shared_state.submit(recovery_payload, callback=self._on_bad_call_fix_with_recovery_recovery)

    def _on_bad_call_fix(self, fut: Future) -> None:
        _, out = fut.result()
        request = self.shared_state.get_sended_view()
        parsed_answer = self._parse_corrected_answer(out)
        if parsed_answer is None:
            self.logger.warning(
                "Bad-call coaching of node %d failed because the corrected answer is invalid",
                request.target_node.get_id(),
            )
            self._reset_bad_call_state()
            self.shared_state.force_stop_coaching()
            return

        self._finalize_bad_call_answer(
            request,
            proposed_answer=parsed_answer,
            add_params={},
        )

    def _on_bad_call_fix_with_recovery_fix(self, fut: Future) -> None:
        _, out = fut.result()
        branch_outputs = self._record_branch_output("fix", out)
        if branch_outputs is not None:
            self._finalize_bad_call_fix_with_recovery(branch_outputs)

    def _on_bad_call_fix_with_recovery_recovery(self, fut: Future) -> None:
        _, out = fut.result()
        branch_outputs = self._record_branch_output("recovery", out)
        if branch_outputs is not None:
            self._finalize_bad_call_fix_with_recovery(branch_outputs)

    def _record_branch_output(
        self,
        branch_name: str,
        raw_output: str,
    ) -> Optional[Dict[str, Optional[Dict[str, Any]]]]:
        parsed_answer = self._parse_corrected_answer(raw_output)
        with self._branch_lock:
            self._branch_outputs[branch_name] = parsed_answer
            if {"fix", "recovery"} - self._branch_outputs.keys():
                return None
            out = dict(self._branch_outputs)
            self._branch_outputs.clear()
            return out

    def _finalize_bad_call_fix_with_recovery(
        self,
        branch_outputs: Dict[str, Optional[Dict[str, Any]]],
    ) -> None:
        request = self.shared_state.get_sended_view()
        fix_answer = branch_outputs.get("fix")
        recovery_answer = branch_outputs.get("recovery")
        if fix_answer is None or recovery_answer is None or self._recovery_status_dict is None:
            self.logger.warning(
                "Bad-call recovery coaching of node %d failed because one corrected answer is invalid",
                request.target_node.get_id(),
            )
            self._reset_bad_call_state()
            self.shared_state.force_stop_coaching()
            return

        self._finalize_bad_call_answer(
            request,
            proposed_answer=fix_answer,
            add_params={
                "pre_child": recovery_answer,
                "status_dict": self._recovery_status_dict,
            },
        )

    def _finalize_bad_call_answer(
        self,
        request: CoachingRequest,
        *,
        proposed_answer: Dict[str, Any],
        add_params: Dict[str, Any],
    ) -> None:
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
            "Completed bad-call coaching for node=%d stage=%d focus=%s traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            request.stage_id,
            request.focus.value,
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )
        self._reset_bad_call_state()
        self.shared_state.add_fixed_answer(
            FixedAnswer(
                fixed_node=fixed_node,
                proposed_answer=proposed_answer,
                traj_solved=len(to_remove) + 1,
                add_params=add_params,
            ),
            to_remove,
        )
        self.historic.append(request.terminal_node.get_id())

    def _get_recovery_context(
        self,
        request: CoachingRequest,
    ) -> Tuple[str, Dict[str, Any]]:
        current_stage_steps = self._get_current_stage_steps(request)
        target_found = False
        for idx, step in enumerate(current_stage_steps):
            if step.node.get_id() != request.target_node.get_id():
                continue
            target_found = True
            if idx + 1 >= len(current_stage_steps):
                break
            recovery_step = current_stage_steps[idx + 1]
            try:
                status_dict = json.loads(recovery_step.query)
            except Exception as exc:
                if request.status_dict is None:
                    raise RuntimeError(
                        "Bad-call recovery requested but neither the following step nor the terminal request expose a status return"
                    ) from exc
                return json.dumps(request.status_dict, ensure_ascii=False), request.status_dict
            if not isinstance(status_dict, dict):
                if request.status_dict is None:
                    raise RuntimeError("Bad-call recovery requested but the following status is not a dict")
                return json.dumps(request.status_dict, ensure_ascii=False), request.status_dict
            return recovery_step.query, status_dict

        if target_found and request.status_dict is not None:
            return json.dumps(request.status_dict, ensure_ascii=False), request.status_dict

        raise RuntimeError("Unable to recover the bad-call recovery step for the selected request")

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
        with self._branch_lock:
            self._branch_outputs.clear()
        self._recovery_status_dict = None

    def _reset_bad_call_state(self) -> None:
        self.current_payload = None
        self.fixed_node = None
        self._reset_recovery_state()
