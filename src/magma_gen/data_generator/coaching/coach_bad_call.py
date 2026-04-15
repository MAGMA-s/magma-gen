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
from magma_gen.data_generator.data_graph import NodeInjection, ReinjectionAnchor
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_base import BaseCoach, SharedCoachingState
from .coach_structure import CoachingRequest, RepairFocus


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
            interaction_history=self._build_stage_interaction_history(
                request,
                request.target_node.get_id(),
            ),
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

    def _on_bad_call_diagnostic(self, fut: Future) -> None:
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a bad-call diagnostic but current payload is None")

        request = self.shared_state.get_active_request()
        fix_payload = BadCallFixPayload(
            query=self.current_payload.interaction_history,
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
        request = self.shared_state.get_active_request()
        parsed_answer = self._parse_json_answer(out)
        if parsed_answer is None:
            self.logger.warning(
                "Bad-call coaching of node %d failed because the corrected answer is invalid",
                request.target_node.get_id(),
            )
            selected_fixed_node = self.fixed_node
            self._reset_bad_call_state()
            self._abort_request(request, fixed_node=selected_fixed_node)
            return

        self._finalize_bad_call_answer(
            request,
            main=NodeInjection(
                answer=parsed_answer,
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
            extras=[],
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
        parsed_answer = self._parse_json_answer(raw_output)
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
        request = self.shared_state.get_active_request()
        fix_answer = branch_outputs.get("fix")
        recovery_answer = branch_outputs.get("recovery")
        if fix_answer is None or recovery_answer is None or self._recovery_status_dict is None:
            self.logger.warning(
                "Bad-call recovery coaching of node %d failed because one corrected answer is invalid",
                request.target_node.get_id(),
            )
            selected_fixed_node = self.fixed_node
            self._reset_bad_call_state()
            self._abort_request(request, fixed_node=selected_fixed_node)
            return

        self._finalize_bad_call_answer(
            request,
            main=NodeInjection(
                answer=fix_answer,
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
            extras=[
                NodeInjection(
                    answer=recovery_answer,
                    anchor=ReinjectionAnchor.RECOVERY_NODE,
                    status_dict=self._recovery_status_dict,
                    send_to_execution=True,
                )
            ],
        )

    def _finalize_bad_call_answer(
        self,
        request: CoachingRequest,
        *,
        main: NodeInjection,
        extras: List[NodeInjection],
    ) -> None:
        fixed_node = self._require_selected_fixed_node(request, self.fixed_node)
        waiting_before, pruned_waiting = self._complete_request(
            request,
            fixed_node=fixed_node,
            main=main,
            extras=extras,
        )
        self._reset_bad_call_state()
        self.logger.info(
            "Completed bad-call coaching for node=%d stage=%d focus=%s traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            request.stage_id,
            request.focus.value,
            pruned_waiting + 1,
            pruned_waiting,
            waiting_before,
        )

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
    def _reset_recovery_state(self) -> None:
        with self._branch_lock:
            self._branch_outputs.clear()
        self._recovery_status_dict = None

    def _reset_bad_call_state(self) -> None:
        self.current_payload = None
        self.fixed_node = None
        self._reset_recovery_state()
