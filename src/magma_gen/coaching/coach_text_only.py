# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from concurrent.futures import Future
import logging
import json

from magma_core.protocol.payload.generic_coaching import FailureTextOnlyFixPayload
from magma_gen.coaching.remote import RemoteCoaching
from magma_gen.graph import NodeInjection, ReinjectionAnchor

from .coach_base import BaseCoach, CoachingBuildContext, SharedCoachingState
from .coach_structure import CoachingRequest, CoachingTerminalEvent, RepairFocus


class TextOnlyCoaching(BaseCoach):
    """
    Generic text-only correction that returns a corrected user-facing message.
    """

    def __init__(
        self,
        shared_state: SharedCoachingState,
        remote: RemoteCoaching | None = None,
        coaching_resume: bool = False,
    ) -> None:
        super().__init__(shared_state, remote, coaching_resume)
        self.logger = logging.getLogger("COACHING.SAY")

    def build_payload(
        self,
        request: CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        if not self.coaching_resume:
            return False
        if request.terminal_event != CoachingTerminalEvent.FAILURE:
            raise RuntimeError(f"Unexpected request event {request.terminal_event} for say coach")
        if request.focus != RepairFocus.TEXT_ONLY_REWRITE:
            raise RuntimeError(f"Unexpected focus {request.focus} for say coach")

        rejected = request.target_node.get_executed_answer().to_dict()
        rejected_text = rejected.get("say")
        if not isinstance(rejected_text, str):
            rejected_text = json.dumps(rejected, ensure_ascii=False, default=str)
        payload = FailureTextOnlyFixPayload(
            stage_goal=context.goal_description,
            rejected_answer=rejected_text,
            rejection_reason=request.get_failure_reason(),
            id=request.target_node.get_id(),
            trajectory=[step.to_diagnose_format() for step in request.steps],
            task_attributes=request.target_node.get_input_situation().attributes,
            task_coaching_hint=context.coaching_hint,
        )
        self._set_request(request)
        self._submit_payload(payload, callback=self._on_say_fix)
        return True

    def _on_say_fix(self, fut: Future) -> None:
        _, out = fut.result()
        if self.request is None:
            raise RuntimeError("Text-only say callback lost track of its request")
        request = self.request
        if not isinstance(out, str) or not out.strip():
            self._abort_request(request)
            return
        outcome = self._complete_request(
            request,
            fixed_node=request.target_node,
            main=NodeInjection(
                extra_keys={"kind": "replace_say", "text": out.strip()},
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
        )
        self.logger.info(
            "Completed text-only say coaching for node=%d stage=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            request.target_node.get_id(),
            request.stage_id,
            outcome.traj_solved,
            outcome.pruned_waiting,
            outcome.waiting_before,
        )
