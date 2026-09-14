# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from concurrent.futures import Future
import logging
from typing import Optional

from magma_core.protocol.payload.diagnosis_payload import SuboptimalDiagnosisPayload
from magma_gen.coaching.remote import RemoteCoaching

from .coach_base import BaseCoach, CoachingBuildContext, SharedCoachingState
from .coach_structure import (
    CoachingRequest,
    CoachingTerminalEvent,
    RepairFocus,
    SuboptimalDiagnosisResult,
)


class SuboptimalDiagnosisCoaching(BaseCoach):
    """Diagnose an optional local inefficiency before agent-specific repair."""

    def __init__(
        self,
        shared_state: SharedCoachingState,
        remote: RemoteCoaching | None = None,
        coaching_resume: bool = False,
    ) -> None:
        super().__init__(shared_state, remote, coaching_resume)
        self.logger = logging.getLogger("COACHING.SUBOPTIMAL")
        self.current_context: Optional[CoachingBuildContext] = None

    def build_payload(
        self,
        request: CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        if request.terminal_event != CoachingTerminalEvent.FINISH_SUBOPTIMAL:
            raise RuntimeError(
                f"Unexpected request event {request.terminal_event} for suboptimal diagnosis"
            )
        if request.focus != RepairFocus.SUBOPTIMAL_DIAGNOSIS:
            raise RuntimeError(
                f"Unexpected focus {request.focus} for suboptimal diagnosis"
            )
        if self.remote is None or "suboptimal" not in self.remote.kinds:
            return False

        diagnosable_steps = self._get_diagnosable_steps(request)
        if len(diagnosable_steps) == 0:
            raise RuntimeError(
                "Suboptimal diagnosis requires at least one diagnosable step"
            )

        payload = SuboptimalDiagnosisPayload(
            task_description=context.task_description,
            stage_goal=context.goal_description,
            permanent_rules=self._get_permanent_rules(request),
            trajectory=[step.to_diagnose_format() for step in request.steps],
            example_trajectory=(
                self.shared_state.example_registry.get_optimal_trajectory(request)
            ),
            id=request.target_node.get_id(),
        )
        self._set_request(request)
        self.current_context = context
        self._submit_payload(payload, callback=self._on_diagnosis)
        return True

    def _on_diagnosis(self, future: Future) -> None:
        _, output = future.result()
        if self.request is None or self.current_context is None:
            raise RuntimeError("Suboptimal diagnosis lost its coaching context")

        diagnosis = SuboptimalDiagnosisResult.from_raw_output(output)
        if diagnosis is None:
            self.logger.warning(
                "Suboptimal diagnosis returned invalid output for node=%d",
                self.request.terminal_node.get_id(),
            )
            self._abort_request(self.request)
            return
        if not diagnosis.suboptimal:
            self.logger.info(
                "No defensible suboptimal decision found for node=%d: %s",
                self.request.terminal_node.get_id(),
                diagnosis.explanation,
            )
            self._abort_request(self.request)
            return

        diagnosable_steps = self._get_diagnosable_steps(self.request)
        selected_index = diagnosis.root_cause_step
        if selected_index is None or selected_index > len(diagnosable_steps):
            self.logger.warning(
                "Suboptimal diagnosis selected decision=%s but only %d decisions are selectable",
                selected_index,
                len(diagnosable_steps),
            )
            self._abort_request(self.request)
            return

        handled = self.remote is not None and self.remote.submit(
            "suboptimal", self.request, self.current_context, self, diagnosis,
        )
        if not handled:
            self._abort_request(self.request)
