# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from concurrent.futures import Future
from magma_core.protocol.agent_coaching import CoachingLog
import json
import logging
from typing import Optional

from magma_core.protocol.payload.diagnosis_payload import (
    CoachDiagnosisPayload,
    SimilarCaseSelectionPayload,
)
from magma_core.protocol.payload.coaching_common import extract_status_error
from magma_gen.coaching.remote import RemoteCoaching

from .coach_base import BaseCoach, CoachingBuildContext, SharedCoachingState
from .coach_structure import (
    CoachingRequest,
    CoachingTerminalEvent,
    DiagnosisResult,
    RepairFocus,
)
from .diagnosis_rules import build_single_step_diagnosis


class DiagnosisCoaching(BaseCoach):
    """
    Generic causal diagnosis step.

    It identifies the earliest causal decision, then delegates the actual repair
    to the active agent policy.
    """

    def __init__(
        self,
        shared_state: SharedCoachingState,
        remote: RemoteCoaching | None = None,
        coaching_resume: bool = False,
    ) -> None:
        super().__init__(shared_state, remote, coaching_resume)
        self.logger = logging.getLogger("COACHING.DIAGNOSIS")
        self.current_context: Optional[CoachingBuildContext] = None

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
                f"Unexpected request event {request.terminal_event} for diagnosis coach"
            )
        if request.focus != RepairFocus.DIAGNOSIS:
            raise RuntimeError(f"Unexpected focus {request.focus} for diagnosis coach")

        diagnosable_steps = self._get_diagnosable_steps(request)
        if len(diagnosable_steps) == 0:
            raise RuntimeError(
                "Diagnosis coaching requires at least one diagnosable step"
            )

        self._set_request(request)
        self.current_context = context
        available_cases = self.shared_state.example_registry.prepare_request(
            request,
            context.goal_description,
        )
        if (
            available_cases
            and self.shared_state.example_registry.provider == "llm"
        ):
            payload = SimilarCaseSelectionPayload(
                stage_goal=context.goal_description,
                trajectory=[step.to_diagnose_format() for step in request.steps],
                cases=available_cases,
                id=request.target_node.get_id(),
            )
            self.shared_state.submit(payload, callback=self._on_case_selection)
            return True

        self._start_diagnosis()
        return True

    def _on_case_selection(self, fut: Future) -> None:
        if self.request is None:
            raise RuntimeError("Case selection lost track of its coaching request")

        try:
            _, output = fut.result()
            parsed = json.loads(output)
            if not isinstance(parsed, list):
                raise ValueError("case selection must be a JSON array")
            self.shared_state.example_registry.select_cases(
                self.request.request_id,
                parsed,
            )
        except Exception as error:
            self.logger.warning(
                "Ignoring invalid coaching case selection request_id=%d error=%s",
                self.request.request_id,
                error,
            )
            self.shared_state.example_registry.select_cases(
                self.request.request_id,
                [],
            )

        try:
            self._start_diagnosis()
        except Exception:
            self.logger.exception(
                "Failed to continue diagnosis after case selection request_id=%d",
                self.request.request_id,
            )
            self._abort_request(self.request)

    def _start_diagnosis(self) -> None:
        if self.request is None or self.current_context is None:
            raise RuntimeError("Diagnosis start lost its coaching context")
        request = self.request
        context = self.current_context
        diagnosable_steps = self._get_diagnosable_steps(request)
        if len(diagnosable_steps) == 1:
            diagnosis = build_single_step_diagnosis(
                terminal_event=request.terminal_event,
                failure_reason=request.get_failure_reason(),
            )
            self.logger.info(
                (
                    "Bypassing model diagnosis for node=%d stage=%d because "
                    "the trajectory has one diagnosable step"
                ),
                request.terminal_node.get_id(),
                request.stage_id,
            )
            if self.remote is not None:
                self.remote.log_writer(CoachingLog(coaching_type="diagnosis", content=(
                    f"# Deterministic diagnosis\n\nNode: {request.terminal_node.get_id()}\n"
                    f"Request: {request.request_id}\n\nOne diagnosable step; no model call.\n\n"
                    f"{json.dumps(diagnosis.to_output_dict(), ensure_ascii=False, indent=2)}\n"
                )))
            self.shared_state.example_registry.record_diagnosis(
                request.request_id,
                diagnosis.to_output_dict(),
            )
            self._delegate_diagnosis(diagnosis)
            return

        payload = CoachDiagnosisPayload(
            stage_goal=self._enrich_stage_description(
                context.goal_description,
                request.error_descriptions,
            ),
            trajectory=[r.to_diagnose_format() for r in request.steps],
            failure_type=request.terminal_event.value,
            id=request.target_node.get_id(),
            task_coaching_hint=context.coaching_hint,
            terminal_feedback=(
                extract_status_error(request.status_dict)
                if request.status_dict is not None
                else None
            ),
        )
        self._submit_payload(payload, callback=self._on_diagnosis)

    def _on_diagnosis(self, fut: Future) -> None:
        _, out = fut.result()
        if self.request is None:
            raise RuntimeError("Diagnosis callback lost track of its request")
        request = self.request
        diagnosis = DiagnosisResult.from_raw_output(out)
        if diagnosis is None:
            self.logger.warning(
                "Diagnosis coaching of node %d failed because the diagnosis output is invalid",
                request.terminal_node.get_id(),
            )
            self._abort_request(request)
            return

        self._delegate_diagnosis(diagnosis)

    def _delegate_diagnosis(self, diagnosis: DiagnosisResult) -> bool:
        if self.request is None:
            raise RuntimeError("Diagnosis delegation lost track of its request")
        if self.current_context is None:
            raise RuntimeError("Diagnosis delegation lost its coaching context")

        diagnosable_steps = self._get_diagnosable_steps(self.request)
        if diagnosis.root_cause_step > len(diagnosable_steps):
            self.logger.warning(
                (
                    "Diagnosis selected decision=%d but only %d decisions are "
                    "selectable; giving up this coaching request"
                ),
                diagnosis.root_cause_step,
                len(diagnosable_steps),
            )
            self._abort_request(self.request)
            return False

        handled = self.remote is not None and self.remote.submit(
            "failure", self.request, self.current_context, self, diagnosis,
        )

        if handled:
            return True

        self.logger.info(
            (
                "Diagnosis completed without agent-specific repair handler for node=%d "
                "stage=%d root_step=%d repair=%s"
            ),
            self.request.terminal_node.get_id(),
            self.request.stage_id,
            diagnosis.root_cause_step,
            diagnosis.recommended_repair,
        )
        self._abort_request(self.request)
        return False
