# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from dataclasses import dataclass
from typing import Mapping

from magma_core.simulation.data_structures import ToolErrorFlag

from .coach_structure import CoachingTerminalEvent, DiagnosisResult


@dataclass(frozen=True)
class DeterministicDiagnosisRule:
    explanation: str
    recommended_repair: str


_TERMINAL_EVENT_RULES: Mapping[
    CoachingTerminalEvent,
    DeterministicDiagnosisRule,
] = {
    CoachingTerminalEvent.FAILURE: DeterministicDiagnosisRule(
        explanation=(
            "This decision has failed du to a goal violation or a bad call. "
            "This call has either arguments not aligned with the goal or invalid ones. "
            "Maybe the tool itself is not the good one."
        ),
        recommended_repair=(
            "Determine if the tool is the correct one and select arguments that follow the goal."
        ),
    ),
    CoachingTerminalEvent.NO_ACTION: DeterministicDiagnosisRule(
        explanation=(
            "The stage stopped without an executable action. The cause can be: " \
            "Bad recovery after a failure or a bad understanding of the requested action."
        ),
        recommended_repair=(
            "Find the tool that need to be used among the API and select the correct argument."
        ),
    ),
    CoachingTerminalEvent.EXCEEDED: DeterministicDiagnosisRule(
        explanation=(
            "The stage exceeded its decision budget, that's means that the tool called is not "
            "the good one or have bad arguments."
        ),
        recommended_repair=(
            "Replace this decision with the most direct valid action available "
            "from the current state, avoiding repetition or an action that does "
            "not advance the stage goal."
        ),
    ),
}


def build_single_step_diagnosis(
    terminal_event: CoachingTerminalEvent,
    failure_reason: str,
) -> DiagnosisResult:
    rule = _TERMINAL_EVENT_RULES.get(terminal_event)
    if rule is None:
        raise ValueError(
            "No deterministic diagnosis rule for "
            f"event={terminal_event.value}"
        )

    explanation = rule.explanation
    normalized_reason = failure_reason.strip()
    if normalized_reason:
        explanation = (
            f"{explanation} Reported failure context: {normalized_reason}"
        )

    return DiagnosisResult(
        root_cause_step=1,
        explanation=explanation,
        recommended_repair=rule.recommended_repair,
    )
