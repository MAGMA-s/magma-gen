from dataclasses import dataclass, field
from enum import Enum
from itertools import count
from typing import Any, Iterable, Literal, Optional

from magma_gen.data_generator.data_graph.node import Node, RunningNode
from ..data_graph import StepStatusSummary


class CoachingTerminalEvent(Enum):
    FINISH_SUBOPTIMAL = "finish_suboptimal"
    FAILURE = "failure"
    NO_ACTION = "no_action"
    EXCEEDED = "exceeded"
    FORMAT_ERROR = "format_error"

class RepairFocus(Enum):
    GENERIC_DIVERGENCE = "generic_divergence"
    INJECTION_DIVERGENCE = "uncertainty_divergence"
    BAD_CALL_FIX = "bad_call_fix"
    BAD_CALL_FIX_WITH_RECOVERY = "bad_call_fix_with_recovery"
    RECOVER_PLANNER_ERROR = "recover_planner_error"
    INFORM_PLANNER_ERROR = "inform_planner_error"
    TEXT_ONLY_REWRITE = "text_only_rewrite"
    MISSING_ACTION_FIX = "missing_action_fix"
    FORMAT_FIX = "format_fix"
    ANSWER_DIVERGENCE = "answer_divergenve" # for text only with tools

CoachName = Literal["bad_call", "failure", "format", "recovery", "suboptimal"]

# Single source of truth for the coaching dispatch table.
# The router uses it to decide whether a candidate is actually supported, and
# the manager uses the same mapping to dispatch the request to the right coach.
SUPPORTED_COACHING_ROUTES: dict[tuple["CoachingTerminalEvent", "RepairFocus"], CoachName] = {
    (CoachingTerminalEvent.FORMAT_ERROR, RepairFocus.FORMAT_FIX): "format",
    (CoachingTerminalEvent.FINISH_SUBOPTIMAL, RepairFocus.GENERIC_DIVERGENCE): "suboptimal",
    (CoachingTerminalEvent.FINISH_SUBOPTIMAL, RepairFocus.BAD_CALL_FIX): "bad_call",
    (CoachingTerminalEvent.FAILURE, RepairFocus.BAD_CALL_FIX): "bad_call",
    (CoachingTerminalEvent.FAILURE, RepairFocus.BAD_CALL_FIX_WITH_RECOVERY): "bad_call",
    (CoachingTerminalEvent.FAILURE, RepairFocus.GENERIC_DIVERGENCE): "failure",
    (CoachingTerminalEvent.FAILURE, RepairFocus.TEXT_ONLY_REWRITE): "failure",
    (CoachingTerminalEvent.FAILURE, RepairFocus.ANSWER_DIVERGENCE): "failure",
    (CoachingTerminalEvent.FAILURE, RepairFocus.INJECTION_DIVERGENCE): "recovery",
    (CoachingTerminalEvent.FAILURE, RepairFocus.RECOVER_PLANNER_ERROR): "recovery",
    (CoachingTerminalEvent.FAILURE, RepairFocus.INFORM_PLANNER_ERROR): "recovery",
    (CoachingTerminalEvent.NO_ACTION, RepairFocus.MISSING_ACTION_FIX): "failure",
    (CoachingTerminalEvent.NO_ACTION, RepairFocus.BAD_CALL_FIX_WITH_RECOVERY): "bad_call",
    (CoachingTerminalEvent.NO_ACTION, RepairFocus.INJECTION_DIVERGENCE): "recovery",
    (CoachingTerminalEvent.NO_ACTION, RepairFocus.RECOVER_PLANNER_ERROR): "recovery",
    (CoachingTerminalEvent.NO_ACTION, RepairFocus.INFORM_PLANNER_ERROR): "recovery",
    (CoachingTerminalEvent.EXCEEDED, RepairFocus.BAD_CALL_FIX): "bad_call",
    (CoachingTerminalEvent.EXCEEDED, RepairFocus.BAD_CALL_FIX_WITH_RECOVERY): "bad_call",
    (CoachingTerminalEvent.EXCEEDED, RepairFocus.INJECTION_DIVERGENCE): "recovery",
    (CoachingTerminalEvent.EXCEEDED, RepairFocus.RECOVER_PLANNER_ERROR): "recovery",
    (CoachingTerminalEvent.EXCEEDED, RepairFocus.INFORM_PLANNER_ERROR): "recovery",
}



def get_coaching_focus_value(coaching_type: str) -> Optional[str]:
    parts = coaching_type.split(":", 1)
    if len(parts) != 2:
        return None
    return parts[1]


def parse_coaching_type(
    coaching_type: str,
) -> tuple[Optional["CoachingTerminalEvent"], Optional[RepairFocus]]:
    parts = coaching_type.split(":", 1)
    if len(parts) != 2:
        return None, None

    event_value, focus_value = parts
    try:
        terminal_event = CoachingTerminalEvent(event_value)
        focus = RepairFocus(focus_value)
    except ValueError:
        return None, None

    return terminal_event, focus


def coaching_type_has_any_focus(
    coaching_type: str,
    focuses: Iterable[RepairFocus],
) -> bool:
    focus_value = get_coaching_focus_value(coaching_type)
    if focus_value is None:
        return False
    return any(focus_value == focus.value for focus in focuses)


def resolve_coach_name(
    terminal_event: CoachingTerminalEvent,
    focus: RepairFocus,
) -> Optional[CoachName]:
    return SUPPORTED_COACHING_ROUTES.get((terminal_event, focus))


def require_coach_name(
    terminal_event: CoachingTerminalEvent,
    focus: RepairFocus,
) -> CoachName:
    coach_name = resolve_coach_name(terminal_event, focus)
    if coach_name is None:
        raise RuntimeError(
            f"No coach associated with terminal_event={terminal_event.value} focus={focus.value}"
        )
    return coach_name


def is_trajectory_diagnostic_focus(
    terminal_event: CoachingTerminalEvent,
    focus: RepairFocus,
) -> bool:
    if focus == RepairFocus.GENERIC_DIVERGENCE:
        return terminal_event in {
            CoachingTerminalEvent.FINISH_SUBOPTIMAL,
            CoachingTerminalEvent.FAILURE,
        }

    if focus == RepairFocus.ANSWER_DIVERGENCE:
        return terminal_event == CoachingTerminalEvent.FAILURE

    return focus == RepairFocus.INJECTION_DIVERGENCE and terminal_event in {
        CoachingTerminalEvent.FAILURE,
        CoachingTerminalEvent.NO_ACTION,
        CoachingTerminalEvent.EXCEEDED,
    }


def coaching_type_applies_trajectory_diagnostic(coaching_type: str) -> bool:
    terminal_event, focus = parse_coaching_type(coaching_type)
    if terminal_event is None or focus is None:
        return False
    return is_trajectory_diagnostic_focus(terminal_event, focus)


_REQUEST_ID_COUNTER = count()


def _next_request_id() -> int:
    return next(_REQUEST_ID_COUNTER)


@dataclass
class TrajectoryStep:
    # Ref to the node (commander / agent)
    node: RunningNode

    # Situation data
    query: str
    memory: list[str]

    # Answers
    answer: dict 
    memory_update : Optional[dict]
    
    # Additional Information
    diagnosable: bool
    in_current_stage : bool

    def get_step_summary(self) -> StepStatusSummary:
        if self.node.step_summary is None:
            raise RuntimeError("Node with empty summary reached coaching")
        return self.node.step_summary


@dataclass
class CoachingRequest:
    # Coaching Taxonomy
    focus: RepairFocus
    terminal_event: CoachingTerminalEvent

    # To Branch again into the graph
    terminal_node: "RunningNode"
    target_node: "Node"
    stage_id: int
    
    traj_id: list[int] # each node id - verify that we do not coach too much the same traj
    steps: list[TrajectoryStep]
    status_dict: Optional[dict[str, Any]]
    error_descriptions: list[str] = field(default_factory=list)

    invalid_answer: Optional[Any] = None # for format errors

    # unique identifier for request to manage the dict correctly inside the manager
    request_id: int = field(default_factory=_next_request_id)

    @property
    def node(self) -> "RunningNode":
        return self.terminal_node

    @property
    def coaching_type(self) -> str:
        return f"{self.terminal_event.value}:{self.focus.value}"

    @property
    def applies_trajectory_diagnostic(self) -> bool:
        """
        Return True if this request implies a diagnostic.
        """
        if self.focus == RepairFocus.ANSWER_DIVERGENCE:
            return len([step for step in self.steps if step.diagnosable]) > 1
        return is_trajectory_diagnostic_focus(self.terminal_event, self.focus)
