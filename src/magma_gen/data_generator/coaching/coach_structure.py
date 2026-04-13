from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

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
    BAD_CALL_FIX = "bad_call_fix"
    BAD_CALL_FIX_WITH_RECOVERY = "bad_call_fix_with_recovery"
    EXPLICIT_RECOVER = "explicit_recover"
    RECOVER_PLANNER_ERROR = "recover_planner_error"
    INFORM_PLANNER_ERROR = "inform_planner_error"
    POST_INJECTION_RECOVERY = "post_injection_recovery"
    TEXT_ONLY_REWRITE = "text_only_rewrite"
    MISSING_ACTION_FIX = "missing_action_fix"
    FORMAT_FIX = "format_fix"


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
    in_current_stage: bool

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
    invalid_answer: Optional[Any] = None

    @property
    def node(self) -> "RunningNode":
        return self.terminal_node
