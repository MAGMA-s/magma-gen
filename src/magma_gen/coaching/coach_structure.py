from dataclasses import dataclass, field
from enum import Enum
from itertools import count
import json
from typing import Any, Dict, Optional

from magma_gen.graph import AgentNode, StepStatusSummary

from magma_core.simulation.data_structures import RobotToolStatus, ToolErrorFlag
from magma_core.simulation.agents import AgentAnswer
from magma_core.protocol.agent import JsonObject

class CoachingTerminalEvent(Enum):
    FINISH_SUBOPTIMAL = "finish_suboptimal"
    FAILURE = "failure"
    NO_ACTION = "no_action"
    EXCEEDED = "exceeded"
    FORMAT_ERROR = "format_error"

class RepairFocus(Enum):
    DIAGNOSIS = "diagnosis"
    SUBOPTIMAL_DIAGNOSIS = "suboptimal_diagnosis"
    FORMAT_FIX = "format_fix"
    TEXT_ONLY_REWRITE = "text_only_rewrite"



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


def is_trajectory_diagnostic_focus(
    terminal_event: CoachingTerminalEvent,
    focus: RepairFocus,
) -> bool:
    return focus in {
        RepairFocus.DIAGNOSIS,
        RepairFocus.SUBOPTIMAL_DIAGNOSIS,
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
class DiagnosisResult:
    root_cause_step: int
    explanation: str
    recommended_repair: str

    @classmethod
    def from_raw_output(cls, raw_output: str) -> Optional["DiagnosisResult"]:
        try:
            data = json.loads(raw_output)
        except (TypeError, json.JSONDecodeError):
            return None

        if not isinstance(data, dict) or set(data) != {
            "decision_index",
            "reason",
            "expected_decision",
        }:
            return None

        decision_index = data["decision_index"]
        reason = data["reason"]
        expected_decision = data["expected_decision"]
        if (
            not isinstance(decision_index, int)
            or isinstance(decision_index, bool)
            or decision_index <= 0
            or not isinstance(reason, str)
            or not reason.strip()
            or not isinstance(expected_decision, str)
            or not expected_decision.strip()
        ):
            return None

        return cls(
            root_cause_step=decision_index,
            explanation=reason,
            recommended_repair=expected_decision,
        )

    def to_output_dict(self) -> Dict[str, Any]:
        return {
            "decision_index": self.root_cause_step,
            "reason": self.explanation,
            "expected_decision": self.recommended_repair,
        }


@dataclass(frozen=True)
class SuboptimalDiagnosisResult:
    suboptimal: bool
    root_cause_step: Optional[int]
    explanation: str

    @classmethod
    def from_raw_output(
        cls,
        raw_output: str,
    ) -> Optional["SuboptimalDiagnosisResult"]:
        try:
            data = json.loads(raw_output)
        except (TypeError, json.JSONDecodeError):
            return None

        if not isinstance(data, dict) or set(data) != {
            "suboptimal",
            "decision_idx",
            "reason",
        }:
            return None

        suboptimal = data["suboptimal"]
        decision_idx = data["decision_idx"]
        reason = data["reason"]
        if not isinstance(suboptimal, bool):
            return None
        if not isinstance(reason, str) or not reason.strip():
            return None
        if suboptimal:
            if (
                not isinstance(decision_idx, int)
                or isinstance(decision_idx, bool)
                or decision_idx <= 0
            ):
                return None
        elif decision_idx is not None:
            return None

        return cls(
            suboptimal=suboptimal,
            root_cause_step=decision_idx,
            explanation=reason.strip(),
        )


@dataclass
class TrajectoryStep:
    # Ref to the node (agent)
    node: AgentNode
    tool_statuses: list[RobotToolStatus]
    
    # Request context
    diagnosable: bool
    in_current_stage : bool
    
    def get_answer(self) -> AgentAnswer:
        return self.node.get_answer()
    
    def get_instruction(self) -> str:
        return self.node.get_input_situation().instruction.get_content()

    @property
    def is_multi_tool(self) -> bool:
        return len(self.node.get_executed_answer().get_action()) > 1

    def has_error_flag(self, flag: ToolErrorFlag) -> bool:
        return any(status.error_flag == flag for status in self.tool_statuses)
    
    def to_diagnose_format(self) -> Dict:
        instruction = self.node.get_input_situation().instruction
        calls_by_robot = {
            call.target_robot_name: call
            for call in self.node.get_executed_answer().get_action()
        }
        execution_results = []
        for status in self.tool_statuses:
            call = calls_by_robot.get(status.robot_name)
            execution_results.append({
                "robot": status.robot_name,
                "tool": call.name if call is not None else None,
                "result": status.result,
                "error_flag": status.error_flag.value,
                "message": status.mess,
            })

        return {
            "diagnosable": self.diagnosable,
            "execution_results": execution_results,
            "input_type": "INSTRUCTION" if instruction.get_role()=="USER" else "FEEDBACK",
            "input_content": instruction.to_string(),
            "answer": self.node.get_answer().to_string(),
            "answer_data": self.node.get_answer().to_dict(),
        }

@dataclass
class CoachingRequest:
    # Coaching Taxonomy
    focus: RepairFocus
    terminal_event: CoachingTerminalEvent

    # To Branch again into the graph
    terminal_node: AgentNode
    target_node: AgentNode
    stage_id: int
    request_type: str
    
    traj_id: list[int] # each node id - verify that we do not coach too much the same traj
    steps: list[TrajectoryStep]
    status_dict: Optional[dict[str, Any]]
    error_descriptions: list[str] = field(default_factory=list)

    # unique identifier for request to manage the dict correctly inside the manager
    request_id: int = field(default_factory=_next_request_id)
    source_metadata: JsonObject = field(default_factory=dict)

    @property
    def coaching_type(self) -> str:
        return f"{self.terminal_event.value}:{self.focus.value}"

    @property
    def applies_trajectory_diagnostic(self) -> bool:
        """
        Return True if this request implies a diagnostic.
        """
        if self.focus == RepairFocus.TEXT_ONLY_REWRITE:
            return len([step for step in self.steps if step.diagnosable]) > 1
        return is_trajectory_diagnostic_focus(self.terminal_event, self.focus)

    def get_failure_reason(self) -> str:
        if self.status_dict is not None:
            failure_reason = self.status_dict.get("failure_reason")
            if isinstance(failure_reason, str) and failure_reason.strip():
                return failure_reason

        descriptions = [desc for desc in self.error_descriptions if desc.strip()]
        if descriptions:
            return "\n".join(descriptions)

        return "The answer was rejected, but no explicit failure reason was provided."
