# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Optional

from magma_core.simulation.data_structures import (
    Instruction,
    RobotToolStatus,
    Situation,
    StageState,
    StageSuccess,
    ToolErrorFlag,
)
from magma_core.simulation.skills import SkillStateRef

if TYPE_CHECKING:
    from .nodes import SituationNode

class StageEndStatus(Enum):
    ERROR = -1
    ONGOING = 0
    SUBOPTIMAL = 1
    OPTIMAL = 2
    UNASSESSED = 4

class ReinjectionAnchor(Enum):
    FIXED_NODE = "fixed_node"
    RECOVERY_NODE = "recovery_node"


@dataclass(frozen=True)
class StageContinuation:
    situation: Optional[Situation]
    override_instruction: Optional[Instruction]
    reset_step: bool
    skill_state_ref: SkillStateRef
    resume_suspended: bool = False


@dataclass(frozen=True)
class ModelGraphWork:
    situation_node: "SituationNode"


@dataclass(frozen=True)
class ResumeGraphWork:
    situation_node: "SituationNode"

@dataclass
class StageStat:
    total: int = 0
    optimal: int = 0
    non_optimal: int = 0
    unassessed: int = 0

    def to_dict(self):
        return {
            "optimal" : self.optimal,
            "non-optimal" : self.non_optimal,
            "unassessed": self.unassessed,
            "total_child" : self.total
        }


@dataclass
class NodeInjection:
    anchor: ReinjectionAnchor
    status_dict: Optional[Dict[str, Any]] = None
    extra_keys: Dict[str, Any] = field(default_factory=dict)
    input_situation: Optional["SituationNode"] = None
    

@dataclass
class StepStatusSummary:
    per_robot_status: list[RobotToolStatus]
    stage_success: StageSuccess
    stage_state: StageState
    tool_calls: int
    forgiven_tool_calls: int
    failure_reason: Optional[str] = None
    failure_diagnostics: Optional[Dict[str, Any]] = None
    reward: Optional[float] = None

    @property
    def effective_tool_calls(self) -> int:
        return self.tool_calls - self.forgiven_tool_calls

    def is_full_of_this_flag(self, flag : ToolErrorFlag) -> bool:
        return len(self.per_robot_status) > 0 and all(
            st.error_flag == flag
            for st in self.per_robot_status
        )

    def is_single_tool(self) -> bool:
        return len(self.per_robot_status) == 1

    def get_single_error_flag(self) -> Optional[ToolErrorFlag]:
        if not self.is_single_tool():
            return None
        return self.per_robot_status[0].error_flag
