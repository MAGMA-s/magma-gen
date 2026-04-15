# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, TYPE_CHECKING
from magma_core.base.data_structures import StageState, StageSuccess, ToolErrorFlag

if TYPE_CHECKING:
    from .node import Node


class ReinjectionAnchor(Enum):
    FIXED_NODE = "fixed_node"
    RECOVERY_NODE = "recovery_node"
    RECOVERY_FIXED_NODE = "recovery_fixed_node"


@dataclass
class NodeInjection:
    answer: Dict[str, Any]
    anchor: ReinjectionAnchor
    status_dict: Optional[Dict[str, Any]] = None
    send_to_execution: bool = True


@dataclass
class FixedAnswer:
    fixed_node : Node
    traj_solved : int # number of traj removed from the waiting list

    main: Optional[NodeInjection] = None # the main correction
    extras: list[NodeInjection] = field(default_factory=list) # additional ones

    coaching_type: Optional[str] = None # The type of coaching
    applies_trajectory_diagnostic: bool = False # Is True if the correction come from a DIAGNOSTIC
    

@dataclass
class StepStatusSummary:
    error_flags: list[ToolErrorFlag]
    results: list[bool]
    stage_success: StageSuccess
    stage_state: StageState

    def is_single_tool(self) -> bool:
        return len(self.error_flags) == 1 and len(self.results) == 1

    def get_single_error_flag(self) -> Optional[ToolErrorFlag]:
        if len(self.error_flags) != 1:
            return None
        return self.error_flags[0]
