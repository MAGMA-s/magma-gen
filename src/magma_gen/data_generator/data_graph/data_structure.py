# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, TYPE_CHECKING
from magma_core.base.data_structures import StageState, StageSuccess, ToolErrorFlag

if TYPE_CHECKING:
    from .node import Node

@dataclass
class FixedAnswer:
    fixed_node : Node
    proposed_answer : Optional[Dict]
    traj_solved : int

    #Allows to specify additional params (specific to coaching)
    add_params : Dict = field(default_factory=dict)
    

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
