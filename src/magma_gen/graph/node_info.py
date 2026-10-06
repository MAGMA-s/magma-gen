# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from collections import defaultdict

from .data_structure import  StageStat

@dataclass
class NodeResult:
    # stage_id -> StageStat
    stage_stats: dict[int, StageStat]

    def __init__(self):
        self.stage_stats = defaultdict(StageStat)

    def add_stage(self, stage : int, stats : StageStat):
        self.stage_stats[stage] = stats

    def merge(self, other: NodeResult):
        for stage, stat in other.stage_stats.items():
            self.stage_stats[stage].total += stat.total
            self.stage_stats[stage].optimal += stat.optimal
            self.stage_stats[stage].non_optimal += stat.non_optimal
            self.stage_stats[stage].unassessed += stat.unassessed

    def get_stage_score(self, stage_id : int) -> Tuple[float,float]:
        stat = self.stage_stats.get(stage_id,None)
        if stat is None or stat.total == 0:
            return 0,0
        return stat.optimal/stat.total, stat.non_optimal/stat.total
    
    def to_dict(self):
        return {f"stage_{k}":v.to_dict() for k,v in self.stage_stats.items()}


@dataclass
class NodeCoachingInfo:
    type_coaching: Optional[str] = None # The coaching type used to create this node (None if not created by coach)
    coaching_role: Optional[str] = None  # The coaching role (fixed_node or recovery_node)

    diagnosed_as_faulty: bool = False # True if corrected
    diagnostic_types: List[str] = field(default_factory=list) # Coaching type already consumed on this node
    trajectory_diagnostic_applied: bool = False # If a diagnostic has been used on this node

    def add_diagnostic_type(self, diagnostic_type: str) -> None:
        if diagnostic_type not in self.diagnostic_types:
            self.diagnostic_types.append(diagnostic_type)

    def has_diagnostic_type(self) -> bool:
        return len(self.diagnostic_types) > 0

    def to_dict(self) -> Dict[str, Union[str, bool, List[str], None]]:
        return {
            "type_coaching": self.type_coaching,
            "coaching_role": self.coaching_role,
            "diagnosed_as_faulty": self.diagnosed_as_faulty,
            "diagnostic_types": self.diagnostic_types.copy(),
            "trajectory_diagnostic_applied": self.trajectory_diagnostic_applied,
        }
