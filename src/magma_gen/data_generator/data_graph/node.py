# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from __future__ import annotations
from typing import Dict, Optional, Tuple, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections import defaultdict

from magma_core.base.data_structures import Situation, CommanderAnswer, BadCommanderAnswer
from .data_structure import StepStatusSummary

@dataclass
class StageStat:
    total: int = 0
    optimal: int = 0
    non_optimal: int = 0

    def to_dict(self):
        return {
            "optimal" : self.optimal,
            "non-optimal" : self.non_optimal,
            "total_child" : self.total
        }
    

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

    def get_stage_score(self, stage_id : int) -> Tuple[float,float]:
        stat = self.stage_stats.get(stage_id,None)
        if not stat:
            return 0,0
        return stat.optimal/stat.total, stat.non_optimal/stat.total
    
    def to_dict(self):
        return {f"stage_{k}":v.to_dict() for k,v in self.stage_stats.items()}

class Node(ABC):

    coaching_attempt_ids: set[int]

    def __init__(self) -> None:
        # Each node keeps the ids of the coaching attempts that created or
        # materially altered it. Successful descendants can then attribute the
        # later stage completion back to the right coaching attempt.
        self.coaching_attempt_ids = set()

    @abstractmethod
    def add_child(self, node : Node):
        raise NotImplementedError()

    @abstractmethod
    def get_level(self) -> int:
        raise NotImplementedError()
    
    @abstractmethod
    def get_data(self) -> Dict:
        raise NotImplementedError()
    
    @abstractmethod
    def get_situation(self) -> Situation:
        raise NotImplementedError()
    
    @abstractmethod
    def get_id(self) -> int:
        raise NotImplementedError()
    
    @abstractmethod
    def get_stage_id(self) -> int:
        raise NotImplementedError()
    
    def add_node_result(self, node_result : NodeResult):
        self.node_result = node_result

    def get_node_result(self) -> Optional[NodeResult]:
        if hasattr(self,"node_result"):
            return self.node_result
        else:
            return None

    def add_coaching_attempt_id(self, attempt_id: int):
        self.coaching_attempt_ids.add(attempt_id)

    def get_coaching_attempt_ids(self) -> set[int]:
        return self.coaching_attempt_ids.copy()
        
class RunningNode(Node):
    id : int

    answer : Union[CommanderAnswer, BadCommanderAnswer]

    bad_answer : bool

    local_state_reward : float # Will stock the reward associate with the env state
    stage_end : int #0 not a stage ending node - 1 non-optimal ending - 2 optimal - 3 additional - -1 error ending
    planning_error : Optional[RunningNode] # Will point to the first ever planning error encountered. None otherwise
    stage_id : int
    coached_node : bool
    step_summary: Optional[StepStatusSummary]

    def __init__(
            self,
            stage_id : int,
            id : int,
        ) -> None:
        super().__init__()
        self.id = id
        self.local_state_reward = 0
        self.stage_end = 0
        self.stage_id = stage_id
        self.planning_error = None
        self.coached_node = False
        self.step_summary = None
        
    def get_stage_id(self) -> int:
        return self.stage_id
    
    def get_data(self) -> Dict:
        return self.answer.to_dict()
    
    def get_id(self) -> int:
        return self.id
    
    def is_bad(self):
        return self.bad_answer

    def mark_as_optimal(self):
        self.stage_end = 2

    def mark_as_non_optimal(self):
        self.stage_end = 1

    def mark_as_error(self):
        self.stage_end = -1

    def mark_as_additional(self):
        self.stage_end = 3

    def mark_as_special(self):
        self.coached_node = True

    def set_step_summary(self, step_summary: StepStatusSummary):
        self.step_summary = step_summary

    def mark_a_planning_error(self):
        if self.planning_error is None:
            self.planning_error = self