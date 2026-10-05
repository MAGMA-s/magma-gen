# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from __future__ import annotations
from typing import Dict, List, Optional, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from magma_core.protocol.agent import JsonObject

from magma_core.simulation.data_structures import Situation
from .data_structure import NodeInjection
from .node_info import NodeCoachingInfo, NodeResult

class Node(ABC):

    coaching_attempt_ids: set[int]
    coaching: NodeCoachingInfo

    def __init__(self) -> None:
        # Each node keeps the ids of the coaching attempts that created or
        # materially altered it. Successful descendants can then attribute the
        # later stage completion back to the right coaching attempt.
        self.coaching_attempt_ids = set()
        self.coaching = NodeCoachingInfo()

    @abstractmethod
    def add_child(self, node : Node):
        raise NotImplementedError()

    @abstractmethod
    def get_step_level(self) -> int:
        raise NotImplementedError()
    
    @abstractmethod
    def get_id(self) -> int:
        raise NotImplementedError()
    
    @abstractmethod
    def get_stage_id(self) -> int:
        raise NotImplementedError()
    
    @abstractmethod
    def is_leaf(self) -> bool:
        raise NotImplementedError()

@dataclass
class FixedAnswer:
    fixed_node : Node
    traj_solved : int # number of traj removed from the waiting list
    coaching_type: str # The type of coaching
    applies_trajectory_diagnostic: bool = False # Is True if the correction come from a DIAGNOSTIC
    coaching_request_id: Optional[int] = None

    main: Optional[NodeInjection] = None # the main correction
    extras: list[NodeInjection] = field(default_factory=list)
    source_metadata: JsonObject = field(default_factory=dict)
