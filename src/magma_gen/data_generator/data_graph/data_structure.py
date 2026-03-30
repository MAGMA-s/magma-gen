# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from .node import Node
from .dual_agent_node import CommanderNode
from .single_agent_node import AgentNode

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, Tuple

@dataclass
class CoachingTrajectory:
    node : Union[CommanderNode,AgentNode]
    traj_id : List[int]
    original_memory : List[str]
    error_descriptions : List[str] = field(default_factory=list, kw_only=True)

@dataclass
class WaitingTrajectory(CoachingTrajectory):
    trajectory : List[Tuple[str,str,bool]] # first str - "ACTION"/"QUERY"/"MEMORY" / 2dn str is the content / 3rd is set to True if it's from the current stage

@dataclass
class FailedTrajectory(CoachingTrajectory):
    stage_id : int
    model_answer : Dict
    user_instruction : str

@dataclass
class ActionFailedTrajectory(FailedTrajectory):
    dual : bool

@dataclass
class RecoverTrajectory(CoachingTrajectory):
    base_for_repeat : Optional[Dict]
    failed_node : Union[CommanderNode,AgentNode]
    status_dict : Dict

@dataclass
class FixedAnswer:
    fixed_node : Node
    proposed_answer : Optional[Dict]
    traj_solved : int

    #Allows to specify additional params (specific to coaching)
    add_params : Dict = field(default_factory=dict)
    
