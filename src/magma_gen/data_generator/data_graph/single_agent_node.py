# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations
from typing import List, Dict, Optional, Union
import logging

from .node import Node, RunningNode
from magma_core.base.data_structures import Situation, CommanderAnswer, BadCommanderAnswer

logger = logging.getLogger("NODE")
    
class SituationNode(Node):

    childs : List[AgentNode]
    situation : Situation
    step_level : int
    
    def __init__(self, situation : Situation) -> None:
        super().__init__()
        self.childs = []
        self.situation = situation
        self.step_level = 1

    def add_child(self, node: Node):
        if isinstance(node, AgentNode):
            self.childs.append(node)
        else:
            raise TypeError()
        
    def to_string(self):
        raise NotImplementedError()
    
    def get_parent(self) -> Union[None, AgentNode]:
        raise NotImplementedError()
    
    def get_stage_id(self) -> int:
        raise NotImplementedError()
    
    def get_situation(self) -> Situation:
        return self.situation
    
    def get_level(self) -> int:
        return self.step_level
    
    def get_data(self) -> Dict:
        raise RuntimeError()
    
class CompleteSituationNode(SituationNode):

    parent : Optional[AgentNode]
    
    def __init__(self, situation : Situation, parent : Optional[AgentNode] = None, reset_step : bool = False) -> None:
        super().__init__(situation)

        if parent != None:
            self.parent = parent
            if reset_step:
                self.step_level = 1
            else:
                self.step_level = self.parent.get_level() + 1
        else:
            self.step_level = 1
            self.parent = None
    
    def get_id(self) -> int:
        if self.parent is not None:
            return self.parent.get_id()
        return 0
    
    def get_stage_id(self) -> int:
        if self.parent is not None:
            precedent_stage_id = self.parent.stage_id
            if self.parent.stage_end >= 1 and self.parent.stage_end <= 3: # If precedent one has completed we automatically increase the stage_id
                return precedent_stage_id + 1
            return precedent_stage_id
        return 0
    
    def get_env_reward(self):
        if self.parent is not None:
            return self.parent.local_state_reward
        return 0
    
    def to_string(self):
        s = f"s({self.step_level})-"
        if self.parent is not None:
            s += self.parent.to_string()
        else:
            s += "|"
        return s
    
    def get_parent(self) -> Union[None, AgentNode]:
        return self.parent
    
class AgentNode(RunningNode):

    parent : SituationNode
    child : SituationNode
    alternatives : List[SituationNode]

    def __init__(
            self,
            parent : SituationNode,
            stage_id : int,
            id : int,
            think : str,
            say : str,
            action : Union[str,Dict],
        ) -> None:
        super().__init__(stage_id,id)
        self.alternatives = []
        self.parent = parent
        self.answer = self._build_model_answer(think,say,action)

    def _build_model_answer(self, think : str, say : str, action : Union[str,Dict]) -> Union[CommanderAnswer, BadCommanderAnswer]:
        if isinstance(action, str): # Bad format
            logger.warning("Non-json commander action received for single-agent node id=%d", self.id)
            self.bad_answer = True
            return BadCommanderAnswer(think,say,action)
        self.bad_answer = False
        return CommanderAnswer(think, say, action, self.parent.get_id(), self.parent.get_level())

    def add_child(self, node: Node):
        if isinstance(node, SituationNode):
            self.child = node
        else:
            raise TypeError(f"AgentNode accepts only SituationNode as child not {type(node)}")

    def add_alternative_child(self, node: Node):
        if isinstance(node, SituationNode):
            self.alternatives.append(node)
        else:
            raise TypeError(f"AgentNode accepts only SituationNode as child not {type(node)}")

    def to_string(self):
        return f"c(id={self.id}|rew={self.local_state_reward})-" + self.parent.to_string()
    
    def get_parent(self):
        return self.parent
    
    def get_level(self) -> int:
        return self.parent.get_level()
    
    def get_situation(self) -> Situation:
        return self.parent.get_situation()
    
    def got_a_planning_error(self) -> Optional[AgentNode]:
        if self.planning_error is not None: return self.planning_error #type: ignore (Running Node is either agentNode or CommanderNode) 
        p = self.get_last_commander_parent()
        if p is not None and p.get_stage_id() == self.stage_id:
            return p.got_a_planning_error()
        return None
    
    def get_last_commander_parent(self) -> Union[None, AgentNode]:
        return self.get_parent().get_parent()
    
class AdditionalSituationNode(SituationNode):
    """
    This class represent situation from which we are generating a model answer to indicates to the user the completion of its step.

    It's one unique commander generation and memorizer generation.
    """

    parent : AgentNode

    next_situation : Union[Situation, None]

    def __init__(self, next_situation: Union[Situation, None], current_situation : Situation, parent: AgentNode) -> None:
        super().__init__(current_situation)
        self.parent = parent
        self.next_situation = next_situation
        self.level = parent.get_level()+1

    def get_id(self) -> int:
        return self.parent.get_id()

    def get_env_reward(self):
        return self.parent.local_state_reward
    
    def get_parent(self) -> AgentNode:
        return self.parent
    
    def get_stage_id(self) -> int:
        return self.parent.get_stage_id() #No incremental from parent because additional is itself an additional step of precedent stage
