# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations
from typing import List, Dict, Optional, Union
import logging

from .node import Node, RunningNode
from magma_core.base.data_structures import Situation, CommanderAnswer, BadCommanderAnswer

logger = logging.getLogger("NODE")

class MemorizerNode(Node):

    parent : CommanderNode

    add : List[str]
    remove : List[int]
    bad_answer : str

    child : SituationNode
    def __init__(self, parent : CommanderNode, output : Union[Dict,List[Dict]]) -> None:
        super().__init__()
        self.parent = parent
        self.bad_answer = "none"
        if isinstance(output, Dict):
            self.add = output.get("add",[])
            self.remove = output.get("remove",[])
        elif isinstance(output, List):
            for func in output:
                if func.get("name","") == "remove":
                    self.remove = func.get("arguments",{}).get("ids",[])
                elif func.get("name", "") == "add":
                    self.add = func.get("arguments",{}).get("statements",[])
        else:
            self.bad_answer = output

    def add_child(self, node: Node):
        if isinstance(node, SituationNode):
            self.child = node
        else:
            raise TypeError()
        
    def get_level(self) -> int:
        return self.parent.get_level()
    
    def get_data(self) -> Dict:
        if self.bad_answer != "none":
            return {"bad_answer": self.bad_answer}
        return {"add":self.add,"remove":self.remove}

    def get_situation(self) -> Situation:
        return self.parent.get_situation()
    
    def get_id(self) -> int:
        return self.parent.get_id()
    
    def to_string(self):
        return f"m()-" + self.parent.to_string()
    
    def get_parent(self):
        return self.parent
    
    def get_stage_id(self) -> int:
        return self.parent.get_stage_id()
    
    @property
    def coached(self) -> bool:
        return self.is_generated_by_coaching()

    def mark_as_coached(self):
        self.mark_created_by_coaching("legacy:memorizer")
    
class SituationNode(Node):

    childs : List[CommanderNode]
    situation : Situation
    step_level : int
    
    def __init__(self, situation : Situation) -> None:
        super().__init__()
        self.childs = []
        self.situation = situation
        self.step_level = 1

    def add_child(self, node: Node):
        if isinstance(node, CommanderNode):
            self.childs.append(node)
        else:
            raise TypeError()
        
    def to_string(self):
        raise NotImplementedError()
    
    def get_parent(self) -> Union[None, MemorizerNode]:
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

    parent : Optional[MemorizerNode]
    
    def __init__(self, situation : Situation, parent : Optional[MemorizerNode] = None, reset_step : bool = False) -> None:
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
            precedent_stage_id = self.parent.parent.stage_id
            if self.parent.parent.stage_end >= 1 and self.parent.parent.stage_end <= 3: # If precedent one has completed we automatically increase the stage_id
                return precedent_stage_id + 1
            return precedent_stage_id
        return 0
    
    def get_env_reward(self):
        if self.parent is not None:
            return self.parent.parent.local_state_reward
        return 0
    
    def to_string(self):
        s = f"s({self.step_level})-"
        if self.parent is not None:
            s += self.parent.to_string()
        else:
            s += "|"
        return s
    
    def get_parent(self) -> Union[None, MemorizerNode]:
        return self.parent
    
class CommanderNode(RunningNode):

    parent : SituationNode
    childs : List[MemorizerNode]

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
        self.parent = parent
        self.childs = []
        self.answer = self._build_model_answer(think,say,action)

    def _build_model_answer(self, think : str, say : str, action : Union[str,Dict]) -> Union[CommanderAnswer, BadCommanderAnswer]:
        if isinstance(action, str): # Bad format
            logger.warning("Non-json commander action received for dual-agent node id=%d", self.id)
            self.bad_answer = True
            return BadCommanderAnswer(think, say, action)     
        self.bad_answer = False
        return CommanderAnswer(think, say, action, self.parent.get_id(), self.parent.get_level())

    def add_child(self, node: Node):
        if isinstance(node, MemorizerNode):
            self.childs.append(node)
        else:
            raise TypeError()
    
    def get_situation(self) -> Situation:
        return self.parent.get_situation()

    def to_string(self):
        return f"c(id={self.id}|rew={self.local_state_reward})-" + self.parent.to_string()
    
    def get_parent(self):
        return self.parent
    
    def get_level(self) -> int:
        return self.parent.get_level()
    
    def got_a_planning_error(self) -> Optional[CommanderNode]:
        if self.planning_error is not None: return self.planning_error #type: ignore (Running Node is either agentNode or CommanderNode) 
        p = self.get_last_commander_parent()
        if p is not None and p.get_stage_id() == self.stage_id:
            return p.got_a_planning_error()
        return None
    
    def get_last_commander_parent(self) -> Union[None, CommanderNode]:
        m_p = self.parent.get_parent()
        if m_p is None:
            return m_p
        return m_p.get_parent()
    
class AdditionalSituationNode(SituationNode):
    """
    This class represent situation from which we are generating a model answer to indicates to the user the completion of its step.

    It's one unique commander generation and memorizer generation.
    """

    parent : MemorizerNode

    next_situation : Union[Situation, None]

    def __init__(self, next_situation: Union[Situation, None], current_situation : Situation, parent: MemorizerNode) -> None:
        super().__init__(current_situation)
        self.parent = parent
        self.next_situation = next_situation
        self.level = parent.get_level()+1

    def get_id(self) -> int:
        return self.parent.parent.get_id()

    def get_env_reward(self):
        return self.parent.parent.local_state_reward
    
    def get_parent(self) -> MemorizerNode:
        return self.parent
    
    def get_stage_id(self) -> int:
        return self.parent.get_stage_id() #No incremental from parent because additional is itself an additional step of precedent stage
