# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from __future__ import annotations
from copy import deepcopy
from itertools import count
from magma_core.protocol.agent import AgentInput, AgentInstruction, AgentOutput
from magma_core.domain.agent_call import Call
from typing import Dict, List, Optional, Union, TYPE_CHECKING

from magma_core.simulation.data_structures.situation import Situation
from magma_core.simulation.skills import SkillStateRef
from magma_core.simulation.agents.answers import (
    AgentAnswer,
    BadAgentAnswer,
    ValidAgentAnswer,
)
from .data_structure import StepStatusSummary, StageEndStatus
from .base_node import Node
from .node_info import NodeResult, NodeCoachingInfo, StageStat

if TYPE_CHECKING:
    from magma_gen.observation import GraphObserver


class AgentNode(Node):
    """
    The agent node is the node which contains data from the agent.
    """
    id : int

    parent : SituationNode
    child : SituationNode
    # Alternatives are fake situation that are created to
    # augment the number of steps. This can be fake 'failure' of tools,
    # crafted situation return to simulate behavior.
    alternatives : List[SituationNode]

    answer : AgentAnswer
    stage_end : StageEndStatus

    step_summary: Optional[StepStatusSummary]

    def __init__(
            self,
            parent : SituationNode,
            id : int,
            answer : AgentAnswer
        ) -> None:
        super().__init__()
        self.observer: GraphObserver | None = None
        self.output_memory = parent.get_situation().memory
        self.internal_steps: list[dict] = []
        self.agent_error = None
        self.coaching_source: dict = {}
        self.child = None
        self.id = id
        self.stage_end = StageEndStatus.ONGOING
        self.step_summary = None
        self.execution_finished = False
        
        self.alternatives = []
        self.parent = parent
        self.answer = answer
        self.executed_answer: Optional[ValidAgentAnswer] = None
        self.output_skill_state_ref: Optional[SkillStateRef] = None
        self.internal_execution = False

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
        return f"c(id={self.id})-" + self.parent.to_string()
    
    ## Getters

    def get_parent(self):
        return self.parent
    
    def get_step_level(self) -> int:
        if self.internal_execution:
            return max(0, self.parent.get_step_level() - 1)
        return self.parent.get_step_level()
    
    def get_input_situation(self) -> Situation:
        return self.parent.get_situation()
    
    def get_last_agent_parent(self) -> Union[None, AgentNode]:
        parent = self.get_parent().get_parent()
        while parent is not None and parent.is_internal_execution():
            parent = parent.get_parent().get_parent()
        return parent
        
    def get_stage_id(self) -> int:
        return self.get_parent().get_stage_id()
    
    def get_id(self) -> int:
        return self.id
    
    def get_answer(self) -> AgentAnswer:
        return self.answer

    def is_internal_execution(self) -> bool:
        return self.internal_execution


    def apply_agent_output(self, output: AgentOutput) -> None:
        self.output_memory = output.memory
        self.internal_steps = output.internal_steps
        self.agent_error = output.error
        if output.status == "error":
            self.answer = BadAgentAnswer(
                say="", raw_action="", reason=output.error.message,
                source_node_id=self.parent.get_id(), agent_step_id=self.parent.get_step_level(),
            )
        else:
            if output.output.say and output.output.tool_calls:
                self.answer = BadAgentAnswer(
                    say=output.output.say,
                    raw_action=output.output.model_dump_json(),
                    reason="The agent returned both a message and tool calls.",
                    source_node_id=self.parent.get_id(),
                    agent_step_id=self.parent.get_step_level(),
                )
                return
            self.answer = ValidAgentAnswer(
                say=output.output.say,
                calls=[Call(name=call.name, arguments=call.arguments,
                            target_robot_name=call.target_robot_name) for call in output.output.tool_calls],
                source_node_id=self.parent.get_id(), agent_step_id=self.parent.get_step_level(),
            )

    def get_executed_answer(self) -> AgentAnswer:
        return self.executed_answer or self.answer

    def set_executed_answer(self, answer: Optional[ValidAgentAnswer]) -> None:
        self.executed_answer = answer
        if self.observer is not None:
            self.observer.update(self)

    def set_output_skill_state_ref(self, state_ref: SkillStateRef) -> None:
        self.output_skill_state_ref = state_ref

    def get_output_skill_state_ref(self) -> SkillStateRef:
        if self.output_skill_state_ref is None:
            raise RuntimeError(f"Node {self.id} has no output skill state")
        return self.output_skill_state_ref

    def mark_internal_execution(self) -> None:
        self.internal_execution = True
    
    def get_node_result(self) -> Optional[NodeResult]:
        if hasattr(self,"node_result"):
            return self.node_result
        else:
            return None
    
    def get_coaching_attempt_ids(self) -> set[int]:
        return self.coaching_attempt_ids.copy()

    def get_coaching_info(self) -> NodeCoachingInfo:
        return self.coaching

    def get_coaching_dict(self) -> Dict[str, Union[str, bool, List[str], None]]:
        return self.coaching.to_dict()

    # Properties

    def is_bad(self) -> bool:
        return isinstance(self.answer,BadAgentAnswer)
    
    def is_generated_by_coaching(self) -> bool:
        return self.coaching.type_coaching is not None
    
    def is_faulty(self) -> bool:
        return self.coaching.diagnosed_as_faulty

    def has_been_handled_by_coaching(self) -> bool:
        return self.coaching.has_diagnostic_type()
    
    def has_trajectory_diagnostic_applied(self) -> bool:
        return self.coaching.trajectory_diagnostic_applied
    
    def is_leaf(self) -> bool:
        if self.child is None:
            return True
        return self.child.is_leaf()
    
    # Setters

    def set_step_summary(self, step_summary: StepStatusSummary) -> None:
        self.step_summary = step_summary
        if self.observer is not None:
            self.observer.update(self)

    def mark_as_optimal(self):
        self.stage_end = StageEndStatus.OPTIMAL
        if self.observer is not None:
            self.observer.update(self)

    def mark_as_non_optimal(self):
        self.stage_end = StageEndStatus.SUBOPTIMAL
        if self.observer is not None:
            self.observer.update(self)

    def mark_as_unassessed(self):
        self.stage_end = StageEndStatus.UNASSESSED
        if self.observer is not None:
            self.observer.update(self)

    def mark_as_error(self):
        self.stage_end = StageEndStatus.ERROR
        if self.observer is not None:
            self.observer.update(self)

    def add_node_result(self, node_result : NodeResult):
        self.node_result = node_result
        if self.observer is not None:
            self.observer.update(self)

    def add_coaching_attempt_id(self, attempt_id: int):
        self.coaching_attempt_ids.add(attempt_id)

    def mark_created_by_coaching(self, coaching_type: str, node_role : str) -> None:
        self.coaching.type_coaching = coaching_type
        self.coaching.coaching_role = node_role
        if self.observer is not None:
            self.observer.update(self)

    def mark_coaching_handled(self, diagnostic_type: str, faulty : bool) -> None:
        self.coaching.add_diagnostic_type(diagnostic_type)
        if faulty:
            self.coaching.diagnosed_as_faulty = True
        if self.observer is not None:
            self.observer.update(self)

    def mark_trajectory_diagnostic_applied(self) -> None:
        self.coaching.trajectory_diagnostic_applied = True
        if self.observer is not None:
            self.observer.update(self)

class SituationNode(Node):
    storage_ids = count()

    """
    A situation Node contains task information + inputs for the agent that follow.
    Step level is set (and incremented) automatically dependly on parents and stage_id
    """

    parent : Optional[AgentNode]
    childs : List[AgentNode]
    situation : Situation

    stage_id : int
    step_level : int
    
    def __init__(
            self,
            situation : Situation,
            stage_id : int,
            step_level : int,
            parent : Optional[AgentNode],
            skill_state_ref: SkillStateRef,
            resume_suspended: bool = False,
        ) -> None:
        super().__init__()
        self.storage_id = next(self.storage_ids)
        self.childs = []
        self.situation = situation
        self.tools: list[dict] = []
        self.extra_keys: dict = {}
        self.request_input_id: int | None = None
        self.num_outputs = 1
        self.stage_id = stage_id
        self.parent = parent
        self.step_level = step_level
        self.skill_state_ref = skill_state_ref
        self.resume_suspended = resume_suspended

    def agent_input(self) -> AgentInput:
        instruction = self.situation.instruction
        return AgentInput.model_construct(
            id=self.get_id() if self.request_input_id is None else self.request_input_id,
            instruction=AgentInstruction(
                type="user" if instruction.get_role() == "USER" else "env",
                content=instruction.get_content(),
            ),
            tools=self.tools, attributes=self.situation.attributes,
            memory=self.situation.memory, extra_keys=self.extra_keys,
            num_outputs=self.num_outputs,
        )

    def add_child(self, node: Node):
        if isinstance(node, AgentNode):
            self.childs.append(node)
        else:
            raise TypeError()
    
    def get_parent(self) -> Union[None, AgentNode]:
        return self.parent
    
    def get_stage_id(self) -> int:
        return self.stage_id
    
    def get_step_level(self) -> int:
        return self.step_level
    
    def get_id(self) -> int:
        if self.parent is not None:
            return self.parent.get_id()
        return 0
    
    def get_situation(self) -> Situation:
        return self.situation

    def get_skill_state_ref(self) -> SkillStateRef:
        return self.skill_state_ref
    
    def is_leaf(self) -> bool:
        return len(self.childs) == 0

    
    def to_string(self):
        s = f"s({self.step_level})-"
        if self.parent is not None:
            s += self.parent.to_string()
        else:
            s += "|"
        return s
    
    def compute_node_result(self) -> NodeResult:
        returns = []
        for c in self.childs:
            res = NodeResult()

            if c.is_internal_execution():
                for alternative in c.alternatives:
                    alternative.compute_node_result()
                if hasattr(c, "child") and c.child is not None:
                    res.merge(c.child.compute_node_result())
                c.add_node_result(res)
                returns.append(res)
                continue

            # Verifying alternative child
            for child in c.alternatives:
                # We do not count them with this node because it's 'fake' situation
                child.compute_node_result()

            if hasattr(c, "child") and c.child is not None:
                if c.stage_end == StageEndStatus.ONGOING:
                    child_result = c.child.compute_node_result()
                else:
                    # End of Stage
                    child_result = c.child.compute_node_result()
                    stat = StageStat(total=1)
                    if c.stage_end == StageEndStatus.OPTIMAL:
                        stat.optimal = 1
                    elif c.stage_end == StageEndStatus.SUBOPTIMAL:
                        stat.non_optimal = 1
                    elif c.stage_end == StageEndStatus.UNASSESSED:
                        stat.unassessed = 1
                    res.add_stage(self.get_stage_id(), stat)
                
                res.merge(child_result)

            else:
                # Leaf node --
                stat = StageStat(total=1)
                if c.stage_end == StageEndStatus.OPTIMAL:
                    stat.optimal = 1
                elif c.stage_end == StageEndStatus.SUBOPTIMAL:
                    stat.non_optimal = 1
                elif c.stage_end == StageEndStatus.UNASSESSED:
                    stat.unassessed = 1
                res.add_stage(self.get_stage_id(), stat)
            
            c.add_node_result(res)
            returns.append(res)

        situ_res = NodeResult()
        for res in returns:
            situ_res.merge(res)
        
        return situ_res
    
class CompleteSituationNode(SituationNode):
    """
    A complete Situation Node is just a situation Node normally instanciated from the environment.
    """
    
    def __init__(
            self, 
            situation : Situation, 
            stage_id : int,
            parent : Optional[AgentNode],
            skill_state_ref: SkillStateRef,
            resume_suspended: bool = False,
        ) -> None:
        if parent is None or parent.get_stage_id() != stage_id:
            step_level = 1
        else:
            step_level = parent.get_step_level()+1
        
        super().__init__(
            situation,
            stage_id,
            step_level,
            parent,
            skill_state_ref,
            resume_suspended,
        )
