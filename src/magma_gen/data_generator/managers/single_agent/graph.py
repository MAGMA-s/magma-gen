# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Optional, Union

from ...data_graph import NodeResult
from ...data_graph.single_agent_node import CompleteSituationNode, SituationNode, AgentNode, AdditionalSituationNode
from magma_core.base.data_structures import (
    ToolStatus, Situation, Instruction,
    StatusReturn
)
from magma_core.utils.text_utils import (
    format_history_message,
    format_model_history_message,
)

from ..generic_graph import BaseGraphManager

from .exporter import export_data_from_graph
from .reward_compute import compute_reward
from ..counter import FinishedTrajectory

class SingleGraphManager(BaseGraphManager[CompleteSituationNode, SituationNode, AgentNode]):
    
    def end_pending_updates(self):
        with self.update_lock:
            self.update = False
        for s_node in self.updating_env: # The remove of pending is here to let the time of new running to be added.
            if isinstance(s_node, CompleteSituationNode): # If additional do not count we do not remove the pending count
                self.counter_manager.del_pending_per_stage(s_node.get_stage_id())
        self.updating_env = []

    def start_root_nodes(self, l : List[Situation]):
        """
        Create root nodes from the list of situation you passed
        """
        for situation in l:     
            n = CompleteSituationNode(
                situation=situation,
                reset_step=True,
            )
            self.counter_manager.count_pending_per_stage(0)
            self.pending.put(n)
            self.root_nodes.append(n)
            self.register_initial_stage_node(n)


    def create_situation_node(
            self,
            situation : Situation,
            reset_step : bool,
            parent_node : AgentNode,
            override_instruction : Optional[Instruction] = None,
        ) -> bool:
        """
        Allow to create a situation node from a given situation.

        If a AgentNode is passed as parent, it will create a situation node for each child of this commander.
        If override_instruction is set, it will override the instruction from the situation.
        If reset_step is set to True (default), it will consider the Situation Node as initial (step_agent=1)
        
        :param situation: Situation to create from
        :type situation: Situation
        :param parent_node: The parent Commander node of this situation. 
        :type parent_node: AgentNode
        :param override_instruction: The new instruction.
        :type override_instruction: Optional[Instruction]
        :param reset_step: Set to true to consider this node as initial (default)
        :return: Description
        :rtype: bool
        """
        # Build from parent data
        parent_data = parent_node.get_data()
        say = parent_data["say"]
        action = parent_data["action"]

        old_situation = parent_node.get_situation()

        h = []
        if old_situation.history is not None:
            h = old_situation.history

        history = self._build_history(
            old_situation.instruction.get_timestamp(),
            old_situation.instruction,
            say,
            action,
            h,
        )
        

        _situation = situation.mix_with(
            new_memory=[], # Erase memory to keep only instruction as normal interaction
            new_query=override_instruction, #if none it automatically keep the original situation instruction
            new_history=history
        )

        n = CompleteSituationNode(
            situation=_situation,
            parent=parent_node,
            reset_step=reset_step
        )
        parent_node.add_child(n)
        if reset_step:
            self.register_initial_stage_node(n)
        self.counter_manager.count_pending_per_stage(n.get_stage_id()) # here we take the stage_id of the situation (automatic increment of stage in case of success in past node)
        self.pending.put(n)

        return True
    
    def create_alt_situation_node(
            self,
            next_situation : Union[Situation, None],
            parent : AgentNode,
            return_status : Dict,
            attributes_modification : List
    ) -> bool:
        """
        Allows to create an alt situation node. 
        """
        source_situation = parent.get_situation()
        history = self._build_history(
            source_situation.instruction.get_timestamp(), 
            source_situation.instruction, 
            parent.get_data()['say'],
            parent.get_data()['action'],
            source_situation.history if source_situation.history is not None else []
        )

        _situation = source_situation.mix_with(
            new_memory=[], # No memory here too.
            new_query=StatusReturn(return_status),
            new_history=history,
        )
        _situation.apply_attributes_modif(attributes_modification)

        n = AdditionalSituationNode(next_situation=next_situation, current_situation=_situation, parent=parent)
        parent.add_child(n)
        # NO COUNT IN PER_STAGE_NB because we do not count additional node
        self.pending.put(n)

        return True
    
    def add_additionals_nodes(self, nodes : List[AgentNode]):
        """
        Compute new pending situation Node from additionals nodes.
        """

        for c_node in nodes:
            c_node.mark_as_additional()
            if c_node.is_bad():
                continue
            
            s_node = c_node.get_parent()
            if not isinstance(s_node, AdditionalSituationNode):
                raise RuntimeError("A non-additional situation has reach add_additionals_node")

            s = s_node.get_parent().stage_end
            if s != 2 and s != 1:
                raise RuntimeError("Weird link between additional nodes and parent")

            if s_node.next_situation:
                _situation = s_node.next_situation.mix_with(
                    new_history=self._build_history(
                        0,
                        s_node.situation.instruction,
                        c_node.get_data()['say'],
                        c_node.get_data()['action'],
                        s_node.situation.history if s_node.situation.history else []),
                    new_memory=[]
                )
            else:
                _situation = None
            
            self.counter_manager.add_finished_node(FinishedTrajectory(
                next_situation=_situation, #could be none to mark as the final stage
                terminal_node=c_node,
                override_instruction=None,
                optimal = s == 2
            ), add=True)
    
    
    # INNER FUNCTIONS

    def _build_history(
        self,
        current_time: float,
        old_query: Instruction,
        old_model_say: str,
        old_model_action,
        message_history: List[Dict],
    ):
        return message_history + [
            format_history_message(
                old_query.get_role(),
                old_query.get_content(),
                current_time,
            ),
            format_model_history_message(
                old_model_say,
                old_model_action,
                current_time,
            ),
        ]
    
    def export(self, commander_folder_path : str, memorizer_folder_path : str) -> NodeResult:
        """
        Launch the export process 
        """
        general_result = compute_reward(self.root_nodes)

        export_data_from_graph(self.root_nodes, commander_folder_path)
        
        return general_result
