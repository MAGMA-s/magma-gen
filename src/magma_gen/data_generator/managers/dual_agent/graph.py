# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Optional, Union
from concurrent.futures import Future
from dataclasses import dataclass
import json

from magma_core.base.data_structures import Situation, Instruction, StatusReturn
from magma_core.protocol.payload.coaching_payload import CleanMemoryPayload
from magma_core.workers import LMWorker, LMWorkerPool
from magma_core.utils.text_utils import transform_memorizer_output_to_json

from magma_gen.data_generator.managers.counter import BaseCounterManager
from ..generic_graph import BaseGraphManager
from magma_gen.data_generator.data_graph import NodeResult
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode, SituationNode, CompleteSituationNode, AdditionalSituationNode, MemorizerNode
from .exporter import export_data_from_graph
from .reward_compute import compute_reward
from ..counter import FinishedTrajectory

@dataclass
class PendingMemoryUpdate:

    old_situation : Situation
    future_situation : Situation
    parent : CommanderNode
    history : List

class DualGraphManager(BaseGraphManager[CompleteSituationNode, SituationNode, CommanderNode]):

    _pending_memory_update : Dict[int,PendingMemoryUpdate]

    def __init__(self, counter_manager: BaseCounterManager, ollama_worker: Union[LMWorker, LMWorkerPool], max_history_length : int) -> None:
        super().__init__(counter_manager, ollama_worker, max_history_length=max_history_length)
        self._pending_memory_update = {}
    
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
            parent_node : CommanderNode,
            override_instruction : Optional[Instruction] = None,
        ) -> bool:
        """
        Allow to create a situation node from a given situation.

        If a commanderNode is passed as parent, it will create a situation node for each child of this commander.
        If override_instruction is set, it will override the instruction from the situation.
        If reset_step is set to True (default), it will consider the Situation Node as initial (step_agent=1)
        
        :param situation: Situation to create from
        :type situation: Situation
        :param parent_node: The parent Commander node of this situation. 
        :type parent_node: CommanderNode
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
        
        if reset_step and override_instruction is None:
            if parent_node.get_id() in self._pending_memory_update:
                raise RuntimeError("Trying to add two time the same id in the pending memory")
            
            self._pending_memory_update[parent_node.get_id()] = PendingMemoryUpdate(
                old_situation,
                situation,
                parent_node,
                history
            )
            constraints = []
            node = parent_node
            while node is not None:
                ins = node.get_situation().instruction
                if ins.get_role() == "SYSTEM":
                    content = json.loads(ins.get_content())
                    content.pop("previous_tool_call", None)
                    content = json.dumps(content)
                else:
                    content = ins.get_content()
                constraints.append(content)
                node = node.get_last_commander_parent()
            payload = CleanMemoryPayload(
                old_situation.memory,
                old_situation.preserved_memory_indices,
                id=parent_node.get_id(),
                list_constraints=constraints,
            )
            self.worker.submit(payload, self._on_corrected_memory)

        for memorizer_node in parent_node.childs:
            upd = memorizer_node.get_data()

            try:
                maj_mem = self._maj_memory(old_situation.memory, upd, old_situation.preserved_memory_indices)
            except Exception as e:
                self.logger.warning("Bad memory output while creating situation node from commander %d: %s", parent_node.get_id(), e)
                continue
            
            # if override_instruction is None:
            #     print(parent_node.answer.to_dict())
            #     print(parent_node.get_id())

            _situation = situation.mix_with(
                new_memory=maj_mem,
                new_query=override_instruction, #if none it automatically keep the original situation instruction
                new_history=history
            )

            n = CompleteSituationNode(
                situation=_situation,
                parent=memorizer_node,
                reset_step=reset_step
            )
            memorizer_node.add_child(n)
            if reset_step:
                self.register_initial_stage_node(n)
            self.counter_manager.count_pending_per_stage(n.get_stage_id()) # here we take the stage_id of the situation (automatic increment of stage in case of success in past node)
            self.pending.put(n)

        return True
    
    def create_alt_situation_node(
            self,
            next_situation : Union[Situation, None],
            parent : CommanderNode,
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

        for memorizer_node in parent.childs:
            upd = memorizer_node.get_data()

            try:
                maj_mem = self._maj_memory(source_situation.memory, upd, source_situation.preserved_memory_indices)
            except Exception as e:
                self.logger.warning(
                    "Bad memory output while creating additional situation node from commander %d",
                    parent.get_id(),
                )
                continue

            _situation = source_situation.mix_with(
                new_memory=maj_mem,
                new_query=StatusReturn(return_status),
                new_history=history,
            )
            _situation.apply_attributes_modif(attributes_modification)

            n = AdditionalSituationNode(next_situation=next_situation, current_situation=_situation, parent=memorizer_node)
            memorizer_node.add_child(n)
            # NO COUNT IN PER_STAGE_NB because we do not count additional node
            self.pending.put(n)

        return True
    
    def add_additionals_nodes(self, nodes : List[CommanderNode]):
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

            s = s_node.get_parent().get_parent().stage_end
            if s != 2 and s != 1:
                raise RuntimeError("Weird link between additional nodes and parent")
            
            if s_node.next_situation:
                _situation = s_node.next_situation.mix_with(
                    new_history=self._build_history(
                        0,
                        s_node.situation.instruction,
                        c_node.get_data()['say'],
                        c_node.get_data()['action'],
                        s_node.situation.history if s_node.situation.history else []
                    ),
                    # new_memory= For now we will keep the memory as it is. We will make the modification depending on which child is chosen later.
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
    
    def _on_corrected_memory(self, fut : Future):
        i, result = fut.result()

        try:
            pend_update = self._pending_memory_update.pop(i)
            upd = transform_memorizer_output_to_json(result)
            maj_mem = self._maj_memory(pend_update.old_situation.memory, upd, pend_update.old_situation.preserved_memory_indices)
        except Exception as e:
            self.logger.warning("Failed to compute a corrected memory for node %d: %s", i, e)
            return
        memorizer_node = MemorizerNode(
            parent=pend_update.parent,
            output=upd
        )
        
        pend_update.parent.add_child(memorizer_node)
        memorizer_node.mark_created_by_coaching("system:clean_memory")
        _situation = pend_update.future_situation.mix_with(
            new_memory=maj_mem,
            new_history=pend_update.history
        )
        
        n = CompleteSituationNode(
            situation=_situation,
            parent=memorizer_node,
            reset_step=True
        )
        self.counter_manager.count_pending_per_stage(n.get_stage_id()) # here we take the stage_id of the situation (automatic increment of stage in case of success in past node)
        memorizer_node.add_child(n)
        self.register_initial_stage_node(n)
        self.pending.put(n)
    
    def _maj_memory(self, origin_memory : List[str], update : Dict[str, List], preserved_memory_indices : List[int]) -> List[str]:
        mem = origin_memory.copy()
        remove_list = update['remove']
        for id in remove_list:
            if id in preserved_memory_indices:
                raise ValueError("You can not remove the 'X' statement")
            if int(id) > len(origin_memory):
                raise ValueError(f"{id} is not existing")
            mem.remove(origin_memory[int(id)])
        
        add_list = update['add']
        mem.extend(add_list)

        return mem
    
    def export(self, commander_folder_path : str, memorizer_folder_path : str) -> NodeResult:
        """
        Launch the export process 
        """
        general_result = compute_reward(self.root_nodes)

        export_data_from_graph(self.root_nodes, commander_folder_path, memorizer_folder_path)
        
        return general_result
