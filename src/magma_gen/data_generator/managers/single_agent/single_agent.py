# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, cast
import time

from ...data_graph.single_agent_node import AgentNode, AdditionalSituationNode, SituationNode
from magma_core.base.data_structures import CommanderAnswer

from ..generic_agent import BaseAgentManager

class SingleAgentManager(BaseAgentManager):
    
    def _send_coaching_pending(self) -> Dict[int, CommanderAnswer]:

        pending_nodes : List[AgentNode] = self.node_manager.extract_coaching_pending_nodes(100)

        # valid_nodes = [c_node for c_node in pending_nodes if not c_node.is_bad()]
        valid_nodes = []
        
        for c_node in pending_nodes:
            if c_node.is_bad():
                self.logger.warning("Bad commander received from coaching for node %d: %s", c_node.get_id(), c_node.get_data())
                continue
            valid_nodes.append(c_node)

        self.graph_manager.add_new_running_nodes(valid_nodes)
        if valid_nodes:
            self.progress_logger.info(
                "WORK | coaching_resume | nodes=[%s]",
                ", ".join(self._format_node_ref(node) for node in valid_nodes),
            )
        
        # for c in commander_nodes:
        #     print(f"{c.get_id()} from {c.parent.get_id()} with step {c.get_level()}")

        # print(f"[MANAGER] Updating of {[node.get_id() for node in pending_nodes]} from coaching done")
        return {node.id: node.answer for node in valid_nodes} # type:ignore
    
    def _send_pending_to_model(self) -> Dict[int, CommanderAnswer]:
        
        pending_nodes : List[SituationNode] = self.graph_manager.extract_pending_nodes(self.max_update_size)

        index = []

        additional_situation_nodes : List[AdditionalSituationNode] = [] 
        is_additional : List[bool] = []
        # Stock IncompleteSituation nodes - Meaning that it's a transition between two steps.

        if not pending_nodes:
            self.logger.debug("Pending extraction returned no node to send to the model")
            return {}

        self.progress_logger.info(
            "WORK | model_batch | nodes=[%s]",
            ", ".join(self._format_node_ref(node) for node in pending_nodes),
        )
        start = time.time()
        
        t = self.tool_executor_ref.get_tools()

        b_memory = []
        b_att = []
        b_tools = []
        b_query = []
        b_query_roles = []
        b_history = []

        ### COMANDER UPDATE BATCHING

        for pending_indice, s_node in enumerate(pending_nodes):
            situation = s_node.get_situation()

            # Build Additional and Is additional List to separate logic after
            # Additional are treated the same in single_agent. If we want to change this, we need to adapt the add counter (not enought add after)
            add = False
            if isinstance(s_node, AdditionalSituationNode):
                additional_situation_nodes.append(cast(AdditionalSituationNode, s_node))
                add = True
            is_additional.append(add)


            # Build parenting and batched data
            index.extend([pending_indice]*self.nb_branch)
            b_memory.extend([situation.memory.copy() for _ in range(self.nb_branch)])
            b_att.extend([situation.attributes.copy() for _ in range(self.nb_branch)])
            b_tools.extend([t.copy() for _ in range(self.nb_branch)])
            b_query.extend([situation.instruction.get_content() for _ in range(self.nb_branch)])
            b_query_roles.extend(
                [situation.instruction.get_role() for _ in range(self.nb_branch)]
            )
            if situation.history is not None:
                history = situation.history.copy()
            else:
                history = []
            b_history.extend([history for _ in range(self.nb_branch)])

        out = self.send_to_container({
            "memory" : b_memory,
            "attributes" : b_att,
            "function" : b_tools,
            "instruction" : b_query,
            "instruction_role": b_query_roles,
            "history" : b_history
        })

        commander_nodes : List[AgentNode] = [] # Stock nodes destinated to be executed to the environment
        add_commander_nodes : List[AgentNode] = [] # Stock nodes destinated to be executed to the environment

        ### COMMANDER PROCESS
          
        for i, src_idx in enumerate(index):

            parent_situation_node : SituationNode = pending_nodes[src_idx]

            # GET NODE ID. If add, we reuse old id.
            if not is_additional[src_idx]:
                node_id = self.graph_manager.get_new_node_id()
            else:
                node_id = parent_situation_node.get_id()

            # GET STAGE ID. The incrementation of stage is handled here
            stage_id = parent_situation_node.get_stage_id()

            n = AgentNode(
                parent = parent_situation_node,
                think=out["think"][i],
                say=out["say"][i],
                action=out["action"][i],
                id=node_id,
                stage_id=stage_id
            )
            parent_situation_node.add_child(n)

            if n.is_bad(): # bad answer format
                if not is_additional[src_idx]:
                    queued = self.node_manager.try_enqueue_format_coaching(n)
                    self.logger.info(
                        "Queued %d format coaching request(s) for malformed node %d at stage %d",
                        queued,
                        n.get_id(),
                        n.get_stage_id(),
                    )
                continue

            if not is_additional[src_idx]: #if tool call is correctly proceeded
                commander_nodes.append(n)
            else:
                add_commander_nodes.append(n)

        if not commander_nodes and not add_commander_nodes:
            self.logger.warning(
                "All model outputs were invalid for pending nodes %s",
                [node.get_id() for node in pending_nodes],
            )
            return {} #DANGEREUX CAR SI TOUT FAIL j'AI PLUS R POUR FINIR LE STEP.
        
        # ADD THEM TO RUNNING
        self.graph_manager.add_additionals_nodes(add_commander_nodes)
        self.graph_manager.add_new_running_nodes(commander_nodes)
        
        # for c in commander_nodes:
        #     print(f"{c.get_id()} from {c.parent.get_id()} with step {c.get_level()}")

        self.logger.info(
            "Updated pending nodes=%s in %.2fs. Remaining graph nodes=%d",
            [node.get_id() for node in pending_nodes],
            time.time() - start,
            self.graph_manager.get_nb_remaining(),
        )
        return {node.id: node.answer for node in commander_nodes} # type:ignore -- node.answer is a not BadCommander because only good are added to commander_nodes
