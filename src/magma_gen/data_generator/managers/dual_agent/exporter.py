# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from ...data_graph import Node
from ...data_graph.dual_agent_node import CommanderNode, CompleteSituationNode, SituationNode

import json, os, logging
from typing import List, Tuple

logger = logging.getLogger("EXPORT")

def export_data_from_graph(root_nodes : List[CompleteSituationNode], commander_folder_path : str, memorizer_folder_path : str):
    logger.info(
        "Starting dual-agent export commander_folder=%s memorizer_folder=%s",
        commander_folder_path,
        memorizer_folder_path,
    )
    saving_list : List[Tuple[int,Node]] = []
    c_id = 0
    m_id = 0
    for s_node in root_nodes:
        saving_list.append((c_id, s_node))
        c_id+=1

    # First all initial situation
    while len(saving_list)!=0:
        id, n = saving_list.pop(0)
        if isinstance(n, SituationNode):
            s_data = n.get_situation().to_dict()
            s_data.pop("preserved_memory_indices")
            answers = []
            for child in n.childs:
                if not child.is_bad() and len(child.childs) > 0:
                    f = f"m{m_id}.json"
                    saving_list.append((m_id, child))
                    m_id+=1
                else:
                    f = "leaf"
                    
                score = child.get_node_result()
                if not score:
                    logger.error("Missing score while exporting commander child: %s", child.to_string())
                    raise RuntimeError()
                answers.append({
                    "data" : child.get_data(),
                    "id" : child.get_id(),
                    "type" : child.stage_end,
                    "file" : f,
                    "score" : score.to_dict(),
                    "coaching": child.get_coaching_dict(),
                })
            data = {
                "situation" : s_data,
                "answers" : answers
            }
            path = os.path.join(commander_folder_path, f"c{id}.json")
        elif isinstance(n, CommanderNode):
            if n.is_bad():
                logger.warning("Skipping bad commander node during export: %d", n.get_id())
                continue
            
            data = {}
            s = n.get_situation()
            prompt_data = {
                "memory" : s.memory,
                "preserved_memory_indices" : s.preserved_memory_indices,
                "think" : n.get_data()['think']
            }
            answers = []
            for m_node in n.childs:
                
                if hasattr(m_node,"child"):
                    saving_list.append((c_id, m_node.child))
                    f = f"c{c_id}.json"
                    c_id+=1
                else:
                    f ="leaf"

                    
                score = m_node.get_node_result()
                if not score:
                    logger.error("Missing score while exporting memorizer node: %s", m_node.to_string())
                    raise RuntimeError("No score found in the memorizer node")
                # faut compute advantage
                answers.append({
                    "data" : m_node.get_data(),
                    "file" : f,
                    "score" : score.to_dict(),
                    "coaching": m_node.get_coaching_dict(),
                })
                    
            data = {
                "situation" : prompt_data,
                "answers" : answers
            }
            path = os.path.join(memorizer_folder_path, f"m{id}.json")
        else:
            raise RuntimeError(f"ERROR got node type {type(n)}")
        
        with open(path, "w+") as f:
            json.dump(data,f,indent=4)
