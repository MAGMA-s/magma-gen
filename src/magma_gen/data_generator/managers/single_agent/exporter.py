# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from ...data_graph import Node
from ...data_graph.single_agent_node import CompleteSituationNode, SituationNode

import json, os, logging
from typing import List, Tuple

logger = logging.getLogger("EXPORT")

def export_data_from_graph(root_nodes : List[CompleteSituationNode], output_folder_path : str):
    logger.info("Starting single-agent export to %s", output_folder_path)
    saving_list : List[Tuple[int,Node]] = []
    c_id = 0
    for s_node in root_nodes:
        saving_list.append((c_id, s_node))
        c_id+=1

    while len(saving_list)!=0:
        id, n = saving_list.pop(0)
        if isinstance(n, SituationNode):
            s_data = n.get_situation().to_dict()
            s_data.pop("preserved_memory_indices")
            answers = []
            for child in n.childs:
                if hasattr(child, "child") and child.child is not None:
                    f = f"{c_id}.json"
                    saving_list.append((c_id, child.child))
                    c_id+=1
                else:
                    f = "leaf"
                
                for alternative_child in child.alternatives:
                    f+=f"+{c_id}.json"
                    saving_list.append((c_id, alternative_child))
                    c_id+=1

                score = child.get_node_result()
                if not score:
                    logger.error("Missing score while exporting single-agent child: %s", child.to_string())
                    raise RuntimeError("A node has no score")
                d = child.get_data()
                if "bad_answer" in d:
                    d = d['bad_answer']
                    
                answers.append({
                    "data" : d,
                    "id" : child.get_id(),
                    "type" : child.stage_end,
                    "file" : f,
                    "score" : score.to_dict(),
                    "coaching" : child.get_coaching_dict(),
                })
            data = {
                "answers" : answers,
                "situation" : s_data
            }
            path = os.path.join(output_folder_path, f"{id}.json")
        else:
            raise RuntimeError(f"ERROR got node type {type(n)}")
        
        with open(path, "w+") as f:
            json.dump(data,f,indent=4)
