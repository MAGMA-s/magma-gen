# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from ...data_graph import StageStat, NodeResult
from ...data_graph.single_agent_node import SituationNode, CompleteSituationNode 

from typing import List

def compute_agent_return(situation : SituationNode, stage : int) -> NodeResult:
    returns = []
    for c in situation.childs:
        res = NodeResult()

        # Verifying alternative child
        for child in c.alternatives:
            compute_agent_return(child, stage)

        if hasattr(c, "child") and c.child is not None:
            if c.stage_end == 0 or c.stage_end == 3: # It's not a ending stage node or it's an additional
                child_result = compute_agent_return(c.child, stage)
            else:
                # End of Stage
                child_result = compute_agent_return(c.child, stage+1 if c.stage_end != -1 else stage)
                stat = StageStat(total=1)
                if c.stage_end == 2: #optimal
                    stat.optimal = 1
                elif c.stage_end == 1: # non optimal
                    stat.non_optimal = 1
                res.add_stage(stage, stat)
            
            res.merge(child_result)

        else:
            # Leaf node --
            # If it's an additional we just do not count it.
            if c.stage_end != 3:
                stat = StageStat(total=1)
                if c.stage_end == 2: #optimal
                    stat.optimal = 1
                elif c.stage_end == 1: # non optimal
                    stat.non_optimal = 1
                res.add_stage(stage, stat)
        
        c.add_node_result(res)
        returns.append(res)

    situ_res = NodeResult()
    for res in returns:
        situ_res.merge(res)
    
    return situ_res

def compute_reward(root_nodes : List[CompleteSituationNode]) -> NodeResult:
    """
    Compute for all nodes in the graph the final env reward, based on local reward, discounted factor of next steps.
    
    :param root_nodes: Description
    :type root_nodes: List[CompleteSituationNode]
    """
    final = NodeResult()
    for situation_node in root_nodes:
        res = compute_agent_return(situation_node, stage=0)
        final.merge(res)

    return final