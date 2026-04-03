# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from ...data_graph import StageStat, NodeResult
from ...data_graph.dual_agent_node import SituationNode, CompleteSituationNode, MemorizerNode 

from typing import List
import logging

logger = logging.getLogger("EXPORT")

def compute_commander_return(situation : SituationNode, stage : int) -> NodeResult:
    returns = []
    for c in situation.childs:
        res = NodeResult()
        if len(c.childs) == 0:
            logger.warning("Commander %d has no memorizer children during reward computation", c.id)

        if c.stage_end == 0 or c.stage_end == 3: # It's not a ending stage node or it's an additional
            child_results = [compute_memorizer_return(m, stage) for m in c.childs]
        else:
            stat = StageStat(total=1)
            if c.stage_end == -1:
                child_results = [compute_memorizer_return(m, stage) for m in c.childs]
            else:
                child_results = [compute_memorizer_return(m, stage+1) for m in c.childs]
            if c.stage_end == 2: #optimal
                stat.optimal = 1
            elif c.stage_end == 1: # non optimal
                stat.non_optimal = 1
            res.add_stage(stage, stat)

        for result in child_results:
            res.merge(result)
            
        c.add_node_result(res)
        returns.append(res)

    situ_res = NodeResult()
    for res in returns:
        situ_res.merge(res)
    
    return situ_res


def compute_memorizer_return(m_node : MemorizerNode, stage : int) -> NodeResult:
    if not hasattr(m_node, "child") or m_node.child is None:
        res = NodeResult()
    else:
        res = compute_commander_return(m_node.child, stage)
    m_node.add_node_result(res)
    return res

def compute_reward(root_nodes : List[CompleteSituationNode]) -> NodeResult:
    """
    Compute for all nodes in the graph the final env reward, based on local reward, discounted factor of next steps.
    
    :param root_nodes: Description
    :type root_nodes: List[CompleteSituationNode]
    """
    final = NodeResult()
    for situation_node in root_nodes:
        res = compute_commander_return(situation_node, stage=0)
        final.merge(res)

    return final
