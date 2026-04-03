# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Optional, Union, Tuple
import json
from concurrent.futures import Future
import logging

from magma_gen.data_generator.managers.coaching.coach_base import SharedCoachingState
from magma_core.protocol.payload.coaching_payload import BuildRepeatPayload, InformUserPayload
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph import RecoverTrajectory, CoachingTrajectory, FixedAnswer

from .coach_base import BaseCoach

class RecoveryCoaching(BaseCoach):
    """
    Coaching for recovery in case of planning errors.
    For now, it's only support repeating. To do : Analysis of the errors.
    """

    results : List[str]

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.results = []
        self.logger = logging.getLogger("COACHING.RECOVERY")

    def _find_traj_error(self, failed_node : Union[CommanderNode, AgentNode], traj_id : List[int]) -> Tuple[int,Dict,str]:
        cpt, good_path, status = 0, {}, ""
        if isinstance(failed_node, AgentNode):
            for child in failed_node.child.childs:
                status = child.get_situation().instruction.get_content()
                if child.get_data()['action'] == failed_node.get_data()['action']:
                    cpt+=1
                    if child.get_id() in traj_id:
                        good_path = child.get_data()
        elif isinstance(failed_node, CommanderNode):
            for m in failed_node.childs:
                if m.child:
                    for child in m.child.childs:
                        status = child.get_situation().instruction.get_content()
                        if child.get_data()['action'] == failed_node.get_data()['action']:
                            cpt+=1
                            if child.get_id() in traj_id:
                                good_path = child.get_data()
        else:
            raise RuntimeError("[COACHING] Unknown node type")
        
        return cpt, good_path, status


    def add_planner_error_trajectory(
            self,
            terminal_node : Union[CommanderNode, AgentNode],
            status_dict : Optional[Dict],
            error_descriptions: Optional[List[str]] = None,
        ):
        runtime_errors = self._normalize_error_descriptions(error_descriptions)
        failed_node = terminal_node.got_a_planning_error()
        if failed_node is None or failed_node.get_stage_id() != terminal_node.get_stage_id():
            raise RuntimeError("A node without planning error reached the Recovery Coach")
        
        if terminal_node.get_id() in self.historic:
            self.logger.info(
                "Skipping recovery coaching for node=%d stage=%d because this exact node was already recovered before",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
            )
            return None

        traj_id = []
        n = terminal_node
        while n is not None:
            traj_id.append(n.get_id())
            n = n.get_last_commander_parent()
        
        if failed_node is terminal_node:
            if status_dict is None:
                raise RuntimeError("Empty status dict while the planning error is the last step")
            return RecoverTrajectory(
                node=terminal_node,
                traj_id=traj_id,
                failed_node=failed_node,
                original_memory=[],
                error_descriptions=runtime_errors,
                base_for_repeat=None,
                status_dict=status_dict
            )        
        
        cpt, good_path, status = self._find_traj_error(failed_node, traj_id) 

        out = RecoverTrajectory(
            node=terminal_node,
            failed_node=failed_node,
            traj_id=traj_id,
            original_memory=failed_node.get_situation().memory,
            error_descriptions=runtime_errors,
            base_for_repeat=None,
            status_dict=json.loads(status)
        )

        if cpt == 0:
            # Build from scratch
            return out
        elif good_path != {}:
            # We reuse and fix the existing child which has repeat the action
            out.base_for_repeat = good_path
            return out
        else:
            # we skip. That's means that a child has already repeated and it's not the trajectory we got.
            self.logger.info(
                "Skipping recovery coaching for node=%d stage=%d because a repeated child already exists outside the current trajectory (failed_node=%d traj=%s)",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
                failed_node.get_id(),
                traj_id,
            )
            return None
        

    def build_payload(self, waiting_traj : RecoverTrajectory) -> bool:
        self.historic.append(waiting_traj.node.get_id())
        payload = BuildRepeatPayload(
            model_answer=waiting_traj.base_for_repeat if waiting_traj.base_for_repeat else {},
            status_return=waiting_traj.status_dict,
            error_descriptions=waiting_traj.error_descriptions,
            id=waiting_traj.failed_node.get_id()
        )
        payload2 = InformUserPayload(
            status_return=waiting_traj.status_dict,
            is_dual_agent=isinstance(waiting_traj.node, CommanderNode),
            error_descriptions=waiting_traj.error_descriptions,
            id=waiting_traj.failed_node.get_id()
        )
        self.shared_state.submit(payload, callback=self._on_repeat)
        self.shared_state.submit(payload2, callback=self._on_repeat)
        return True
    
    def _on_repeat(self, fut : Future):
        i, res = fut.result()
        
        with self.thread_lock:
            if len(self.results) >= 2:
                raise RuntimeError("Too many results was received")
            
            self.results.append(res)

            if len(self.results) < 2:
                return
        coaching_trajectory = self.shared_state.get_sended_view()
        with self.thread_lock:
            try:
                repeat, inform = json.loads(self.results[0]), json.loads(self.results[1])

                if not "think" in repeat or not "say" in repeat:
                    raise TypeError("Bad repeat structure")
                if not "think" in inform or not "say" in inform:
                    raise TypeError("Bad inform structure")
                
            except Exception as e:
                self.logger.warning("Coaching of node %d fail due to %s", coaching_trajectory.node.id, e)
                self.shared_state.force_stop_coaching()
                return
            
            self.results = []
        
        if not isinstance(coaching_trajectory, RecoverTrajectory):
            raise RuntimeError("Bad recovery trajectory type")

        repeat["action"] = coaching_trajectory.failed_node.get_data()['action'].copy() #Repeating repeat the same tool call for now
        inform['action'] = {} #Informing do not call any tool

        to_remove : List[CoachingTrajectory] = []
        waitings = self.shared_state.get_waiting_ids_view()
        for w in waitings:
            if w.node.get_id() == coaching_trajectory.node.get_id():
                # print(f"FOUND {i} in waiting node {waiting.node.id} with {waiting.traj_id}")
                to_remove.append(w)

        self.logger.info(
            "Completed recovery coaching for failed_node=%d stage=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            coaching_trajectory.failed_node.get_id(),
            coaching_trajectory.failed_node.get_stage_id(),
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )

        self.shared_state.add_fixed_answer(FixedAnswer(
                fixed_node=coaching_trajectory.failed_node,
                traj_solved=len(to_remove)+1,
                proposed_answer=repeat,
                add_params={
                    "pre_child": inform,
                    "use_fixed_as_parent": True,
                    "status_dict": coaching_trajectory.status_dict
                }
            ),
            to_remove
        )
        
        self.historic.append(coaching_trajectory.node.get_id())
