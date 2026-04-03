# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Optional, Union
from concurrent.futures import Future
from magma_gen.data_generator.managers.coaching.coach_base import SharedCoachingState
from magma_core.utils.text_utils import extract_json_from_answer
import json, logging

from magma_core.protocol.payload.coaching_payload import DiagnosticSubOptimalPayload, FixSubOptimalPayload
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph import WaitingTrajectory, FixedAnswer, CoachingTrajectory

from .coach_base import BaseCoach

class SuboptimalCoaching(BaseCoach):

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.logger = logging.getLogger("COACHING.SUBOPTIMAL")
        self.current_request_node_id: Optional[int] = None

    def add_non_optimal_trajectory(
            self,
            terminal_node : Union[CommanderNode, AgentNode],
            stage_descriptions : List,
            error_descriptions: Optional[List[str]] = None,
        ) -> Optional[WaitingTrajectory]:
        """
        Allows to pass a terminal node which end a trajectory in a non-optimal state.
        Return True if the trjaectory was added to the waiting list.
        False means that we already solve a node which is present in the trajectory you tried to optimize.
        """

        if isinstance(terminal_node, CommanderNode):
            element = self._extract_trajectory_commander(
                terminal_node,
                stage_descriptions,
                error_descriptions=error_descriptions,
            )
        else:
            element = self._extract_trajectory_agent(
                terminal_node,
                stage_descriptions,
                error_descriptions=error_descriptions,
            )
        
        # print(f"COACHING RECEPT {terminal_node.id} with {traj} / non_optimal_historic = {self.non_optimal_historic}")
        with self.thread_lock:
            if terminal_node.get_id() in self.historic:
                self.logger.info(
                    "Skipping non-optimal coaching for node=%d stage=%d because this exact node was already coached before",
                    terminal_node.get_id(),
                    terminal_node.get_stage_id(),
                )
                return None

        return element
    
    def build_payload(self, waiting_traj : WaitingTrajectory, task_description : str) -> bool:
        enriched_task_description = self._enrich_stage_description(
            task_description,
            waiting_traj.error_descriptions,
        )
        payload = DiagnosticSubOptimalPayload(
            task_description=enriched_task_description,
            stage_instruction=waiting_traj.trajectory[0][1],
            stage_memory=waiting_traj.original_memory,
            trajectory=waiting_traj.trajectory,
            dual_mode=isinstance(waiting_traj.node, CommanderNode),
            id=0
        )
        self.current_request_node_id = waiting_traj.node.get_id()
        self.shared_state.submit(payload, callback=self._on_task_diagnostic)
        return True
    
    def _on_task_diagnostic(self, fut : Future):
        i, list_messages = fut.result()
        coaching_trajectory = self.shared_state.get_sended_view()
        if not isinstance(coaching_trajectory, WaitingTrajectory):
            raise RuntimeError("A bad coaching_trajectory type reached the suboptimal coach")
        try:
            out_dict = json.loads(list_messages[-1]['content'])

            error_type = out_dict.get("error_type", None)
            error_step = out_dict.get("error_step", None)

            if error_step is None:
                # error voir ce qu'on fait ici
                raise RuntimeError("NO CORRECT DICT FOUND")
            
            if error_type is None and isinstance(coaching_trajectory.node, CommanderNode):
                raise RuntimeError("NO CORRECT DICT FOUND")
            
            with self.thread_lock:
                total_step = len(coaching_trajectory.traj_id)
                c_p = coaching_trajectory.node

            if isinstance(c_p, AgentNode):
                for i in range(total_step-int(error_step)):
                    c_p = c_p.get_last_commander_parent()
                    if not c_p:
                        # print(list_messages[-2]['content'])
                        # print(coaching_trajectory.node.id, " -> DIAGNOSTIC : ", out_dict)
                        raise RuntimeError("STEP TOO HIGH")

                if error_type == "MEMORY": raise RuntimeError("Trying to optimize memory in a Single Agent Node")
                node=c_p
                situation_mem = str(coaching_trajectory.original_memory)
            else:
                m_p = None
                for i in range(total_step-int(error_step)): # Keep decompose because we need to keep a trace of the memorizer
                    s_p = c_p.get_parent()
                    m_p = s_p.get_parent()
                    if not m_p:
                        # print(list_messages[-2]['content'])
                        # print(coaching_trajectory.node.id, " -> DIAGNOSTIC : ", out_dict)
                        raise RuntimeError("STEP TOO HIGH")
                    c_p = m_p.get_parent()

                if m_p is None:
                    raise RuntimeError("IMPOSSIBLE Fail")

                if error_type == "MEMORY":
                    node = m_p
                else:
                    node = c_p

                situation_mem = node.get_situation().memory_to_memorizer_format()
            
        except Exception as e:
            self.logger.warning("Coaching of node %d fail due to %s", coaching_trajectory.node.id, e)
            self.shared_state.add_fixed_answer(FixedAnswer(coaching_trajectory.node,None,traj_solved=1))
            return

        payload = FixSubOptimalPayload(
            old_messages=list_messages,
            ori_query=coaching_trajectory.trajectory[0][1],
            cur_mem=situation_mem,
            cur_query=node.get_situation().instruction.content,
            model_answer=json.dumps(node.get_data()),
            id=c_p.get_id(),
        )
        self.fixed_node = node
        self.shared_state.submit(payload, callback=self._on_correction)

    
    def _on_correction(self, fut : Future):
        i, result = fut.result()

        try:
            new_answer = extract_json_from_answer(result, "CORRECTED_ANSWER")
        except:
            self.shared_state.force_stop_coaching()
            self.logger.warning("Coaching of node %d fail : Failed to find the json answer in coaching proposal", self.fixed_node.get_id())
            return 
        
        # print(coaching_trajectory.node.id, " -> CORRECTION")
        
        to_remove : List[CoachingTrajectory] = []
        waitings = self.shared_state.get_waiting_ids_view()
        for w in waitings:
            if self.current_request_node_id is not None and w.node.get_id() == self.current_request_node_id:
                # print(f"FOUND {i} in waiting node {waiting.node.id} with {waiting.traj_id}")
                to_remove.append(w)

        self.logger.info(
            "Completed suboptimal coaching for fixed_node=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            self.fixed_node.get_id(),
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )

        self.shared_state.add_fixed_answer(FixedAnswer(
                fixed_node=self.fixed_node,
                proposed_answer=new_answer,
                traj_solved=len(to_remove)+1 # +1 because we also remove the one we just did.
            ),
            to_remove
        )

        waitings = self.shared_state.get_waiting_ids_view()
        
        if self.current_request_node_id is not None:
            self.historic.append(self.current_request_node_id)
