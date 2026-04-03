# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Optional, Union
import threading, logging

from magma_core.protocol.payload import BasePayload
from magma_core.workers import LMWorker
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph import WaitingTrajectory, FixedAnswer, CoachingTrajectory

class SharedCoachingState:

    waiting_answer : List[FixedAnswer] # Contains answer that are waiting to be sended back to the pipeline
    waiting_trajectory : List[CoachingTrajectory] # Contains trajectory that are waiting to be coached
    sended : Optional[CoachingTrajectory] # Is set to the coaching trajectory which is being coached. None otherwise

    shared_thread_lock = threading.Lock()

    worker : LMWorker

    def __init__(self, worker : LMWorker) -> None:
        self.waiting_answer = []
        self.waiting_trajectory = []
        self.worker = worker
        self.sended = None

    def add_fixed_answer(self, a : FixedAnswer, del_traj : List[CoachingTrajectory] = []):
        with self.shared_thread_lock:
            self.waiting_answer.append(a)
            
            for traj in del_traj:
                self.waiting_trajectory.remove(traj)
            self.sended = None

    def add_novel_trajectory(self, c : CoachingTrajectory):
        with self.shared_thread_lock:
            self.waiting_trajectory.append(c)

    def someone_coaching(self) -> bool:
        with self.shared_thread_lock:
            return self.sended is not None
    
    def keep_alive(self):
        with self.shared_thread_lock:
            return self.sended is not None or len(self.waiting_trajectory) > 0 or len(self.waiting_answer) > 0

    def submit(self, payload : BasePayload, callback):
        self.worker.submit(payload,callback)

    def get_for_coaching(self):
        with self.shared_thread_lock:
            if len(self.waiting_trajectory) > 0 and self.sended is None:
                self.sended = self.waiting_trajectory.pop(0)
                return self.sended
        return None
    
    def get_sended_view(self) -> CoachingTrajectory:
        with self.shared_thread_lock:
            if self.sended is None:
                raise RuntimeError("Asking a view of sended but it is None")
            return self.sended

    def get_waiting_ids_view(self) -> List[CoachingTrajectory]:
        with self.shared_thread_lock:
            return [waiting for waiting in self.waiting_trajectory]

    def get_waiting_trajectory_count(self) -> int:
        with self.shared_thread_lock:
            return len(self.waiting_trajectory)

    def get_waiting_answer_count(self) -> int:
        with self.shared_thread_lock:
            return len(self.waiting_answer)

    def get_pending_summary(self) -> tuple[int, bool, int]:
        """
        Return a compact snapshot of the coaching pipeline:
        waiting trajectories, whether one is currently being coached, and
        waiting answers that still need to be reinjected in the graph.
        """
        with self.shared_thread_lock:
            return (
                len(self.waiting_trajectory),
                self.sended is not None,
                len(self.waiting_answer),
            )
        
    def force_stop_coaching(self):
        with self.shared_thread_lock:
            self.waiting_answer.append(FixedAnswer(
                self.sended.node,
                proposed_answer=None,
                traj_solved=1
            ))
            self.sended = None

    def has_waiting_answer(self) -> bool:
        with self.shared_thread_lock:
            return len(self.waiting_answer) > 0

    def get_waiting_answer(self) -> List[FixedAnswer]:
        with self.shared_thread_lock:
            out = self.waiting_answer.copy()
            self.waiting_answer.clear()
        return out


class BaseCoach():

    historic : List # Allows to stock historic of data already done (format free)

    thread_lock = threading.Lock() # Lock local multithreading modification

    shared_state : SharedCoachingState

    logger : logging.Logger

    def __init__(self, shared_state : SharedCoachingState) -> None:
        self.historic = []
        self.shared_state = shared_state

    def _normalize_error_descriptions(self, error_descriptions: Optional[List[str]]) -> List[str]:
        if error_descriptions is None:
            return []
        return [desc.strip() for desc in error_descriptions if desc]

    def _enrich_stage_description(self, stage_description: str, error_descriptions: Optional[List[str]]) -> str:
        runtime_errors = self._normalize_error_descriptions(error_descriptions)
        if len(runtime_errors) == 0:
            return stage_description

        bullet_list = "\n".join(f"- {desc}" for desc in runtime_errors)
        return (
            f"{stage_description}\n\n"
            "Active environment errors for this trajectory:\n"
            f"{bullet_list}"
        )

    def _extract_trajectory_commander(
            self,
            terminal_node : CommanderNode,
            stages_description : List[Dict],
            error_descriptions: Optional[List[str]] = None,
        ) -> WaitingTrajectory:
        traj = [terminal_node.get_id()]
        traj_data = [("ACTION",str(terminal_node.get_data()['action']),True)]
        situ_parent = terminal_node.get_parent()
        traj_data.insert(0, ("QUERY",situ_parent.get_situation().instruction.content, True))
        parent = situ_parent.get_parent()
        original_memory = situ_parent.get_situation().memory
        original_stage = terminal_node.get_stage_id()
        cur_stage = True
        while not parent is None:
            commander_parent = parent.get_parent()
            if commander_parent.stage_end != 0:
                # IF we left the original stage context, we continue only if the current stage was originaly an empty_instruction
                if not stages_description[original_stage]["empty_instruction"] or not stages_description[commander_parent.get_stage_id()]["empty_instruction"]:
                    break # We stop the trajectory if the instruction is correctly finished.
                cur_stage = False
            if cur_stage:
                traj_data.insert(0, ("MEMORY UPDATE", str(parent.get_data()), True))
                traj.insert(0,commander_parent.get_id())
            traj_data.insert(0, ("ACTION",str(commander_parent.get_data()['action']), cur_stage))
            situ_parent = commander_parent.get_parent()
            traj_data.insert(0, ("QUERY",situ_parent.get_situation().instruction.content, cur_stage))
            parent = situ_parent.get_parent()
            original_memory = situ_parent.get_situation().memory
        return WaitingTrajectory(
            node=terminal_node,
            traj_id=traj,
            trajectory=traj_data,
            original_memory=original_memory,
            error_descriptions=self._normalize_error_descriptions(error_descriptions),
        )
    
    def _extract_trajectory_agent(
            self,
            terminal_node : AgentNode,
            stages_description : List[Dict],
            error_descriptions: Optional[List[str]] = None,
        ) -> WaitingTrajectory:
        traj = [terminal_node.get_id()]
        traj_data = [("ACTION",str(terminal_node.get_data()['action']), True)]
        situ_parent = terminal_node.get_parent()
        traj_data.insert(0, ("QUERY",situ_parent.get_situation().instruction.content, True))
        original_memory = situ_parent.get_situation().memory
        parent = situ_parent.get_parent()
        original_stage = terminal_node.get_stage_id()
        cur_stage = True
        while not parent is None:
            if parent.stage_end != 0:
                # IF we left the original stage context, we continue only if the current stage was originaly an empty_instruction
                if not stages_description[original_stage]["empty_instruction"] or not stages_description[parent.get_stage_id()]["empty_instruction"]:
                    break # We stop the trajectory if the instruction is correctly finished.
                cur_stage = False
            if cur_stage:
                traj.insert(0,parent.get_id())
            traj_data.insert(0, ("ACTION",str(parent.get_data()['action']), cur_stage))
            situ_parent = parent.get_parent()
            traj_data.insert(0, ("QUERY",situ_parent.get_situation().instruction.content, cur_stage))
            original_memory = situ_parent.get_situation().memory
            parent = situ_parent.get_parent()
        return WaitingTrajectory(
            node=terminal_node,
            traj_id=traj,
            trajectory=traj_data,
            original_memory=original_memory,
            error_descriptions=self._normalize_error_descriptions(error_descriptions),
        )
