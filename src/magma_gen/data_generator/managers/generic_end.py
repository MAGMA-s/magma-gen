# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Any, Tuple, Optional, Union
from concurrent.futures import Future
from abc import ABC, abstractmethod
import logging

from ..data_graph import FixedAnswer
from .coaching import CoachingManager
from .generic_graph import BaseGraphManager
from .counter import CounterManager, FinishedTrajectory

from magma_core.base.data_structures import (
     ToolStatus, StageSuccess, StageState, 
      UserInstruction,  StatusReturn, EmptyInstruction
)
from magma_core.workers import LMWorker
from magma_core.protocol.payload.user_sim_payload import SimulateUserPayload

class BaseNodeEndManager(ABC):

    worker : LMWorker
    coaching_manager : Optional[CoachingManager]
    graph_manager : BaseGraphManager
    counter_manager : CounterManager
    deactivate_coaching : bool

    def __init__(self, graph_manager : BaseGraphManager, coaching_manager : Optional[CoachingManager], ollama_worker : LMWorker, counter_manager : CounterManager) -> None:
        self.worker = ollama_worker
        self.coaching_manager = coaching_manager
        self.graph_manager = graph_manager
        self.counter_manager = counter_manager
        self.deactivate_coaching = False
        self.logger = logging.getLogger("RUNNER")

    @abstractmethod
    def has_coaching_pending(self) -> bool:
        raise NotImplementedError("This is not supported for this type of end manager")
    
    @abstractmethod
    def extract_coaching_pending_nodes(self, max_update_size : int) -> List:
        raise NotImplementedError("This is not supported for this type of end manager")
    
    def node_ended(self, node_id : int, status : ToolStatus) -> bool:
        """
        Mark the node as ended and compute pending updates.
        """

        commander_node = self.graph_manager.node_ended(node_id)

        if status.mess == None:
            status_dict = {}
        else :
            status_dict = self.graph_manager._build_status(status, commander_node)

        if status.has_single_planning_errors():
            commander_node.mark_a_planning_error()
 
        # print(commander_node.answer.to_dict())
        # print(commander_node.to_string())

        # Look if the step is finish
        if status.stage_success == StageSuccess.FINISH:
            precedent_situation = commander_node.get_situation()
            next_situation = status.get_mixed_next_situation(precedent_situation)
            if next_situation:
                #We have some attributes modification to apply
                next_situation.apply_attributes_modif(status.attributes_modif)

            override_status = None

            if status.stage_state == StageState.ACCEPTABLE or status.stage_state == StageState.EXCEEDED: #This means that the current agent steps has took more steps than targetted
                
                if commander_node.got_a_planning_error():
                    # That's mean we have suceed even under a planning error.
                    commander_node.mark_as_optimal()
                else:
                    if self.coaching_manager is not None and not self.deactivate_coaching:
                        #create an optimized data
                        added = self.coaching_manager.add_non_optimal_trajectory(
                            commander_node,
                            error_descriptions=status.error_descriptions,
                        )
                        if added:
                            self.logger.info("Node %d sent to coaching for stage %d (Node stage %d)", commander_node.id, status.stage_id, commander_node.get_stage_id())
                            self.counter_manager.count_coaching_per_stage(status.stage_id)
                    commander_node.mark_as_non_optimal()
            else:
                commander_node.mark_as_optimal()

            if next_situation is None:
                print(f"[RUNNER] Node {node_id} has completed the Task")
            else:
                print(f"[RUNNER] Node {node_id} has completed Stage {status.stage_id}")


            if next_situation is not None and isinstance(next_situation.instruction, EmptyInstruction): #automatic instruction building from return
                if status.mess == None:
                    raise RuntimeError(f"[RUNNER] Use of automatic instruction building but no return message was found")
                
                override_status=status_dict
            
            if precedent_situation.flag_answer_to_user: #Generate an additional step for the model to answer to the user that's it have finished.
                # We need to indicates to the counting manager that we have some additionals in compute
                
                self.counter_manager.mark_an_additional_node(status.stage_id, node_id)
                
                self.graph_manager.create_alt_situation_node(
                    next_situation = next_situation,
                    parent = commander_node,
                    return_status=status_dict,
                    attributes_modification=status.attributes_modif
                )
                
            else:
                self.counter_manager.add_finished_node(FinishedTrajectory(
                    next_situation=next_situation, # could be none to mark as the final stage
                    terminal_node=commander_node,
                    override_instruction=StatusReturn(override_status) if override_status else None,
                    optimal= commander_node.stage_end == 2
                ), add=False)
            return True
            
        # if failure   
        elif status.stage_success == StageSuccess.FAILED:
            if self.coaching_manager is not None and not commander_node.coached_node and not self.deactivate_coaching:
                if commander_node.got_a_planning_error():
                    added = self.coaching_manager.add_planning_error_trajectory(
                        commander_node,
                        status_dict,
                        error_descriptions=status.error_descriptions,
                    )
                else:
                    added = self.coaching_manager.add_failed_trajectory(
                        commander_node,
                        status.stage_id,
                        exceeds=False,
                        error_descriptions=status.error_descriptions,
                    )
                if added:
                    self.logger.info("Node %d sent to coaching for stage %d (Node stage %d)", commander_node.id, status.stage_id, commander_node.get_stage_id())
                    self.counter_manager.count_coaching_per_stage(status.stage_id)
            commander_node.mark_as_error()
            return True

        else : #step is ongoing

            if status.stage_state == StageState.EXCEEDED or status.stage_state == StageState.EXCEEDED_OPTIMAL:
                #no success and step exceed
                if self.coaching_manager is not None and not commander_node.coached_node and not self.deactivate_coaching:
                    if commander_node.got_a_planning_error():
                        added = self.coaching_manager.add_planning_error_trajectory(
                            commander_node,
                            status_dict,
                            error_descriptions=status.error_descriptions,
                        )
                    else:
                        added = self.coaching_manager.add_failed_trajectory(
                            commander_node,
                            status.stage_id,
                            exceeds=True,
                            error_descriptions=status.error_descriptions,
                        )
                    if added:
                        self.logger.info("Node %d sent to coaching for stage %d (Node stage %d)", commander_node.id, status.stage_id, commander_node.get_stage_id())
                        self.counter_manager.count_coaching_per_stage(status.stage_id)
                commander_node.mark_as_error()
                return True
            
            action = commander_node.get_data()['action']
            if action == {}: #No tool called - need for user answer
                task_scenario = commander_node.get_situation().user_scenario
                if task_scenario == "none": #No user scenario defined - meaning the model is supposed to take an action here.
                    # print("- EXIT (empty call)")
                    commander_node.mark_as_error()
                    return True # We can try to correct with an additional call to external model
                
                payload = SimulateUserPayload(
                    user_scenario=task_scenario,
                    model_answer=commander_node.get_data()['say'],
                    id=node_id
                )

                self.graph_manager.add_new_running_nodes([commander_node])

                self.worker.submit(payload, callback=self._on_user_answer_done)
            else:
                # a tool was executed, step is not finish so we continue
                situation = commander_node.get_situation()
                situation.apply_attributes_modif(status.attributes_modif)
                # print("- continue")
                self.graph_manager.create_situation_node(
                    situation,
                    parent_node=commander_node,
                    override_instruction=StatusReturn(status_dict) if status_dict else None,
                    reset_step=False,
                )
            # print(f"The env {env_id} prending update : ", status_dict)
        return True


    def _on_user_answer_done(self, fut : Future[Tuple[int,str]]):
        """
        Callback function to handle asynchron return from the LMWorker when the request is for a simulated user answer
        """
        node_id, user_answer = fut.result()
        commander_node = self.graph_manager.node_ended(node_id)
        if not "STOP" in user_answer:
            self.graph_manager.create_situation_node(
                commander_node.get_situation(),
                parent_node=commander_node,
                override_instruction=UserInstruction(user_answer),
                reset_step=False,
            )

    @abstractmethod
    def add_coaching_nodes(self, coaching_answers : List[FixedAnswer]):
        """
        Create node from the coaching answers and add them to the graph.
        """
        raise NotImplementedError
