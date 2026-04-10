# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List
from queue import Queue

from ...data_graph import FixedAnswer
from ...data_graph.single_agent_node import AgentNode 
from ...data_graph.single_agent_node import CompleteSituationNode
from magma_core.base.data_structures import StatusReturn

from ..generic_end import BaseNodeEndManager

class SingleNodeEndManager(BaseNodeEndManager):

    coaching_pending : Queue[AgentNode] = Queue() # Stock Commander node (from coaching) which need to be completed by a Memory node and executed

    def has_coaching_pending(self) -> bool:
        return not self.coaching_pending.empty()
    
    def extract_coaching_pending_nodes(self, max_update_size : int) -> List[AgentNode]:
        """
        Get some nodes to update from coaching pending.
        
        :param max_update_size: The maximal number of nodes to extract from pending.
        :type max_update_size: int
        :return: The List of CommanderNode.
        :rtype: List[CommanderNode]
        """
        pending_env = []
        for _ in range(min(max_update_size, self.coaching_pending.qsize())):
            pending_env.append(self.coaching_pending.get())
        return pending_env

    def add_coaching_nodes(self, coaching_answers : List[FixedAnswer]):
        """
        Create node from the coaching answers and add them to the graph.
        """
        for answer in coaching_answers:
            stage_id = answer.fixed_node.get_stage_id()
            # print(f"stage {stage_id} Trajectory solved : {answer.traj_solved}")
            self.logger.info(
                "Applying coaching result for node=%d stage=%d traj_solved=%d has_proposal=%s",
                answer.fixed_node.get_id(),
                stage_id,
                answer.traj_solved,
                answer.proposed_answer is not None,
            )

            if not self._is_valid_coaching_proposal(answer.proposed_answer):
                # The coaching attempt really happened, but it did not produce a
                # reusable correction. We still count it as "completed" so the
                # stage budget can stop retrying endlessly.
                self.counter_manager.register_completed_coaching(stage_id, track_future_success=False)
                self.counter_manager.del_coaching_per_stage(stage_id, answer.traj_solved)
                self.logger.warning(
                    "Coaching returned an invalid proposal for node=%d stage=%d; skipping reinjection",
                    answer.fixed_node.get_id(),
                    stage_id,
                )
                continue
            if answer.proposed_answer is None: raise RuntimeError("Impossible fail")

            if isinstance(answer.fixed_node, AgentNode):
                # We verify if a status is specified 
                status_dict = answer.add_params.get("status_dict", None)
                
                # If true, we use the fixed node as parent
                if answer.add_params.get("use_fixed_as_parent", False):
                    if not status_dict:
                        raise RuntimeError("A use_fixed_as_parent data must have a status dict specified to build the situation")
                    old_situation = answer.fixed_node.get_situation()
                    histo = self.graph_manager._build_history(
                        old_situation.instruction.get_timestamp(),
                        old_situation.instruction, 
                        answer.fixed_node.get_data()['say'],
                        old_situation.history if old_situation.history is not None else []
                    )
                    _situ = old_situation.mix_with(
                        new_history=histo,
                        new_query=StatusReturn(status_dict)
                    )
                    s_node = CompleteSituationNode(
                        situation=_situ,
                        parent=answer.fixed_node,
                        reset_step=False,
                    )
                    s_node.step_level-=1 # As we build a child with coaching, but we do not want to increment the step level
                    answer.fixed_node.add_child(s_node)
                else:
                    #Otherwise we add the data at the same level than fixed node
                    s_node = answer.fixed_node.get_parent()

                node_id = self.graph_manager.get_new_node_id()
                
                n = AgentNode(
                    parent=s_node,
                    id=node_id,
                    think=answer.proposed_answer['think'],
                    say=answer.proposed_answer['say'],
                    action=answer.proposed_answer["action"],
                    stage_id=stage_id
                )
                
                # print("RECEPT new coaching  com nodes : ", n.get_data())
                s_node.add_child(n)
                n.mark_as_special()
                if n.is_bad():
                    self.counter_manager.register_completed_coaching(stage_id, track_future_success=False)
                    self.logger.warning(
                        "Coaching reinjection for node=%d stage=%d produced a malformed answer; keeping the node as a dead leaf",
                        answer.fixed_node.get_id(),
                        stage_id,
                    )
                else:
                    self.coaching_pending.put(n)
                    # The injected coached node is the anchor we will later look
                    # for in successful descendants to credit this coaching.
                    attempt_id = self.counter_manager.register_completed_coaching(stage_id, track_future_success=True)
                    if attempt_id is not None:
                        n.add_coaching_attempt_id(attempt_id)

                # We verify if there is a pre-build child for the node just created.
                pre_child_data = answer.add_params.get("pre_child",None)
                if pre_child_data is not None and not n.is_bad():
                    if not status_dict:
                        raise RuntimeError("A pre child data must have a status dict specified to build the situation")
                    old_situation = n.get_situation() #equal to n_situ
                    histo = self.graph_manager._build_history(
                        old_situation.instruction.get_timestamp(),
                        old_situation.instruction, 
                        answer.proposed_answer['say'],
                        old_situation.history if old_situation.history is not None else []
                    )
                    _situ = old_situation.mix_with(
                        new_history=histo,
                        new_query=StatusReturn(status_dict)
                    )
                    s_node = CompleteSituationNode(
                        situation=_situ,
                        parent=n,
                        reset_step=False,
                    )
                    n.add_alternative_child(s_node)
                    n2 = AgentNode(
                        parent=s_node,
                        id=self.graph_manager.get_new_node_id(),
                        think=pre_child_data['think'],
                        say=pre_child_data['say'],
                        action=pre_child_data["action"],
                        stage_id=stage_id
                    )
                    s_node.add_child(n2)
                    n2.mark_as_special()
                    n2.mark_as_optimal()
                    # self.coaching_pending.put(n2) To Do : stage continuation

            else:
                raise RuntimeError(f"Coaching returned an unknow type {type(answer.fixed_node)}. Want only AgentNode.")

            self.counter_manager.del_coaching_per_stage(stage_id, answer.traj_solved) # We do this after to ensure that the node is added before to pending coaching
            self.logger.info(
                "Coaching reinjection completed for node=%d stage=%d pending_coaching=%d",
                answer.fixed_node.get_id(),
                stage_id,
                self.counter_manager.get_coaching_budget(stage_id).pending,
            )


    
