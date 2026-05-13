# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Dict, Optional, Union
from queue import Queue
from concurrent.futures import Future
from dataclasses import dataclass
import threading

from magma_gen.data_generator.coaching.coaching import CoachingManager
from magma_gen.data_generator.managers.counter import BaseCounterManager
from magma_gen.data_generator.managers.generic_graph import BaseGraphManager
from magma_gen.data_generator.data_graph import FixedAnswer
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode, MemorizerNode, CompleteSituationNode
from ..generic_end import BaseNodeEndManager

from magma_core.base.data_structures import StatusReturn
from magma_core.protocol.payload.coaching_payload import CleanMemoryPayload
from magma_core.workers import LMWorker, LMWorkerPool
from magma_core.utils.text_utils import transform_memorizer_output_to_json

@dataclass
class PendingMemory:
    node : CommanderNode
    status_dict : Dict
    child_data : Dict

class DualNodeEndManager(BaseNodeEndManager):

    coaching_pending : Queue[CommanderNode] = Queue() # Stock Commander node (from coaching) which need to be completed by a Memory node and executed
    
    memory_pending : Dict[int, PendingMemory] # A dict containing commander node to which we are generating a memory update using Coach directly (either cleaning stage or correction)
    mem_lock = threading.Lock()

    def __init__(self, graph_manager: BaseGraphManager, coaching_manager: Optional[CoachingManager], ollama_worker: Union[LMWorker, LMWorkerPool], counter_manager: BaseCounterManager) -> None:
        super().__init__(graph_manager, coaching_manager, ollama_worker, counter_manager)
        self.memory_pending = {}

    def has_coaching_pending(self) -> bool:
        with self.mem_lock:
            return not self.coaching_pending.empty() or len(self.memory_pending) > 0

    def format_debug_snapshot(self) -> str:
        with self.mem_lock:
            memory_pending = sorted(self.memory_pending.keys())
        return (
            f"end_coaching_pending={self.coaching_pending.qsize()} "
            f"end_memory_pending={memory_pending or '-'}"
        )
    
    def extract_coaching_pending_nodes(self, max_update_size : int) -> List[CommanderNode]:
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
        raise NotImplementedError()
        for answer in coaching_answers:
            stage_id = answer.fixed_node.get_stage_id()
            self.logger.info(
                "Applying coaching result for node=%d stage=%d traj_solved=%d has_proposal=%s",
                answer.fixed_node.get_id(),
                stage_id,
                answer.traj_solved,
                answer.proposed_answer is not None,
            )

            if not self._is_valid_coaching_proposal(answer.proposed_answer):
                self.counter_manager.register_completed_coaching(stage_id, track_future_success=False)
                self.counter_manager.del_coaching_per_stage(stage_id, answer.traj_solved)
                self.logger.warning(
                    "Coaching returned an invalid proposal for node=%d stage=%d; skipping reinjection",
                    answer.fixed_node.get_id(),
                    stage_id,
                )
                continue
            if answer.proposed_answer is None:
                raise RuntimeError("Impossible fail")

            if isinstance(answer.fixed_node, CommanderNode):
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
                        answer.fixed_node.get_data()['action'],
                        old_situation.history if old_situation.history is not None else []
                    )

                    _situ = old_situation.mix_with(
                        new_history=histo,
                        new_query=StatusReturn(status_dict),
                    )
                    # act = answer.fixed_node.get_data()['action']
                    # act_name = act.get("name",None)
                    # if act_name is None:
                    #     act_name = act
                    if len(answer.fixed_node.childs) == 0:
                        link_memory_node = MemorizerNode(
                            parent = answer.fixed_node,
                            output={}
                        )
                        answer.fixed_node.add_child(link_memory_node)
                    
                    s_node = CompleteSituationNode(
                        situation=_situ,
                        parent=answer.fixed_node.childs[0],
                        reset_step=False,
                    )
                    s_node.step_level-=1 # As we build a child with coaching, but we do not want to increment the step level
                    answer.fixed_node.childs[0].add_child(s_node)
                else:
                    #Otherwise we add the data at the same level than fixed node
                    s_node = answer.fixed_node.get_parent()

                node_id = self.graph_manager.get_new_node_id()
                
                n = CommanderNode(
                    parent=s_node,
                    id=node_id,
                    think=answer.proposed_answer['think'],
                    say=answer.proposed_answer['say'],
                    action=answer.proposed_answer["action"],
                    stage_id=stage_id
                )
                # print(f"RECEPT new coaching node {node_id} from {answer.fixed_node.id} at stage {stage_id} - removing {answer.traj_solved}")
                s_node.add_child(n)
                n.mark_as_special()
                if n.is_bad():
                    self.counter_manager.register_completed_coaching(stage_id, track_future_success=False)
                    self.logger.warning(
                        "Coaching reinjection for node=%d stage=%d produced a malformed commander answer; keeping the node as a dead leaf",
                        answer.fixed_node.get_id(),
                        stage_id,
                    )
                else:
                    # The new commander node is the concrete output of the coaching
                    # attempt, so we tag it to attribute later successful
                    # descendants back to this exact attempt.
                    attempt_id = self.counter_manager.register_completed_coaching(stage_id, track_future_success=True)
                    if attempt_id is not None:
                        n.add_coaching_attempt_id(attempt_id)
                    self.coaching_pending.put(n)

                pre_child_data = answer.add_params.get("pre_child",None)
                if pre_child_data is not None and not n.is_bad():
                    if not status_dict:
                        raise RuntimeError("A pre child data must have a status dict specified to build the situation")
                    old_situation = n.get_situation() #equal to n_situ
                    with self.mem_lock:
                        self.memory_pending[answer.fixed_node.id] = PendingMemory(
                            n,
                            status_dict,
                            pre_child_data
                        )
                    payload = CleanMemoryPayload(
                        memory=old_situation.memory,
                        preserved_indices=old_situation.preserved_memory_indices,
                        id=answer.fixed_node.id,
                        list_constraints=None
                    )
                    self.worker.submit(payload, callback=self._generate_memory)

            elif isinstance(answer.fixed_node, MemorizerNode):
                c_node = answer.fixed_node.get_parent()
                m = MemorizerNode(c_node,answer.proposed_answer)
                m.mark_as_coached()
                # Memory-only coaching reuses the same commander node, so the
                # new memorizer node becomes the anchor we inspect later when a
                # descendant trajectory eventually succeeds.
                attempt_id = self.counter_manager.register_completed_coaching(stage_id, track_future_success=True)
                if attempt_id is not None:
                    m.add_coaching_attempt_id(attempt_id)
                c_node.add_child(m)
                child_situ = answer.fixed_node.child
                if child_situ is not None:
                    # if c_node.stage_end != 0: - Je ne me souviens plus de ça
                        self.graph_manager.create_situation_node(
                            situation=c_node.get_situation(),
                            parent_node=c_node,
                            override_instruction=child_situ.get_situation().instruction,
                            reset_step=False
                        )
                # print("RECEPT new coaching  memo nodes : ", m.get_data())
            else:
                raise RuntimeError(f"Coaching returned a type {type(answer.fixed_node)} which is not a Commander or a Memorizer")
            self.logger.info("Node %d have been coached for stage %d", answer.fixed_node.get_id(), stage_id)
            try:
                self.counter_manager.del_coaching_per_stage(stage_id, answer.traj_solved) # We do this after to ensure that the node is added before to pending coaching
                self.logger.info(
                    "Coaching reinjection completed for node=%d stage=%d pending_coaching=%d",
                    answer.fixed_node.get_id(),
                    stage_id,
                    self.counter_manager.get_coaching_budget(stage_id).pending,
                )
            except:
                self.logger.error("Error in stage counting for coaching. Deactivating coaching")
                self.counter_manager.empty_all_coaching()
                self.coaching_manager.active = False #type: ignore
                self.deactivate_coaching = True


    def _generate_memory(self, fut : Future):
        raise NotImplementedError()
        i, result = fut.result()

        try:
            with self.mem_lock:
                pending = self.memory_pending.pop(i)
            output = transform_memorizer_output_to_json(result)
        except:
            self.logger.info("Failed to compute a valid memory output for %d", i)
            return

        old_situation = pending.node.get_situation()
        histo = self.graph_manager._build_history(
            old_situation.instruction.get_timestamp(),
            old_situation.instruction, 
            pending.node.get_data()['say'],
            pending.node.get_data()['action'],
            old_situation.history if old_situation.history is not None else []
        )

        ac = pending.node.get_data()['action']
        name = ac.get("name", None)
        if name is None:
            if len(ac) > 1:
                raise NotImplementedError("Impossible to extract the name because it's not implemented yet for multiple tool call")
            else:
                name = next(iter(ac.values()))['name']

        memo = old_situation.memory.copy()
        memo.append(f"Failure while doing {name}. I am retrying")
        _situ = old_situation.mix_with(
            new_history=histo,
            new_query=StatusReturn(pending.status_dict),
            new_memory=memo
        )
        
        link_memory_node = MemorizerNode(
            parent = pending.node,
            output={'add':f"Failure while doing {name}. I am retrying"}
        )
        link_memory_node.mark_as_coached()

        s_node = CompleteSituationNode(
            situation=_situ,
            parent=link_memory_node,
            reset_step=False,
        )
        link_memory_node.add_child(s_node)
        
        n2 = CommanderNode(
            parent=s_node,
            id=self.graph_manager.get_new_node_id(),
            think=pending.child_data['think'],
            say=pending.child_data['say'],
            action=pending.child_data["action"],
            stage_id=pending.node.get_stage_id()
        )
        s_node.add_child(n2)
        last_memory = MemorizerNode(
            n2,
            output
        )
        last_memory.mark_as_coached()
        n2.add_child(last_memory)

        s_node.add_child(n2)
        n2.mark_as_special()
        n2.mark_as_optimal()
