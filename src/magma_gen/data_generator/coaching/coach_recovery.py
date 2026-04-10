# # SPDX-License-Identifier: BSD-2-Clause
# # Copyright (c) 2026, Loan Bernat

# from typing import Dict, List, Tuple, Union
# import json
# from concurrent.futures import Future
# import logging

# from .coach_base import SharedCoachingState
# from magma_core.protocol.payload.coaching_payload import BuildRepeatPayload, InformUserPayload
# from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
# from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
# from magma_gen.data_generator.data_graph import FixedAnswer

# from .coach_structure import CoachingRequest
# from .coach_base import BaseCoach

# class RecoveryCoaching(BaseCoach):
#     """
#     Coaching for recovery in case of planning errors.
#     For now, it's only support repeating. To do : Analysis of the errors.
#     """

#     results : List[str]

#     def __init__(self, shared_state: SharedCoachingState) -> None:
#         super().__init__(shared_state)
#         self.results = []
#         self.logger = logging.getLogger("COACHING.RECOVERY")
#         self.current_status_dict: Dict = {}

#     def _find_traj_error(self, failed_node : Union[CommanderNode, AgentNode], traj_id : List[int]) -> Tuple[int,Dict,str]:
#         cpt, good_path, status = 0, {}, ""
#         if isinstance(failed_node, AgentNode):
#             for child in failed_node.child.childs:
#                 status = child.get_situation().instruction.get_content()
#                 if child.get_data()['action'] == failed_node.get_data()['action']:
#                     cpt+=1
#                     if child.get_id() in traj_id:
#                         good_path = child.get_data()
#         elif isinstance(failed_node, CommanderNode):
#             for m in failed_node.childs:
#                 if m.child:
#                     for child in m.child.childs:
#                         status = child.get_situation().instruction.get_content()
#                         if child.get_data()['action'] == failed_node.get_data()['action']:
#                             cpt+=1
#                             if child.get_id() in traj_id:
#                                 good_path = child.get_data()
#         else:
#             raise RuntimeError("[COACHING] Unknown node type")
        
#         return cpt, good_path, status

#     def build_payload(self, request: CoachingRequest) -> bool:
#         self.historic.append(request.terminal_node.get_id())
#         try:
#             base_for_repeat, status_dict = self._build_repeat_context(request)
#         except Exception as e:
#             self.logger.warning("Recovery coaching of node %d skipped due to %s", request.terminal_node.get_id(), e)
#             self.shared_state.add_fixed_answer(FixedAnswer(request.target_node, None, traj_solved=1))
#             return False
#         self.current_status_dict = status_dict
#         payload = BuildRepeatPayload(
#             model_answer=base_for_repeat if base_for_repeat else {},
#             status_return=status_dict,
#             error_descriptions=request.error_descriptions,
#             id=request.target_node.get_id()
#         )
#         payload2 = InformUserPayload(
#             status_return=status_dict,
#             is_dual_agent=isinstance(request.target_node, CommanderNode),
#             error_descriptions=request.error_descriptions,
#             id=request.target_node.get_id()
#         )
#         self.shared_state.submit(payload, callback=self._on_repeat)
#         self.shared_state.submit(payload2, callback=self._on_repeat)
#         return True

#     def _build_repeat_context(self, request: CoachingRequest) -> Tuple[Dict, Dict]:
#         failed_node = request.target_node
#         if not isinstance(failed_node, (CommanderNode, AgentNode)):
#             raise RuntimeError("Recovery coaching expects a running node target")

#         if failed_node is request.terminal_node:
#             if request.status_dict is None:
#                 raise RuntimeError("Empty status dict while the recovery target is the last step")
#             return {}, request.status_dict

#         cpt, good_path, status = self._find_traj_error(failed_node, request.traj_id)
#         if not status:
#             raise RuntimeError("Unable to recover the status dict for the recovery target")

#         status_dict = json.loads(status)
#         if cpt == 0:
#             return {}, status_dict
#         if good_path != {}:
#             return good_path, status_dict

#         raise RuntimeError(
#             f"Skipping recovery coaching because a repeated child already exists outside the current trajectory for node {request.terminal_node.get_id()}"
#         )
    
#     def _on_repeat(self, fut : Future):
#         i, res = fut.result()
        
#         with self.thread_lock:
#             if len(self.results) >= 2:
#                 raise RuntimeError("Too many results was received")
            
#             self.results.append(res)

#             if len(self.results) < 2:
#                 return
#         request = self.shared_state.get_sended_view()
#         with self.thread_lock:
#             try:
#                 repeat, inform = json.loads(self.results[0]), json.loads(self.results[1])

#                 if not "think" in repeat or not "say" in repeat:
#                     raise TypeError("Bad repeat structure")
#                 if not "think" in inform or not "say" in inform:
#                     raise TypeError("Bad inform structure")
                
#             except Exception as e:
#                 self.logger.warning("Coaching of node %d fail due to %s", request.terminal_node.id, e)
#                 self.shared_state.force_stop_coaching()
#                 return
            
#             self.results = []

#         if not isinstance(request.target_node, (CommanderNode, AgentNode)):
#             raise RuntimeError("Bad recovery target type")

#         repeat["action"] = request.target_node.get_data()['action'].copy() #Repeating repeat the same tool call for now
#         inform['action'] = {} #Informing do not call any tool

#         to_remove : List[CoachingRequest] = []
#         waitings = self.shared_state.get_waiting_ids_view()
#         for w in waitings:
#             if w.terminal_node.get_id() == request.terminal_node.get_id():
#                 # print(f"FOUND {i} in waiting node {waiting.node.id} with {waiting.traj_id}")
#                 to_remove.append(w)

#         self.logger.info(
#             "Completed recovery coaching for target_node=%d stage=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
#             request.target_node.get_id(),
#             request.stage_id,
#             len(to_remove) + 1,
#             len(to_remove),
#             len(waitings),
#         )

#         self.shared_state.add_fixed_answer(FixedAnswer(
#                 fixed_node=request.target_node,
#                 traj_solved=len(to_remove)+1,
#                 proposed_answer=repeat,
#                 add_params={
#                     "pre_child": inform,
#                     "use_fixed_as_parent": True,
#                     "status_dict": self.current_status_dict
#                 }
#             ),
#             to_remove
#         )
#         self.current_status_dict = {}
        
#         self.historic.append(request.terminal_node.get_id())
