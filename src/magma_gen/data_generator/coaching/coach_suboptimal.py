# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Optional, Union
from concurrent.futures import Future
from .coach_base import SharedCoachingState
from magma_core.utils.text_utils import extract_json_from_answer
import json, logging

from magma_core.protocol.payload.sub_optimal_coaching import (
    SubOptimalDiagnosticPayload,
    SubOptimalFixPayload,
)
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode, MemorizerNode
from magma_gen.data_generator.data_graph import FixedAnswer, NodeInjection, ReinjectionAnchor

from .coach_structure import CoachingRequest, CoachingTerminalEvent, RepairFocus

from .coach_base import BaseCoach

class SuboptimalCoaching(BaseCoach):

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.logger = logging.getLogger("COACHING.SUBOPTIMAL")
        self.current_request_node_id: Optional[int] = None
        self.fixed_node: Optional[Union[AgentNode, CommanderNode, MemorizerNode]] = None

    def build_payload(self, request : CoachingRequest, task_description : str) -> bool:
        if request.terminal_event != CoachingTerminalEvent.FINISH_SUBOPTIMAL:
            raise RuntimeError(f"Unexpected request family {request.terminal_event} for suboptimal coach")
        if request.focus != RepairFocus.GENERIC_DIVERGENCE:
            raise RuntimeError(f"Unexpected focus {request.focus} for suboptimal coach")

        enriched_task_description = self._enrich_stage_description(
            task_description,
            request.error_descriptions,
        )

        payload = SubOptimalDiagnosticPayload(
            task_description=enriched_task_description,
            stage_instruction=request.steps[0].query,
            stage_memory=request.steps[0].memory,
            trajectory=self._format_trajectory(request),
            dual_mode=isinstance(request.terminal_node, CommanderNode),
            id=0
        )

        self.current_request_node_id = request.terminal_node.get_id()
        self.shared_state.submit(payload, callback=self._on_task_diagnostic)
        return True

    def _format_trajectory(self, request: CoachingRequest) -> List[tuple[str, str, bool]]:
        trajectory: List[tuple[str, str, bool]] = []

        for step in request.steps:
            trajectory.append(("QUERY", step.query, step.in_current_stage))
            trajectory.append(("ACTION", str(step.answer['action']), step.in_current_stage))
            if step.in_current_stage and step.memory_update is not None:
                trajectory.append(("MEMORY UPDATE", str(step.memory_update), step.in_current_stage))

        return trajectory
    
    def _on_task_diagnostic(self, fut : Future):
        i, list_messages = fut.result()
        request = self.shared_state.get_sended_view()
        if request.terminal_event != CoachingTerminalEvent.FINISH_SUBOPTIMAL:
            raise RuntimeError("A bad coaching request reached the suboptimal coach")
        try:
            out_dict = json.loads(list_messages[-1]['content'])

            error_type = out_dict.get("error_type", None)
            error_step = out_dict.get("error_step", None)

            if error_step is None:
                # error voir ce qu'on fait ici
                raise RuntimeError("NO CORRECT DICT FOUND")
            
            if error_type is None and isinstance(request.terminal_node, CommanderNode):
                raise RuntimeError("NO CORRECT DICT FOUND")

            current_stage_steps = self._get_current_stage_steps(request)
            step_index = int(error_step) - 1
            if step_index < 0 or step_index >= len(current_stage_steps):
                raise RuntimeError("STEP TOO HIGH")

            target_step = current_stage_steps[step_index]
            if isinstance(request.terminal_node, AgentNode):
                if error_type == "MEMORY":
                    raise RuntimeError("Trying to optimize memory in a Single Agent Node")
                node = target_step.node
                situation_mem = str(request.steps[0].memory)
            else:
                if error_type == "MEMORY":
                    if step_index + 1 >= len(current_stage_steps):
                        raise RuntimeError("No memorizer node available for the selected step")
                    memorizer_node = current_stage_steps[step_index + 1].node.get_parent().get_parent() #type: ignore
                    if not isinstance(memorizer_node, MemorizerNode):
                        raise RuntimeError("Unable to recover memorizer node for suboptimal correction")
                    node = memorizer_node
                else:
                    node = target_step.node

                if not isinstance(node, (CommanderNode, MemorizerNode)):
                    raise RuntimeError("Unexpected target node for dual-agent suboptimal coaching")
                situation_mem = node.get_situation().memory_to_memorizer_format()
        except Exception as e:
            self.logger.warning("Coaching of node %d fail due to %s", request.terminal_node.id, e)
            self.fixed_node = None
            self.shared_state.add_fixed_answer(FixedAnswer(request.target_node, traj_solved=1))
            return

        payload = SubOptimalFixPayload(
            old_messages=list_messages,
            original_query=request.steps[0].query,
            current_memory=situation_mem,
            current_query=node.get_situation().instruction.content,
            model_answer=json.dumps(node.get_data()),
            id=node.get_id(),
        )
        self.fixed_node = node
        self.shared_state.submit(payload, callback=self._on_correction)

    
    def _on_correction(self, fut : Future):
        i, result = fut.result()
        request = self.shared_state.get_sended_view()

        try:
            new_answer = extract_json_from_answer(result, "CORRECTED_ANSWER")
        except:
            self.shared_state.force_stop_coaching()
            self.logger.warning("Coaching of node %d fail : Failed to find the json answer in coaching proposal", self.fixed_node.get_id())
            return 
        
        # print(coaching_trajectory.node.id, " -> CORRECTION")
        
        to_remove : List[CoachingRequest] = []
        waitings = self.shared_state.get_waiting_ids_view()
        for w in waitings:
            if (
                self.current_request_node_id is not None
                and w.terminal_node.get_id() == self.current_request_node_id
                and w.target_node.get_id() == request.target_node.get_id()
                and w.focus == request.focus
                and w.terminal_event == request.terminal_event
            ):
                to_remove.append(w)

        fixed_node = self._require_selected_fixed_node(request, self.fixed_node)
        self.logger.info(
            "Completed suboptimal coaching for fixed_node=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )
        self.fixed_node = None

        self.shared_state.add_fixed_answer(FixedAnswer(
                fixed_node=fixed_node,
                traj_solved=len(to_remove)+1, # +1 because we also remove the one we just did.
                main=NodeInjection(
                    answer=new_answer,
                    anchor=ReinjectionAnchor.FIXED_NODE,
                ),
            ),
            to_remove
        )

        waitings = self.shared_state.get_waiting_ids_view()
        
        if self.current_request_node_id is not None:
            self.historic.append(self.current_request_node_id)
