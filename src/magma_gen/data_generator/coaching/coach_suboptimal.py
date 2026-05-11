# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Optional
from concurrent.futures import Future
from .coach_base import SharedCoachingState
from magma_core.utils.text_utils import extract_json_from_answer
import json, logging

from magma_core.protocol.payload.sub_optimal_coaching import (
    SubOptimalDiagnosticPayload,
    SubOptimalFixPayload,
)
from magma_core.protocol.payload.coaching_common import format_memory
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph import NodeInjection, ReinjectionAnchor

from .coach_structure import CoachingRequest, CoachingTerminalEvent, RepairFocus

from .coach_base import BaseCoach, CoachTarget, CoachingBuildContext

class SuboptimalCoaching(BaseCoach):

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.logger = logging.getLogger("COACHING.SUBOPTIMAL")
        self.fixed_node: Optional[CoachTarget] = None
        self.current_memory: Optional[List[str]] = None

    def build_payload(
        self,
        request : CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        if request.terminal_event != CoachingTerminalEvent.FINISH_SUBOPTIMAL:
            raise RuntimeError(f"Unexpected request family {request.terminal_event} for suboptimal coach")
        if request.focus != RepairFocus.GENERIC_DIVERGENCE:
            raise RuntimeError(f"Unexpected focus {request.focus} for suboptimal coach")

        description = self._enrich_stage_description(
            context.goal_description,
            request.error_descriptions,
        )
        payload_memory = self._get_payload_memory(request, context)
        self.current_memory = payload_memory

        payload = SubOptimalDiagnosticPayload(
            task_description=description,
            stage_instruction=request.steps[0].query,
            stage_memory=payload_memory,
            trajectory=self._build_action_trajectory(request),
            dual_mode=isinstance(request.terminal_node, CommanderNode),
            id=0
        )

        self._set_request(request)
        self._submit_payload(payload, callback=self._on_task_diagnostic)
        return True
    
    def _on_task_diagnostic(self, fut : Future):
        i, list_messages = fut.result()
        if self.request is None:
            raise RuntimeError("Suboptimal diagnostic callback lost track of its request")
        request = self.request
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

            stage_steps = self._get_diagnosable_steps(request)
            step_index = int(error_step) - 1
            if step_index < 0 or step_index >= len(stage_steps):
                raise RuntimeError("STEP TOO HIGH")

            target_step = stage_steps[step_index]
            if isinstance(request.terminal_node, AgentNode):
                if error_type == "MEMORY":
                    raise RuntimeError("Trying to optimize memory in a Single Agent Node")
                node = target_step.node
                situation_mem = format_memory(self.current_memory or [])
            else:
                raise NotImplementedError("Dual AGent is not supported anymore for CORL")
                # if error_type == "MEMORY":
                #     if step_index + 1 >= len(stage_steps):
                #         raise RuntimeError("No memorizer node available for the selected step")
                #     memorizer_node = current_stage_steps[step_index + 1].node.get_parent().get_parent() #type: ignore
                #     if not isinstance(memorizer_node, MemorizerNode):
                #         raise RuntimeError("Unable to recover memorizer node for suboptimal correction")
                #     node = memorizer_node
                # else:
                #     node = target_step.node

                # if not isinstance(node, (CommanderNode, MemorizerNode)):
                #     raise RuntimeError("Unexpected target node for dual-agent suboptimal coaching")
                # situation_mem = node.get_situation().memory_to_memorizer_format()
        except Exception as e:
            self.logger.warning("Coaching of node %d fail due to %s", request.terminal_node.id, e)
            self.fixed_node = None
            self.request = None
            self._abort_request(request)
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
        self._submit_payload(payload, callback=self._on_correction)

    
    def _on_correction(self, fut : Future):
        i, result = fut.result()
        if self.request is None:
            raise RuntimeError("Suboptimal correction callback lost track of its request")
        request = self.request

        try:
            new_answer = extract_json_from_answer(result, "CORRECTED_ANSWER")
        except:
            selected_fixed_node = self.fixed_node
            self.fixed_node = None
            self.request = None
            self._abort_request(request, fixed_node=selected_fixed_node)
            target_node_id = (
                request.target_node.get_id()
                if selected_fixed_node is None
                else selected_fixed_node.get_id()
            )
            self.logger.warning(
                "Coaching of node %d fail : Failed to find the json answer in coaching proposal",
                target_node_id,
            )
            return 
        
        fixed_node = self._require_selected_fixed_node(request, self.fixed_node)
        outcome = self._complete_request(
            request,
            fixed_node=fixed_node,
            main=NodeInjection(
                answer=new_answer,
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
        )
        self.logger.info(
            "Completed suboptimal coaching for fixed_node=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            outcome.traj_solved,
            outcome.pruned_waiting,
            outcome.waiting_before,
        )
        self.fixed_node = None
        self.request = None
