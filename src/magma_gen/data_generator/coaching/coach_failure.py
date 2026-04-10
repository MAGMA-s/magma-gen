# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Optional
import json, logging
from concurrent.futures import Future

from .coach_base import SharedCoachingState
from magma_core.protocol.payload.coaching_payload import FixTextOnlyStage, DiagnosticFailure, FixActionStage
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode

from magma_gen.data_generator.data_graph import FixedAnswer
from .coach_structure import CoachingRequest, RepairFocus, CoachingTerminalEvent
from .coach_base import BaseCoach

class FailureCoaching(BaseCoach):
    """
    Failure case coaching.
    Currently supporting text-only failures and short single-agent action
    failures.

    Allowing to propose a fixed version of the original data ensuring completion.
    """

    current_payload : Optional[DiagnosticFailure]

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.current_payload = None
        self.logger = logging.getLogger("COACHING.FAILURE")

    def build_payload(
        self,
        request: CoachingRequest,
        goal_description: str,
        tools: List,
        stages_description: List,
    ) -> bool:
        if request.terminal_event not in {
            CoachingTerminalEvent.FAILURE,
            CoachingTerminalEvent.NO_ACTION,
            CoachingTerminalEvent.EXCEEDED,
        }:
            raise RuntimeError(f"Unexpected request family {request.terminal_event} for failure coach")

        # TODO: POst Injection - Error
        # if request.focus == RepairFocus.POST_INJECTION_RECOVERY:
        #     if recovery_helper is None:
        #         raise RuntimeError("A recovery helper is required for post-injection recovery")
        #     return recovery_helper.build_payload(request)

        stage_description = self._enrich_stage_description(
            goal_description,
            request.error_descriptions,
        )

        if request.focus == RepairFocus.TEXT_ONLY_REWRITE:
            target_step = self._find_running_step(request, request.target_node.get_id())
            if target_step is None:
                raise RuntimeError("Unable to recover target step for text-only coaching")
            payload = FixTextOnlyStage(
                stage_description=stage_description,
                model_answer=request.target_node.get_data(),
                user_instruction=target_step.query,
                memory=target_step.memory,
                id=0,
            )
            self.shared_state.submit(payload, callback=self._on_failure_correction)
            return True

        if not isinstance(request.target_node, AgentNode):
            raise RuntimeError("Action-stage failure coaching currently supports only AgentNode targets")

        target_step = self._find_running_step(request, request.target_node.get_id())
        if target_step is None:
            raise RuntimeError("Unable to recover target step for failure coaching")

        set_of_constraints = self._get_text_constraints_before_stage(request.stage_id, stages_description)
        payload = DiagnosticFailure(
            stage_description=stage_description,
            model_answer=request.target_node.get_data(),
            user_instruction=target_step.query,
            memory=set_of_constraints,
            dual_mode=False,
            tools=tools,
            attributes=request.target_node.get_situation().attributes,
            id=0,
        )
        if self.current_payload is not None:
            raise RuntimeError("Trying to set a new payload while precedent is still active")
        self.current_payload = payload
        self.shared_state.submit(payload, callback=self._on_action_diagnostic)
        return True

    def _get_text_constraints_before_stage(self, stage_id: int, stages_description: List) -> List[str]:
        # Constraints are carried by text-only stages completed before the current one.
        # We keep this legacy context because the existing failure prompts expect it.
        constraints: List[str] = []
        for idx, stage_description in enumerate(stages_description):
            if idx >= stage_id:
                break
            if stage_description.get("has_constraints", False):
                constraints.append(stage_description["instruction"])
        return constraints
    
    def _on_action_diagnostic(self, fut : Future):
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a diagnostic but current payload is None")
        # print("DIAGNOSTIC :\n", list_messages[-1]["content"])
        payload = FixActionStage(
            list_messages,
            attributes=self.current_payload.attributes,
            tools=self.current_payload.tools,
            id = 0
        )
        self.shared_state.submit(payload, callback=self._on_failure_correction)
        
    
    def _on_failure_correction(self, fut : Future):
        _, out = fut.result()
        
        request = self.shared_state.get_sended_view()

        try:
            out_dict = json.loads(out)
            think = out_dict.get("think", None)
            say = out_dict.get("say", None)
            action = out_dict.get("action",{})

            if think is None or say is None:
                raise RuntimeError("No correct dict found")
            
            if isinstance(action,List):
                action = action[0]
            
        except Exception as e:
            self.logger.warning("Coaching of node %d fail due to %s", request.terminal_node.id, e)
            self.shared_state.force_stop_coaching()
            return
            
        to_remove : List[CoachingRequest] = []
        waitings = []
        waitings = self.shared_state.get_waiting_ids_view()
        for waiting in waitings:
            if (
                waiting.terminal_node.get_id() == request.terminal_node.get_id()
                and waiting.target_node.get_id() == request.target_node.get_id()
                and waiting.focus == request.focus
                and waiting.terminal_event == request.terminal_event
            ):
                to_remove.append(waiting)

        self.logger.info(
            "Completed failure coaching for node=%d stage=%d focus=%s traj_solved=%d pruned_waiting=%d waiting_before=%d",
            request.target_node.get_id(),
            request.stage_id,
            request.focus.value,
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )
        self.current_payload = None
        self.shared_state.add_fixed_answer(FixedAnswer(
                fixed_node=request.target_node,
                proposed_answer={
                    "think":think,
                    "say" : say,
                    "action" : action
                },
                traj_solved=len(to_remove)+1 # +1 because we also remove the one we just did.
            ),
            to_remove
        )
       
        self.historic.append(request.terminal_node.get_id())
