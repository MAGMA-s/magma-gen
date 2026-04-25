# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Any, List, Optional
import json, logging
from concurrent.futures import Future

from .coach_base import SharedCoachingState
from magma_core.protocol.payload.failure_coaching import (
    FailureDiagnosticPayload,
    FailureFixPayload,
    FailureTextOnlyAnswerDiagnosticPayload,
    FailureTextOnlyAnswerFixPayload,
    FailureTextOnlyFixPayload,
    MissingActionDiagnosticPayload,
    MissingActionFixPayload,
)
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from magma_gen.data_generator.data_graph import NodeInjection, ReinjectionAnchor
from .coach_structure import CoachingRequest, RepairFocus, CoachingTerminalEvent, TrajectoryStep
from .coach_base import BaseCoach, CoachTarget, CoachingBuildContext


class FailureCoaching(BaseCoach):
    """
    Failure case coaching.
    Currently supporting text-only failures and short single-agent action
    failures.

    Allowing to propose a fixed version of the original data ensuring completion.
    """

    current_payload: Optional[Any]
    fixed_node: Optional[CoachTarget]

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.current_payload = None
        self.fixed_node = None
        self.logger = logging.getLogger("COACHING.FAILURE")

    def build_payload(
        self,
        request: CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        if request.terminal_event not in {
            CoachingTerminalEvent.FAILURE,
            CoachingTerminalEvent.NO_ACTION,
        }:
            raise RuntimeError(f"Unexpected request family {request.terminal_event} for failure coach")
        if request.focus not in {
            RepairFocus.TEXT_ONLY_REWRITE,
            RepairFocus.ANSWER_DIVERGENCE,
            RepairFocus.GENERIC_DIVERGENCE,
            RepairFocus.MISSING_ACTION_FIX,
        }:
            raise RuntimeError(f"Unexpected focus {request.focus} for failure coach")

        stage_description = self._enrich_stage_description(
            context.goal_description,
            request.error_descriptions,
        )
        self._set_request(request)

        if request.focus == RepairFocus.TEXT_ONLY_REWRITE:
            target_step = self._find_running_step(request, request.target_node.get_id())
            if target_step is None:
                raise RuntimeError("Unable to recover target step for text-only coaching")
            text_only_memory = target_step.memory
            if isinstance(request.target_node, AgentNode):
                text_only_memory = self._get_text_constraints_before_stage(
                    request.stage_id,
                    context.stages_description,
                )
            payload = FailureTextOnlyFixPayload(
                stage_description=stage_description,
                model_answer=request.target_node.get_data(),
                user_instruction=target_step.query,
                memory=text_only_memory,
                id=0,
            )
            self.fixed_node = request.target_node
            self.shared_state.submit(payload, callback=self._on_failure_correction)
            return True

        if request.focus == RepairFocus.ANSWER_DIVERGENCE:
            text_only_memory = self._get_text_constraints_before_stage(
                request.stage_id,
                context.stages_description,
            )
            diagnosable_steps = self._get_diagnosable_steps(request)
            if len(diagnosable_steps) <= 1:
                target_step = diagnosable_steps[-1]
                if not isinstance(target_step.node, AgentNode):
                    raise RuntimeError("Text-only answer correction currently supports only AgentNode targets")
                payload = FailureTextOnlyAnswerFixPayload(
                    old_messages=[],
                    stage_description=stage_description,
                    tools=context.tools,
                    original_query=request.steps[0].query,
                    current_query=target_step.query,
                    current_memory=text_only_memory,
                    model_answer=target_step.node.get_data(),
                    id=0,
                )
                self.fixed_node = target_step.node
                self.shared_state.submit(payload, callback=self._on_failure_correction)
                return True

            payload = FailureTextOnlyAnswerDiagnosticPayload(
                stage_description=stage_description,
                original_instruction=request.steps[0].query,
                original_memory=text_only_memory,
                trajectory=self._build_action_trajectory(request, include_say = True),
                tools=context.tools,
                id=0,
            )
            if self.current_payload is not None:
                raise RuntimeError("Trying to set a new payload while precedent is still active")
            self.current_payload = payload
            self.shared_state.submit(payload, callback=self._on_text_only_answer_diagnostic)
            return True

        if request.focus == RepairFocus.MISSING_ACTION_FIX:
            target_step = self._find_running_step(request, request.target_node.get_id())
            if target_step is None:
                raise RuntimeError("Unable to recover target step for missing-action coaching")
            payload = MissingActionDiagnosticPayload(
                stage_description=stage_description,
                interaction_history=self._build_stage_interaction_history(
                    request,
                    request.target_node.get_id(),
                ),
                memory=target_step.memory,
                tools=context.tools,
                model_answer=request.target_node.get_data(),
                id=0,
            )
            if self.current_payload is not None:
                raise RuntimeError("Trying to set a new payload while precedent is still active")
            self.current_payload = payload
            self.shared_state.submit(payload, callback=self._on_missing_action_diagnostic)
            return True

        if not isinstance(request.target_node, AgentNode):
            raise RuntimeError("Action-stage failure coaching currently supports only AgentNode targets")

        payload = FailureDiagnosticPayload(
            task_description=stage_description,
            original_instruction=request.steps[0].query,
            original_memory=request.steps[0].memory,
            trajectory=self._build_action_trajectory(request),
            dual_mode=False,
            id=0,
        )
        if self.current_payload is not None:
            raise RuntimeError("Trying to set a new payload while precedent is still active")
        self.current_payload = payload
        self.shared_state.submit(payload, callback=self._on_action_diagnostic)
        return True

    def _get_generic_failure_target_step(
        self,
        list_messages: List[dict],
        request: CoachingRequest,
    ) -> Optional[TrajectoryStep]:
        stage_steps = self._get_diagnosable_steps(request)

        try:
            out_dict = json.loads(list_messages[-1]["content"])
            error_step = int(out_dict["error_step"])
            step_index = error_step - 1
            if step_index < 0 or step_index >= len(stage_steps):
                raise RuntimeError("Failure diagnosis selected an out-of-range step")
            return stage_steps[step_index]
        except Exception as exc:
            self.logger.warning(
                "Failure diagnostic for node %d did not yield a valid causal step; aborting correction: %s",
                request.terminal_node.get_id(),
                exc,
            )
            return None
    
    def _on_action_diagnostic(self, fut : Future):
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a diagnostic but current payload is None")
        if self.request is None:
            raise RuntimeError("Failure diagnostic callback lost track of its request")
        request = self.request

        target_step = self._get_generic_failure_target_step(list_messages, request)
        if target_step is None:
            self._abort_request(request)
            return
        if not isinstance(target_step.node, AgentNode):
            raise RuntimeError("Generic failure correction currently supports only AgentNode targets")
        self.fixed_node = target_step.node
        payload = FailureFixPayload(
            old_messages=list_messages,
            original_query=request.steps[0].query,
            current_query=target_step.query,
            current_memory=target_step.memory,
            model_answer=target_step.node.get_data(),
            dual_mode=False,
            id=0,
        )
        self.shared_state.submit(payload, callback=self._on_failure_correction)

    def _on_text_only_answer_diagnostic(self, fut: Future):
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a text-only answer diagnostic but current payload is None")
        if self.request is None:
            raise RuntimeError("Text-only answer diagnostic callback lost track of its request")
        request = self.request

        target_step = self._get_generic_failure_target_step(list_messages, request)
        if target_step is None:
            self._abort_request(request)
            return
        if not isinstance(target_step.node, AgentNode):
            raise RuntimeError("Text-only answer correction currently supports only AgentNode targets")

        self.fixed_node = target_step.node
        payload = FailureTextOnlyAnswerFixPayload(
            old_messages=list_messages,
            stage_description=self.current_payload.description,  # type: ignore[attr-defined]
            tools=self.current_payload.tools,  # type: ignore[attr-defined]
            original_query=request.steps[0].query,
            current_query=target_step.query,
            current_memory=self.current_payload.memory_constraints,  # type: ignore[attr-defined]
            model_answer=target_step.node.get_data(),
            id=0,
        )
        self.shared_state.submit(payload, callback=self._on_failure_correction)

    def _on_missing_action_diagnostic(self, fut: Future):
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a missing-action diagnostic but current payload is None")
        if self.request is None:
            raise RuntimeError("Missing-action diagnostic callback lost track of its request")
        request = self.request
        self.fixed_node = request.target_node #type: ignore
        payload = MissingActionFixPayload(
            old_messages=list_messages,
            tools=self.current_payload.tools,  # type: ignore[attr-defined]
            attributes=request.target_node.get_situation().attributes,
            id=0,
        )
        self.shared_state.submit(payload, callback=self._on_failure_correction)
        
    
    def _on_failure_correction(self, fut : Future):
        _, out = fut.result()
        if self.request is None:
            raise RuntimeError("Failure correction callback lost track of its request")
        request = self.request
        require_action_key = request.focus in {
            RepairFocus.ANSWER_DIVERGENCE,
            RepairFocus.MISSING_ACTION_FIX,
        }
        parsed_answer = self._parse_json_answer(
            out,
            require_action_key=require_action_key,
            require_non_empty_action=request.focus == RepairFocus.MISSING_ACTION_FIX,
        )
        if parsed_answer is None:
            self.logger.warning(
                "Coaching of node %d failed because the corrected answer is invalid",
                request.terminal_node.get_id(),
            )
            self._abort_request(request, fixed_node=self.fixed_node)
            return

        fixed_node = self._require_selected_fixed_node(request, self.fixed_node)
        outcome = self._complete_request(
            request,
            fixed_node=fixed_node,
            main=NodeInjection(
                answer=parsed_answer,
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
        )
        self.logger.info(
            "Completed failure coaching for node=%d stage=%d focus=%s traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            request.stage_id,
            request.focus.value,
            outcome.traj_solved,
            outcome.pruned_waiting,
            outcome.waiting_before,
        )
