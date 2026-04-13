# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Any, List, Optional, Union
import json, logging
from concurrent.futures import Future

from .coach_base import SharedCoachingState
from magma_core.protocol.payload.failure_coaching import (
    FailureDiagnosticPayload,
    FailureFixPayload,
    FailureTextOnlyFixPayload,
    MissingActionDiagnosticPayload,
    MissingActionFixPayload,
)
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from magma_gen.data_generator.data_graph import FixedAnswer, NodeInjection, ReinjectionAnchor
from .coach_structure import CoachingRequest, RepairFocus, CoachingTerminalEvent, TrajectoryStep
from .coach_base import BaseCoach


FailureTarget = Union[AgentNode, CommanderNode]


class FailureCoaching(BaseCoach):
    """
    Failure case coaching.
    Currently supporting text-only failures and short single-agent action
    failures.

    Allowing to propose a fixed version of the original data ensuring completion.
    """

    current_payload: Optional[Any]
    fixed_node: Optional[FailureTarget]

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.current_payload = None
        self.fixed_node = None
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
        }:
            raise RuntimeError(f"Unexpected request family {request.terminal_event} for failure coach")
        if request.focus not in {
            RepairFocus.TEXT_ONLY_REWRITE,
            RepairFocus.GENERIC_DIVERGENCE,
            RepairFocus.MISSING_ACTION_FIX,
        }:
            raise RuntimeError(f"Unexpected focus {request.focus} for failure coach")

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
            text_only_memory = target_step.memory
            if isinstance(request.target_node, AgentNode):
                text_only_memory = self._get_text_constraints_before_stage(
                    request.stage_id,
                    stages_description,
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
                tools=tools,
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

        target_step = self._find_running_step(request, request.target_node.get_id())
        if target_step is None:
            raise RuntimeError("Unable to recover target step for failure coaching")

        payload = FailureDiagnosticPayload(
            task_description=stage_description,
            original_instruction=request.steps[0].query,
            original_memory=request.steps[0].memory,
            trajectory=self._build_failure_trajectory(request),
            dual_mode=False,
            id=0,
        )
        if self.current_payload is not None:
            raise RuntimeError("Trying to set a new payload while precedent is still active")
        self.current_payload = payload
        self.shared_state.submit(payload, callback=self._on_action_diagnostic)
        return True

    

    def _build_failure_trajectory(self, request: CoachingRequest) -> List[tuple[str, str, bool]]:
        trajectory: List[tuple[str, str, bool]] = []

        for step in request.steps:
            trajectory.append(("QUERY", step.query, step.in_current_stage))
            trajectory.append(("ACTION", str(step.answer["action"]), step.in_current_stage))
            if step.in_current_stage and step.memory_update is not None:
                trajectory.append(("MEMORY UPDATE", str(step.memory_update), step.in_current_stage))

        return trajectory

    def _get_generic_failure_target_step(
        self,
        list_messages: List[dict],
        request: CoachingRequest,
    ) -> TrajectoryStep:
        current_stage_steps = self._get_current_stage_steps(request)
        fallback_step = current_stage_steps[-1]

        try:
            out_dict = json.loads(list_messages[-1]["content"])
            error_step = int(out_dict["error_step"])
            step_index = error_step - 1
            if step_index < 0 or step_index >= len(current_stage_steps):
                raise RuntimeError("Failure diagnosis selected an out-of-range step")
            return current_stage_steps[step_index]
        except Exception as exc:
            self.logger.warning(
                "Failure diagnostic for node %d did not yield a valid causal step, falling back to terminal step: %s",
                request.terminal_node.get_id(),
                exc,
            )
            return fallback_step
    
    def _on_action_diagnostic(self, fut : Future):
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a diagnostic but current payload is None")
        request = self.shared_state.get_sended_view()

        target_step = self._get_generic_failure_target_step(list_messages, request)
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

    def _on_missing_action_diagnostic(self, fut: Future):
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a missing-action diagnostic but current payload is None")

        request = self.shared_state.get_sended_view()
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

            if (
                request.focus == RepairFocus.MISSING_ACTION_FIX
                and isinstance(action, dict)
                and action == {}
            ):
                raise RuntimeError("Missing-action coaching returned an empty action")
            
        except Exception as e:
            self.logger.warning("Coaching of node %d fail due to %s", request.terminal_node.id, e)
            self.current_payload = None
            self.fixed_node = None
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

        fixed_node = self._require_selected_fixed_node(request, self.fixed_node)
        self.logger.info(
            "Completed failure coaching for node=%d stage=%d focus=%s traj_solved=%d pruned_waiting=%d waiting_before=%d",
            fixed_node.get_id(),
            request.stage_id,
            request.focus.value,
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )
        self.current_payload = None
        self.fixed_node = None
        self.shared_state.add_fixed_answer(FixedAnswer(
                fixed_node=fixed_node,
                traj_solved=len(to_remove)+1, # +1 because we also remove the one we just did.
                main=NodeInjection(
                    answer={
                        "think": think,
                        "say": say,
                        "action": action,
                    },
                    anchor=ReinjectionAnchor.FIXED_NODE,
                ),
            ),
            to_remove
        )
       
        self.historic.append(request.terminal_node.get_id())
