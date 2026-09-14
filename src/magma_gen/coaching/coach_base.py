# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Optional
import logging

from magma_gen.graph import NodeInjection, AgentNode
from magma_gen.coaching.remote import RemoteCoaching
from magma_core.protocol.payload import BasePayload
from magma_core.protocol.agent_coaching import CoachingLog
from magma_core.workers import HumanCoachingError, HumanCoachingSkip

from .coach_structure import CoachingRequest, TrajectoryStep
from .coach_shared_state import SharedCoachingState, RequestFinalization

@dataclass(frozen=True)
class CoachingBuildContext:
    goal_description: str
    tools: List[Any]
    stages_description: List[Dict[str, Any]]
    task_description: str = ""
    coaching_hint: Optional[str] = None


class BaseCoach(ABC):
    shared_state : SharedCoachingState

    logger : logging.Logger
    request: Optional[CoachingRequest]

    def __init__(
        self,
        shared_state: SharedCoachingState,
        remote: RemoteCoaching | None = None,
        coaching_resume: bool = False,
    ) -> None:
        self.shared_state = shared_state
        self.remote = remote
        self.coaching_resume = coaching_resume
        self.logger = logging.getLogger("COACHING.BASE")
        self.request = None

    @abstractmethod
    def build_payload(
        self,
        request: CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        raise NotImplementedError()

    def _set_request(self, request: CoachingRequest) -> None:
        self.request = request

    def _submit_payload(
        self,
        payload: BasePayload,
        callback: Callable[[Future], None],
    ) -> Future:
        request = self.request
        if request is not None:
            payload.log_context = f"- Request: `{request.request_id}`\n- Stage: `{request.stage_id}`"
            self.shared_state.example_registry.prepare_payload(request, payload)

        def _safe_callback(fut: Future) -> None:
            try:
                if request is not None:
                    _, output = fut.result()
                    self.shared_state.example_registry.record_turn(
                        request.request_id,
                        payload,
                        output,
                    )
                    if payload.force_save_example:
                        self.shared_state.example_registry.request_force_save(
                            request.request_id
                        )
                callback(fut)
            except Exception as exc:
                if isinstance(exc, HumanCoachingError):
                    self.shared_state.set_fatal_error(exc)
                request_id = request.request_id if request is not None else None
                if (
                    request is None
                    or not self.shared_state.has_request(request.request_id)
                ):
                    log = (
                        self.logger.info
                        if isinstance(exc, HumanCoachingSkip)
                        else self.logger.exception
                    )
                    log(
                        "Coaching callback ended after request finalization "
                        "request_id=%s payload=%s",
                        request_id,
                        payload.__class__.__name__,
                    )
                    return

                if isinstance(exc, HumanCoachingSkip):
                    self.logger.info(
                        (
                            "Human skipped coaching request_id=%d type=%s stage=%d "
                            "node=%d target=%d payload=%s reason=%s"
                        ),
                        request.request_id,
                        request.coaching_type,
                        request.stage_id,
                        request.terminal_node.get_id(),
                        request.target_node.get_id(),
                        payload.__class__.__name__,
                        exc,
                    )
                else:
                    self.logger.exception(
                        (
                            "Coaching callback failed; aborting request_id=%d type=%s "
                            "stage=%d node=%d target=%d payload=%s error=%s"
                        ),
                        request.request_id,
                        request.coaching_type,
                        request.stage_id,
                        request.terminal_node.get_id(),
                        request.target_node.get_id(),
                        payload.__class__.__name__,
                        exc,
                    )
                try:
                    self._abort_request(request)
                except Exception:
                    self.logger.exception(
                        "Failed to abort coaching request_id=%d after callback failure; discarding it",
                        request.request_id,
                    )
                    self.shared_state.discard_request(request)

        return self.shared_state.submit(payload, callback=_safe_callback)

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
            "Active environment errors (Not known by the agent):\n"
            f"{bullet_list}"
        )


    def _get_permanent_rules(
        self,
        request: CoachingRequest,
    ) -> List[str]:
        memory = request.terminal_node.get_input_situation().memory
        permanent_rules = memory.get("memory_list", [])
        if not isinstance(permanent_rules, list) or any(
            not isinstance(rule, str)
            for rule in permanent_rules
        ):
            raise TypeError("Situation memory_list must be a list of strings")
        return permanent_rules.copy()

    def _get_diagnosable_steps(self, request: CoachingRequest) -> List[TrajectoryStep]:
        return [step for step in request.steps if step.diagnosable]






    def _abort_request(
        self,
        request: CoachingRequest,
        *,
        fixed_node : Optional[AgentNode] = None,
    ) -> RequestFinalization:
        log_sink = getattr(self.shared_state.worker, "log_sink", None)
        if log_sink is not None:
            log_sink(CoachingLog(coaching_type=request.focus.value, content=(
                f"# Coaching abandoned\n\nNode: {request.target_node.id}\n"
                f"Request: {request.request_id}\nStage: {request.stage_id}\n"
                f"Type: {request.coaching_type}\nNo reinjectable correction.\n"
            )))
        outcome = self.shared_state.abort_request(
            request,
            fixed_node=request.target_node if fixed_node is None else fixed_node,
        )
        return outcome

    def _complete_request(
        self,
        request: CoachingRequest,
        *,
        fixed_node: AgentNode,
        main: Optional[NodeInjection],
        extras: Optional[List[NodeInjection]] = None,
        prune_waiting: bool = True,
    ) -> RequestFinalization:
        outcome = self.shared_state.complete_request(
            request,
            fixed_node=fixed_node,
            main=main,
            extras=extras,
            prune_waiting=prune_waiting,
        )
        return outcome
