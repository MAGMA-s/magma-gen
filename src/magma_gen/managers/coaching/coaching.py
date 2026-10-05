# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations

from magma_core.configs import CoachingExamplesConfig
from magma_core.workers import PayloadWorker
from magma_gen.graph import FixedAnswer, AgentNode, StageEndStatus, NodeInjection, ReinjectionAnchor
from magma_core.protocol.agent import AgentDecision
from magma_gen.managers.counter import BaseCounterManager
from magma_gen.coaching.remote import RemoteCoaching

from magma_gen.coaching.coach_diagnosis import DiagnosisCoaching
from magma_gen.coaching.coach_format import FormatCoaching
from magma_gen.coaching.coach_text_only import TextOnlyCoaching
from magma_gen.coaching.coach_suboptimal import SuboptimalDiagnosisCoaching
from magma_gen.coaching.coach_base import BaseCoach, CoachingBuildContext, SharedCoachingState
from magma_gen.coaching.coach_structure import (
    CoachingRequest, CoachingTerminalEvent,
    RepairFocus
)
from magma_gen.coaching.examples import CoachingExampleRegistry
from .router import CoachingRouter

from typing import TYPE_CHECKING, Dict, List, Optional
import threading, logging


COACH_REGISTRY: Dict[str, type[BaseCoach]] = {
    RepairFocus.DIAGNOSIS.value: DiagnosisCoaching,
    RepairFocus.SUBOPTIMAL_DIAGNOSIS.value: SuboptimalDiagnosisCoaching,
    RepairFocus.FORMAT_FIX.value: FormatCoaching,
    RepairFocus.TEXT_ONLY_REWRITE.value: TextOnlyCoaching,
}


def _resolve_parallel_capacity(worker: object) -> int:
    if worker is None:
        return 1
    get_capacity = getattr(worker, "get_capacity", None)
    if callable(get_capacity):
        return max(1, int(get_capacity()))
    return 1


class CoachingManager():

    shared_state : SharedCoachingState

    _current_task_description : Dict
    _tools : List
    router: CoachingRouter
    remote: RemoteCoaching | None
    coaching_resume: bool
    active : bool

    def __init__(
        self,
        ollama_worker: PayloadWorker,
        remote: RemoteCoaching | None = None,
        coaching_resume: bool = False,
        examples_config: Optional[CoachingExamplesConfig] = None,
        agent_type: str = "remote",
    ) -> None:
        example_registry = CoachingExampleRegistry(
            examples_config or CoachingExamplesConfig(),
            agent_type=agent_type,
        )
        self.shared_state = SharedCoachingState(
            ollama_worker,
            example_registry=example_registry,
        )
        self.remote = remote
        self.coaching_resume = coaching_resume
        self.router = CoachingRouter()
        self.reset()
        self.logger = logging.getLogger("COACHING")
        self.max_parallel_requests = _resolve_parallel_capacity(ollama_worker)

        self.thread_running = False
        self._thread_started = False
        self.thread = threading.Thread(target=self._periodic_coaching, daemon=True)
        self.thread_exception = None
        self.exception_lock = threading.Lock()

    @property
    def example_registry(self) -> CoachingExampleRegistry:
        return self.shared_state.example_registry

    def reset(self):
        self.active = True

    def set_descriptions(
        self,
        desc: Dict,
        tools: List,
        *,
        scenario_id: str = "unknown",
    ) -> None:
        self._current_task_description = desc
        self._tools = tools
        self.router.set_descriptions(desc)
        stages_description = desc.get("stages_description", [])
        stage_names = [
            stage.get("stage_name", f"Stage{stage_id}")
            for stage_id, stage in enumerate(stages_description)
        ]
        self.example_registry.configure_scenario(scenario_id, stage_names)

    def register_optimal_trajectory(self, terminal_node: AgentNode) -> None:
        """Persist the first fully optimal linked trajectory for this stage."""
        if (
            not self.example_registry.config.register_successful
            or terminal_node.stage_end != StageEndStatus.OPTIMAL
        ):
            return
        steps = self.router.extract_steps(terminal_node)
        if steps is None or len(steps) == 0:
            return

        for step in steps:
            boundary_node = step.node
            if boundary_node.is_internal_execution():
                boundary_node = boundary_node.get_last_agent_parent()
                if boundary_node is None:
                    return
            if boundary_node.stage_end not in {
                StageEndStatus.ONGOING,
                StageEndStatus.OPTIMAL,
            }:
                self.logger.info(
                    (
                        "Skipping optimal example for node=%d because linked "
                        "trajectory node=%d ended as %s"
                    ),
                    terminal_node.get_id(),
                    boundary_node.get_id(),
                    boundary_node.stage_end.name,
                )
                return

        stage_id = terminal_node.get_stage_id()
        stage_description = self._current_task_description["stages_description"][stage_id]
        request_type = stage_description.get("request_type", "unknown")
        if not isinstance(request_type, str) or not request_type.strip():
            request_type = "unknown"
        self.example_registry.register_optimal_trajectory(
            stage_id,
            request_type,
            [step.to_diagnose_format() for step in steps],
        )

    def submit_manual_intervention(
        self,
        node: AgentNode,
        decision: AgentDecision,
        reason: str,
        expected_decision: str,
        command_id: str,
        counter_manager: BaseCounterManager,
    ) -> int:
        """Publish a supplied correction immediately, using normal success tracking."""
        if node.is_bad() or node.is_internal_execution() or not node.execution_finished:
            raise ValueError("Select an executed agent decision")
        if node.step_summary is None:
            raise ValueError("The decision has no execution summary")
        if (bool(decision.say.strip()) == bool(decision.tool_calls)
                or (decision.say and decision.tool_calls)):
            raise ValueError("Supply either a nonempty say or tool calls")
        if not reason.strip() or not expected_decision.strip():
            raise ValueError("Reason and expected decision are required")
        steps = self.router.extract_steps(node)
        if not steps:
            raise ValueError("The decision has no available diagnostic trajectory")
        diagnosable = [step for step in steps if step.diagnosable]
        decision_index = next((index for index, step in enumerate(diagnosable, 1)
                               if step.node is node), None)
        if decision_index is None:
            raise ValueError("The selected decision is not diagnosable")
        stage_id = node.get_stage_id()
        stage = self._current_task_description["stages_description"][stage_id]
        diagnosis = {"decision_index": decision_index, "reason": reason.strip(),
                     "expected_decision": expected_decision.strip()}
        request = CoachingRequest(
            focus=RepairFocus.DIAGNOSIS, terminal_event=CoachingTerminalEvent.FAILURE,
            terminal_node=node, target_node=node, stage_id=stage_id,
            request_type=stage.get("request_type") or "unknown",
            traj_id=[step.node.id for step in steps if step.in_current_stage],
            steps=steps, status_dict=None,
            source_metadata={"origin": "human", "command_id": command_id, "diagnosis": diagnosis},
        )
        reserved = False
        try:
            self.example_registry.prepare_request(request, stage["goal_description"])
            self.example_registry.record_diagnosis(request.request_id, diagnosis)
            injection = NodeInjection(
                extra_keys={"kind": "replace_decision", "decision": decision.model_dump(mode="json")},
                anchor=ReinjectionAnchor.FIXED_NODE,
            )
            counter_manager.count_coaching_per_stage(stage_id)
            reserved = True
            self.shared_state.complete_request(request, fixed_node=node, main=injection, prune_waiting=True)
        except Exception:
            self.example_registry.discard_request(request.request_id)
            if reserved:
                counter_manager.del_coaching_per_stage(stage_id, 1)
            raise
        self.logger.info("Manual intervention command=%s request=%d node=%d", command_id, request.request_id, node.id)
        return request.request_id

    def dispatch_request(self, request: CoachingRequest) -> bool:
        try:
            coach_cls = COACH_REGISTRY[request.focus.value]
            coach_session = coach_cls(self.shared_state, self.remote, self.coaching_resume)

            # Building context
            stages_description = self._current_task_description["stages_description"]
            goal_description = stages_description[request.stage_id].get("goal_description")
            
            if stages_description is None or goal_description is None:
                raise RuntimeError("Error accessing stages / task data from coaching Manager")

            context = CoachingBuildContext(
                task_description=self._current_task_description.get("task_description", ""),
                goal_description=goal_description,
                tools=self._tools,
                stages_description=stages_description,
                coaching_hint=self._current_task_description.get("coaching_hint"),
            )

            payload_built = coach_session.build_payload(
                request,
                context,
            )
            if not payload_built:
                self.logger.warning(
                    (
                        "Coaching request produced no payload request_id=%d type=%s "
                        "stage=%d node=%d target=%d; completing without reinjection"
                    ),
                    request.request_id,
                    request.coaching_type,
                    request.stage_id,
                    request.terminal_node.get_id(),
                    request.target_node.get_id(),
                )
                self.shared_state.abort_request(request, fixed_node=request.target_node)
                return False
            
        except Exception as exc:
            self.logger.exception(
                (
                    "Coaching dispatch failed; completing without reinjection "
                    "request_id=%d type=%s stage=%d node=%d target=%d error=%s"
                ),
                request.request_id,
                request.coaching_type,
                request.stage_id,
                request.terminal_node.get_id(),
                request.target_node.get_id(),
                exc,
            )
            try:
                self.shared_state.abort_request(request, fixed_node=request.target_node)
            except Exception:
                self.logger.exception(
                    "Failed to abort coaching request_id=%d after dispatch failure; discarding it",
                    request.request_id,
                )
                self.shared_state.discard_request(request)
            return False

        return True

    def _wait_for_next_request(self) -> Optional[CoachingRequest]:
        with self.shared_state.dispatch_condition:
            while self.thread_running:
                if self.shared_state.fatal_error is not None:
                    raise self.shared_state.fatal_error
                if self.active:
                    request = self.shared_state.get_waiting_request(
                        self.max_parallel_requests
                    )
                    if request is not None:
                        return request
                self.shared_state.dispatch_condition.wait()
        return None

    def _periodic_coaching(self):
        self.thread_running = True
        try:
            while self.thread_running:
                request = self._wait_for_next_request()
                if request is None:
                    break

                self.logger.info(
                    "Start coaching type=%s request_id=%d node=%d target=%d stage=%d traj=%s",
                    request.coaching_type,
                    request.request_id,
                    request.terminal_node.get_id(),
                    request.target_node.get_id(),
                    request.stage_id,
                    request.traj_id
                )
                self.dispatch_request(request)
        except Exception as e:
            with self.exception_lock:
                self.thread_exception = e
        
        self.thread_running = False

    def _ensure_scheduling_thread_started(self) -> None:
        if self.thread_exception is not None:
            raise self.thread_exception
        if self.thread_running or self._thread_started:
            return
        self.thread.start()
        self._thread_started = True


    def enqueue_terminal_node(
        self,
        terminal_node: AgentNode,
        terminal_event: CoachingTerminalEvent,
        error_descriptions: List[str],
        status_dict: Optional[Dict] = None,
    ) -> int:
        try:
            requests = self.router.build_requests(
                terminal_node,
                terminal_event,
                status_dict=status_dict,
                error_descriptions=error_descriptions,
            )
        except Exception as exc:
            self.logger.exception(
                (
                    "Failed to build coaching request for node=%d stage=%d event=%s; "
                    "skipping coaching error=%s"
                ),
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
                terminal_event.value,
                exc,
            )
            return 0
        if len(requests) == 0:
            self.logger.info(
                "No coaching request queued for node=%d stage=%d because no eligible request was produced for %s",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
                terminal_event.value
            )
            return 0
        return self._add_requests(requests)

    def enqueue_format_node(
        self,
        terminal_node: AgentNode,
    ) -> int:
        try:
            requests = self.router.build_format_requests(terminal_node)
        except Exception as exc:
            self.logger.exception(
                (
                    "Failed to build format coaching request for node=%d stage=%d; "
                    "skipping coaching error=%s"
                ),
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
                exc,
            )
            return 0
        if len(requests) == 0:
            self.logger.info(
                "No format coaching request queued for node=%d stage=%d because no eligible request was produced",
                terminal_node.get_id(),
                terminal_node.get_stage_id(),
            )
            return 0
        return self._add_requests(requests)

    def _add_requests(self, requests: List[CoachingRequest]) -> int:
        remote = self.remote
        kinds = remote.kinds if remote is not None else set()
        requests = [request for request in requests if (
            (request.focus == RepairFocus.TEXT_ONLY_REWRITE and self.coaching_resume)
            or (request.focus == RepairFocus.DIAGNOSIS and "failure" in kinds)
            or (request.focus == RepairFocus.SUBOPTIMAL_DIAGNOSIS and "suboptimal" in kinds)
            or (request.focus == RepairFocus.FORMAT_FIX and "format" in kinds)
        )]
        if not requests:
            return 0
        for request in requests:
            self.shared_state.add_novel_trajectory(request)
        waiting_count, running_count, _ = self.shared_state.get_pending_summary()
        for idx, request in enumerate(requests, start=1):
            self.logger.info(
                "Queued coaching %d/%d type=%s request_id=%d node=%d target=%d stage=%d waiting=%d running=%d/%d",
                idx,
                len(requests),
                request.coaching_type,
                request.request_id,
                request.terminal_node.get_id(),
                request.target_node.get_id(),
                request.stage_id,
                waiting_count,
                running_count,
                self.max_parallel_requests,
            )
        self._ensure_scheduling_thread_started()

        return len(requests)

    def is_coaching(self) -> bool:
        """
        Return True if a coaching is still in generation.
        """
        return self.shared_state.keep_alive()

    def raise_if_failed(self) -> None:
        if self.thread_exception is not None:
            raise self.thread_exception
        self.shared_state.raise_if_failed()

    def format_debug_snapshot(self) -> str:
        return self.shared_state.format_debug_snapshot()

    def get_recent_coaching(self) -> List[FixedAnswer]:
        """
        Return a list of recent fixed nodes
        """
        answers = self.shared_state.get_waiting_answer()
        if answers:
            waiting_count, running_count, _ = self.shared_state.get_pending_summary()
            self.logger.info(
                "Retrieved %d completed coaching answers for reinjection (waiting=%d running=%d/%d)",
                len(answers),
                waiting_count,
                running_count,
                self.max_parallel_requests,
            )
        return answers
    
    def has_pending_answer(self) -> bool:
        return self.shared_state.has_waiting_answer()
    
