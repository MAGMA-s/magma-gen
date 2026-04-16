# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from queue import Queue
from typing import Any, Dict, List, Optional, Union
import copy
import json
import logging
import threading
import time

from magma_core._clients import ClientFactory, LLMClientBase
from magma_core.configs import BackendConfig
from magma_core.protocol.payload import BasePayload
from magma_core.workers import LMWorker
from magma_gen.data_generator.data_graph import FixedAnswer
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

from .coach_structure import (
    CoachingRequest,
    CoachingTerminalEvent,
    coaching_type_applies_trajectory_diagnostic,
)
from .coaching import CoachingManager


TerminalNode = Union[CommanderNode, AgentNode]


@dataclass
class DebugNodeCoachingState:
    node_id: int
    created_by_coaching: Optional[str] = None
    created_node_role: Optional[str] = None
    diagnostic_types: List[str] = field(default_factory=list)
    diagnosed_as_faulty: Optional[bool] = None
    trajectory_diagnostic_applied: Optional[bool] = None


@dataclass
class CoachingDebugCase:
    descriptions: Dict[str, Any]
    tools: List[Dict[str, Any]]
    terminal_node: TerminalNode
    terminal_event: Optional[CoachingTerminalEvent]
    status_dict: Optional[Dict[str, Any]] = None
    error_descriptions: List[str] = field(default_factory=list)
    format_entrypoint: bool = False
    initial_node_coaching: List[DebugNodeCoachingState] = field(default_factory=list)


@dataclass
class WorkerTrace:
    payload_class: str
    augment_type: str
    payload_id: int
    payload_dict: Optional[Dict[str, Any]]
    prompt: Optional[str]
    assistant_content: Optional[str]
    assistant_reasoning: Optional[str]
    error: Optional[str] = None
    error_traceback: Optional[str] = None


@dataclass
class CoachingDebugResult:
    case_name: str
    selected_request_index: int
    requests: List[CoachingRequest]
    selected_request: CoachingRequest
    traces: List[WorkerTrace]
    fixed_answers: List[FixedAnswer]
    elapsed_s: float


@dataclass
class DebugLogEntry:
    logger_name: str
    level_name: str
    message: str


class _CapturedLogHandler(logging.Handler):
    def __init__(self, entries: List[DebugLogEntry]) -> None:
        super().__init__(level=logging.INFO)
        self._entries = entries

    def emit(self, record: logging.LogRecord) -> None:
        self._entries.append(
            DebugLogEntry(
                logger_name=record.name,
                level_name=record.levelname,
                message=record.getMessage(),
            )
        )


class TracingLMWorker(LMWorker):
    def __init__(
        self,
        backend_config: Optional[BackendConfig] = None,
        *,
        client: Optional[LLMClientBase] = None,
    ) -> None:
        if backend_config is None and client is None:
            raise ValueError("TracingLMWorker requires either a backend_config or a client override")

        self.pending_call = Queue()
        if client is not None:
            self.client = client
        else:
            if backend_config is None:
                raise RuntimeError("Unreachable state: backend_config cannot be None here")
            self.client = ClientFactory.create_client(backend_config)
            self.client.test_server()

        self.logger = logging.getLogger("WORKER.DEBUG")
        self.thread = threading.Thread(target=self._periodic_call, daemon=True)
        self.thread_running = False
        self._thread_start_lock = threading.Lock()
        self._thread_started = False
        self._trace_lock = threading.Lock()
        self._callback_lock = threading.Lock()
        self._traces: List[WorkerTrace] = []
        self._callback_errors: List[BaseException] = []

    def _stringify_response_part(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts = [
                part
                for part in (self._stringify_response_part(item) for item in value)
                if part
            ]
            if len(parts) == 0:
                return None
            return "\n".join(parts)
        if isinstance(value, dict):
            text = value.get("text")
            if isinstance(text, str):
                return text
            content = value.get("content")
            if isinstance(content, str):
                return content
            return json.dumps(value, ensure_ascii=False, default=str)

        for attr_name in ("text", "content"):
            attr_value = getattr(value, attr_name, None)
            if isinstance(attr_value, str):
                return attr_value

        return str(value)

    def _extract_assistant_fields_from_candidate(
        self,
        candidate: Any,
    ) -> tuple[Optional[str], Optional[str]]:
        if candidate is None:
            return None, None

        if isinstance(candidate, str):
            return candidate, None

        if isinstance(candidate, dict):
            message = candidate.get("message")
            if message is not None:
                content, reasoning = self._extract_assistant_fields_from_candidate(message)
                if content is not None or reasoning is not None:
                    return content, reasoning

            choices = candidate.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    content, reasoning = self._extract_assistant_fields_from_candidate(choice)
                    if content is not None or reasoning is not None:
                        return content, reasoning

            content = self._stringify_response_part(candidate.get("content"))
            reasoning = self._stringify_response_part(
                candidate.get("reasoning")
                or candidate.get("reasoning_content")
                or candidate.get("thinking")
            )
            if content is not None or reasoning is not None:
                return content, reasoning

            delta = candidate.get("delta")
            if delta is not None:
                return self._extract_assistant_fields_from_candidate(delta)

            return None, None

        if isinstance(candidate, list):
            for item in reversed(candidate):
                content, reasoning = self._extract_assistant_fields_from_candidate(item)
                if content is not None or reasoning is not None:
                    return content, reasoning
            return None, None

        message = getattr(candidate, "message", None)
        if message is not None:
            content, reasoning = self._extract_assistant_fields_from_candidate(message)
            if content is not None or reasoning is not None:
                return content, reasoning

        choices = getattr(candidate, "choices", None)
        if choices is not None:
            content, reasoning = self._extract_assistant_fields_from_candidate(choices)
            if content is not None or reasoning is not None:
                return content, reasoning

        content = self._stringify_response_part(getattr(candidate, "content", None))
        reasoning = self._stringify_response_part(
            getattr(candidate, "reasoning", None)
            or getattr(candidate, "reasoning_content", None)
            or getattr(candidate, "thinking", None)
        )
        if content is not None or reasoning is not None:
            return content, reasoning

        return None, None

    def _extract_assistant_fields(
        self,
        *,
        raw_response: Any,
        result: Any,
    ) -> tuple[Optional[str], Optional[str]]:
        for candidate in (raw_response, result):
            content, reasoning = self._extract_assistant_fields_from_candidate(candidate)
            if content is not None or reasoning is not None:
                return content, reasoning
        return None, None

    def clear_traces(self) -> None:
        with self._trace_lock:
            self._traces.clear()

    def get_traces(self) -> List[WorkerTrace]:
        with self._trace_lock:
            return copy.deepcopy(self._traces)

    def clear_callback_errors(self) -> None:
        with self._callback_lock:
            self._callback_errors.clear()

    def get_callback_errors(self) -> List[BaseException]:
        with self._callback_lock:
            return list(self._callback_errors)

    def _write_coaching_debug_log(
        self,
        payload: BasePayload,
        *,
        payload_dict: Optional[Dict[str, Any]],
        prompt: Optional[str],
        raw_response: Any,
        result: Any,
        error: Optional[BaseException] = None,
        error_traceback: Optional[str] = None,
    ) -> None:
        super()._write_coaching_debug_log(
            payload,
            payload_dict=payload_dict,
            prompt=prompt,
            raw_response=raw_response,
            result=result,
            error=error,
            error_traceback=error_traceback,
        )

        assistant_content, assistant_reasoning = self._extract_assistant_fields(
            raw_response=raw_response,
            result=result,
        )
        trace = WorkerTrace(
            payload_class=payload.__class__.__name__,
            augment_type=payload.augment_type.name,
            payload_id=payload.id,
            payload_dict=copy.deepcopy(payload_dict),
            prompt=prompt,
            assistant_content=assistant_content,
            assistant_reasoning=assistant_reasoning,
            error=None if error is None else f"{error.__class__.__name__}: {error}",
            error_traceback=error_traceback,
        )
        with self._trace_lock:
            self._traces.append(trace)

    def submit(self, payload: BasePayload, callback):
        wrapped_callback = callback
        if callback is not None:
            def _wrapped_callback(fut):
                try:
                    callback(fut)
                except Exception as exc:
                    with self._callback_lock:
                        self._callback_errors.append(exc)
                    self.logger.exception(
                        "Coaching callback failed for payload=%s id=%s",
                        payload.__class__.__name__,
                        payload.id,
                    )
            wrapped_callback = _wrapped_callback

        return super().submit(payload, wrapped_callback)


class CoachingDebugRunner:
    def __init__(
        self,
        worker: TracingLMWorker,
        *,
        poll_interval_s: float = 0.05,
    ) -> None:
        self.worker = worker
        self.manager = CoachingManager(worker)
        self.poll_interval_s = poll_interval_s
        self._last_build_logs: List[DebugLogEntry] = []

    def get_last_build_logs(self) -> List[DebugLogEntry]:
        return copy.deepcopy(self._last_build_logs)

    @contextmanager
    def _capture_build_logs(self) -> List[DebugLogEntry]:
        entries: List[DebugLogEntry] = []
        handler = _CapturedLogHandler(entries)
        logger_names = ("COACHING.ROUTER", "COACHING")
        loggers = [logging.getLogger(name) for name in logger_names]
        previous_levels = [logger.level for logger in loggers]
        try:
            for logger in loggers:
                logger.addHandler(handler)
                if logger.getEffectiveLevel() > logging.INFO:
                    logger.setLevel(logging.INFO)
            yield entries
        finally:
            for logger, previous_level in zip(loggers, previous_levels):
                logger.removeHandler(handler)
                logger.setLevel(previous_level)

    def _collect_case_nodes(self, terminal_node: TerminalNode) -> Dict[int, TerminalNode]:
        nodes: Dict[int, TerminalNode] = {}
        current: Optional[TerminalNode] = terminal_node
        while current is not None:
            nodes[current.get_id()] = current

            parent_situation = current.get_parent()
            parent = parent_situation.get_parent() if parent_situation is not None else None
            if not isinstance(parent, (AgentNode, CommanderNode)):
                break
            current = parent
        return nodes

    def _apply_initial_node_coaching(self, case: CoachingDebugCase) -> None:
        if len(case.initial_node_coaching) == 0:
            return

        available_nodes = self._collect_case_nodes(case.terminal_node)
        for state in case.initial_node_coaching:
            node = available_nodes.get(state.node_id)
            if node is None:
                known_ids = ", ".join(str(node_id) for node_id in sorted(available_nodes.keys()))
                raise ValueError(
                    (
                        f"Debug coaching state targets unknown node_id={state.node_id}. "
                        f"Available nodes from terminal ancestry: [{known_ids}]"
                    )
                )

            if state.created_by_coaching is not None:
                created_node_role = state.created_node_role or "fixed_node"
                node.mark_created_by_coaching(state.created_by_coaching, created_node_role)
            for diagnostic_type in state.diagnostic_types:
                node.mark_coaching_handled(
                    diagnostic_type,
                    True if state.diagnosed_as_faulty is None else state.diagnosed_as_faulty,
                )
            if self._state_applies_trajectory_diagnostic(state):
                node.mark_trajectory_diagnostic_applied()

    def _state_applies_trajectory_diagnostic(
        self,
        state: DebugNodeCoachingState,
    ) -> bool:
        if state.trajectory_diagnostic_applied is not None:
            return state.trajectory_diagnostic_applied

        if any(
            coaching_type_applies_trajectory_diagnostic(diagnostic_type)
            for diagnostic_type in state.diagnostic_types
        ):
            return True

        if state.created_by_coaching is None:
            return False

        created_node_role = state.created_node_role or "fixed_node"
        return (
            created_node_role == "fixed_node"
            and coaching_type_applies_trajectory_diagnostic(state.created_by_coaching)
        )

    def _normalize_requests_after_initial_coaching(
        self,
        requests: List[CoachingRequest],
    ) -> List[CoachingRequest]:
        if len(requests) == 0:
            return requests

        for request in requests:
            if len(request.steps) == 0:
                continue
            boundary_idx: Optional[int] = None
            for idx, step in enumerate(request.steps):
                if step.in_current_stage and step.node.has_trajectory_diagnostic_applied():
                    boundary_idx = idx

            if boundary_idx is not None:
                for idx, step in enumerate(request.steps):
                    if idx <= boundary_idx and step.in_current_stage:
                        step.in_current_stage = False
                        step.diagnosable = False
                    else:
                        step.diagnosable = step.in_current_stage
            request.traj_id = [
                step.node.get_id()
                for step in request.steps
                if step.diagnosable and step.in_current_stage
            ]
        return requests

    def build_requests(self, case: CoachingDebugCase) -> List[CoachingRequest]:
        self.manager.set_descriptions(case.descriptions, case.tools)
        with self._capture_build_logs() as captured_logs:
            self._apply_initial_node_coaching(case)
            if case.format_entrypoint:
                requests = self.manager.router.build_format_requests(case.terminal_node)
            else:
                if case.terminal_event is None:
                    raise ValueError("A non-format debug case must define terminal_event")

                requests = self.manager.router.build_requests(
                    case.terminal_node,
                    case.terminal_event,
                    status_dict=case.status_dict,
                    error_descriptions=case.error_descriptions,
                )
        self._last_build_logs = captured_logs
        return self._normalize_requests_after_initial_coaching(requests)

    def run_case(
        self,
        case_name: str,
        case: CoachingDebugCase,
        *,
        request_index: Optional[int] = None,
        timeout_s: float = 60.0,
    ) -> CoachingDebugResult:
        self.worker.clear_traces()
        self.worker.clear_callback_errors()
        self.manager.reset()
        self.manager.set_descriptions(case.descriptions, case.tools)
        self.manager.get_recent_coaching()

        requests = self.build_requests(case)
        if len(requests) == 0:
            raise RuntimeError(f"Debug case '{case_name}' did not produce any coaching request")

        if request_index is None:
            if len(requests) != 1:
                raise ValueError(
                    f"Debug case '{case_name}' produced {len(requests)} requests. "
                    "Please provide request_index to select one."
                )
            selected_request_index = 0
        else:
            if request_index < 0 or request_index >= len(requests):
                raise IndexError(
                    f"request_index={request_index} is out of range for debug case "
                    f"'{case_name}' ({len(requests)} requests)"
                )
            selected_request_index = request_index

        selected_request = requests[selected_request_index]
        start_time = time.monotonic()
        self.manager.dispatch_request(selected_request)
        fixed_answers = self._wait_for_completion(timeout_s)
        elapsed_s = time.monotonic() - start_time

        return CoachingDebugResult(
            case_name=case_name,
            selected_request_index=selected_request_index,
            requests=requests,
            selected_request=selected_request,
            traces=self.worker.get_traces(),
            fixed_answers=fixed_answers,
            elapsed_s=elapsed_s,
        )

    def _wait_for_completion(self, timeout_s: float) -> List[FixedAnswer]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            callback_errors = self.worker.get_callback_errors()
            if len(callback_errors) > 0:
                raise callback_errors[0]

            if self.manager.has_pending_answer():
                return self.manager.get_recent_coaching()

            time.sleep(self.poll_interval_s)

        raise TimeoutError(f"Timed out after {timeout_s:.2f}s while waiting for coaching completion")
