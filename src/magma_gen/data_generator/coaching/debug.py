# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations

from dataclasses import dataclass, field
from queue import Queue
from typing import Any, Dict, List, Optional, Union
import copy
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

from .coach_structure import CoachingRequest, CoachingTerminalEvent
from .coaching import CoachingManager


TerminalNode = Union[CommanderNode, AgentNode]


@dataclass
class CoachingDebugCase:
    descriptions: Dict[str, Any]
    tools: List[Dict[str, Any]]
    terminal_node: TerminalNode
    terminal_event: Optional[CoachingTerminalEvent]
    status_dict: Optional[Dict[str, Any]] = None
    error_descriptions: List[str] = field(default_factory=list)
    format_entrypoint: bool = False


@dataclass
class WorkerTrace:
    payload_class: str
    augment_type: str
    payload_id: int
    payload_dict: Optional[Dict[str, Any]]
    prompt: Optional[str]
    raw_response: Any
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
        self._trace_lock = threading.Lock()
        self._callback_lock = threading.Lock()
        self._traces: List[WorkerTrace] = []
        self._callback_errors: List[BaseException] = []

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

        trace = WorkerTrace(
            payload_class=payload.__class__.__name__,
            augment_type=payload.augment_type.name,
            payload_id=payload.id,
            payload_dict=copy.deepcopy(payload_dict),
            prompt=prompt,
            raw_response=copy.deepcopy(raw_response),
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

    def build_requests(self, case: CoachingDebugCase) -> List[CoachingRequest]:
        self.manager.set_descriptions(case.descriptions, case.tools)
        if case.format_entrypoint:
            return self.manager.router.build_format_requests(case.terminal_node)

        if case.terminal_event is None:
            raise ValueError("A non-format debug case must define terminal_event")

        return self.manager.router.build_requests(
            case.terminal_node,
            case.terminal_event,
            status_dict=case.status_dict,
            error_descriptions=case.error_descriptions,
        )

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
