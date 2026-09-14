from dataclasses import dataclass
from typing import Dict, List, Optional
import threading
import logging
import time

from magma_core.protocol.payload import BasePayload
from magma_core.workers import PayloadWorker
from magma_gen.graph import FixedAnswer, NodeInjection, AgentNode

from .coach_structure import CoachingRequest, is_trajectory_diagnostic_focus
from .examples import CoachingExampleRegistry

@dataclass(frozen=True)
class RequestFinalization:
    waiting_before: int
    pruned_waiting: int

    @property
    def traj_solved(self) -> int:
        return 1 + self.pruned_waiting

class SharedCoachingState:

    waiting_answer : List[FixedAnswer] # Completed answers waiting to be reinjected in the graph
    waiting_trajectory : List[CoachingRequest] # Requests waiting to be coached
    running_requests: Dict[int, CoachingRequest] # Requests currently being processed by coaching workers
    running_started_at: Dict[int, float]

    shared_thread_lock: threading.Lock
    dispatch_condition: threading.Condition
    logger: logging.Logger

    worker : PayloadWorker

    def __init__(
        self,
        worker: PayloadWorker,
        example_registry: CoachingExampleRegistry,
    ) -> None:
        self.waiting_answer = []
        self.waiting_trajectory = []
        self.running_requests = {}
        self.running_started_at = {}
        self.shared_thread_lock = threading.Lock()
        self.dispatch_condition = threading.Condition(self.shared_thread_lock)
        self.logger = logging.getLogger("COACHING.STATE")
        self.worker = worker
        self.example_registry = example_registry
        self.fatal_error: Optional[BaseException] = None

    def _get_target_parent_id(
        self,
        request: CoachingRequest,
    ) -> Optional[int]:
        target_id = request.target_node.get_id()
        try:
            target_index = request.traj_id.index(target_id)
        except ValueError:
            return None

        if target_index <= 0:
            return None
        return request.traj_id[target_index - 1]

    def get_waiting_request(
        self,
        max_parallel_requests: int,
    ) -> Optional[CoachingRequest]:
        if (len(self.running_requests) >= max_parallel_requests
                or len(self.waiting_trajectory) == 0):
            return None

        for idx, request in enumerate(self.waiting_trajectory):
            blocked_by: Optional[CoachingRequest] = None
            block_reason: Optional[str] = None
            request_parent_id = self._get_target_parent_id(request)
            for running_request in self.running_requests.values():
                if request.coaching_type == running_request.coaching_type:
                    if request.target_node.get_id() == running_request.target_node.get_id():
                        block_reason = "same_coaching_type_same_target"
                    elif request_parent_id is not None:
                        running_parent_id = self._get_target_parent_id(running_request)
                        if running_parent_id is not None and running_parent_id == request_parent_id:
                            block_reason = "same_coaching_type_same_target_parent"

                if (
                    block_reason is None
                    and request.applies_trajectory_diagnostic
                    and running_request.applies_trajectory_diagnostic
                ):
                    # Diagnosis requests reason over a trajectory prefix. Until
                    # validated-prefix caching is defined, avoid running two
                    # overlapping trajectory diagnostics in parallel; the later
                    # post-verification pass should reuse validated prefixes
                    # instead of rediagnosing them.
                    shared_overlap = len(set(request.traj_id) & set(running_request.traj_id))
                    min_traj_length = min(len(request.traj_id), len(running_request.traj_id))
                    if min_traj_length > 0 and (2 * shared_overlap) >= min_traj_length:
                        block_reason = "diagnostic_overlap_ge_half"

                if block_reason is not None:
                    blocked_by = running_request
                    break

            if blocked_by is not None and block_reason is not None:
                self.logger.info(
                    (
                        "Dispatch blocked candidate_request_id=%d candidate_type=%s "
                        "blocking_request_id=%d blocking_type=%s reason=%s"
                    ),
                    request.request_id,
                    request.coaching_type,
                    blocked_by.request_id,
                    blocked_by.coaching_type,
                    block_reason,
                )
                continue

            request = self.waiting_trajectory.pop(idx)
            self.running_requests[request.request_id] = request
            self.running_started_at[request.request_id] = time.time()
            self.logger.info(
                "Dispatch selected request_id=%d type=%s target=%d traj_id=%s running=%d/%d",
                request.request_id,
                request.coaching_type,
                request.target_node.get_id(),
                request.traj_id,
                len(self.running_requests),
                max_parallel_requests,
            )
            return request

        return None

    def add_novel_trajectory(self, c : CoachingRequest):
        with self.dispatch_condition:
            self.waiting_trajectory.append(c)
            self.dispatch_condition.notify_all()
    
    def keep_alive(self):
        with self.shared_thread_lock:
            return (
                len(self.running_requests) > 0
                or len(self.waiting_trajectory) > 0
                or len(self.waiting_answer) > 0
            )

    def submit(self, payload : BasePayload, callback):
        return self.worker.submit(payload,callback)

    def set_fatal_error(self, error: BaseException) -> None:
        with self.dispatch_condition:
            if self.fatal_error is None:
                self.fatal_error = error
            self.dispatch_condition.notify_all()

    def raise_if_failed(self) -> None:
        with self.shared_thread_lock:
            error = self.fatal_error
        if error is not None:
            raise RuntimeError(f"Fatal human coaching failure: {error}") from error

   

    def get_pending_summary(self) -> tuple[int, int, int]:
        """
        Return a compact snapshot of the coaching pipeline:
        waiting trajectories, the number currently being coached, and
        waiting answers that still need to be reinjected in the graph.
        """
        with self.shared_thread_lock:
            return (
                len(self.waiting_trajectory),
                len(self.running_requests),
                len(self.waiting_answer),
            )

    def has_request(self, request_id: int) -> bool:
        with self.shared_thread_lock:
            return (
                request_id in self.running_requests
                or any(request.request_id == request_id for request in self.waiting_trajectory)
            )

    @staticmethod
    def _format_limited_items(items: List[str], limit: int = 12) -> str:
        if not items:
            return "-"
        visible = items[:limit]
        if len(items) > limit:
            visible.append(f"+{len(items) - limit} more")
        return ", ".join(visible)

    def format_debug_snapshot(self) -> str:
        with self.shared_thread_lock:
            now = time.time()
            waiting = [
                (
                    f"{request.request_id}:{request.coaching_type}:"
                    f"s{request.stage_id}:node={request.terminal_node.get_id()}:"
                    f"target={request.target_node.get_id()}"
                )
                for request in self.waiting_trajectory
            ]
            running = [
                (
                    f"{request.request_id}:{request.coaching_type}:"
                    f"s{request.stage_id}:node={request.terminal_node.get_id()}:"
                    f"target={request.target_node.get_id()}:"
                    f"age={now - self.running_started_at.get(request_id, now):.1f}s"
                )
                for request_id, request in self.running_requests.items()
            ]
            return (
                f"coaching_waiting={len(waiting)}[{self._format_limited_items(waiting)}] "
                f"coaching_running={len(running)}[{self._format_limited_items(running)}] "
                f"coaching_answers={len(self.waiting_answer)}"
            )

    def _finalize_request_locked(
        self,
        request: CoachingRequest,
        *,
        fixed_node: AgentNode,
        main: Optional[NodeInjection],
        extras: Optional[List[NodeInjection]],
        applies_trajectory_diagnostic: bool,
        prune_waiting: bool,
    ) -> RequestFinalization:
        self.running_requests.pop(request.request_id, None)
        self.running_started_at.pop(request.request_id, None)
        self.waiting_trajectory = [
            waiting_request
            for waiting_request in self.waiting_trajectory
            if waiting_request.request_id != request.request_id
        ]

        waiting_before = len(self.waiting_trajectory)
        pruned_waiting = 0
        fixed_node_id = fixed_node.get_id()

        if prune_waiting:
            self.logger.info(
                (
                    "Prune start source_request_id=%d source_type=%s "
                    "source_fixed_node=%d source_traj_id=%s waiting=%d"
                ),
                request.request_id,
                request.coaching_type,
                fixed_node_id,
                request.traj_id,
                waiting_before,
            )
            kept_waiting: List[CoachingRequest] = []
            request_parent_id = self._get_target_parent_id(request)
            for waiting_request in self.waiting_trajectory:
                should_remove = False
                reason = "kept"
                if fixed_node_id == waiting_request.target_node.get_id():
                    should_remove = True
                    reason = "same_target_node"
                elif request.coaching_type == waiting_request.coaching_type and request_parent_id is not None:
                    waiting_parent_id = self._get_target_parent_id(waiting_request)
                    if waiting_parent_id is not None and waiting_parent_id == request_parent_id:
                        should_remove = True
                        reason = "same_coaching_type_same_target_parent"
                elif (
                    fixed_node_id in waiting_request.traj_id
                    and is_trajectory_diagnostic_focus(waiting_request.terminal_event, waiting_request.focus)
                ):
                    should_remove = True
                    reason = "trajectory_diagnostic_contains_fixed_node"

                reason_suffix = f" reason={reason}" if should_remove else ""
                self.logger.info(
                    (
                        "Prune candidate source_request_id=%d source_fixed_node=%d "
                        "candidate_request_id=%d candidate_type=%s candidate_target=%d "
                        "candidate_traj_id=%s keep=%s%s"
                    ),
                    request.request_id,
                    fixed_node_id,
                    waiting_request.request_id,
                    waiting_request.coaching_type,
                    waiting_request.target_node.get_id(),
                    waiting_request.traj_id,
                    not should_remove,
                    reason_suffix,
                )
                if should_remove:
                    pruned_waiting += 1
                    continue
                kept_waiting.append(waiting_request)
            self.waiting_trajectory = kept_waiting
            self.logger.info(
                "Prune summary source_request_id=%d source_fixed_node=%d kept=%d removed=%d",
                request.request_id,
                fixed_node_id,
                waiting_before - pruned_waiting,
                pruned_waiting,
            )

        self.waiting_answer.append(
            FixedAnswer(
                fixed_node=fixed_node,
                traj_solved=1 + pruned_waiting,
                main=main,
                extras=list(extras or []),
                coaching_type=request.coaching_type,
                coaching_request_id=request.request_id,
                applies_trajectory_diagnostic=applies_trajectory_diagnostic,
            )
        )
        self.dispatch_condition.notify_all()
        return RequestFinalization(
            waiting_before=waiting_before,
            pruned_waiting=pruned_waiting,
        )

    def abort_request(
        self,
        request: CoachingRequest,
        *,
        fixed_node: AgentNode,
    ) -> RequestFinalization:
        self.example_registry.discard_request(request.request_id)
        with self.dispatch_condition:
            return self._finalize_request_locked(
                request,
                fixed_node=fixed_node,
                main=None,
                extras=None,
                applies_trajectory_diagnostic=False,
                prune_waiting=False,
            )

    def discard_request(self, request: CoachingRequest) -> None:
        """
        Trigerred when the request fail to clean the state from it
        """
        self.example_registry.discard_request(request.request_id)
        with self.dispatch_condition:
            self.running_requests.pop(request.request_id, None)
            self.running_started_at.pop(request.request_id, None)
            self.waiting_trajectory = [
                waiting_request
                for waiting_request in self.waiting_trajectory
                if waiting_request.request_id != request.request_id
            ]
            self.dispatch_condition.notify_all()

    def complete_request(
        self,
        request: CoachingRequest,
        *,
        fixed_node: AgentNode,
        main: Optional[NodeInjection],
        extras: Optional[List[NodeInjection]] = None,
        prune_waiting: bool = True,
    ) -> RequestFinalization:
        self.example_registry.register_forced_request(request.request_id)
        with self.dispatch_condition:
            return self._finalize_request_locked(
                request,
                fixed_node=fixed_node,
                main=main,
                extras=extras,
                applies_trajectory_diagnostic=request.applies_trajectory_diagnostic,
                prune_waiting=prune_waiting,
            )
        
    def force_stop_coaching(self):
        """
        Called from error to force the end of the coaching of this node.
        """
        with self.dispatch_condition:
            if len(self.running_requests) == 0:
                raise RuntimeError("Trying to force a coaching to end while nothing is being coached.")
            request = next(iter(self.running_requests.values()))
            self.example_registry.discard_request(request.request_id)
            self._finalize_request_locked(
                request,
                fixed_node=request.target_node,
                main=None,
                extras=None,
                applies_trajectory_diagnostic=False,
                prune_waiting=False,
            )

    def has_waiting_answer(self) -> bool:
        with self.shared_thread_lock:
            return len(self.waiting_answer) > 0

    def get_waiting_answer(self) -> List[FixedAnswer]:
        with self.shared_thread_lock:
            out = self.waiting_answer.copy()
            self.waiting_answer.clear()
        return out

    # Debugging function
    def take_next_request(self, max_parallel_requests: int) -> Optional[CoachingRequest]:
        with self.dispatch_condition:
            return self.get_waiting_request(max_parallel_requests)

    def get_waiting_ids_view(self) -> List[CoachingRequest]:
        with self.shared_thread_lock:
            return [waiting for waiting in self.waiting_trajectory]

    def get_running_requests_view(self) -> Dict[int, CoachingRequest]:
        with self.shared_thread_lock:
            return dict(self.running_requests)
