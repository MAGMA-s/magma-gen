from dataclasses import dataclass
from typing import Dict, List, Optional, Union
import threading

from magma_core.protocol.payload import BasePayload
from magma_core.workers import LMWorker, LMWorkerPool
from magma_gen.data_generator.data_graph import FixedAnswer, NodeInjection
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode

from .coach_structure import CoachingRequest, is_trajectory_diagnostic_focus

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

    shared_thread_lock: threading.Lock
    dispatch_condition: threading.Condition

    worker : LMWorker | LMWorkerPool

    def __init__(self, worker : LMWorker | LMWorkerPool) -> None:
        self.waiting_answer = []
        self.waiting_trajectory = []
        self.running_requests = {}
        self.shared_thread_lock = threading.Lock()
        self.dispatch_condition = threading.Condition(self.shared_thread_lock)
        self.worker = worker

    def _is_terminal_running_locked(self, terminal_node_id: int) -> bool:
        return any(
            running_request.terminal_node.get_id() == terminal_node_id
            for running_request in self.running_requests.values()
        )

    def _can_dispatch_request_locked(
        self,
        request: CoachingRequest,
        max_parallel_requests: int,
        reserved_terminal_ids: set[int],
    ) -> bool:
        if len(self.running_requests) >= max_parallel_requests:
            return False
        terminal_node_id = request.terminal_node.get_id()
        if terminal_node_id in reserved_terminal_ids:
            return False
        return not self._is_terminal_running_locked(terminal_node_id)

    def _should_prune_request_locked(
        self,
        request: CoachingRequest,
        fixed_node_id: int,
    ) -> bool:
        if fixed_node_id == request.target_node.get_id():
            return True
        return (
            fixed_node_id in request.traj_id
            and is_trajectory_diagnostic_focus(request.terminal_event, request.focus)
        )

    def _has_dispatchable_request_locked(self, max_parallel_requests: int) -> bool:
        if len(self.running_requests) >= max_parallel_requests:
            return False
        for request in self.waiting_trajectory:
            if not self._is_terminal_running_locked(request.terminal_node.get_id()):
                return True
        return False

    def has_dispatchable_request(self, max_parallel_requests: int) -> bool:
        with self.shared_thread_lock:
            return self._has_dispatchable_request_locked(max_parallel_requests)

    def add_novel_trajectory(self, c : CoachingRequest):
        with self.dispatch_condition:
            self.waiting_trajectory.append(c)
            self.dispatch_condition.notify_all()

    def ensure_request_running(self, request: CoachingRequest) -> None:
        with self.dispatch_condition:
            current_request = self.running_requests.get(request.request_id)
            if current_request is request:
                return
            if current_request is not None and current_request is not request:
                raise RuntimeError(
                    f"Coaching request id={request.request_id} is already associated with another instance"
                )

            terminal_node_id = request.terminal_node.get_id()
            if self._is_terminal_running_locked(terminal_node_id):
                raise RuntimeError(
                    (
                        "Trying to dispatch a coaching request while another request is already active "
                        f"for terminal_node={terminal_node_id}"
                    )
                )

            for idx, waiting_request in enumerate(self.waiting_trajectory):
                if waiting_request.request_id == request.request_id:
                    self.waiting_trajectory.pop(idx)
                    break

            self.running_requests[request.request_id] = request

    def someone_coaching(self) -> bool:
        with self.shared_thread_lock:
            return len(self.running_requests) > 0
    
    def keep_alive(self):
        with self.shared_thread_lock:
            return (
                len(self.running_requests) > 0
                or len(self.waiting_trajectory) > 0
                or len(self.waiting_answer) > 0
            )

    def submit(self, payload : BasePayload, callback):
        self.worker.submit(payload,callback)

    def get_for_coaching(self, max_parallel_requests: int) -> List[CoachingRequest]:
        with self.dispatch_condition:
            dispatchable_requests: List[CoachingRequest] = []
            reserved_terminal_ids: set[int] = set()
            idx = 0

            while idx < len(self.waiting_trajectory):
                request = self.waiting_trajectory[idx]
                if not self._can_dispatch_request_locked(
                    request,
                    max_parallel_requests,
                    reserved_terminal_ids,
                ):
                    idx += 1
                    continue

                dispatchable_requests.append(request)
                reserved_terminal_ids.add(request.terminal_node.get_id())
                self.running_requests[request.request_id] = request
                self.waiting_trajectory.pop(idx)

            return dispatchable_requests

    def get_waiting_ids_view(self) -> List[CoachingRequest]:
        with self.shared_thread_lock:
            return [waiting for waiting in self.waiting_trajectory]

    def get_running_requests_view(self) -> Dict[int, CoachingRequest]:
        with self.shared_thread_lock:
            return dict(self.running_requests)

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

    def _finalize_request_locked(
        self,
        request: CoachingRequest,
        *,
        fixed_node: Union[AgentNode, CommanderNode],
        main: Optional[NodeInjection],
        extras: Optional[List[NodeInjection]],
        applies_trajectory_diagnostic: bool,
        prune_waiting: bool,
    ) -> RequestFinalization:
        self.running_requests.pop(request.request_id, None)
        self.waiting_trajectory = [
            waiting_request
            for waiting_request in self.waiting_trajectory
            if waiting_request.request_id != request.request_id
        ]

        waiting_before = len(self.waiting_trajectory)
        pruned_waiting = 0
        fixed_node_id = fixed_node.get_id()

        if prune_waiting:
            kept_waiting: List[CoachingRequest] = []
            for waiting_request in self.waiting_trajectory:
                if self._should_prune_request_locked(waiting_request, fixed_node_id):
                    pruned_waiting += 1
                    continue
                kept_waiting.append(waiting_request)
            self.waiting_trajectory = kept_waiting

        self.waiting_answer.append(
            FixedAnswer(
                fixed_node=fixed_node,
                traj_solved=1 + pruned_waiting,
                main=main,
                extras=list(extras or []),
                coaching_type=request.coaching_type,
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
        fixed_node: Union[AgentNode, CommanderNode],
    ) -> RequestFinalization:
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
        with self.dispatch_condition:
            self.running_requests.pop(request.request_id, None)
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
        fixed_node: Union[AgentNode, CommanderNode],
        main: Optional[NodeInjection],
        extras: Optional[List[NodeInjection]] = None,
    ) -> RequestFinalization:
        with self.dispatch_condition:
            return self._finalize_request_locked(
                request,
                fixed_node=fixed_node,
                main=main,
                extras=extras,
                applies_trajectory_diagnostic=request.applies_trajectory_diagnostic,
                prune_waiting=True,
            )
        
    def force_stop_coaching(self):
        """
        Called from error to force the end of the coaching of this node.
        """
        with self.dispatch_condition:
            if len(self.running_requests) == 0:
                raise RuntimeError("Trying to force a coaching to end while nothing is being coached.")
            request = next(iter(self.running_requests.values()))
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
