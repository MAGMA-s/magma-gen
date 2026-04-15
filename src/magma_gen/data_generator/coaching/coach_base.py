# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Any, Dict, List, Optional
import threading, logging

from magma_core.protocol.payload import BasePayload
from magma_core.workers import LMWorker
from magma_gen.data_generator.data_graph import FixedAnswer

from .coach_structure import CoachingRequest, TrajectoryStep

class SharedCoachingState:

    waiting_answer : List[FixedAnswer] # Contains answer that are waiting to be sended back to the pipeline
    waiting_trajectory : List[CoachingRequest] # Contains requests that are waiting to be coached
    sended : Optional[CoachingRequest] # Is set to the coaching request which is being coached. None otherwise

    shared_thread_lock = threading.Lock()

    worker : LMWorker

    def __init__(self, worker : LMWorker) -> None:
        self.waiting_answer = []
        self.waiting_trajectory = []
        self.worker = worker
        self.sended = None

    def add_fixed_answer(self, a : FixedAnswer, del_traj : List[CoachingRequest] = []):
        with self.shared_thread_lock:
            self.waiting_answer.append(a)
            
            for traj in del_traj:
                self.waiting_trajectory.remove(traj)
            self.sended = None

    def add_novel_trajectory(self, c : CoachingRequest):
        with self.shared_thread_lock:
            self.waiting_trajectory.append(c)

    def set_active_request(self, request: CoachingRequest):
        with self.shared_thread_lock:
            if self.sended is not None and self.sended is not request:
                raise RuntimeError("Trying to start a coaching request while another one is already active")
            self.sended = request

    def clear_active_request(self):
        with self.shared_thread_lock:
            self.sended = None

    def someone_coaching(self) -> bool:
        with self.shared_thread_lock:
            return self.sended is not None
    
    def keep_alive(self):
        with self.shared_thread_lock:
            return self.sended is not None or len(self.waiting_trajectory) > 0 or len(self.waiting_answer) > 0

    def submit(self, payload : BasePayload, callback):
        self.worker.submit(payload,callback)

    def get_for_coaching(self):
        with self.shared_thread_lock:
            if len(self.waiting_trajectory) > 0 and self.sended is None:
                self.sended = self.waiting_trajectory.pop(0)
                return self.sended
        return None
    
    def get_sended_view(self) -> CoachingRequest:
        with self.shared_thread_lock:
            if self.sended is None:
                raise RuntimeError("Asking a view of sended but it is None")
            return self.sended

    def get_waiting_ids_view(self) -> List[CoachingRequest]:
        with self.shared_thread_lock:
            return [waiting for waiting in self.waiting_trajectory]

    def get_waiting_trajectory_count(self) -> int:
        with self.shared_thread_lock:
            return len(self.waiting_trajectory)

    def get_waiting_answer_count(self) -> int:
        with self.shared_thread_lock:
            return len(self.waiting_answer)

    def get_pending_summary(self) -> tuple[int, bool, int]:
        """
        Return a compact snapshot of the coaching pipeline:
        waiting trajectories, whether one is currently being coached, and
        waiting answers that still need to be reinjected in the graph.
        """
        with self.shared_thread_lock:
            return (
                len(self.waiting_trajectory),
                self.sended is not None,
                len(self.waiting_answer),
            )
        
    def force_stop_coaching(self):
        """
        Called from error to force the end of the coaching of this node.
        """
        if self.sended is None:
            raise RuntimeError("TRying to force a coaching to end while nothing is being coached.")
        with self.shared_thread_lock:
            self.waiting_answer.append(FixedAnswer(
                self.sended.target_node,
                traj_solved=1
            ))
            self.sended = None

    def has_waiting_answer(self) -> bool:
        with self.shared_thread_lock:
            return len(self.waiting_answer) > 0

    def get_waiting_answer(self) -> List[FixedAnswer]:
        with self.shared_thread_lock:
            out = self.waiting_answer.copy()
            self.waiting_answer.clear()
        return out


class BaseCoach():

    historic : List # Allows to stock historic of data already done (format free)

    thread_lock = threading.Lock() # Lock local multithreading modification

    shared_state : SharedCoachingState

    logger : logging.Logger

    def __init__(self, shared_state : SharedCoachingState) -> None:
        self.historic = []
        self.shared_state = shared_state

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

    def _get_current_stage_steps(self, request: CoachingRequest) -> List[TrajectoryStep]:
        return [step for step in request.steps if step.in_current_stage]
    
    def _get_interaction_history(self, request: CoachingRequest) -> List[tuple[str, str, bool]]:
        trajectory: List[tuple[str, str, bool]] = []

        for step in request.steps:
            trajectory.append(("QUERY", step.query, step.diagnosable))
            trajectory.append(("ACTION", str(step.answer["action"]), step.diagnosable))
            if step.diagnosable and step.memory_update is not None:
                trajectory.append(("MEMORY UPDATE", str(step.memory_update), step.diagnosable))

        return trajectory

    def _find_running_step(
        self,
        request: CoachingRequest,
        node_id: int,
    ) -> Optional[TrajectoryStep]:
        for step in request.steps:
            if step.node.get_id() == node_id:
                return step
        return None

    def _require_selected_fixed_node(
        self,
        request: CoachingRequest,
        selected_node,
    ):
        if selected_node is None:
            raise RuntimeError(
                (
                    f"{self.__class__.__name__} lost track of the selected fixed node "
                    f"for terminal={request.terminal_node.get_id()} target={request.target_node.get_id()}"
                )
            )
        return selected_node

    def _build_stage_interaction_history(
        self,
        request: CoachingRequest,
        stop_at_node_id: int,
    ) -> str:
        """
        Build the interaction history for the extracted trajectory slice up to
        the selected node.

        This follows the bad-call convention:
        - include each query as `USER i: ...`
        - include the corresponding robot answer only for steps *before* the
          target node
        - stop as soon as the target step is reached
        """
        lines: List[str] = []
        for idx, step in enumerate(request.steps, start=1):
            lines.append(f"USER {idx}: {step.query}")
            if step.node.get_id() == stop_at_node_id:
                return "\n".join(lines)

            answer = step.answer if isinstance(step.answer, dict) else {}
            action = answer.get("action")
            if isinstance(action, dict) and action != {}:
                lines.append(f"ROBOT {idx} ACTION: {action}")
            else:
                lines.append(f"ROBOT {idx} SAY: {answer.get('say', '')}")

        raise RuntimeError(
            "Unable to build stage interaction history: target node is missing from request steps"
        )
