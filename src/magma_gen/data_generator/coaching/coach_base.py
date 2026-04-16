# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Any, Dict, List, Optional, Union
import threading, logging
import json

from magma_core.protocol.payload import BasePayload
from magma_core.workers import LMWorker, LMWorkerPool
from magma_gen.data_generator.data_graph import FixedAnswer, NodeInjection
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode

from .coach_structure import CoachingRequest, TrajectoryStep, is_trajectory_diagnostic_focus

class SharedCoachingState:

    waiting_answer : List[FixedAnswer] # Completed answers waiting to be reinjected in the graph
    waiting_trajectory : List[CoachingRequest] # Requests waiting to be coached
    active_request : Optional[CoachingRequest] # Request currently being processed by the coaching worker

    shared_thread_lock = threading.Lock()

    worker : LMWorker | LMWorkerPool

    def __init__(self, worker : LMWorker | LMWorkerPool) -> None:
        self.waiting_answer = []
        self.waiting_trajectory = []
        self.worker = worker
        self.active_request = None

    def add_fixed_answer(
        self,
        a: FixedAnswer,
        del_traj: Optional[List[CoachingRequest]] = None,
    ):
        with self.shared_thread_lock:
            self.waiting_answer.append(a)
            
            for traj in del_traj or []:
                self.waiting_trajectory.remove(traj)
            self.active_request = None

    def add_novel_trajectory(self, c : CoachingRequest):
        with self.shared_thread_lock:
            self.waiting_trajectory.append(c)

    def set_active_request(self, request: CoachingRequest):
        with self.shared_thread_lock:
            if self.active_request is not None and self.active_request is not request:
                raise RuntimeError("Trying to start a coaching request while another one is already active")
            self.active_request = request

    def clear_active_request(self):
        with self.shared_thread_lock:
            self.active_request = None

    def someone_coaching(self) -> bool:
        with self.shared_thread_lock:
            return self.active_request is not None
    
    def keep_alive(self):
        with self.shared_thread_lock:
            return (
                self.active_request is not None
                or len(self.waiting_trajectory) > 0
                or len(self.waiting_answer) > 0
            )

    def submit(self, payload : BasePayload, callback):
        self.worker.submit(payload,callback)

    def get_for_coaching(self):
        with self.shared_thread_lock:
            if len(self.waiting_trajectory) > 0 and self.active_request is None:
                self.active_request = self.waiting_trajectory.pop(0)
                return self.active_request
        return None
    
    def get_active_request(self) -> CoachingRequest:
        with self.shared_thread_lock:
            if self.active_request is None:
                raise RuntimeError("Asking the active coaching request while nothing is active")
            return self.active_request

    def get_waiting_ids_view(self) -> List[CoachingRequest]:
        with self.shared_thread_lock:
            return [waiting for waiting in self.waiting_trajectory]

    def get_pending_summary(self) -> tuple[int, bool, int]:
        """
        Return a compact snapshot of the coaching pipeline:
        waiting trajectories, whether one is currently being coached, and
        waiting answers that still need to be reinjected in the graph.
        """
        with self.shared_thread_lock:
            return (
                len(self.waiting_trajectory),
                self.active_request is not None,
                len(self.waiting_answer),
            )
        
    def force_stop_coaching(self):
        """
        Called from error to force the end of the coaching of this node.
        """
        if self.active_request is None:
            raise RuntimeError("Trying to force a coaching to end while nothing is being coached.")
        with self.shared_thread_lock:
            request = self.active_request
            self.waiting_answer.append(FixedAnswer(
                fixed_node=request.target_node,
                traj_solved=1,
                coaching_type=request.coaching_type,
                applies_trajectory_diagnostic=False,
            ))
            self.active_request = None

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

    def _get_diagnosable_steps(self, request: CoachingRequest) -> List[TrajectoryStep]:
        return [step for step in request.steps if step.diagnosable]
    
    def _get_current_stage_steps(self, request: CoachingRequest) -> List[TrajectoryStep]:
        return [step for step in request.steps if step.in_current_stage]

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
        selected_node : Union[AgentNode, CommanderNode],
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

        This follows:
        - include each query as `USER i: ...` or `SYSTEM i: ...`
        - include the corresponding robot answer only for steps *before* the
          target node
        - stop as soon as the target step is reached
        """
        lines: List[str] = []
        for idx, step in enumerate(request.steps, start=1):
            r, v = self._get_query_for_interaction(step.query)
            lines.append(f"{r} {idx}: {v}")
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
    
    def _get_query_for_interaction(self, query : str) -> tuple[str,str]:
        try:
            query_dict : Dict = json.loads(query)
            if "previous_tool_call" in query_dict:
                query_dict.pop("previous_tool_call")
            return "SYSTEM", json.dumps(query_dict)
        except:
            return "USER", query

    def _build_action_trajectory(
        self,
        request: CoachingRequest,
    ) -> List[tuple[str, str, bool]]:
        """
        Serialize a trajectory in the format expected by the trajectory-level
        diagnostic prompts.
        Only diagnosable node are set to True
        """
        trajectory: List[tuple[str, str, bool]] = []
        for step in request.steps:
            answer = step.answer if isinstance(step.answer, dict) else {}
            r, v = self._get_query_for_interaction(step.query)
            trajectory.append((r, v, step.diagnosable))
            trajectory.append(("ACTION", str(answer.get("action", {})), step.diagnosable))
            if step.diagnosable and step.memory_update is not None:
                trajectory.append(("MEMORY UPDATE", str(step.memory_update), step.diagnosable))
        return trajectory

    def _parse_json_answer(
        self,
        raw_output: str,
        *,
        require_action_key: bool = True,
        require_non_empty_action: bool = False,
    ) -> Optional[Dict[str, Any]]:
        try:
            out_dict = json.loads(raw_output)
        except Exception:
            return None

        think = out_dict.get("think")
        say = out_dict.get("say")
        if think is None or say is None:
            return None

        if "action" not in out_dict:
            if require_action_key:
                return None
            action: Any = {}
        else:
            action = out_dict["action"]
            if isinstance(action, list):
                action = action[0] if len(action) > 0 else {}

        if not isinstance(action, dict):
            return None
        if require_non_empty_action and action == {}:
            return None

        return {
            "think": think,
            "say": say,
            "action": action,
        }

    def _abort_request(
        self,
        request: CoachingRequest,
        *,
        fixed_node=None,
        history_node_id: Optional[int] = None,
    ) -> None:
        self.shared_state.add_fixed_answer(
            FixedAnswer(
                fixed_node=request.target_node if fixed_node is None else fixed_node,
                traj_solved=1,
                coaching_type=request.coaching_type,
                applies_trajectory_diagnostic=False,
            )
        )
        self.historic.append(
            history_node_id if history_node_id is not None else request.terminal_node.get_id()
        )

    def _complete_request(
        self,
        request: CoachingRequest,
        *,
        fixed_node: Union[AgentNode, CommanderNode],
        main: Optional[NodeInjection],
        extras: Optional[List[NodeInjection]] = None,
        history_node_id: Optional[int] = None,
    ) -> tuple[int, int]:
        waitings = self.shared_state.get_waiting_ids_view()
        to_remove = []

        for waiting_traj in waitings:
            if fixed_node.get_id() in waiting_traj.traj_id:
                # Case 1 : We fixed a node and this node was already present into the diagnostic 
                if is_trajectory_diagnostic_focus(waiting_traj.terminal_event, waiting_traj.focus):
                    to_remove.append(waiting_traj)
                
                # Case 2 : We fixed the same targeted node by the coaching request.
                elif fixed_node.get_id() == waiting_traj.target_node.get_id():
                    to_remove.append(waiting_traj)


        self.shared_state.add_fixed_answer(
            FixedAnswer(
                fixed_node=fixed_node,
                traj_solved=len(to_remove) + 1,
                main=main,
                extras=list(extras or []),
                coaching_type=request.coaching_type,
                applies_trajectory_diagnostic=request.applies_trajectory_diagnostic,
            ),
            to_remove,
        )
        self.historic.append(
            history_node_id if history_node_id is not None else request.terminal_node.get_id()
        )
        return len(waitings), len(to_remove)
