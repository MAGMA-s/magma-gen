# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Optional, Union
import json, logging
from concurrent.futures import Future

from magma_gen.data_generator.managers.coaching.coach_base import SharedCoachingState
from magma_core.protocol.payload.coaching_payload import FixTextOnlyStage, DiagnosticFailure, FixActionStage
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode

from magma_gen.data_generator.data_graph import FailedTrajectory, CoachingTrajectory, FixedAnswer, ActionFailedTrajectory
from .coach_base import BaseCoach

class FailureCoaching(BaseCoach):
    """
    Failure case coaching.
    Currently supporting text-only failures and short single-agent action
    failures.

    Allowing to propose a fixed version of the original data ensuring completion.
    """

    current_payload : Optional[DiagnosticFailure]

    def __init__(self, shared_state: SharedCoachingState) -> None:
        super().__init__(shared_state)
        self.current_payload = None
        self.logger = logging.getLogger("COACHING.FAILURE")

    def add_failed_trajectory(
            self,
            terminal_node : Union[CommanderNode, AgentNode],
            stage_id : int,
            stages_description : List,
            exceeds : bool,
            error_descriptions: Optional[List[str]] = None,
        ) -> Optional[FailedTrajectory]:
        set_of_constraints = []
        if not stages_description[stage_id]["text_only"]:
            if isinstance(terminal_node, CommanderNode):
                self.logger.info(
                    "Skipping failure coaching for node=%d stage=%d because dual-agent action failure coaching is not implemented yet",
                    terminal_node.get_id(),
                    stage_id,
                )
                return None
            if exceeds:
                self.logger.info(
                    "Skipping failure coaching for node=%d stage=%d because exceeded action-stage failure coaching is not implemented yet",
                    terminal_node.get_id(),
                    stage_id,
                )
                return None
            # Specific coaching in case of instant catastrophic failure (breaking constraints, missing goals)
            for i in range(len(stages_description)):
                if i >= stage_id:
                    break
                if stages_description[i]["text_only"]: #todo : Handle constraint + cycle at the same time
                    set_of_constraints.append(stages_description[i]["instruction"])

        if isinstance(terminal_node, CommanderNode):
            element = self._extract_trajectory_commander(
                terminal_node,
                stages_description,
                error_descriptions=error_descriptions,
            )
        else:
            element = self._extract_trajectory_agent(
                terminal_node,
                stages_description,
                error_descriptions=error_descriptions,
            )

        if len(element.traj_id) > 2:
            self.logger.info(
                "Skipping failure coaching for node=%d stage=%d because multi-step failure coaching is not implemented yet (traj_len=%d traj=%s)",
                terminal_node.get_id(),
                stage_id,
                len(element.traj_id),
                element.traj_id,
            )
            return None
        
        with self.thread_lock:
            if terminal_node.get_id() in self.historic:
                self.logger.info(
                    "Skipping failure coaching for node=%d stage=%d because this exact node was already coached before",
                    terminal_node.get_id(),
                    stage_id,
                )
                return None

        if stages_description[stage_id]["text_only"]:
                return FailedTrajectory(
                    node=terminal_node,
                    user_instruction=element.trajectory[0][1],
                    model_answer=terminal_node.get_data(),
                    traj_id=element.traj_id,
                    original_memory=element.original_memory,
                    error_descriptions=element.error_descriptions,
                    stage_id = stage_id
                )
        else:
            return ActionFailedTrajectory(
                node=terminal_node,
                user_instruction=element.trajectory[0][1],
                model_answer=terminal_node.get_data(),
                traj_id=element.traj_id,
                original_memory=set_of_constraints,
                error_descriptions=element.error_descriptions,
                stage_id = stage_id,
                dual=isinstance(terminal_node, CommanderNode),
            )
    
    def build_payload(self, waiting_traj : FailedTrajectory, goal_description : str, tools : List) -> bool:
        stage_description = self._enrich_stage_description(
            goal_description,
            waiting_traj.error_descriptions,
        )
        if isinstance(waiting_traj, ActionFailedTrajectory):
            payload = DiagnosticFailure(
                stage_description=stage_description,
                model_answer=waiting_traj.model_answer,
                user_instruction=waiting_traj.user_instruction,
                memory=waiting_traj.original_memory,
                dual_mode=waiting_traj.dual,
                tools=tools,
                attributes=waiting_traj.node.get_situation().attributes,
                id=0
            )
            
            if self.current_payload is not None:
                raise RuntimeError("Trying to set a new payload while precedent is still active")
            self.current_payload = payload
            self.shared_state.submit(payload, callback=self._on_action_diagnostic)
        else:
            payload = FixTextOnlyStage(
                stage_description=stage_description,
                model_answer=waiting_traj.model_answer,
                user_instruction=waiting_traj.user_instruction,
                memory=waiting_traj.original_memory,    
                id=0
            )
            self.shared_state.submit(payload, callback=self._on_failure_correction)
        return True
    
    def _on_action_diagnostic(self, fut : Future):
        _, list_messages = fut.result()
        if self.current_payload is None:
            raise RuntimeError("Getting a diagnostic but current payload is None")
        # print("DIAGNOSTIC :\n", list_messages[-1]["content"])
        payload = FixActionStage(
            list_messages,
            attributes=self.current_payload.attributes,
            tools=self.current_payload.tools,
            id = 0
        )
        self.shared_state.submit(payload, callback=self._on_failure_correction)
        
    
    def _on_failure_correction(self, fut : Future):
        _, out = fut.result()
        
        coached_traj = self.shared_state.get_sended_view()

        try:
            out_dict = json.loads(out)
            think = out_dict.get("think", None)
            say = out_dict.get("say", None)
            action = out_dict.get("action",{})

            if think is None or say is None:
                raise RuntimeError("No correct dict found")
            
            if isinstance(action,List):
                action = action[0]
            
        except Exception as e:
            self.logger.warning("Coaching of node %d fail due to %s", coached_traj.node.id, e)
            self.shared_state.force_stop_coaching()
            return
            
        to_remove : List[CoachingTrajectory] = []
        waitings = []
        waitings = self.shared_state.get_waiting_ids_view()
        for waiting in waitings:
            if waiting.node.get_id() == coached_traj.node.get_id():
                # print(f"FOUND {i} in waiting node {waiting.node.id} with {waiting.traj_id}")
                to_remove.append(waiting)

        self.logger.info(
            "Completed failure coaching for node=%d stage=%d traj_solved=%d pruned_waiting=%d waiting_before=%d",
            coached_traj.node.get_id(),
            coached_traj.stage_id,
            len(to_remove) + 1,
            len(to_remove),
            len(waitings),
        )
        self.current_payload = None
        self.shared_state.add_fixed_answer(FixedAnswer(
                fixed_node=coached_traj.node,
                proposed_answer={
                    "think":think,
                    "say" : say,
                    "action" : action
                },
                traj_solved=len(to_remove)+1 # +1 because we also remove the one we just did.
            ),
            to_remove
        )
       
        self.historic.append(coached_traj.node.get_id())
