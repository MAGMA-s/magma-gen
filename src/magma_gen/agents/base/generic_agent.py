# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from typing import Dict, List, Optional, Type
import time, requests
import threading, logging
from requests.exceptions import ConnectionError, RequestException
from uuid import uuid4
from magma_core.simulation.agents import BadAgentAnswer

from magma_core.simulation.data_structures import Situation
from magma_core.protocol.agent import AgentOutput, AgentRequest, AgentResponse
from magma_core.simulation.agents import AgentAnswer, ValidAgentAnswer
from magma_core.simulation.skills import (
    BaseSkill,
    SkillExecutionContext,
    SkillManager,
    SkillRegistration,
)

from magma_gen.graph import (
    AgentNode,
    ModelGraphWork,
    ResumeGraphWork,
    SituationNode,
    Node,
    FixedAnswer,
)
from magma_gen.managers import GraphManager, NodeEndManager
from .agent_coaching import BaseAgentCoachingManager

class BaseAgentManager:


    max_update_size : int

    logger : logging.Logger
    progress_logger : logging.Logger

    # Reference
    graph_manager : GraphManager
    agent_coaching_manager : BaseAgentCoachingManager
    skill_manager : SkillManager

    def __init__(
            self,
            server_address : str,
            number_of_branch: int, # Branch number per nodes.
            graph_manager : GraphManager,
            node_end_manager : NodeEndManager,
            llm_min_interval_time : float = 5.0, # in seconds,
            max_update_size : int = 10,
            skill_types: Optional[List[Type[BaseSkill]]] = None,
            timeout: float = 360,
        ):
        self.logger = logging.getLogger("MANAGER")
        self.progress_logger = logging.getLogger("PROGRESS")
        self.nb_branch = number_of_branch
        self.agents_container_url = server_address.rstrip("/")
        self.timeout = timeout
        self.max_update_size = max_update_size
        self.skill_manager = SkillManager(skill_types)

        self.graph_manager = graph_manager
        self.agent_coaching_manager = BaseAgentCoachingManager(
            graph_manager=graph_manager,
            node_end_manager=node_end_manager,
            logger=self.logger,
        )

        self.thread_exception = None
        self.exception_lock = threading.Lock()

        self.thread_running = False
        self.stop_requested = threading.Event()
        self.thread = threading.Thread(target=self._periodic_computing_of_actions, args=(llm_min_interval_time,), daemon=True)

    def still_running(self) -> bool:
        """Allows to verify that there is still running or pending envs"""
        with self.exception_lock:
            if self.thread_exception != None:
                raise self.thread_exception
        return self.thread_running

    def send_to_container(self, request: AgentRequest) -> List[AgentOutput]:
        wire_request = request.model_dump(mode="json")
        AgentRequest.model_validate(wire_request)
        endpoint = "/v1/responses"
        try:
            ti = time.time()
            response = requests.post(
                f"{self.agents_container_url}{endpoint}",
                json=wire_request,
                timeout=self.timeout,
            )
            ti = time.time() - ti
            response.raise_for_status()
        except ConnectionError as e:
            raise RuntimeError(f"[MagmaLLM] Connection error: {e}") from e
        except RequestException as e:
            response_text = ""
            if getattr(e, "response", None) is not None:
                response_text = f"\nResponse body: {e.response.text}"
            raise RuntimeError(f"[MagmaLLM] Request failed: {e}{response_text}") from e

        self.logger.info(
            "Container call endpoint=%s completed in %.2fs with payload_size=%d",
            endpoint,
            ti,
            len(request.inputs),
        )
        parsed = AgentResponse.model_validate(response.json())
        parsed.validate_request(request)
        outputs = parsed.root
        if self.stop_requested.is_set():
            raise RuntimeError("Generation stopped while waiting for a model response")
        return outputs

    def _format_node_ref(self, node : Node) -> str:
        return f"{node.get_id()}@s{node.get_stage_id()}#step{node.get_step_level()}"

    def _periodic_computing_of_actions(self, interval : float = 5.0):
        self.thread_running = True
        try:
            while self.thread_running and not self.stop_requested.is_set():
                start_time = time.time()

                # Check if there is some coaching pending nodes
                if self.agent_coaching_manager.has_coaching_pending():
                    self.graph_manager.start_pending_updates()
                    pending_nodes = self.agent_coaching_manager.extract_coaching_pending_nodes(100)
                    # Computing agent Answer
                    agent_answer_dict = self._send_coaching_pending(pending_nodes)
                    # Converting to Skill execution
                    self._register_agent_answers(agent_answer_dict)
                    self.agent_coaching_manager.complete_coaching_pending_nodes(
                        pending_nodes
                    )

                # Check if there is some pending nodes
                elif self.graph_manager.has_pending():
                    self.graph_manager.start_pending_updates()
                    pending_work = self.graph_manager.extract_pending_work(
                        self.max_update_size
                    )
                    model_nodes = [
                        work.situation_node
                        for work in pending_work
                        if isinstance(work, ModelGraphWork)
                    ]
                    if model_nodes:
                        agent_answer_dict = self._send_pending_to_model(model_nodes)
                        self._register_agent_answers(agent_answer_dict)

                    for work in pending_work:
                        if not isinstance(work, ResumeGraphWork):
                            continue
                        situation_node = work.situation_node
                        suspended = self.skill_manager.get_suspended_answer(
                            situation_node.get_skill_state_ref()
                        )
                        if suspended is None:
                            raise RuntimeError(
                                "A resume graph work item has no suspended answer"
                            )
                        resumed_node = AgentNode(
                            situation_node,
                            self.graph_manager.get_new_node_id(),
                            suspended,
                        )
                        resumed_node.mark_internal_execution()
                        situation_node.add_child(resumed_node)
                        if self.graph_manager.observer is not None:
                            self.graph_manager.observer.publish(resumed_node)
                        self.graph_manager.add_new_running_nodes([resumed_node])
                        self.skill_manager.resume(
                            resumed_node.get_id(),
                            situation_node.get_skill_state_ref(),
                            self._build_skill_execution_context(situation_node),
                        )
                        self.progress_logger.info(
                            "WORK | suspended_resume | nodes=[%s]",
                            self._format_node_ref(resumed_node),
                        )

                else:
                    nodes = self.graph_manager.get_running_nodes_id()
                    if len(nodes) > 0:
                        self.logger.info("Skipping model call because nodes are still running: %s", nodes)
                    else:
                        self.logger.info("Skipping model call because coaching/counter updates are still in progress")

                self.graph_manager.end_pending_updates()
                elapsed = time.time() - start_time
                sleep_time = max(0, interval - elapsed)
                self.stop_requested.wait(sleep_time)

        except Exception as e:
            with self.exception_lock:
                self.thread_exception = e

        self.thread_running = False

    def _send_coaching_pending(self, pending_nodes: List[AgentNode]) -> Dict[int, AgentAnswer]:
        for index, node in enumerate(pending_nodes):
            node.parent.request_input_id = index
            node.parent.num_outputs = 1
        request = AgentRequest(request_id=uuid4().hex, inputs=[
            node.parent.agent_input() for node in pending_nodes
        ])
        outputs = self.send_to_container(request)
        valid = []
        for output in outputs:
            node = pending_nodes[output.source_id]
            node.apply_agent_output(output)
            if self.graph_manager.observer is not None:
                self.graph_manager.observer.publish(node)
            if node.is_bad():
                node.mark_as_error()
                self.try_enqueue_format_coaching(node)
            else:
                valid.append(node)
        self.graph_manager.add_new_running_nodes(valid)
        return {node.id: node.answer for node in valid}

    def _send_pending_to_model(self, pending_nodes: List[SituationNode]) -> Dict[int, AgentAnswer]:
        if not pending_nodes:
            return {}
        tools = self.skill_manager.get_api()
        for index, node in enumerate(pending_nodes):
            node.tools = tools
            node.request_input_id = index
            node.num_outputs = self.nb_branch
        request = AgentRequest(request_id=uuid4().hex, inputs=[
            node.agent_input() for node in pending_nodes
        ])
        outputs = self.send_to_container(request)
        valid = []
        for output in outputs:
            parent = pending_nodes[output.source_id]
            node = AgentNode(parent, self.graph_manager.get_new_node_id(), BadAgentAnswer(
                say="", raw_action="", reason="Pending agent response",
                source_node_id=parent.get_id(), agent_step_id=parent.get_step_level(),
            ))
            node.apply_agent_output(output)
            parent.add_child(node)
            if self.graph_manager.observer is not None:
                self.graph_manager.observer.publish(node)
            if node.is_bad():
                self.try_enqueue_format_coaching(node)
            else:
                valid.append(node)
        self.graph_manager.add_new_running_nodes(valid)
        return {node.id: node.answer for node in valid}

    def start(
            self,
            situation : Situation
        ):
        """This allows to create original env nodes from the base situation and launch the llm thread."""

        self.skill_manager.reset_states()
        state_ref = self.skill_manager.initialize_robot_statuses(situation.attributes)
        self.graph_manager.start_root_nodes([situation], [state_ref])
        if not self.thread_running:
            self.thread_running = True
            self.thread.start()

    def _build_skill_execution_context(
        self,
        situation_node: SituationNode,
    ) -> SkillExecutionContext:
        parent = situation_node.get_parent()
        stage_id = situation_node.get_stage_id()
        step_summary = (
            parent.step_summary
            if parent is not None and parent.get_stage_id() == stage_id
            else None
        )
        return SkillExecutionContext(
            stage_id=stage_id,
            attributes=situation_node.get_situation().attributes,
            tool_calls=step_summary.tool_calls if step_summary is not None else 0,
            forgiven_tool_calls=(
                step_summary.forgiven_tool_calls
                if step_summary is not None
                else 0
            ),
            flag_answer_to_user=(
                situation_node.get_situation().flag_answer_to_user
            ),
        )

    def _register_agent_answers(
        self,
        answers: Dict[int, AgentAnswer],
    ) -> None:
        registrations = {}
        for node_id, answer in answers.items():
            node = self.graph_manager.get_running_node(node_id)
            situation_node = node.get_parent()
            if not isinstance(answer, ValidAgentAnswer):
                raise TypeError("Only valid answers can reach the skill manager")
            registrations[node_id] = SkillRegistration(
                answer=answer,
                execution_context=self._build_skill_execution_context(situation_node),
                state_ref=situation_node.get_skill_state_ref(),
            )
        if registrations:
            self.skill_manager.register(registrations)

    def has_coaching_pending(self) -> bool:
        """
        Return True when coached nodes are waiting to be re-executed.
        """
        return self.agent_coaching_manager.has_coaching_pending()

    def add_coaching_nodes(self, coaching_answers: List[FixedAnswer]) -> None:
        """
        Materialize coaching proposals through the generic reinjection manager.
        """
        self.agent_coaching_manager.add_coaching_nodes(coaching_answers)

    def try_enqueue_format_coaching(self, agent_node: AgentNode) -> int:
        """
        Entry point used by concrete agents when model output is malformed.
        """
        return self.agent_coaching_manager.try_enqueue_format_coaching(agent_node)
