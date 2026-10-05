# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from typing import List
import logging
from copy import deepcopy
from magma_core.simulation.agents import BadAgentAnswer

from magma_core.simulation.data_structures import StatusReturn

from magma_gen.graph import AgentNode, CompleteSituationNode, FixedAnswer, NodeInjection, ReinjectionAnchor
from magma_gen.managers import GraphManager, NodeEndManager


class BaseAgentCoachingManager():
    """
    Converts coaching answers into graph nodes and execution queue entries.

    It is used by runner and agents to handle nodes that come from coaching.
    If coaching is deactivated, it's never used.
    """

    logger : logging.Logger

    node_end_manager : NodeEndManager
    graph_manager : GraphManager

    def __init__(
            self,
            graph_manager : GraphManager,
            node_end_manager : NodeEndManager,
            logger : logging.Logger,
        ) -> None:
        self.logger = logger
        self.node_end_manager = node_end_manager
        self.graph_manager = graph_manager

    def has_coaching_pending(self) -> bool:
        """
        Return True when coached nodes are waiting for agent-side re-execution.
        """
        return not self.node_end_manager.coaching_pending.empty()

    def extract_coaching_pending_nodes(self, max_update_size : int) -> List[AgentNode]:
        """
        Pop coached nodes that the AgentManager should send back to execution.
        """
        pending_nodes = []
        for _ in range(min(max_update_size, self.node_end_manager.coaching_pending.qsize())):
            pending_nodes.append(self.node_end_manager.coaching_pending.get())
        return pending_nodes

    def complete_coaching_pending_nodes(
        self,
        pending_nodes: List[AgentNode],
    ) -> None:
        """Mark coached nodes as no longer waiting after agent registration."""
        for node in pending_nodes:
            self.node_end_manager.counter_manager.del_pending_per_stage(
                node.get_stage_id()
            )

    def try_enqueue_format_coaching(self, agent_node : AgentNode) -> int:
        """
        Ask NodeEndManager to enqueue format coaching for a malformed node.
        """
        return self.node_end_manager.try_enqueue_format_coaching(agent_node)

    def add_coaching_nodes(self, coaching_answers: List[FixedAnswer]) -> None:
        """
        Materialize coaching answers into graph nodes.
        Called from the runner after getting the list of Fixed Answers
        """
        for answer in coaching_answers:
            stage_id = answer.fixed_node.get_stage_id()

            if not isinstance(answer.fixed_node, AgentNode):
                raise RuntimeError(
                    f"Coaching returned an unknow type {type(answer.fixed_node)}. "
                    "Want only AgentNode."
                )

            injections: List[NodeInjection] = []
            if answer.main is not None:
                injections.append(answer.main)
            injections.extend(answer.extras)

            created_nodes: List[AgentNode] = []
            skipped_injections = 0

            if answer.applies_trajectory_diagnostic:
                answer.fixed_node.mark_trajectory_diagnostic_applied()

            for injection_idx, injection in enumerate(injections):
                if not injection.extra_keys:
                    skipped_injections += 1
                    self.logger.warning(
                        "Skipping invalid coaching injection %d/%d for node=%d stage=%d anchor=%s",
                        injection_idx + 1,
                        len(injections),
                        answer.fixed_node.get_id(),
                        stage_id,
                        injection.anchor.value,
                    )
                    continue

                created = self._create_injected_node(
                    fixed_node=answer.fixed_node,
                    injection=injection,
                    coaching_type=answer.coaching_type,
                )

                created.coaching_source = {**answer.source_metadata, "node_id": answer.fixed_node.id,
                                           "request_id": answer.coaching_request_id}
                created_nodes.append(created)

            self._finalize_coaching_answer(
                answer=answer,
                stage_id=stage_id,
                created_nodes=created_nodes,
                skipped_injections=skipped_injections,
                total_injections=len(injections),
            )

    def _finalize_coaching_answer(
        self,
        *,
        answer: FixedAnswer,
        stage_id: int,
        created_nodes: List[AgentNode],
        skipped_injections: int,
        total_injections: int,
    ) -> None:
        """
        Update counters and queues after one coaching answer was processed.
        """
        if not created_nodes:
            if (
                answer.coaching_request_id is not None
                and self.node_end_manager.coaching_manager is not None
            ):
                self.node_end_manager.coaching_manager.example_registry.discard_request(
                    answer.coaching_request_id
                )
            self.node_end_manager.counter_manager.register_completed_coaching(
                stage_id,
                track_future_success=False,
            )
            self.node_end_manager.counter_manager.del_coaching_per_stage(
                stage_id,
                answer.traj_solved,
            )
            self.logger.warning(
                (
                    "Coaching returned no reinjectable node for node=%d stage=%d "
                    "(injections=%d skipped=%d)"
                ),
                answer.fixed_node.get_id(),
                stage_id,
                total_injections,
                skipped_injections,
            )
            return

        attempt_id = self.node_end_manager.counter_manager.register_completed_coaching(
            stage_id,
            track_future_success=True,
        )
        for node in created_nodes:
            self.node_end_manager.counter_manager.count_pending_per_stage(
                node.get_stage_id()
            )
            self.node_end_manager.coaching_pending.put(node)
            if attempt_id is not None:
                node.add_coaching_attempt_id(attempt_id)
        if (
            attempt_id is not None
            and answer.coaching_request_id is not None
            and self.node_end_manager.coaching_manager is not None
        ):
            self.node_end_manager.coaching_manager.example_registry.bind_attempt(
                attempt_id,
                answer.coaching_request_id,
            )

        self.node_end_manager.counter_manager.del_coaching_per_stage(stage_id, answer.traj_solved)
        self.logger.info(
            "Coaching reinjection completed for node=%d stage=%d pending_coaching=%d",
            answer.fixed_node.get_id(),
            stage_id,
            self.node_end_manager.counter_manager.get_coaching_budget(stage_id).pending,
        )

    def _create_injected_node(
        self,
        *,
        fixed_node: AgentNode,
        injection: NodeInjection,
        coaching_type: str,
    ) -> AgentNode:
        """
        Create one coached replacement/recovery AgentNode.
        """
        fixed_node.mark_coaching_handled(coaching_type, injection.anchor == ReinjectionAnchor.FIXED_NODE)
        original = injection.input_situation
        if original is None:
            if injection.anchor == ReinjectionAnchor.FIXED_NODE:
                original = fixed_node.get_parent()
            else:
                original = self._get_or_build_recovery_situation(
                    anchor_node=fixed_node, status_dict=injection.status_dict,
                )
        parent_situation = CompleteSituationNode(
            situation=original.situation.copy_with(), parent=original.parent,
            stage_id=original.get_stage_id(), skill_state_ref=original.get_skill_state_ref(),
        )
        parent_situation.step_level = original.step_level
        parent_situation.tools = original.tools
        parent_situation.extra_keys = deepcopy(original.extra_keys)
        parent_situation.extra_keys["coaching"] = deepcopy(injection.extra_keys)
        # Keep the alternative input reachable without mutating shared original input.
        if original.parent is not None:
            original.parent.add_alternative_child(parent_situation)
        else:
            self.graph_manager.root_nodes.append(parent_situation)
        node_id = self.graph_manager.get_new_node_id()
        created = AgentNode(parent_situation, node_id, BadAgentAnswer(
            say="", raw_action="", reason="Awaiting coaching materialization",
            source_node_id=parent_situation.get_id(), agent_step_id=parent_situation.get_step_level(),
        ))
        parent_situation.add_child(created)
        created.mark_created_by_coaching(coaching_type, injection.anchor.value)
        if (
            injection.anchor == ReinjectionAnchor.FIXED_NODE
            and fixed_node.has_trajectory_diagnostic_applied()
        ):
            created.mark_trajectory_diagnostic_applied()
        return created

    def _get_or_build_recovery_situation(
        self,
        *,
        anchor_node: AgentNode,
        status_dict: dict,
    ) -> CompleteSituationNode:
        """
        Reuse an existing recovery child or build one from terminal feedback.
        """
        child_situation = anchor_node.child if hasattr(anchor_node, "child") else None
        if child_situation is None:
            self.logger.info(
                (
                    "Recovery reinjection for node=%d stage=%d has no existing child situation; "
                    "building one from the terminal status"
                ),
                anchor_node.get_id(),
                anchor_node.get_stage_id(),
            )
            return self._build_recovery_situation(
                anchor_node=anchor_node,
                status_dict=status_dict,
            )
        if not isinstance(child_situation, CompleteSituationNode):
            raise RuntimeError(
                "Recovery reinjection for node=%d stage=%d expected a complete child situation"
                % (anchor_node.get_id(), anchor_node.get_stage_id())
            )
        return child_situation

    def _build_recovery_situation(
        self,
        *,
        anchor_node: AgentNode,
        status_dict: dict,
    ) -> CompleteSituationNode:
        """
        Build a SituationNode that resumes from an error status.
        """
        old_situation = anchor_node.get_input_situation()
        mixed_situation = old_situation.mix_with(
            new_memory=anchor_node.output_memory,
            new_history=[], new_query=StatusReturn(status_dict),
        )
        situation_node = CompleteSituationNode(
            situation=mixed_situation,
            parent=anchor_node,
            stage_id=anchor_node.get_stage_id(),
            skill_state_ref=anchor_node.get_output_skill_state_ref(),
        )
        situation_node.tools = anchor_node.parent.tools
        situation_node.extra_keys = deepcopy(anchor_node.parent.extra_keys)
        situation_node.extra_keys.pop("coaching", None)
        situation_node.step_level -= 1

        has_primary_child = anchor_node.child is not None if hasattr(anchor_node, "child") else False
        if has_primary_child:
            anchor_node.add_alternative_child(situation_node)
        else:
            anchor_node.add_child(situation_node)
        return situation_node
