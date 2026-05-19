# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Optional
from queue import Queue

from ...data_graph import FixedAnswer, NodeInjection, ReinjectionAnchor
from ...data_graph.single_agent_node import AgentNode 
from ...data_graph.single_agent_node import CompleteSituationNode
from magma_core.base.data_structures import StatusReturn

from ..generic_end import BaseNodeEndManager

# Baseline switch: keep coached nodes attached to the graph/export, but do not
# send them back to the executor for validation/continuation.
REEXECUTE_COACHED_NODES = False

class SingleNodeEndManager(BaseNodeEndManager):

    coaching_pending : Queue[AgentNode] = Queue() # Stock Commander node (from coaching) which need to be completed by a Memory node and executed

    def has_coaching_pending(self) -> bool:
        return not self.coaching_pending.empty()

    def format_debug_snapshot(self) -> str:
        return f"end_coaching_pending={self.coaching_pending.qsize()}"
    
    def extract_coaching_pending_nodes(self, max_update_size : int) -> List[AgentNode]:
        """
        Get some nodes to update from coaching pending.
        
        :param max_update_size: The maximal number of nodes to extract from pending.
        :type max_update_size: int
        :return: The List of CommanderNode.
        :rtype: List[CommanderNode]
        """
        pending_env = []
        for _ in range(min(max_update_size, self.coaching_pending.qsize())):
            pending_env.append(self.coaching_pending.get())
        return pending_env

    def add_coaching_nodes(self, coaching_answers : List[FixedAnswer]):
        """
        Create node from the coaching answers and add them to the graph.
        """
        for answer in coaching_answers:
            stage_id = answer.fixed_node.get_stage_id()

            if not isinstance(answer.fixed_node, AgentNode):
                raise RuntimeError(f"Coaching returned an unknow type {type(answer.fixed_node)}. Want only AgentNode.")

            injections: List[NodeInjection] = []
            if answer.main is not None:
                injections.append(answer.main)
            injections.extend(answer.extras)

            created_nodes: List[AgentNode] = []
            executed_nodes: List[AgentNode] = []
            saved_only_nodes: List[AgentNode] = []
            new_fixed_node: Optional[AgentNode] = None
            skipped_injections = 0

            if answer.applies_trajectory_diagnostic:
                answer.fixed_node.mark_trajectory_diagnostic_applied()

            for injection_idx, injection in enumerate(injections):
                if not self._is_valid_coaching_proposal(injection.answer):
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
                    stage_id=stage_id,
                    new_fixed_node=new_fixed_node,
                    coaching_type=answer.coaching_type,
                )

                if created is None:
                    skipped_injections += 1
                    self.logger.warning(
                        (
                            "Skipping coaching injection %d/%d for node=%d stage=%d anchor=%s "
                            "because its anchor is unavailable"
                        ),
                        injection_idx + 1,
                        len(injections),
                        answer.fixed_node.get_id(),
                        stage_id,
                        injection.anchor.value,
                    )
                    continue

                created_nodes.append(created)
                if injection is answer.main:
                    new_fixed_node = created
                if injection.send_to_execution:
                    if REEXECUTE_COACHED_NODES:
                        executed_nodes.append(created)
                    else:
                        saved_only_nodes.append(created)

            if not created_nodes:
                self.counter_manager.register_completed_coaching(stage_id, track_future_success=False)
                self.counter_manager.del_coaching_per_stage(stage_id, answer.traj_solved)
                self.logger.warning(
                    (
                        "Coaching returned no reinjectable node for node=%d stage=%d "
                        "(injections=%d skipped=%d)"
                    ),
                    answer.fixed_node.get_id(),
                    stage_id,
                    len(injections),
                    skipped_injections,
                )
                continue

            for node in created_nodes:
                if node in executed_nodes or node in saved_only_nodes:
                    continue
                has_child = hasattr(node, "child") and node.child is not None
                if not has_child and len(node.alternatives) == 0:
                    node.mark_as_optimal()

            if executed_nodes:
                attempt_id = self.counter_manager.register_completed_coaching(stage_id, track_future_success=True)
                for node in executed_nodes:
                    self.coaching_pending.put(node)
                    if attempt_id is not None:
                        node.add_coaching_attempt_id(attempt_id)
            else:
                self.counter_manager.register_completed_coaching(stage_id, track_future_success=False)
                if saved_only_nodes:
                    self.logger.info(
                        (
                            "Coaching re-execution disabled; saved %d coached node(s) for node=%d "
                            "stage=%d without queuing them for execution"
                        ),
                        len(saved_only_nodes),
                        answer.fixed_node.get_id(),
                        stage_id,
                    )

            self.counter_manager.del_coaching_per_stage(stage_id, answer.traj_solved) # We do this after to ensure that the node is added before to pending coaching
            self.logger.info(
                "Coaching reinjection completed for node=%d stage=%d pending_coaching=%d",
                answer.fixed_node.get_id(),
                stage_id,
                self.counter_manager.get_coaching_budget(stage_id).pending,
            )

    def _create_injected_node(
        self,
        *,
        fixed_node: AgentNode,
        injection: NodeInjection,
        stage_id: int,
        new_fixed_node: Optional[AgentNode],
        coaching_type: str,
    ) -> Optional[AgentNode]:
        if injection.anchor == ReinjectionAnchor.FIXED_NODE:
            parent_situation = fixed_node.get_parent()
            # If it's a fixed node case, that's means we replace the older one
            fixed_node.mark_coaching_handled(coaching_type, True) 

        elif injection.anchor == ReinjectionAnchor.RECOVERY_NODE:
            fixed_node.mark_coaching_handled(coaching_type, False)
            if injection.status_dict is None:
                raise RuntimeError("A recovery_node injection requires a status_dict")
            parent_situation = self._get_or_build_recovery_situation(
                anchor_node=fixed_node,
                status_dict=injection.status_dict,
                decrement_step=True,
                attach_as_alternative=True,
            )

        elif injection.anchor == ReinjectionAnchor.RECOVERY_FIXED_NODE:
            if new_fixed_node is None:
                return None
            if injection.status_dict is None:
                raise RuntimeError("A recovery_fixed_node injection requires a status_dict")
            parent_situation = self._build_recovery_situation(
                anchor_node=new_fixed_node,
                status_dict=injection.status_dict,
                decrement_step=False,
                attach_as_alternative=True,
            )
        else:
            raise RuntimeError(f"Unexpected reinjection anchor {injection.anchor}")

        created = AgentNode(
            parent=parent_situation,
            id=self.graph_manager.get_new_node_id(),
            think=injection.answer["think"],
            say=injection.answer["say"],
            action=injection.answer["action"],
            stage_id=stage_id
        )
        parent_situation.add_child(created)
        created.mark_created_by_coaching(coaching_type, injection.anchor.value)
        if injection.anchor == ReinjectionAnchor.FIXED_NODE and fixed_node.has_trajectory_diagnostic_applied():
            # We do this to ensure that we mark the novel trajectory also as diagnosed (only if the fixed node was diagnosided)
            created.mark_trajectory_diagnostic_applied()
        return created

    def _get_or_build_recovery_situation(
        self,
        *,
        anchor_node: AgentNode,
        status_dict: dict,
        decrement_step: bool,
        attach_as_alternative: bool,
    ) -> CompleteSituationNode:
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
                decrement_step=decrement_step,
                attach_as_alternative=attach_as_alternative,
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
        decrement_step: bool,
        attach_as_alternative: bool,
    ) -> CompleteSituationNode:
        old_situation = anchor_node.get_situation()
        histo = self.graph_manager._build_history(
            old_situation.instruction.get_timestamp(),
            old_situation.instruction,
            anchor_node.get_data()["say"],
            anchor_node.get_data()["action"],
            old_situation.history if old_situation.history is not None else [],
        )
        mixed_situation = old_situation.mix_with(
            new_history=histo,
            new_query=StatusReturn(status_dict),
        )
        situation_node = CompleteSituationNode(
            situation=mixed_situation,
            parent=anchor_node,
            reset_step=False,
        )
        if decrement_step:
            situation_node.step_level -= 1

        has_primary_child = anchor_node.child is not None if hasattr(anchor_node, "child") else False
        # A recovery path should only become an alternative when the anchor
        # already exposes a primary continuation. Otherwise we materialize it as
        # the primary child to avoid serializing `leaf+N.json` for a single
        # recovery continuation.
        if has_primary_child:
            anchor_node.add_alternative_child(situation_node)
        else:
            anchor_node.add_child(situation_node)
        return situation_node


    
