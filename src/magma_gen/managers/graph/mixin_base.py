# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from queue import Queue
from typing import Dict, List, Optional
from abc import ABC
import logging, threading

from magma_core.simulation.data_structures import (
    EmptyInstruction,
    Instruction,
    Situation,
)
from magma_core.simulation.skills import SkillStateRef
from magma_core.workers import LMWorker, LMWorkerPool

from magma_gen.graph.data_structure import (
    ModelGraphWork,
    ResumeGraphWork,
    StageContinuation,
)
from magma_gen.graph.node_info import NodeResult
from magma_gen.graph.nodes import (
    AgentNode,
    CompleteSituationNode,
    SituationNode,
)
from magma_gen.managers.counter import BaseCounterManager

class GraphManagerMixin(ABC):
    """
    Base class for GraphManager mixins.

    Mixins document and type a slice of GraphManager behavior. 
    They are not valid standalone objects because their state 
    is initialized by GraphManager.
    
    This base builds graph nodes and derives the next Situation 
    from an executed AgentNode.

    """

    root_nodes: List[CompleteSituationNode]
    retry_stage_nodes: Dict[int, List[SituationNode]]
    pending: Queue[ModelGraphWork | ResumeGraphWork]
    updating_env: List[ModelGraphWork | ResumeGraphWork]

    counter_manager: BaseCounterManager

    pending_for_paraphrasing: Dict
    paraphrasing_lock: threading.Lock
    pending_instruction_releases: int

    nodes_by_id: Dict[int, AgentNode]
    running: Dict[int, AgentNode]
    running_lock: threading.Lock

    update: bool
    update_lock: threading.Lock

    NODE_ID: int
    no_more_node_availaible: int
    release_updating: threading.Event

    thread_running: bool
    thread_exception: Optional[BaseException]
    exception_lock: threading.Lock

    worker: Optional[LMWorker | LMWorkerPool]
    logger: logging.Logger

    def __init__(self) -> None:
        if type(self).__name__.endswith("Mixin"):
            raise TypeError(
                f"{type(self).__name__} is a GraphManager mixin and cannot be "
                "instantiated directly"
            )
    
    def register_initial_stage_node(self, node: SituationNode) -> None:
        """
        Remember the first SituationNode of a stage for future stage retries.
        """
        stage_id = node.get_stage_id()
        nodes = self.retry_stage_nodes.setdefault(stage_id, [])
        if node not in nodes:
            nodes.append(node)

    def start_root_nodes(
        self,
        situations: List[Situation],
        state_refs: List[SkillStateRef],
    ) -> None:
        """
        Create and enqueue the root SituationNodes for a new generation run.
        """
        if len(situations) != len(state_refs):
            raise ValueError("Each root situation requires one skill state reference")
        for situation, state_ref in zip(situations, state_refs):
            node = CompleteSituationNode(
                situation=situation,
                stage_id=0,
                parent=None,
                skill_state_ref=state_ref,
            )
            self.counter_manager.count_pending_per_stage(0)
            self.enqueue_model_work(node)
            self.root_nodes.append(node)
            self.register_initial_stage_node(node)

    # These fonctions are called to create transition nodes between agents one

    def create_situation_node(
        self,
        continuation: StageContinuation,
        parent_node: AgentNode,
    ) -> CompleteSituationNode:
        """
        Create the next normal SituationNode after an executed AgentNode.

        reset_step=True means the parent completed a stage, so the new
        SituationNode starts the next stage at step 1.
        """
        memory = parent_node.output_memory
        situation = continuation.situation
        if situation is None:
            raise RuntimeError("Cannot create a graph node without a continuation situation")
        if continuation.resume_suspended:
            if not isinstance(situation.instruction, EmptyInstruction):
                raise RuntimeError(
                    "Suspended work can resume automatically only behind an empty input"
                )
            if continuation.override_instruction is not None:
                raise RuntimeError(
                    "A resumed execution cannot override its empty stage input"
                )
            next_situation = situation.copy_with(memory={}, history=[])
        else:
            next_situation = situation.mix_with(
                new_query=continuation.override_instruction,
                new_memory={},
                new_history=[],
            )

        # Memory is an immutable agent-owned snapshot until the next HTTP boundary.
        next_situation.memory = memory
        stage_id = parent_node.get_stage_id()
        if continuation.reset_step:
            stage_id += 1

        node = CompleteSituationNode(
            situation=next_situation,
            parent=parent_node,
            stage_id=stage_id,
            skill_state_ref=continuation.skill_state_ref,
            resume_suspended=continuation.resume_suspended,
        )
        node.tools = parent_node.parent.tools
        node.extra_keys = {key: value for key, value in parent_node.parent.extra_keys.items() if key != "coaching"}
        parent_node.add_child(node)
        if continuation.reset_step:
            # If the situation node is the first one from a stage
            # we mark it to be able to reset to it in case of errors
            self.register_initial_stage_node(node)

        self.counter_manager.count_pending_per_stage(stage_id)
        if continuation.resume_suspended:
            self.enqueue_resume_work(node)
        else:
            self.enqueue_model_work(node)
        return node
