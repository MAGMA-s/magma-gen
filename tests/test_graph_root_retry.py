# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from queue import Queue
import logging

from magma_core.base.data_structures import Situation, UserInstruction
from magma_gen.data_generator.data_graph.single_agent_node import CompleteSituationNode
from magma_gen.data_generator.managers.counter import CounterManager, RootTrajectory, StageRetryTrajectory
from magma_gen.data_generator.managers.single_agent.graph import SingleGraphManager


def _make_root(query: str) -> CompleteSituationNode:
    return CompleteSituationNode(
        Situation(
            memory=[f"memory::{query}"],
            preserved_memory_indices=[],
            attributes={},
            instruction=UserInstruction(query),
            flag_answer_to_user=False,
        )
    )


def test_root_retry_requeues_root_nodes() -> None:
    counter = CounterManager(nb_branch=2, max_launch=10, dual_mode=False)
    graph = object.__new__(SingleGraphManager)
    graph.counter_manager = counter
    graph.pending = Queue()
    graph.root_nodes = [_make_root("q0"), _make_root("q1")]
    graph.logger = logging.getLogger("TEST.GRAPH")

    graph._handle_released_trajectory(RootTrajectory())

    assert graph.pending.qsize() == 2
    assert counter.get_stage_progress(0).pending == 2
    assert [graph.pending.get(), graph.pending.get()] == graph.root_nodes


def test_stage_retry_requeues_registered_initial_stage_nodes() -> None:
    counter = CounterManager(nb_branch=1, max_launch=10, dual_mode=False)
    graph = object.__new__(SingleGraphManager)
    graph.counter_manager = counter
    graph.pending = Queue()
    graph.root_nodes = []
    graph.retry_stage_nodes = {}
    graph.logger = logging.getLogger("TEST.GRAPH")

    stage_node = _make_root("stage-1")
    graph.retry_stage_nodes[1] = [stage_node]

    graph._handle_released_trajectory(StageRetryTrajectory(1))

    assert graph.pending.qsize() == 1
    assert counter.get_stage_progress(1).pending == 1
    assert graph.pending.get() == stage_node
