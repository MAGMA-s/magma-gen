# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from queue import Queue
from typing import List, Optional, Union
import logging

from magma_core.workers import LMWorker, LMWorkerPool
from magma_core.configs import CoachingConfig

from magma_gen.graph import AgentNode
from magma_gen.managers.coaching import CoachingManager
from magma_gen.managers.counter import BaseCounterManager
from magma_gen.managers.graph import GraphManager

from .status_flow import NodeEndStatusFlowMixin


class NodeEndManager(
    NodeEndStatusFlowMixin,
):
    """
    Public manager responsible for turning executor results into graph updates.

    The runner calls this object when a tool execution ends. The manager then:

    - removes the AgentNode from graph running state;
    - classifies the ToolStatus as success, failure, continuation, or pruning;
    - updates counters and completion logs;
    - optionally queues coaching requests or coached nodes.

    The graph remains mode-agnostic. Agent-specific node creation should
    eventually be delegated to the active agent package; the temporary coaching
    reinjection path is isolated in NodeEndCoachingMixin.
    """

    def __init__(
        self,
        graph_manager: GraphManager,
        coaching_manager: Optional[CoachingManager],
        ollama_worker: Union[LMWorker, LMWorkerPool],
        counter_manager: BaseCounterManager,
        coaching_config: CoachingConfig,
    ) -> None:
        self.worker = ollama_worker
        self.coaching_manager = coaching_manager
        self.graph_manager = graph_manager
        self.counter_manager = counter_manager
        self.coaching_config = coaching_config

        self.deactivate_coaching = False
        self.coaching_pending: Queue[AgentNode] = Queue()

        self.logger = logging.getLogger("FLOW")
        self.progress_logger = logging.getLogger("PROGRESS")
        self.completion_events = []
