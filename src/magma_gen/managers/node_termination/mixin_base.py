# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from queue import Queue
from dataclasses import dataclass
from typing import List, Optional, Union, Dict, Any
import logging

from magma_core.simulation.data_structures import (
    ToolErrorFlag, ToolStatus, StageSuccess
)
from magma_core.workers import LMWorker, LMWorkerPool
from magma_core.configs import CoachingConfig

from magma_gen.graph import AgentNode
from magma_gen.managers.coaching import CoachingManager
from magma_gen.managers.counter import BaseCounterManager
from magma_gen.managers.graph import GraphManager

@dataclass(frozen=True)
class CompletionEvent:
    """
    Compact event emitted when an executed node reaches a terminal route.

    The runner groups these events to produce readable progress logs without
    logging one line per finished node.
    """

    node_id: int
    stage_id: int
    route: str

class NodeEndManagerMixin:
    """
    Shared typed contract for NodeEndManager mixins.

    NodeEndManager initializes these attributes. The mixins only split behavior
    by responsibility while keeping a single public manager object.
    """

    worker: Union[LMWorker, LMWorkerPool]
    coaching_manager: Optional[CoachingManager]
    coaching_config: CoachingConfig
    deactivate_coaching: bool
    coaching_pending: Queue[AgentNode]

    graph_manager: GraphManager
    counter_manager: BaseCounterManager

    logger: logging.Logger
    progress_logger: logging.Logger
    completion_events : List[CompletionEvent]

    def __init__(self) -> None:
        if type(self).__name__.endswith("Mixin"):
            raise TypeError(
                f"{type(self).__name__} is a NodeEndManager mixin and cannot "
                "be instantiated directly"
            )

    def format_debug_snapshot(self) -> str:
        """Format node-termination liveness state for watchdog logs."""
        return f"end_coaching_pending={self.coaching_pending.qsize()}"

    def has_coaching_pending(self) -> bool:
        """Return True when coached AgentNodes are waiting for execution."""
        return not self.coaching_pending.empty()

    def extract_coaching_pending_nodes(self, max_update_size: int) -> List[AgentNode]:
        """
        Remove at most max_update_size coached nodes from the execution queue.
        """
        pending_nodes = []
        for _ in range(min(max_update_size, self.coaching_pending.qsize())):
            pending_nodes.append(self.coaching_pending.get())
        return pending_nodes


    def pop_completion_events(self) -> List[CompletionEvent]:
        """
        Return and clear completion events accumulated since the last runner log.
        """
        out = self.completion_events.copy()
        self.completion_events.clear()
        return out


    ### Helpers function

    def _record_completion_route(
            self,
            node_id: int,
            stage_id: int,
            route: str,
        ) -> None:
            """Record the path taken by a node after executor completion."""
            self.completion_events.append(CompletionEvent(
                node_id=node_id,
                stage_id=stage_id,
                route=route,
            ))

    def _prune_consecutive(
        self,
        agent_node: AgentNode,
        status: ToolStatus,
        desired_flag : ToolErrorFlag,
    ) -> None:
        """
        Force trajectory pruning after two consecutive flag.
        """
        if not status.is_full_of_this_flag(desired_flag):
            return

        parent_running_node = agent_node.get_last_agent_parent()
        if parent_running_node is None:
            return

        if parent_running_node.get_stage_id() != agent_node.get_stage_id():
            return

        if parent_running_node.step_summary is None:
            return
        
        if not parent_running_node.step_summary.is_full_of_this_flag(desired_flag):
            return

        self.logger.info(
            (
                "Force failure pruning on node %d stage %d because it repeats a consecutive "
                "%s after parent node %d"
            ),
            agent_node.get_id(),
            agent_node.get_stage_id(),
            desired_flag.value,
            parent_running_node.get_id(),
        )
        status.stage_success = StageSuccess.FAILED
