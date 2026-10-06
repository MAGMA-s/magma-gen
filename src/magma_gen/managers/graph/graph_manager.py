# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from queue import Queue
from typing import Dict, List, Optional, Union
import logging, threading
import os
from magma_gen.observation import GraphObserver

from magma_core.workers import LMWorker, LMWorkerPool

from magma_gen.graph.nodes import (
    AgentNode,
    CompleteSituationNode,
    SituationNode,
    NodeResult,
)
from magma_gen.graph import ModelGraphWork, ResumeGraphWork
from .queue_state import GraphQueueStateMixin
from .trajectory_release import TrajectoryReleaseMixin
from magma_gen.managers.counter import BaseCounterManager


class GraphManager(
    TrajectoryReleaseMixin,
    GraphQueueStateMixin,
):
    """
    Public graph facade used by the runner, agent managers, and node termination.

    The graph topology is intentionally mode-agnostic:

        SituationNode -> AgentNode -> SituationNode

    Agent behavior belongs to the HTTP service. This class owns graph state,
    queueing, trajectory release and generic SituationNode creation.
    """

    def __init__(
        self,
        counter_manager: BaseCounterManager,
        ollama_worker: Optional[Union[LMWorker, LMWorkerPool]],
        observer: GraphObserver | None = None,
    ) -> None:
        from itertools import count
        SituationNode.storage_ids = count()
        self.observer = observer
        self.counter_manager = counter_manager
        self.worker = ollama_worker
        self.logger = logging.getLogger("GRAPH")

        self.root_nodes: List[CompleteSituationNode] = []
        self.retry_stage_nodes: Dict[int, List[SituationNode]] = {}
        self.pending: Queue[ModelGraphWork | ResumeGraphWork] = Queue()
        self.updating_env: List[ModelGraphWork | ResumeGraphWork] = []

        self.pending_for_paraphrasing: Dict = {}
        self.paraphrasing_lock = threading.Lock()
        self.pending_instruction_releases = 0

        self.running: Dict[int, AgentNode] = {}
        self.nodes_by_id: Dict[int, AgentNode] = {}
        self.running_lock = threading.Lock()

        self.update = False
        self.update_lock = threading.Lock()

        self.NODE_ID = 1
        self.no_more_node_availaible = 0
        self.release_updating = threading.Event()

        self.thread_exception = None
        self.exception_lock = threading.Lock()
        self.thread_running = True
        self.thread = threading.Thread(
            target=self._periodic_success_get,
            args=(10,),
            daemon=True,
        )
        self.thread.start()

    def export(self, output_folder_path: str) -> NodeResult:
        from pathlib import Path
        from magma_gen.storage.records import situation_record
        pending = list(self.root_nodes)
        situations: list[SituationNode] = []
        visited: set[int] = set()
        candidate_ids: set[int] = set()
        folder = Path(output_folder_path)
        while pending:
            node = pending.pop()
            if node.storage_id in visited:
                raise ValueError("A situation appears more than once in the graph")
            visited.add(node.storage_id)
            situations.append(node)
            for candidate in node.childs:
                if candidate.id in candidate_ids or candidate.parent is not node:
                    raise ValueError("Duplicate agent node or inconsistent graph parent")
                candidate_ids.add(candidate.id)
                if candidate.child is not None:
                    pending.append(candidate.child)
                pending.extend(candidate.alternatives)
        # Validate reachability before recursive scoring, so malformed topology
        # is rejected without recursion errors or partially written situations.
        final = NodeResult()
        for root in self.root_nodes:
            final.merge(root.compute_node_result())
        for node in situations:
            record = situation_record(node)
            temporary = folder / f"{node.storage_id}.json.tmp"
            temporary.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            os.replace(temporary, folder / f"{node.storage_id}.json")
        return final
