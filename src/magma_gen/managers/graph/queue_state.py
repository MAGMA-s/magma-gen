# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat


from queue import Queue
from typing import List

from magma_gen.managers.graph.mixin_base import GraphManagerMixin
from magma_gen.graph import ModelGraphWork, ResumeGraphWork
from magma_gen.graph.nodes import AgentNode, CompleteSituationNode, SituationNode


class GraphQueueStateMixin(GraphManagerMixin):
    """
    Owns the graph queues and running-node bookkeeping.

    The agent manager only needs this small API: extract pending situations,
    register running agent nodes, and know whether graph work remains.
    """

    def reset(self) -> None:
        """
        Clear graph-local state before a new generation run.

        The worker thread itself is not restarted here; this mirrors the old
        manager behavior and only resets queues and cached ids. The runner
        resets the counter manager separately.
        """
        self.root_nodes = []
        self.retry_stage_nodes = {}
        self.pending = Queue()
        with self.running_lock:
            self.running.clear()
            self.nodes_by_id.clear()
            self.NODE_ID = 1
        with self.update_lock:
            self.updating_env = []
            self.update = False
        with self.paraphrasing_lock:
            self.pending_for_paraphrasing.clear()
            self.pending_instruction_releases = 0
        self.no_more_node_availaible = 0

    def get_new_node_id(self) -> int:
        """Return a fresh graph node id for a newly generated AgentNode."""
        with self.running_lock:
            node_id = self.NODE_ID
            self.NODE_ID += 1
            return node_id

    def has_pending(self) -> bool:
        """Return True when at least one SituationNode is waiting for an agent."""
        return not self.pending.empty()

    def enqueue_model_work(self, node: SituationNode) -> None:
        self.pending.put(ModelGraphWork(node))

    def enqueue_resume_work(
        self,
        situation_node: SituationNode,
    ) -> None:
        self.pending.put(ResumeGraphWork(situation_node))

    def get_running_nodes_id(self) -> List[int]:
        """Return ids currently executing in the environment."""
        with self.running_lock:
            return list(self.running.keys())

    def get_node(self, node_id: int) -> AgentNode:
        """Keep executed decisions addressable for viewer interventions."""
        with self.running_lock:
            try:
                return self.nodes_by_id[node_id]
            except KeyError as error:
                raise ValueError(f"Unknown agent node {node_id}") from error

    def get_running_node(self, node_id: int) -> AgentNode:
        with self.running_lock:
            try:
                return self.running[node_id]
            except KeyError as error:
                raise RuntimeError(f"Unknown running graph node {node_id}") from error

    def keep_alive(self) -> bool:
        """
        Return True while the graph still has pending, running, or async update
        work. Surface graph thread exceptions through the main runner loop.
        """
        if not self.thread_running:
            with self.exception_lock:
                if self.thread_exception is not None:
                    self.logger.error("The graph thread ended with an exception")
                    raise self.thread_exception

        if not self.pending.empty():
            return True

        with self.running_lock:
            if len(self.running) != 0:
                return True

        with self.update_lock:
            if self.update:
                return True

        if self.counter_manager.trajectory_available.is_set():
            return True

        with self.paraphrasing_lock:
            if self.pending_instruction_releases > 0:
                return True

        return self.release_updating.is_set()

    def get_number_of_empty_get(self) -> int:
        """
        Return consecutive release-loop polls that found no finished trajectory.
        """
        return self.no_more_node_availaible

    def start_pending_updates(self) -> None:
        """
        Mark the graph as being updated by an agent manager batch.

        This prevents the runner watchdog from treating the graph as idle while
        pending nodes have been removed from the queue but their resulting
        running nodes have not been registered yet.
        """
        with self.update_lock:
            self.update = True
        self.no_more_node_availaible = 0

    def end_pending_updates(self) -> None:
        """
        Close an agent-manager update batch and update pending counters.
        """
        with self.update_lock:
            self.update = False

        for work in self.updating_env:
            situation_node = work.situation_node
            if isinstance(situation_node, CompleteSituationNode):
                self.counter_manager.del_pending_per_stage(
                    situation_node.get_stage_id()
                )
        self.updating_env = []

    def extract_pending_work(
        self,
        max_update_size: int,
    ) -> List[ModelGraphWork | ResumeGraphWork]:
        """
        Remove up to max_update_size pending situation nodes.

        The pending counter is decremented only in end_pending_updates, after
        the agent manager has had a chance to register new running nodes.
        """
        self.updating_env = []
        for _ in range(min(max_update_size, self.pending.qsize())):
            work = self.pending.get()
            self.updating_env.append(work)
        return self.updating_env

    def add_new_running_nodes(self, running_nodes: List[AgentNode]) -> None:
        """
        Register valid AgentNodes that have been sent to the executor.
        """
        with self.running_lock:
            added = {node.get_id(): node for node in running_nodes}
            if len(added) != len(running_nodes) or self.nodes_by_id.keys() & added.keys():
                raise ValueError("Agent node identifiers must be unique within a graph")
            for node in running_nodes:
                self.counter_manager.add_running_per_stage(node.get_stage_id())
            self.running.update(added)
            self.nodes_by_id.update(added)

    def get_nb_remaining(self) -> int:
        """Return pending plus running node count for progress logs."""
        with self.running_lock:
            running_count = len(self.running)
        return self.pending.qsize() + running_count

    def format_debug_snapshot(self) -> str:
        """Format graph liveness state for watchdog logs."""
        with self.running_lock:
            running_ids = sorted(self.running.keys())
        with self.update_lock:
            updating = self.update
        return (
            f"graph_pending={self.pending.qsize()} "
            f"graph_running={running_ids or '-'} "
            f"graph_update={updating} "
            f"graph_empty_gets={self.no_more_node_availaible}"
        )

    def node_ended(self, node_id: int) -> AgentNode:
        """
        Remove a completed AgentNode from running state and return it.

        Node termination owns the interpretation of the executor status; the
        graph only updates bookkeeping here.
        """
        with self.running_lock:
            agent_node = self.running.pop(node_id)
        agent_node.execution_finished = True
        if agent_node.observer is not None:
            agent_node.observer.update(agent_node)
        self.counter_manager.del_running_per_stage(agent_node.get_stage_id())
        return agent_node
