from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Lock
from time import monotonic
from typing import Any, Callable, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from magma_gen.graph import AgentNode


@dataclass(frozen=True)
class GraphEvent:
    kind: Literal["context", "node", "update", "finished", "stages"]
    key: int
    data: dict[str, Any]


class GraphObserver:
    """Collect detached observations; only the runner drains this queue."""

    def __init__(self, apply: Callable[[list[GraphEvent]], None]) -> None:
        self._apply = apply
        self._events: Queue[GraphEvent] = Queue()
        self._lock = Lock()
        self._context_id = 0
        self._last_tick = 0.0
        self._closed = False

    def stages(self, descriptions: list[dict[str, Any]]) -> None:
        with self._lock:
            if not self._closed:
                self._events.put(GraphEvent("stages", 0, {"stages": deepcopy(descriptions)}))

    def context(self, data: dict[str, Any]) -> int:
        with self._lock:
            self._context_id += 1
            key = self._context_id
            if not self._closed:
                self._events.put(GraphEvent("context", key, deepcopy(data)))
            return key

    def publish(self, node: AgentNode, context_id: int | None = None) -> None:
        from magma_gen.storage.records import candidate_record
        key = node.parent.storage_id
        data = candidate_record(node).model_dump(mode="json")
        data["context_id"] = key
        with self._lock:
            if self._closed:
                return
            self._events.put(GraphEvent("context", key, node.parent.agent_input().model_dump(mode="json")))
            self._events.put(GraphEvent("node", node.id, data))
            node.observer = self

    def update(self, node: AgentNode) -> None:
        self.publish(node)

    def tick(self, force: bool = False) -> None:
        now = monotonic()
        if not force and now - self._last_tick < 0.3:
            return
        self._last_tick = now
        batch: list[GraphEvent] = []
        # A bounded snapshot of the queue prevents busy producers starving the runner.
        for _ in range(self._events.qsize()):
            try:
                batch.append(self._events.get_nowait())
            except Empty:
                break
        if batch:
            self._apply(batch)

    def finish(self, status: str = "finished") -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._events.put(GraphEvent("finished", 0, {"status": status}))
        self.tick(force=True)
