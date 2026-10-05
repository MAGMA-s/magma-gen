from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from threading import Lock
from typing import Any

from magma_gen.observation.observer import GraphEvent


class GraphStore:
    """Latest read-only projection; no graph objects or retained event log."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._nodes: dict[int, dict[str, Any]] = {}
        self._contexts: dict[int, dict[str, Any]] = {}
        self._tools: dict[str, Any] = {}
        self._stages: list[dict[str, Any]] = []
        self._stages_revision = 0
        self._revision = 0
        self._status = "running"

    def apply(self, events: list[GraphEvent]) -> None:
        with self._lock:
            for event in events:
                self._revision += 1
                if event.kind == "context":
                    context = deepcopy(event.data)
                    for field in ("tools",):
                        if field in context:
                            tools = context.pop(field)
                            key = sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest()
                            self._tools.setdefault(key, tools)
                            context[field + "_ref"] = key
                    self._contexts[event.key] = context
                elif event.kind == "stages":
                    self._stages = event.data["stages"]
                    self._stages_revision = self._revision
                elif event.kind == "finished":
                    self._status = event.data["status"]
                else:
                    node = self._nodes.setdefault(event.key, {"id": event.key})
                    node.update(event.data)
                    node["revision"] = self._revision

    def graph(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            nodes = [
                {
                    **{key: node.get(key) for key in ("id", "parent_id", "status", "revision", "stage_id", "origin")},
                    "coaching_command_id": (node.get("coaching_source") or {}).get("command_id"),
                }
                for node in self._nodes.values()
                if node["revision"] > since
            ]
            result = {"revision": self._revision, "status": self._status, "nodes": nodes}
            if since == 0 or since < self._stages_revision:
                result["stages"] = deepcopy(self._stages)
            return result

    def node(self, node_id: int) -> dict[str, Any] | None:
        with self._lock:
            if node_id not in self._nodes:
                return None
            node = deepcopy(self._nodes[node_id])
            node["input"] = deepcopy(self._contexts[node["context_id"]])
            for field in ("tools",):
                key = node["input"].pop(field + "_ref", None)
                if key is not None:
                    node["input"][field] = deepcopy(self._tools[key])
            return node
