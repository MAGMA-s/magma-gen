from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import Any
import json
import re
from uuid import uuid5, NAMESPACE_URL

from magma_gen.storage.reader import SavedGraph, validate_graph_metadata
from magma_gen.observation.observer import GraphEvent
from .store import GraphStore
from .control import RunControl
from magma_gen.observation.control import CommandResult, ControlDelivery, ControlStatus, ViewerCommand


@dataclass
class Run:
    id: str
    path: Path
    metadata: dict[str, Any]
    status: str
    signature: tuple[int, int] | None = None
    reason: str = ''


class ExportIndex:
    """The shared graph contract is also the offline viewer representation."""

    def __init__(self, run: Run) -> None:
        self.run = run
        self.graph = SavedGraph(run.path)
        self.stages = self.graph.metadata.get('task_description', {}).get('stages_description', [])
        self.nodes = {
            node_id: {
                **{key: getattr(record, key) for key in ('id', 'parent_id', 'stage_id', 'status', 'origin')},
                'revision': 1,
                'coaching_command_id': record.coaching_source.get('command_id'),
            }
            for node_id, record in self.graph.candidates.items()
        }

    def node(self, node_id: int) -> dict[str, Any]:
        return {**self.graph.candidates[node_id].model_dump(mode='json'),
                'revision': 1, 'input': self.graph.candidate_inputs[node_id].model_dump(mode='json')}


class RunCatalog:
    def __init__(self, output_dir: Path) -> None:
        self.root = output_dir.resolve()
        self.lock = RLock()
        self.runs: dict[str, Run] = {}
        self.controls: dict[str, RunControl] = {}
        self.active_id: str | None = None
        self.live: GraphStore | None = None
        self.last_seen = 0.0
        self.sequence = 0
        self.cached: ExportIndex | None = None
        self.refresh()

    def _path(self, path: str | Path) -> Path:
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(self.root) or resolved == self.root:
            raise ValueError('Run must be inside the viewer output directory')
        return resolved

    def _expire(self) -> None:
        if self.active_id and monotonic() - self.last_seen > 20:
            self.runs[self.active_id].status = 'interrupted'
            self.controls[self.active_id].close()
            self.active_id = None
            self.live = None

    def refresh(self) -> None:
        with self.lock:
            self._expire()
            found: set[str] = set()
            for config in self.root.glob('**/config.json'):
                try:
                    path = self._path(config.parent)
                    if config.is_symlink() or config.resolve().parent != path:
                        continue
                    stat = config.stat()
                    signature = (stat.st_mtime_ns, stat.st_size)
                    metadata = json.loads(config.read_text())
                    metadata = {key: metadata[key] for key in ('run_id', 'generator_version', 'export_complete', 'schema_version', 'agent_id', 'agent_version', 'scenario', 'target', 'target_kind') if key in metadata}
                    reason = ''
                    try:
                        validate_graph_metadata(metadata)
                    except ValueError as error:
                        status, reason = 'unsupported', str(error)
                    else:
                        status = 'finished' if metadata.get('export_complete') is True else 'incomplete'
                    run_id = metadata.get('run_id', str(uuid5(NAMESPACE_URL, str(path))))
                    found.add(run_id)
                    if run_id == self.active_id:
                        continue
                    previous = self.runs.get(run_id)
                    if self.cached and self.cached.run.id == run_id and (previous is None or previous.signature != signature):
                        self.cached = None
                    self.runs[run_id] = Run(run_id, path, metadata, status, signature, reason)
                except (OSError, ValueError, TypeError):
                    continue
            for run_id in list(self.runs):
                if run_id != self.active_id and run_id not in found and (self.runs[run_id].status == 'finished' or not self.runs[run_id].path.exists()):
                    del self.runs[run_id]
                    if self.cached and self.cached.run.id == run_id:
                        self.cached = None

    def listing(self) -> list[dict[str, Any]]:
        with self.lock:
            self._expire()
            for control in self.controls.values():
                control.expire_presence()
            return [{'id': run.id, 'name': run.path.name, 'status': run.status,
                     'scenario': run.metadata.get('scenario', 'unknown'),
                     'target': run.metadata.get('target', run.path.name),
                     'generation': str(run.signature) if run.signature else run.status,
                     'reason': run.reason,
                     'control': self.controls[run.id].status.model_dump(mode='json') if run.id in self.controls else None} for run in self.runs.values()]

    def register(self, metadata: dict[str, Any]) -> None:
        validate_graph_metadata(metadata)
        with self.lock:
            self._expire()
            if self.active_id:
                raise ValueError('Another generation is already connected')
            path = self._path(metadata['path'])
            for run_id, old in list(self.runs.items()):
                if old.path == path:
                    del self.runs[run_id]
            self.cached = None
            run_id = metadata['run_id']
            self.runs[run_id] = Run(run_id, path, metadata, 'running')
            self.active_id, self.live = run_id, GraphStore()
            self.controls[run_id] = RunControl()
            self.sequence, self.last_seen = 0, monotonic()

    def batch(
        self, run_id: str, sequence: int, events: list[GraphEvent],
        control_status: ControlStatus, results: list[CommandResult],
    ) -> ControlDelivery:
        with self.lock:
            self._expire()
            if run_id != self.active_id or self.live is None:
                raise ValueError('Run is not active')
            self.last_seen = monotonic()
            if sequence > self.sequence:
                if sequence != self.sequence + 1:
                    raise ValueError('Missing event batch')
                self.live.apply(events)
                self.sequence = sequence
            return self.controls[run_id].exchange(control_status, results)

    def submit_command(self, run_id: str, command: ViewerCommand) -> dict:
        with self.lock:
            self._expire()
            if run_id != self.active_id:
                raise ValueError('Run is not active')
            return self.controls[run_id].submit(command)

    def command_result(self, run_id: str, command_id: str) -> dict:
        with self.lock:
            self._expire()
            return self.controls[run_id].result(command_id)

    def coach_presence(self, run_id: str, session_id: str) -> None:
        with self.lock:
            self._expire()
            if run_id != self.active_id:
                raise ValueError('Run is not active')
            self.controls[run_id].presence(session_id)

    def finish(self, run_id: str, completed: bool) -> None:
        with self.lock:
            if run_id != self.active_id:
                raise ValueError('Run is not active')
            run = self.runs[run_id]
            if completed:
                config = run.path / 'config.json'
                if config.resolve().parent != run.path:
                    raise ValueError('Invalid config location')
                metadata = json.loads(config.read_text())
                validate_graph_metadata(metadata)
                if metadata.get('run_id') != run_id or metadata.get('export_complete') is not True:
                    raise ValueError('Export is not complete')
                run.metadata = {key: metadata[key] for key in ('run_id', 'generator_version', 'export_complete', 'schema_version', 'agent_id', 'agent_version', 'scenario', 'target', 'target_kind') if key in metadata}
                stat = config.stat()
                run.signature = (stat.st_mtime_ns, stat.st_size)
            self.controls[run_id].close()
            run.status = 'finished' if completed else 'interrupted'
            self.active_id, self.live = None, None
            self.cached = None

    def _index(self, run_id: str) -> ExportIndex:
        run = self.runs[run_id]
        if run.status != 'finished':
            raise ValueError(run.reason or f'Run is {run.status}; only complete saves are readable')
        config = run.path / 'config.json'
        if not config.is_file():
            del self.runs[run_id]
            self.cached = None
            raise KeyError(run_id)
        if config.is_symlink():
            raise ValueError('Invalid config location')
        stat = config.stat()
        if run.signature != (stat.st_mtime_ns, stat.st_size):
            self.refresh()
            run = self.runs[run_id]
        if self.cached is None or self.cached.run.id != run_id:
            self.cached = ExportIndex(run)
        return self.cached

    def graph(self, run_id: str, since: int) -> dict[str, Any]:
        with self.lock:
            self._expire()
            if run_id == self.active_id and self.live:
                return {**self.live.graph(since), 'source': 'live'}
            index = self._index(run_id)
            return {'revision': 1, 'status': 'finished', 'source': 'disk', 'nodes': list(index.nodes.values()), 'stages': index.stages}

    def node(self, run_id: str, node_id: int) -> dict[str, Any]:
        with self.lock:
            self._expire()
            if run_id == self.active_id and self.live:
                result = self.live.node(node_id)
                if result is None:
                    raise KeyError(node_id)
                return result
            return self._index(run_id).node(node_id)
