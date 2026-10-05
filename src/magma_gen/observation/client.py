"""Optional local viewer transport; failures never stop data generation."""
from dataclasses import asdict
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any
import logging
import os
import requests

from .observer import GraphEvent
from .control import (
    VIEWER_PROTOCOL_VERSION, CommandResult, ControlDelivery, ControlStatus, ViewerCommand,
)


class ViewerClient:
    def __init__(self, url: str, metadata: dict[str, Any]) -> None:
        self.url = url.rstrip('/')
        self.run_id = metadata['run_id']
        self.queue: Queue[list[GraphEvent]] = Queue(maxsize=32)
        self.stopped = Event()
        self.failed = Event()
        self.completed = False
        self.control_lock = Lock()
        self.control_status = ControlStatus()
        self.commands: list[ViewerCommand] = []
        self.received_commands: set[str] = set()
        self.results: dict[str, CommandResult] = {}
        self.session_id: str | None = None
        self.present_until = 0.0
        self.thread = Thread(target=self._send, daemon=True)

    @classmethod
    def connect(cls, metadata: dict[str, Any]) -> 'ViewerClient | None':
        url = os.environ.get('MAGMA_VIEWER_URL', 'http://127.0.0.1:8900').rstrip('/')
        try:
            response = requests.get(url + '/api/health', timeout=1)
            response.raise_for_status()
            if response.json() != {'service': 'magma-gen-viewer', 'protocol': VIEWER_PROTOCOL_VERSION}:
                raise ValueError('Unexpected viewer protocol')
            response = requests.post(url + '/api/runs', json=metadata, timeout=1)
            if response.status_code >= 400:
                logging.getLogger('VIEWER').warning(
                    'Viewer refused this generation: %s', response.text,
                )
            response.raise_for_status()
        except (requests.RequestException, ValueError):
            print('Visualization deactivated', flush=True)
            return None
        client = cls(url, metadata)
        client.thread.start()
        print('Visualization activated', flush=True)
        return client

    def apply(self, events: list[GraphEvent]) -> None:
        if self.failed.is_set() or self.stopped.is_set():
            return
        try:
            self.queue.put_nowait(events)
        except Full:
            self.failed.set()
            logging.getLogger('VIEWER').warning('Visualization deactivated: event queue full')

    def set_control_status(self, status: ControlStatus, results: list[CommandResult] | None = None) -> None:
        with self.control_lock:
            if self.control_status.accepting:
                self.control_status = status.model_copy(deep=True)
            for result in results or []:
                self.results[result.command_id] = result

    def take_commands(self) -> tuple[list[ViewerCommand], str | None, float]:
        with self.control_lock:
            commands, self.commands = self.commands, []
            return commands, self.session_id, self.present_until

    def stop_accepting(self) -> None:
        with self.control_lock:
            self.control_status.accepting = False
            self.control_status.coach_mode_active = False
            self.control_status.session_id = None
            self.control_status.reason = "Run stopped accepting commands"
            for command in self.commands:
                self.results[command.command_id] = CommandResult(
                    command_id=command.command_id, status="rejected", message=self.control_status.reason,
                )
            self.commands.clear()

    def _send(self) -> None:
        sequence = 0
        try:
            while not self.failed.is_set():
                try:
                    events = self.queue.get(timeout=2)
                except Empty:
                    events = []
                sequence += 1
                with self.control_lock:
                    results = list(self.results.values())
                    status = self.control_status.model_copy(deep=True)
                response = requests.post(
                    f'{self.url}/api/runs/{self.run_id}/events',
                    json={'sequence': sequence, 'events': [asdict(event) for event in events],
                          'control_status': status.model_dump(mode='json'),
                          'results': [result.model_dump(mode='json') for result in results]}, timeout=1,
                )
                response.raise_for_status()
                delivery = ControlDelivery.model_validate(response.json())
                with self.control_lock:
                    for result in results:
                        self.results.pop(result.command_id, None)
                    self.session_id = delivery.session_id
                    self.present_until = monotonic() + delivery.lease_seconds
                    for command in delivery.commands:
                        if command.command_id in self.received_commands:
                            continue
                        self.received_commands.add(command.command_id)
                        if self.control_status.accepting:
                            self.commands.append(command)
                        else:
                            self.results[command.command_id] = CommandResult(
                                command_id=command.command_id, status="rejected", message="Run stopped accepting commands",
                            )
                if self.stopped.is_set() and self.queue.empty():
                    requests.post(f'{self.url}/api/runs/{self.run_id}/finish', json={'completed': self.completed}, timeout=1).raise_for_status()
                    break
        except (requests.RequestException, ValueError, TypeError):
            self.failed.set()
            logging.getLogger('VIEWER').warning('Visualization deactivated: connection lost')
        finally:
            while not self.queue.empty():
                try:
                    self.queue.get_nowait()
                except Empty:
                    break

    def close(self, completed: bool) -> None:
        self.completed = completed
        self.stopped.set()
        self.thread.join(timeout=36)
