"""Optional local viewer transport; failures never stop data generation."""
from dataclasses import asdict
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any
import logging
import os
import requests

from .observer import GraphEvent


class ViewerClient:
    def __init__(self, url: str, metadata: dict[str, Any]) -> None:
        self.url = url.rstrip('/')
        self.run_id = metadata['run_id']
        self.queue: Queue[list[GraphEvent]] = Queue(maxsize=32)
        self.stopped = Event()
        self.failed = Event()
        self.completed = False
        self.thread = Thread(target=self._send, daemon=True)

    @classmethod
    def connect(cls, metadata: dict[str, Any]) -> 'ViewerClient | None':
        url = os.environ.get('MAGMA_VIEWER_URL', 'http://127.0.0.1:8900').rstrip('/')
        try:
            response = requests.get(url + '/api/health', timeout=1)
            response.raise_for_status()
            if response.json() != {'service': 'magma-gen-viewer', 'protocol': 1}:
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

    def _send(self) -> None:
        sequence = 0
        try:
            while not self.failed.is_set():
                try:
                    events = self.queue.get(timeout=2)
                except Empty:
                    events = []
                sequence += 1
                response = requests.post(
                    f'{self.url}/api/runs/{self.run_id}/events',
                    json={'sequence': sequence, 'events': [asdict(event) for event in events]}, timeout=1,
                )
                response.raise_for_status()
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
