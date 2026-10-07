from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path
from threading import Event, Thread
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from magma_core.protocol.agent import ContractModel
import uvicorn

from magma_gen.observation.observer import GraphEvent
from magma_gen.observation.control import (
    CoachPresence, CommandResult, ControlStatus, ViewerCommand,
)
from .catalog import RunCatalog


class Registration(ContractModel):
    run_id: str = Field(min_length=1)
    path: str
    scenario: str
    target: str
    target_kind: str
    generator_version: str = Field(min_length=1)


class EventData(BaseModel):
    kind: Literal['context', 'node', 'update', 'finished', 'stages']
    key: int
    data: dict[str, Any]


class Batch(BaseModel):
    sequence: int = Field(ge=1)
    events: list[EventData]
    control_status: ControlStatus
    results: list[CommandResult] = Field(default_factory=list)


class Completion(BaseModel):
    completed: bool


def create_app(output_dir: Path) -> FastAPI:
    static = files('magma_gen_gui').joinpath('static')
    if not static.joinpath('index.html').is_file():
        raise RuntimeError('Viewer assets missing: run npm ci and npm run build in magma-gen-dev/frontend')
    catalog = RunCatalog(output_dir)
    stop = Event()

    def expire_runs() -> None:
        while not stop.wait(2):
            catalog.listing()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        thread = Thread(target=expire_runs, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.catalog = catalog

    @app.get('/api/health')
    def health() -> dict[str, Any]:
        return {'service': 'magma-gen-viewer'}

    @app.get('/api/runs')
    def runs() -> list[dict[str, Any]]:
        return catalog.listing()

    @app.post('/api/refresh')
    def refresh() -> list[dict[str, Any]]:
        catalog.refresh()
        return catalog.listing()

    @app.post('/api/runs')
    def register(request: Registration) -> dict[str, bool]:
        try:
            catalog.register(request.model_dump())
        except (ValueError, OSError) as error:
            raise HTTPException(409, str(error)) from error
        return {'ok': True}

    @app.post('/api/runs/{run_id}/events')
    def events(run_id: str, batch: Batch) -> dict[str, Any]:
        try:
            delivery = catalog.batch(run_id, batch.sequence,
                                     [GraphEvent(item.kind, item.key, item.data) for item in batch.events],
                                     batch.control_status, batch.results)
        except (ValueError, KeyError) as error:
            raise HTTPException(409, str(error)) from error
        return delivery.model_dump(mode='json')

    @app.post('/api/runs/{run_id}/commands', status_code=202)
    def command(run_id: str, request: ViewerCommand) -> dict[str, Any]:
        try:
            return catalog.submit_command(run_id, request)
        except (ValueError, KeyError) as error:
            raise HTTPException(409, str(error)) from error

    @app.get('/api/runs/{run_id}/commands/{command_id}')
    def command_result(run_id: str, command_id: str) -> dict[str, Any]:
        try:
            return catalog.command_result(run_id, command_id)
        except KeyError as error:
            raise HTTPException(404, 'Command or run missing') from error

    @app.post('/api/runs/{run_id}/coach-presence')
    def presence(run_id: str, request: CoachPresence) -> dict[str, bool]:
        try:
            catalog.coach_presence(run_id, request.session_id)
        except (ValueError, KeyError) as error:
            raise HTTPException(409, str(error)) from error
        return {'ok': True}

    @app.post('/api/runs/{run_id}/finish')
    def finish(run_id: str, completion: Completion) -> dict[str, bool]:
        try:
            catalog.finish(run_id, completion.completed)
        except (ValueError, OSError, KeyError) as error:
            raise HTTPException(409, str(error)) from error
        return {'ok': True}

    @app.get('/api/runs/{run_id}/graph')
    def graph(run_id: str, since: int = Query(default=0, ge=0)) -> dict[str, Any]:
        try:
            return catalog.graph(run_id, since)
        except KeyError as error:
            raise HTTPException(404, 'Run missing; refresh the catalog') from error
        except (ValueError, OSError, TypeError) as error:
            raise HTTPException(409, str(error)) from error

    @app.get('/api/runs/{run_id}/nodes/{node_id}')
    def node(run_id: str, node_id: int) -> dict[str, Any]:
        try:
            return catalog.node(run_id, node_id)
        except KeyError as error:
            raise HTTPException(404, 'Node or run missing') from error
        except (ValueError, OSError, TypeError) as error:
            raise HTTPException(409, str(error)) from error

    app.mount('/', StaticFiles(directory=str(static), html=True), name='frontend')
    return app


def main() -> int:
    parser = argparse.ArgumentParser(description='Persistent local MAGMA-GEN viewer')
    parser.add_argument('--output-dir', type=Path, default=Path('output'))
    parser.add_argument('--port', type=int, default=8900)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    print(f'[VIEWER] http://127.0.0.1:{args.port} — {args.output_dir.resolve()}', flush=True)
    uvicorn.run(create_app(args.output_dir), host='127.0.0.1', port=args.port)
    return 0
