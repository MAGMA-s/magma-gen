import importlib
import sys
import types
from types import SimpleNamespace

import pytest

from magma_core.configs import BackendConfig
from magma_core.protocol.payload.user_sim_payload import JudgePayload
from magma_core.workers.pool import LMWorkerPool
from magma_gen.data_generator.coaching.coach_base import SharedCoachingState


def _make_backend(name: str) -> BackendConfig:
    return BackendConfig(
        type="ollama",
        endpoint=f"http://{name}.example.com",
        default_model="model",
        headers={},
    )


class _FakeLMWorker:
    instances = []

    def __init__(self, backend_config: BackendConfig, backend_name: str | None = None) -> None:
        self.backend_config = backend_config
        self.backend_name = backend_name
        self.__class__.instances.append(self)

    def run_payload(self, payload, fut):
        fut.set_result((payload.id, "coaching-result"))


@pytest.fixture
def _stub_magma_scenarios(monkeypatch):
    for module_name in list(sys.modules):
        if module_name == "magma_gen.data_generator.managers" or module_name.startswith(
            "magma_gen.data_generator.managers."
        ):
            sys.modules.pop(module_name, None)
    fake_module = types.ModuleType("magma_scenarios")
    fake_module.load_preset = lambda value: value
    fake_module.load_definition = lambda value: value
    monkeypatch.setitem(sys.modules, "magma_scenarios", fake_module)
    return fake_module


def test_launch_cli_accepts_multiple_backend_instances(monkeypatch, _stub_magma_scenarios) -> None:
    launch_module = importlib.import_module("magma_gen.launch")
    monkeypatch.setattr(
        sys,
        "argv",
        ["launch.py", "out", "--preset", "scenario.task", "-bi", "backend_a", "backend_b"],
    )

    args = launch_module.parse_args()
    override = launch_module.build_generate_override_from_cli(args)

    assert args.backends_instance == ["backend_a", "backend_b"]
    assert override["active_backends"] == ["backend_a", "backend_b"]


def test_launch_cli_normalizes_comma_separated_backend_instances(monkeypatch, _stub_magma_scenarios) -> None:
    launch_module = importlib.import_module("magma_gen.launch")
    monkeypatch.setattr(
        sys,
        "argv",
        ["launch.py", "out", "--preset", "scenario.task", "-bi", "backend_a,backend_b"],
    )

    args = launch_module.parse_args()
    override = launch_module.build_generate_override_from_cli(args)

    assert args.backends_instance == ["backend_a,backend_b"]
    assert override["active_backends"] == ["backend_a", "backend_b"]


def test_launch_cli_overrides_max_launch_per_stage(monkeypatch, _stub_magma_scenarios) -> None:
    launch_module = importlib.import_module("magma_gen.launch")
    monkeypatch.setattr(
        sys,
        "argv",
        ["launch.py", "out", "--preset", "scenario.task", "--max_launch_per_stage", "3"],
    )

    args = launch_module.parse_args()
    override = launch_module.build_generate_override_from_cli(args)

    assert args.max_launch_per_stage == 3
    assert override["generate"]["max_start_per_stage"] == 3


def test_build_submit_worker_uses_pool_for_one_backend(monkeypatch, _stub_magma_scenarios) -> None:
    base_gen_runner_module = importlib.import_module("magma_gen.runners.base_gen_runner")

    class _PoolWorker:
        def __init__(self, backends) -> None:
            self.backends = backends

    monkeypatch.setattr(base_gen_runner_module, "LMWorkerPool", _PoolWorker)

    backend = _make_backend("backend_a")
    worker = base_gen_runner_module._build_submit_worker({"backend_a": backend})

    assert isinstance(worker, _PoolWorker)
    assert worker.backends == {"backend_a": backend}


def test_build_submit_worker_uses_pool_for_multiple_backends(monkeypatch, _stub_magma_scenarios) -> None:
    base_gen_runner_module = importlib.import_module("magma_gen.runners.base_gen_runner")

    class _PoolWorker:
        def __init__(self, backends) -> None:
            self.backends = backends

    monkeypatch.setattr(base_gen_runner_module, "LMWorkerPool", _PoolWorker)

    backends = {
        "backend_a": _make_backend("backend_a"),
        "backend_b": _make_backend("backend_b"),
    }
    worker = base_gen_runner_module._build_submit_worker(backends)

    assert isinstance(worker, _PoolWorker)
    assert worker.backends is backends


def test_shared_coaching_state_can_submit_through_worker_pool(monkeypatch) -> None:
    _FakeLMWorker.instances = []
    monkeypatch.setattr("magma_core.workers.pool.LMWorker", _FakeLMWorker)
    pool = LMWorkerPool(
        {
            "backend_a": _make_backend("backend_a"),
            "backend_b": _make_backend("backend_b"),
        }
    )
    state = SharedCoachingState(pool)
    callback_results = []

    state.submit(
        JudgePayload("rule", "answer", id=7),
        callback=lambda fut: callback_results.append(fut.result()),
    )

    for _ in range(50):
        if callback_results:
            break
        import time
        time.sleep(0.01)

    assert callback_results == [(7, "coaching-result")]


def test_shared_coaching_state_releases_waiting_request_when_capacity_is_available() -> None:
    state = SharedCoachingState(None)  # type: ignore[arg-type]
    request = SimpleNamespace(
        request_id=7,
        coaching_type="failure:generic_divergence",
        target_node=SimpleNamespace(get_id=lambda: 7),
        traj_id=[7],
    )
    state.waiting_trajectory.append(request)  # type: ignore[arg-type]

    selected = state.get_waiting_request(max_parallel_requests=1)

    assert selected is request
    assert state.running_requests == {7: request}
