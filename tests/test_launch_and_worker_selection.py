import importlib
import sys
import types
from types import SimpleNamespace
from typing import Optional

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

    def __init__(self, backend_config: BackendConfig, backend_name: Optional[str] = None) -> None:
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


def test_launch_cli_accepts_task_generator_target_step_budget(monkeypatch, _stub_magma_scenarios) -> None:
    launch_module = importlib.import_module("magma_gen.launch")
    monkeypatch.setattr(
        sys,
        "argv",
        ["launch.py", "out", "--definition", "scenario.task", "--max_total_target_steps", "24"],
    )

    args = launch_module.parse_args()
    override = launch_module.build_generate_override_from_cli(args)

    assert args.max_total_target_steps == 24
    assert "generate" not in override


def test_launch_export_cli_accepts_skip_pre_made(monkeypatch) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    monkeypatch.setattr(
        sys,
        "argv",
        ["launch_export.py", "out", "SFT", "--skip_pre_made"],
    )

    args = launch_export_module.parse_args()

    assert args.skip_pre_made is True


def test_launch_export_cli_accepts_skip_coached_answers(monkeypatch) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    monkeypatch.setattr(
        sys,
        "argv",
        ["launch_export.py", "out", "SFT", "--skip_coached_answers"],
    )

    args = launch_export_module.parse_args()

    assert args.skip_coached_answers is True


def test_launch_export_cli_accepts_only_first_child(monkeypatch) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    monkeypatch.setattr(
        sys,
        "argv",
        ["launch_export.py", "out", "SFT", "--only-first-child"],
    )

    args = launch_export_module.parse_args()

    assert args.only_first_child is True


def test_launch_export_build_builder_passes_skip_coached_answers(monkeypatch) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    captured = {}

    class _FakeSFTSingleBuilder:
        def __init__(
            self,
            commander_mode,
            nb_of_augment,
            backends,
            force_export_coached_answers=False,
            skip_coached_answers=False,
            only_first_child=False,
        ) -> None:
            captured["commander_mode"] = commander_mode
            captured["nb_of_augment"] = nb_of_augment
            captured["backends"] = backends
            captured["force_export_coached_answers"] = force_export_coached_answers
            captured["skip_coached_answers"] = skip_coached_answers
            captured["only_first_child"] = only_first_child

    monkeypatch.setattr(launch_export_module, "SFT_SA_Builder", _FakeSFTSingleBuilder)
    monkeypatch.setattr(
        launch_export_module,
        "resolve_builder_class",
        lambda args: _FakeSFTSingleBuilder,
    )

    args = SimpleNamespace(
        commander_mode="lazy",
        nb_of_augment=2,
        force_export_coached_answers=False,
        skip_coached_answers=True,
        only_first_child=True,
    )

    builder = launch_export_module.build_builder(args, {"backend": object()})

    assert isinstance(builder, _FakeSFTSingleBuilder)
    assert captured["skip_coached_answers"] is True
    assert captured["only_first_child"] is True


def test_launch_export_only_first_child_is_single_sft_only(monkeypatch) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    monkeypatch.setattr(
        launch_export_module,
        "resolve_builder_class",
        lambda args: launch_export_module.DPO_SA_Builder,
    )

    args = SimpleNamespace(only_first_child=True)

    with pytest.raises(NotImplementedError):
        launch_export_module.build_builder(args, {"backend": object()})


def test_launch_export_splits_pre_made_folders(tmp_path) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    done_folder = tmp_path / "done"
    todo_folder = tmp_path / "todo"
    done_folder.mkdir()
    todo_folder.mkdir()
    (done_folder / "commander_data.json").write_text("[]")

    to_process, skipped = launch_export_module.split_pre_made_folders(
        [str(done_folder), str(todo_folder)],
        launch_export_module.SFT_SA_Builder,
    )

    assert to_process == [str(todo_folder)]
    assert skipped == [str(done_folder)]


def test_launch_export_resolves_data_folder_relative_to_config_folder(tmp_path) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    run_folder = tmp_path / "moved_output" / "team_coffee-1"
    commander_folder = run_folder / "commander_datas"
    commander_folder.mkdir(parents=True)

    config = launch_export_module.normalize_config_data_folders(
        {
            "mode": "single",
            "commander_folder": "output/team_coffee-1/commander_datas",
        },
        str(run_folder),
    )

    assert config["commander_folder"] == str(commander_folder)


def test_launch_export_missing_sources_do_not_load_backends(monkeypatch, tmp_path) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    incomplete_folder = tmp_path / "incomplete"
    incomplete_folder.mkdir()
    (incomplete_folder / "config.json").write_text(
        '{"mode": "single", "commander_folder": "missing/commander_datas"}'
    )

    def _fail_load(_path):
        raise AssertionError("MAGMAConfig.load should not run without processable folders")

    monkeypatch.setattr(launch_export_module.MAGMAConfig, "load", _fail_load)

    args = SimpleNamespace(
        folder_name=str(tmp_path),
        export_type="SFT",
        memorizer_mode="none",
        skip_pre_made=False,
    )

    launch_export_module.main(args)


def test_launch_export_skip_pre_made_does_not_load_backends(monkeypatch, tmp_path) -> None:
    launch_export_module = importlib.import_module("magma_gen.launch_export")
    done_folder = tmp_path / "done"
    done_folder.mkdir()
    (done_folder / "config.json").write_text("{}")
    (done_folder / "commander_data.json").write_text("[]")

    def _fail_load(_path):
        raise AssertionError("MAGMAConfig.load should not run when every folder is skipped")

    monkeypatch.setattr(launch_export_module.MAGMAConfig, "load", _fail_load)

    args = SimpleNamespace(
        folder_name=str(tmp_path),
        export_type="SFT",
        memorizer_mode="none",
        skip_pre_made=True,
    )

    launch_export_module.main(args)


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
