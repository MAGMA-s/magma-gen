# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import importlib.util
import sys
import types
from pathlib import Path


_MANAGERS_PATH = Path(__file__).resolve().parents[1] / "src/magma_gen/data_generator/managers"
_managers_pkg = types.ModuleType("magma_gen.data_generator.managers")
_managers_pkg.__path__ = [str(_MANAGERS_PATH)]
sys.modules.setdefault("magma_gen.data_generator.managers", _managers_pkg)


def _load_counter_module():
    spec = importlib.util.spec_from_file_location(
        "magma_gen.data_generator.managers.counter",
        _MANAGERS_PATH / "counter.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load counter module for tests")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_counter_module = _load_counter_module()
_counter_base_module = sys.modules["magma_gen.data_generator.managers.counter_base"]
CounterManager = _counter_module.CounterManager
BaseCounterManager = _counter_module.BaseCounterManager
BranchingCounterManager = _counter_module.BranchingCounterManager
SingleBranchCounterManager = _counter_module.SingleBranchCounterManager
FinishedTrajectory = _counter_module.FinishedTrajectory
RootTrajectory = _counter_module.RootTrajectory
StageRetryTrajectory = _counter_module.StageRetryTrajectory


def _set_stage_launched(manager: CounterManager, stage_id: int, launched: int) -> None:
    stage = manager.per_stage_nb[stage_id]
    stage.optimal_done = [[stage_id, idx] for idx in range(launched)]


class _FakeTerminalNode:
    stage_end = 0

    def __init__(self, node_id: int, stage_id: int) -> None:
        self.id = node_id
        self.stage_id = stage_id

    def get_id(self) -> int:
        return self.id

    def get_last_commander_parent(self):
        return None

    def get_coaching_attempt_ids(self) -> set[int]:
        return set()


def _make_finished_traj(node_id: int, stage_id: int):
    return FinishedTrajectory(
        next_situation=object(),
        override_instruction=None,
        terminal_node=_FakeTerminalNode(node_id, stage_id),
        optimal=True,
    )

class _ListHandler:
    def __init__(self, messages: list[str]) -> None:
        self.messages = messages
        self.level = 0

    def handle(self, record) -> bool:
        self.messages.append(record.getMessage())
        return True


def test_retry_logs_are_aggregated_and_deduplicated(monkeypatch) -> None:
    current_time = [100.0]
    monkeypatch.setattr(_counter_base_module.time, "time", lambda: current_time[0])

    manager = CounterManager(nb_branch=2, max_launch=10, dual_mode=False)
    _set_stage_launched(manager, 0, launched=10)
    _set_stage_launched(manager, 1, launched=4)
    _set_stage_launched(manager, 2, launched=9)

    messages: list[str] = []
    progress_logger = _counter_base_module.logging.getLogger("PROGRESS")
    previous_level = progress_logger.level
    handler = _ListHandler(messages)
    progress_logger.addHandler(handler)
    progress_logger.setLevel(_counter_base_module.logging.INFO)

    try:
        manager.extract_news_success_trajectory()

        assert messages == [
            "RETRY | s1 missing=6, s2 missing=1 | "
            "s1 4/10 (pool=0, launched=4, run=0, pen=0, coach=0) | "
            "s2 9/10 (pool=0, launched=9, run=0, pen=0, coach=0)"
        ]

        messages.clear()
        current_time[0] += 10.0
        manager.extract_news_success_trajectory()
        assert messages == []

        messages.clear()
        current_time[0] += 61.0
        manager.extract_news_success_trajectory()
        assert messages == [
            "RETRY | unchanged | s1 missing=6, s2 missing=1 | "
            "s1 4/10 (pool=0, launched=4, run=0, pen=0, coach=0) | "
            "s2 9/10 (pool=0, launched=9, run=0, pen=0, coach=0)"
        ]
    finally:
        progress_logger.removeHandler(handler)
        progress_logger.setLevel(previous_level)


def test_stage0_success_disables_root_relaunch() -> None:
    manager = CounterManager(nb_branch=2, max_launch=10, dual_mode=False)
    _set_stage_launched(manager, 0, launched=1)
    manager.per_stage_nb[1]

    released = manager.extract_news_success_trajectory()

    assert released == []
    assert manager.FORCED_ROOT_LAUNCH == 0


def test_factory_selects_single_branch_counter() -> None:
    assert isinstance(
        BaseCounterManager.create(nb_branch=1, max_launch=3, dual_mode=False),
        SingleBranchCounterManager,
    )
    assert isinstance(
        BaseCounterManager.create(nb_branch=2, max_launch=3, dual_mode=False),
        BranchingCounterManager,
    )


def test_single_branch_success_is_completion_not_retry() -> None:
    manager = CounterManager(nb_branch=1, max_launch=3, dual_mode=False)
    _set_stage_launched(manager, 0, launched=1)
    _set_stage_launched(manager, 1, launched=1)

    released = manager.extract_news_success_trajectory()

    assert released == []
    assert manager.retry_count_per_stage[1] == 0
    assert manager.FORCED_ROOT_LAUNCH == 0
    assert manager.get_stage_progress(0).has_completed_stage is True


def test_single_branch_retries_idle_zero_success_stage() -> None:
    manager = CounterManager(nb_branch=1, max_launch=3, dual_mode=False)
    manager.per_stage_nb[0]

    released = manager.extract_news_success_trajectory()

    assert len(released) == 1
    assert isinstance(released[0], RootTrajectory)
    assert manager.retry_count_per_stage[0] == 1


def test_single_branch_forwards_available_previous_success_without_extra_root_retry() -> None:
    manager = CounterManager(nb_branch=1, max_launch=3, dual_mode=False)
    traj = _make_finished_traj(node_id=10, stage_id=0)
    manager.per_stage_nb[0].optimal_suc.append(traj)
    manager.per_stage_nb[1]

    released = manager.extract_news_success_trajectory()

    assert released == [traj]
    assert manager.retry_count_per_stage[1] == 0
    assert manager.FORCED_ROOT_LAUNCH == 0


def test_single_branch_retries_stage_without_relaunching_previous_stage() -> None:
    manager = CounterManager(nb_branch=1, max_launch=3, dual_mode=False)
    _set_stage_launched(manager, 0, launched=1)
    manager.per_stage_nb[1]

    released = manager.extract_news_success_trajectory()

    assert len(released) == 1
    assert isinstance(released[0], StageRetryTrajectory)
    assert released[0].stage_id == 1
    assert manager.retry_count_per_stage[1] == 1
    assert manager.FORCED_ROOT_LAUNCH == 0


def test_single_branch_launches_buffered_successes_until_the_cap() -> None:
    manager = CounterManager(nb_branch=1, max_launch=2, dual_mode=False)
    traj_0 = _make_finished_traj(node_id=10, stage_id=0)
    traj_1 = _make_finished_traj(node_id=11, stage_id=0)
    traj_2 = _make_finished_traj(node_id=12, stage_id=0)
    manager.per_stage_nb[0].optimal_suc.extend([traj_0, traj_1, traj_2])

    released = manager.extract_news_success_trajectory()

    assert released == [traj_0, traj_1]
    assert manager.per_stage_nb[0].optimal_suc == [traj_2]
    assert manager.per_stage_nb[0].optimal_done == [[10], [11]]


def test_single_branch_retry_count_is_capped_by_max_launch() -> None:
    manager = CounterManager(nb_branch=1, max_launch=2, dual_mode=False)
    manager.per_stage_nb[0]

    assert isinstance(manager.extract_news_success_trajectory()[0], RootTrajectory)
    assert isinstance(manager.extract_news_success_trajectory()[0], RootTrajectory)
    assert manager.extract_news_success_trajectory() == []
    assert manager.retry_count_per_stage[0] == 2
