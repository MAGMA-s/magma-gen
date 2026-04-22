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
CounterManager = _counter_module.CounterManager


def _set_stage_launched(manager: CounterManager, stage_id: int, launched: int) -> None:
    stage = manager.per_stage_nb[stage_id]
    stage.optimal_done = [[stage_id, idx] for idx in range(launched)]

class _ListHandler:
    def __init__(self, messages: list[str]) -> None:
        self.messages = messages
        self.level = 0

    def handle(self, record) -> bool:
        self.messages.append(record.getMessage())
        return True


def test_retry_logs_are_aggregated_and_deduplicated(monkeypatch) -> None:
    current_time = [100.0]
    monkeypatch.setattr(_counter_module.time, "time", lambda: current_time[0])

    manager = CounterManager(nb_branch=2, max_launch=10, dual_mode=False)
    _set_stage_launched(manager, 0, launched=10)
    _set_stage_launched(manager, 1, launched=4)
    _set_stage_launched(manager, 2, launched=9)

    messages: list[str] = []
    progress_logger = _counter_module.logging.getLogger("PROGRESS")
    previous_level = progress_logger.level
    handler = _ListHandler(messages)
    progress_logger.addHandler(handler)
    progress_logger.setLevel(_counter_module.logging.INFO)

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
