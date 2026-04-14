# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

"""
Coverage map for this file:

- Empty-tool classification for non-text stages.
- Soft-reset policy in the generation executor, which should stay reserved
  for planner errors and not bad calls.
"""

from types import SimpleNamespace
import threading

import pytest

from magma_core.base.data_structures import StageState, ToolErrorFlag
from magma_gen.executor.gen_executor import ToolsGenExecutor


class _FakeScalar:
    def __init__(self, value: int) -> None:
        self._value = value

    def item(self) -> int:
        return self._value


class _FakeToolInfos:
    def __init__(self, flag: ToolErrorFlag) -> None:
        self.node_id = 99
        self.current_task_stage = 0
        self.current_agent_step = 1
        self.composite_progress = {}
        self.error_state = {}
        self.tool_robots = [object()]
        self._flag = flag

    def compute_tool_results(self, obs):
        return False

    def all_finished(self) -> bool:
        return True

    def is_full_error(self) -> bool:
        return False

    def build_return(self):
        return [False], "failed", []

    def get_error_flags(self):
        return [self._flag]

    def get_error_descriptions(self):
        return [""]

    def _get_logs(self):
        return [], []


class _FakeEnvExecutionManager:
    def __init__(self, snapshot):
        self._snapshot = snapshot
        self.captured_soft_reset = None
        self.executing_envs = {}

    def get_current_env_execution(self):
        return self._snapshot

    def tools_completed(self, env_ids, env_state_dict, must_be_soft_reset, robot_names):
        self.captured_soft_reset = list(must_be_soft_reset)

    def pass_to_next_stage(self, env_id):
        return None


class _FakeTaskRef:
    _default_env_state = {}

    def is_stage_text_only(self, stage_id: int) -> bool:
        return False

    def get_stage_state(self, stage_id: int, agent_step: int, optional_log=None, error_state=None):
        return StageState.OPTIMAL

    def get_nb_total_stage(self) -> int:
        return 2

    def get_init_situation(self, stage_id: int):
        return object()

    def verif_stage_env_completion(self, stage_id, obs, env_ids):
        return [_FakeScalar(0) for _ in env_ids]

    def verif_stage_log_completion(self, stage_id, full_log, stage_log, composite_progress):
        return 0

    def combine_stage_verif_scores(self, stage_id, env_score, log_score):
        return 0

    def should_reset_same_stage(self, stage_id: int) -> bool:
        return False


def _build_executor(snapshot) -> ToolsGenExecutor:
    executor = ToolsGenExecutor.__new__(ToolsGenExecutor)
    executor.tmp_empty_tool = []
    executor.tmp_verified_tool = {}
    executor.verif_lock = threading.Lock()
    executor.randomized = False
    executor.task_ref = _FakeTaskRef()
    executor.env_execution_manager = _FakeEnvExecutionManager(snapshot)
    executor.env = SimpleNamespace(get_state_dict=lambda: {})
    executor.trajectory_converter = SimpleNamespace(agents_name=["robot"])
    executor._log_executor_end = lambda *args, **kwargs: None
    return executor


def test_check_empty_tool_non_text_stage_uses_none_error_flag() -> None:
    executor = _build_executor({})
    executor.tmp_empty_tool = [
        SimpleNamespace(
            node_id=12,
            current_task_stage=0,
            current_agent_step=1,
        )
    ]

    out = executor._check_empty_tool()

    assert out[12].error_flags == [ToolErrorFlag.NONE]


@pytest.mark.parametrize(
    ("flag", "expected_soft_reset"),
    [
        pytest.param(ToolErrorFlag.PLANNER_ERROR, [True], id="planner_error"),
        pytest.param(ToolErrorFlag.BAD_CALL, [False], id="bad_call"),
    ],
)
def test_verif_ended_tool_soft_reset_policy(
    flag: ToolErrorFlag,
    expected_soft_reset: list[bool],
) -> None:
    executor = _build_executor({0: _FakeToolInfos(flag)})

    executor.verif_ended_tool(obs={})

    assert executor.env_execution_manager.captured_soft_reset == expected_soft_reset
