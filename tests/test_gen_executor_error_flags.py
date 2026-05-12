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
import logging
from concurrent.futures import Future

import pytest

from magma_core.base.data_structures import StageState, StageSuccess, ToolErrorFlag
from magma_gen.executor.gen_executor import ToolsGenExecutor


class _FakeScalar:
    def __init__(self, value: int) -> None:
        self._value = value

    def item(self) -> int:
        return self._value


class _FakeToolInfos:
    def __init__(
        self,
        flag: ToolErrorFlag,
        *,
        must_fail_stage: bool = False,
        full_error: bool = False,
    ) -> None:
        self.node_id = 99
        self.current_task_stage = 0
        self.current_agent_step = 1
        self.composite_progress = {}
        self.error_state = {}
        self.tool_robots = [object()]
        self._flag = flag
        self._must_fail_stage = must_fail_stage
        self._full_error = full_error

    def compute_tool_results(self, obs):
        return False

    def all_finished(self) -> bool:
        return True

    def is_full_error(self) -> bool:
        return self._full_error

    def has_terminal_tool_failure(self) -> bool:
        return self._must_fail_stage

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
    def __init__(self, *, text_only: bool = False, allow_tools_before_answer: bool = False) -> None:
        self._text_only = text_only
        self.stages = [SimpleNamespace(allow_tools_before_answer=allow_tools_before_answer)]
        self.name = "fake-task"

    _default_env_state = {}

    def is_stage_text_only(self, stage_id: int) -> bool:
        return self._text_only

    def get_stage_state(self, stage_id: int, agent_step: int, optional_log=None, error_state=None):
        return StageState.OPTIMAL

    def get_nb_total_stage(self) -> int:
        return 2

    def get_init_situation(self, stage_id: int):
        return SimpleNamespace(
            instruction=SimpleNamespace(get_content=lambda: f"stage {stage_id} question")
        )

    def get_stage_rule(self, stage_id: int):
        return "answer must be correct"

    def verif_stage_env_completion(self, stage_id, obs, env_ids):
        return [_FakeScalar(0) for _ in env_ids]

    def verif_stage_log_completion(self, stage_id, full_log, stage_log, composite_progress):
        return 0

    def combine_stage_verif_scores(self, stage_id, env_score, log_score):
        return 0

    def should_reset_same_stage(self, stage_id: int) -> bool:
        return False


def _build_executor(
    snapshot,
    *,
    text_only: bool = False,
    allow_tools_before_answer: bool = False,
) -> ToolsGenExecutor:
    executor = ToolsGenExecutor.__new__(ToolsGenExecutor)
    executor.tmp_empty_tool = []
    executor.tmp_verified_tool = {}
    executor.verif_lock = threading.Lock()
    executor.randomized = False
    executor.task_ref = _FakeTaskRef(
        text_only=text_only,
        allow_tools_before_answer=allow_tools_before_answer,
    )
    executor.env_execution_manager = _FakeEnvExecutionManager(snapshot)
    executor.env = SimpleNamespace(get_state_dict=lambda: {})
    executor.trajectory_converter = SimpleNamespace(agents_name=["robot"])
    executor.worker = SimpleNamespace(submit=lambda payload, callback: None)
    executor.tool_in_verif = {}
    executor._log_executor_end = lambda *args, **kwargs: None
    executor.logger = logging.getLogger("TEST.EXECUTOR")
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


def test_verif_ended_tool_text_only_stage_still_auto_fails() -> None:
    executor = _build_executor(
        {0: _FakeToolInfos(ToolErrorFlag.BAD_CALL)},
        text_only=True,
    )

    out = executor.verif_ended_tool(obs={})

    assert out[99].stage_success == StageSuccess.FAILED
    assert out[99].reward == 0


def test_verif_ended_tool_full_error_with_terminal_failure_marks_failed() -> None:
    executor = _build_executor(
        {0: _FakeToolInfos(ToolErrorFlag.BAD_CALL, must_fail_stage=True, full_error=True)},
        text_only=True,
    )
    executor.task_ref.get_stage_state = lambda *args, **kwargs: StageState.EXCEEDED

    out = executor.verif_ended_tool(obs={})

    assert out[99].stage_success == StageSuccess.FAILED
    assert out[99].stage_state == StageState.EXCEEDED
    assert out[99].error_flags == [ToolErrorFlag.BAD_CALL]


def test_verif_ended_tool_tool_assisted_text_stage_returns_ongoing_feedback() -> None:
    executor = _build_executor(
        {0: _FakeToolInfos(ToolErrorFlag.BAD_CALL)},
        text_only=True,
        allow_tools_before_answer=True,
    )

    out = executor.verif_ended_tool(obs={})

    assert out[99].stage_success == StageSuccess.ONGOING
    assert out[99].reward == 0
    assert out[99].result == [False]
    assert executor.env_execution_manager.captured_soft_reset == [False]


def test_verif_ended_tool_tool_assisted_text_stage_can_mark_terminal_failure() -> None:
    executor = _build_executor(
        {0: _FakeToolInfos(ToolErrorFlag.BAD_CALL, must_fail_stage=True)},
        text_only=True,
        allow_tools_before_answer=True,
    )

    out = executor.verif_ended_tool(obs={})

    assert out[99].stage_success == StageSuccess.FAILED
    assert out[99].error_flags == [ToolErrorFlag.BAD_CALL]


def test_check_empty_tool_tool_assisted_text_stage_still_uses_judge() -> None:
    submissions = []
    executor = _build_executor({}, text_only=True, allow_tools_before_answer=True)
    executor.worker = SimpleNamespace(submit=lambda payload, callback: submissions.append((payload, callback)))
    executor.tmp_empty_tool = [
        SimpleNamespace(
            node_id=12,
            answer=SimpleNamespace(
                get_tool_call=lambda: SimpleNamespace(get_names=lambda: [None]),
                say="final answer",
            ),
            current_agent_step=2,
            current_task_stage=0,
        )
    ]

    out = executor._check_empty_tool()

    assert out == {}
    assert len(submissions) == 1
    assert submissions[0][0].to_dict()["question"] == "stage 0 question"
    assert 12 in executor.tool_in_verif


def test_judge_done_marks_rejected_text_only_answer_as_failed() -> None:
    executor = _build_executor({}, text_only=True)
    executor.task_ref.get_stage_state = lambda *args, **kwargs: StageState.EXCEEDED_OPTIMAL
    executor.tool_in_verif = {
        12: (
            SimpleNamespace(
                current_task_stage=0,
                current_agent_step=1,
            ),
            0,
        )
    }

    future = Future()
    future.set_result((12, '{"explanation": "wrong", "verdict": false}'))

    executor._judge_done(future)

    assert executor.tmp_verified_tool[12].stage_success == StageSuccess.FAILED
    assert executor.tmp_verified_tool[12].stage_state == StageState.EXCEEDED_OPTIMAL


def test_judge_done_treats_string_false_verdict_as_failed() -> None:
    executor = _build_executor({}, text_only=True)
    executor.tool_in_verif = {
        12: (
            SimpleNamespace(
                current_task_stage=0,
                current_agent_step=1,
            ),
            0,
        )
    }

    future = Future()
    future.set_result((12, '{"explanation": "wrong", "verdict": "false"}'))

    executor._judge_done(future)

    assert executor.tmp_verified_tool[12].stage_success == StageSuccess.FAILED
    assert executor.tmp_verified_tool[12].reward == 0


def test_judge_done_accepts_legacy_good_bad_response() -> None:
    executor = _build_executor({}, text_only=True)
    executor.tool_in_verif = {
        12: (
            SimpleNamespace(
                current_task_stage=0,
                current_agent_step=1,
            ),
            0,
        )
    }

    future = Future()
    future.set_result((12, "Bad"))

    executor._judge_done(future)

    assert executor.tmp_verified_tool[12].stage_success == StageSuccess.FAILED
    assert executor.tmp_verified_tool[12].reward == 0


def test_judge_done_finishes_final_text_only_stage_without_advancing() -> None:
    submissions = []
    executor = _build_executor({}, text_only=True)
    executor.worker = SimpleNamespace(submit=lambda payload, callback: submissions.append((payload, callback)))
    executor.tool_in_verif = {
        12: (
            SimpleNamespace(
                current_task_stage=1,
                current_agent_step=1,
            ),
            0,
        )
    }

    future = Future()
    future.set_result((12, '{"explanation": "correct", "verdict": true}'))

    executor._judge_done(future)

    assert executor.tmp_verified_tool[12].stage_success == StageSuccess.FINISH
    assert executor.tmp_verified_tool[12].next_situation is None
    assert executor.tmp_verified_tool[12].reward == 1
    assert submissions == []


def test_judge_done_logs_precise_parse_failure_and_retries() -> None:
    submissions = []
    warnings = []
    executor = _build_executor({}, text_only=True)
    executor.worker = SimpleNamespace(submit=lambda payload, callback: submissions.append((payload, callback)))
    executor.logger = SimpleNamespace(
        warning=lambda msg, *args: warnings.append(msg % args),
        info=lambda *args, **kwargs: None,
    )
    executor.tool_in_verif = {
        12: (
            SimpleNamespace(
                current_task_stage=0,
                current_agent_step=1,
                answer=SimpleNamespace(say="final answer"),
                node_id=12,
            ),
            0,
        )
    }

    future = Future()
    future.set_result((12, "I cannot decide"))

    executor._judge_done(future)

    assert len(submissions) == 1
    assert submissions[0][0].to_dict()["question"] == "stage 0 question"
    assert len(warnings) == 1
    assert "cause=ValueError: invalid JSON response" in warnings[0]
    assert "raw_response=I cannot decide" in warnings[0]
    assert "answer=final answer" in warnings[0]
    assert "rule=answer must be correct" in warnings[0]
