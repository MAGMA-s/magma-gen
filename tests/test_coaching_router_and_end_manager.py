# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

from magma_core.base.data_structures import (
    Situation,
    ToolErrorFlag,
    ToolStatus,
    StageState,
    StageSuccess,
    UserInstruction,
)
from magma_gen.data_generator.coaching.coach_structure import (
    CoachingTerminalEvent,
    RepairFocus,
    StepStatusSummary,
)
from magma_gen.data_generator.coaching.router import CoachingRouter
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode, CompleteSituationNode

_MANAGERS_PATH = Path(__file__).resolve().parents[1] / "src/magma_gen/data_generator/managers"
_managers_pkg = types.ModuleType("magma_gen.data_generator.managers")
_managers_pkg.__path__ = [str(_MANAGERS_PATH)]
sys.modules.setdefault("magma_gen.data_generator.managers", _managers_pkg)

_generic_end_spec = importlib.util.spec_from_file_location(
    "magma_gen.data_generator.managers.generic_end",
    _MANAGERS_PATH / "generic_end.py",
)
if _generic_end_spec is None or _generic_end_spec.loader is None:
    raise RuntimeError("Unable to load generic_end module for tests")
_generic_end_module = importlib.util.module_from_spec(_generic_end_spec)
sys.modules[_generic_end_spec.name] = _generic_end_module
_generic_end_spec.loader.exec_module(_generic_end_module)
BaseNodeEndManager = _generic_end_module.BaseNodeEndManager


def _make_situation(query: str, *, user_scenario: str = "none") -> Situation:
    return Situation(
        memory=[f"memory::{query}"],
        preserved_memory_indices=[],
        attributes={},
        instruction=UserInstruction(query),
        flag_answer_to_user=False,
        user_scenario=user_scenario,
    )


def _make_summary(
    error_flag: ToolErrorFlag,
    *,
    result: bool = True,
    stage_success: StageSuccess = StageSuccess.ONGOING,
    stage_state: StageState = StageState.OPTIMAL,
) -> StepStatusSummary:
    return StepStatusSummary(
        error_flags=[error_flag],
        results=[result],
        stage_success=stage_success,
        stage_state=stage_state,
    )


def _build_agent_chain(actions, summaries):
    root = CompleteSituationNode(_make_situation("q0"))
    previous_situation = root
    nodes = []

    for idx, (action, summary) in enumerate(zip(actions, summaries), start=1):
        node = AgentNode(
            parent=previous_situation,
            stage_id=0,
            id=idx,
            think=f"think-{idx}",
            say=f"say-{idx}",
            action=action,
        )
        node.set_step_summary(summary)
        previous_situation.add_child(node)
        nodes.append(node)

        if idx != len(actions):
            previous_situation = CompleteSituationNode(
                _make_situation(f"q{idx}"),
                parent=node,
                reset_step=False,
            )
            node.add_child(previous_situation)

    return root, nodes


class _FakeCoachingManager:
    def __init__(self, queued_requests: int = 1) -> None:
        self.queued_requests = queued_requests
        self.events = []

    def enqueue_terminal_node(self, node, terminal_event, status_dict=None, error_descriptions=None):
        self.events.append((node, terminal_event, status_dict, error_descriptions))
        return self.queued_requests


class _FakeGraphManager:
    def __init__(self, node, status_dict=None) -> None:
        self.node = node
        self.status_dict = status_dict or {"error": "boom", "previous_tool_call": {"name": "take"}}
        self.additional_calls = []
        self.situation_calls = []

    def node_ended(self, node_id):
        return self.node

    def _build_status(self, status, commander_node):
        return self.status_dict

    def create_alt_situation_node(self, **kwargs):
        self.additional_calls.append(kwargs)

    def create_situation_node(self, *args, **kwargs):
        self.situation_calls.append((args, kwargs))


class _FakeCounterManager:
    def __init__(self) -> None:
        self.added_finished = []
        self.additional_marks = []
        self.coaching_count = 0

    def get_coaching_budget(self, stage_id):
        return SimpleNamespace(pending=0, unproven=0, completed=0, success=0)

    def count_coaching_per_stage(self, stage_id, nb=1):
        self.coaching_count += nb

    def add_finished_node(self, finished_trajectory, add=False):
        self.added_finished.append((finished_trajectory, add))

    def mark_an_additional_node(self, stage_id, node_id):
        self.additional_marks.append((stage_id, node_id))


class _TestEndManager(BaseNodeEndManager):
    def has_coaching_pending(self) -> bool:
        return False

    def extract_coaching_pending_nodes(self, max_update_size: int):
        return []

    def add_coaching_nodes(self, coaching_answers):
        return None


def _build_router() -> CoachingRouter:
    router = CoachingRouter()
    router.set_descriptions(
        {
            "stages_description": [
                {
                    "empty_instruction": False,
                    "text_only": False,
                    "composite": [],
                    "instruction": "constraint",
                    "goal_description": "goal",
                }
            ]
        }
    )
    return router


def test_router_skips_multi_tool_trajectory() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[
            StepStatusSummary(
                error_flags=[ToolErrorFlag.NONE, ToolErrorFlag.NONE],
                results=[True, True],
                stage_success=StageSuccess.ONGOING,
                stage_state=StageState.OPTIMAL,
            )
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert requests == []


def test_router_targets_immediate_bad_call_before_no_action() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {}],
        summaries=[
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            _make_summary(ToolErrorFlag.NONE, result=True),
        ],
    )
    router = _build_router()

    request = router.build_requests(nodes[-1], CoachingTerminalEvent.NO_ACTION, status_dict=None)[0]

    assert request is not None
    assert request.focus == RepairFocus.BAD_CALL_FIX
    assert request.target_node is nodes[0]


def test_router_returns_multiple_bad_call_requests_for_failure() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "take"}],
        summaries=[
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert [request.focus for request in requests] == [
        RepairFocus.BAD_CALL_FIX,
        RepairFocus.BAD_CALL_RECOVERY,
    ]
    assert [request.target_node for request in requests] == [nodes[0], nodes[1]]


def test_router_returns_bad_call_requests_for_exceeded() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "take"}],
        summaries=[
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            _make_summary(
                ToolErrorFlag.BAD_CALL,
                result=False,
                stage_state=StageState.EXCEEDED,
            ),
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.EXCEEDED, status_dict={"error": "boom"})

    assert [request.focus for request in requests] == [
        RepairFocus.BAD_CALL_FIX,
        RepairFocus.BAD_CALL_RECOVERY,
    ]
    assert [request.target_node for request in requests] == [nodes[0], nodes[1]]


def test_router_skips_exceeded_without_bad_call() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE, result=True),
            _make_summary(
                ToolErrorFlag.PLANNER_ERROR,
                result=False,
                stage_state=StageState.EXCEEDED,
            ),
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.EXCEEDED, status_dict={"error": "boom"})

    assert requests == []


def test_router_does_not_requeue_coached_node_but_allows_descendant() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
        ],
    )
    router = _build_router()

    nodes[0].mark_as_special()
    request = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})[0]
    assert request is not None

    nodes[-1].mark_as_special()
    blocked = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})
    assert blocked == []


def test_generic_end_attaches_step_summary_and_classifies_failure() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[_make_summary(ToolErrorFlag.NONE)],
    )
    coaching_manager = _FakeCoachingManager()
    graph_manager = _FakeGraphManager(nodes[0])
    counter_manager = _FakeCounterManager()
    manager = _TestEndManager(
        graph_manager=graph_manager,
        coaching_manager=coaching_manager,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,
    )
    status = ToolStatus(
        result=[False],
        error_flags=[ToolErrorFlag.BAD_CALL],
        stage_id=0,
        error_descriptions=["bad call"],
        mess="boom",
    )
    status.stage_success = StageSuccess.FAILED
    status.stage_state = StageState.OPTIMAL

    manager.node_ended(nodes[0].get_id(), status)

    assert nodes[0].step_summary is not None
    assert nodes[0].step_summary.error_flags == [ToolErrorFlag.BAD_CALL]
    assert coaching_manager.events[0][1] == CoachingTerminalEvent.FAILURE


def test_generic_end_counts_all_created_coaching_requests() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[_make_summary(ToolErrorFlag.NONE)],
    )
    coaching_manager = _FakeCoachingManager(queued_requests=2)
    graph_manager = _FakeGraphManager(nodes[0])
    counter_manager = _FakeCounterManager()
    manager = _TestEndManager(
        graph_manager=graph_manager,
        coaching_manager=coaching_manager,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,
    )
    status = ToolStatus(
        result=[False],
        error_flags=[ToolErrorFlag.BAD_CALL],
        stage_id=0,
        error_descriptions=["bad call"],
        mess="boom",
    )
    status.stage_success = StageSuccess.FAILED
    status.stage_state = StageState.OPTIMAL

    manager.node_ended(nodes[0].get_id(), status)

    assert counter_manager.coaching_count == 2


def test_generic_end_forces_exceeded_on_consecutive_bad_calls() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "take"}],
        summaries=[
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            _make_summary(ToolErrorFlag.NONE),
        ],
    )
    coaching_manager = _FakeCoachingManager()
    graph_manager = _FakeGraphManager(nodes[-1])
    counter_manager = _FakeCounterManager()
    manager = _TestEndManager(
        graph_manager=graph_manager,
        coaching_manager=coaching_manager,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,
    )
    status = ToolStatus(
        result=[False],
        error_flags=[ToolErrorFlag.BAD_CALL],
        stage_id=0,
        error_descriptions=["bad call"],
        mess="boom",
    )
    status.stage_success = StageSuccess.FAILED
    status.stage_state = StageState.OPTIMAL

    manager.node_ended(nodes[-1].get_id(), status)

    assert coaching_manager.events[0][1] == CoachingTerminalEvent.EXCEEDED
    assert nodes[-1].step_summary is not None
    assert nodes[-1].step_summary.stage_state == StageState.EXCEEDED


def test_generic_end_classifies_all_terminal_events() -> None:
    statuses = [
        (
            {"name": "take"},
            StageSuccess.FINISH,
            StageState.ACCEPTABLE,
            CoachingTerminalEvent.FINISH_SUBOPTIMAL,
            "boom",
        ),
        (
            {"name": "take"},
            StageSuccess.FAILED,
            StageState.OPTIMAL,
            CoachingTerminalEvent.FAILURE,
            "boom",
        ),
        (
            {"name": "take"},
            StageSuccess.ONGOING,
            StageState.EXCEEDED,
            CoachingTerminalEvent.EXCEEDED,
            "boom",
        ),
        (
            {},
            StageSuccess.ONGOING,
            StageState.OPTIMAL,
            CoachingTerminalEvent.NO_ACTION,
            None,
        ),
    ]

    recorded_events = []
    for idx, (action, stage_success, stage_state, expected_event, mess) in enumerate(statuses, start=1):
        _, nodes = _build_agent_chain(
            actions=[action],
            summaries=[_make_summary(ToolErrorFlag.NONE)],
        )
        coaching_manager = _FakeCoachingManager()
        graph_manager = _FakeGraphManager(nodes[0])
        counter_manager = _FakeCounterManager()
        manager = _TestEndManager(
            graph_manager=graph_manager,
            coaching_manager=coaching_manager,
            ollama_worker=None,  # type: ignore[arg-type]
            counter_manager=counter_manager,
        )
        status = ToolStatus(
            result=[True],
            error_flags=[ToolErrorFlag.NONE],
            stage_id=0,
            error_descriptions=[""],
            mess=mess,
        )
        status.stage_success = stage_success
        status.stage_state = stage_state

        manager.node_ended(idx, status)
        recorded_events.append(coaching_manager.events[0][1])

    assert recorded_events == [
        CoachingTerminalEvent.FINISH_SUBOPTIMAL,
        CoachingTerminalEvent.FAILURE,
        CoachingTerminalEvent.EXCEEDED,
        CoachingTerminalEvent.NO_ACTION,
    ]
