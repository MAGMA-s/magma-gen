# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

"""
Coverage map for this file:

- Router classification: which coaching focus is selected for a terminal node.
- Router targeting: which node becomes the fixed-node candidate.
- Generic end-manager integration: how terminal statuses become coaching
  requests and accounting events.

This file is the source of truth for focus selection. Coach payload contents
and graph reinjection topology are covered in
``test_coaching_debug_runner.py`` and ``test_format_coaching.py``.
"""

import importlib.util
import logging
import sys
import types
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from magma_core.base.data_structures import (
    Situation,
    ToolErrorFlag,
    ToolStatus,
    StageState,
    StageSuccess,
    UserInstruction,
)
from magma_gen.data_generator.coaching.coach_structure import (
    CoachingRequest,
    CoachingTerminalEvent,
    RepairFocus,
    StepStatusSummary,
)
from magma_gen.data_generator.coaching.coach_base import BaseCoach, CoachingBuildContext, SharedCoachingState
from magma_gen.data_generator.coaching.coaching import CoachingManager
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


def _shift_node_ids(nodes: list[AgentNode], offset: int) -> None:
    for node in nodes:
        node.id += offset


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


class _TestCoach(BaseCoach):
    def build_payload(
        self,
        request: CoachingRequest,
        context: CoachingBuildContext,
    ) -> bool:
        return False


class _ImmediateWorker:
    def submit(self, payload, callback):
        fut = Future()
        fut.set_result((0, "ok"))
        callback(fut)
        return fut


def _build_router() -> CoachingRouter:
    router = CoachingRouter()
    router.set_descriptions(
        {
            "stages_description": [
                {
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": False,
                    "composite": [],
                    "instruction": "constraint",
                    "goal_description": "goal",
                }
            ]
        }
    )
    return router


def _make_request(
    *,
    terminal_node: AgentNode,
    target_node: AgentNode,
    focus: RepairFocus,
    terminal_event: CoachingTerminalEvent,
    traj_id: list[int],
) -> CoachingRequest:
    return CoachingRequest(
        focus=focus,
        terminal_event=terminal_event,
        terminal_node=terminal_node,
        target_node=target_node,
        stage_id=terminal_node.get_stage_id(),
        traj_id=traj_id,
        steps=[],
        status_dict=None,
        error_descriptions=[],
    )


def _build_cross_stage_chain() -> tuple[AgentNode, AgentNode]:
    root = CompleteSituationNode(_make_situation("q0"))
    first = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take"},
    )
    first.set_step_summary(_make_summary(ToolErrorFlag.NONE, result=True))
    first.mark_as_optimal()
    root.add_child(first)

    second_situation = CompleteSituationNode(
        Situation(
            memory=["memory::q1"],
            preserved_memory_indices=[],
            attributes={},
            instruction=UserInstruction("q1"),
            flag_answer_to_user=False,
            user_scenario="none",
        ),
        parent=first,
        reset_step=True,
    )
    first.add_child(second_situation)

    second = AgentNode(
        parent=second_situation,
        stage_id=1,
        id=2,
        think="think-2",
        say="say-2",
        action={"name": "place"},
    )
    second.set_step_summary(
        _make_summary(
            ToolErrorFlag.NONE,
            result=False,
            stage_success=StageSuccess.FAILED,
        )
    )
    second_situation.add_child(second)
    return first, second


# Router classification and target-node selection.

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
    assert request.focus == RepairFocus.BAD_CALL_FIX_WITH_RECOVERY
    assert request.target_node is nodes[0]


def test_router_returns_missing_action_fix_without_prior_bad_call() -> None:
    _, nodes = _build_agent_chain(
        actions=[{}],
        summaries=[_make_summary(ToolErrorFlag.NONE, result=True)],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.NO_ACTION, status_dict=None)

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.MISSING_ACTION_FIX
    assert requests[0].target_node is nodes[0]


def test_router_prioritizes_explicit_recover_over_missing_action() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {}],
        summaries=[
            _make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
            _make_summary(ToolErrorFlag.NONE, result=True),
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.NO_ACTION, status_dict=None)

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.RECOVER_PLANNER_ERROR
    assert requests[0].target_node is nodes[0]


@pytest.mark.parametrize(
    ("terminal_event", "final_summary"),
    [
        pytest.param(
            CoachingTerminalEvent.FAILURE,
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            id="failure",
        ),
        pytest.param(
            CoachingTerminalEvent.EXCEEDED,
            _make_summary(
                ToolErrorFlag.BAD_CALL,
                result=False,
                stage_state=StageState.EXCEEDED,
            ),
            id="exceeded",
        ),
    ],
)
def test_router_returns_bad_call_fix_with_recovery_request(
    terminal_event: CoachingTerminalEvent,
    final_summary: StepStatusSummary,
) -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "take"}],
        summaries=[
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            final_summary,
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], terminal_event, status_dict={"error": "boom"})

    assert [request.focus for request in requests] == [
        RepairFocus.BAD_CALL_FIX_WITH_RECOVERY,
    ]
    assert [request.target_node for request in requests] == [nodes[0]]


@pytest.mark.parametrize(
    ("terminal_event", "final_summary"),
    [
        pytest.param(
            CoachingTerminalEvent.FAILURE,
            _make_summary(
                ToolErrorFlag.BAD_CALL,
                result=False,
                stage_success=StageSuccess.FAILED,
            ),
            id="failure_focuses",
        ),
        pytest.param(
            CoachingTerminalEvent.EXCEEDED,
            _make_summary(
                ToolErrorFlag.NONE,
                result=True,
                stage_state=StageState.EXCEEDED,
            ),
            id="exceeded",
        ),
    ],
)
def test_router_prioritizes_explicit_recover_over_other_focuses(
    terminal_event: CoachingTerminalEvent,
    final_summary: StepStatusSummary,
) -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
            final_summary,
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], terminal_event, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.RECOVER_PLANNER_ERROR
    assert requests[0].target_node is nodes[0]


def test_router_skips_single_step_failure_without_bad_call_when_no_diagnostic_prefix_remains() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[
            _make_summary(
                ToolErrorFlag.NONE,
                result=False,
                stage_success=StageSuccess.FAILED,
            )
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert requests == []


def test_router_classifies_single_step_planner_failure_as_explicit_recover() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[
            _make_summary(
                ToolErrorFlag.PLANNER_ERROR,
                result=False,
                stage_success=StageSuccess.FAILED,
            )
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.RECOVER_PLANNER_ERROR
    assert requests[0].target_node is nodes[0]


def test_router_keeps_text_only_rewrite_for_pure_text_only_failure() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[
            _make_summary(
                ToolErrorFlag.BAD_CALL,
                result=False,
                stage_success=StageSuccess.FAILED,
            )
        ],
    )
    router = CoachingRouter()
    router.set_descriptions(
        {
            "stages_description": [
                {
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": True,
                    "allow_tools_before_answer": False,
                    "composite": [],
                    "instruction": "constraint",
                    "goal_description": "goal",
                }
            ]
        }
    )

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.TEXT_ONLY_REWRITE


def test_router_uses_bad_call_fix_for_tool_assisted_text_only_failure() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[
            _make_summary(
                ToolErrorFlag.BAD_CALL,
                result=False,
                stage_success=StageSuccess.FAILED,
            )
        ],
    )
    router = CoachingRouter()
    router.set_descriptions(
        {
            "stages_description": [
                {
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": True,
                    "allow_tools_before_answer": True,
                    "composite": [],
                    "instruction": "constraint",
                    "goal_description": "goal",
                }
            ]
        }
    )

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.BAD_CALL_FIX
    assert requests[0].target_node is nodes[0]


@pytest.mark.parametrize(
    ("terminal_event", "final_summary"),
    [
        pytest.param(
            CoachingTerminalEvent.FAILURE,
            _make_summary(
                ToolErrorFlag.PLANNER_ERROR,
                result=False,
                stage_success=StageSuccess.FAILED,
            ),
            id="failure",
        ),
        pytest.param(
            CoachingTerminalEvent.EXCEEDED,
            _make_summary(
                ToolErrorFlag.PLANNER_ERROR,
                result=False,
                stage_state=StageState.EXCEEDED,
            ),
            id="exceeded",
        ),
    ],
)
def test_router_classifies_two_consecutive_planner_errors_as_inform_planner_error(
    terminal_event: CoachingTerminalEvent,
    final_summary: StepStatusSummary,
) -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "take"}],
        summaries=[
            _make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
            final_summary,
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], terminal_event, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.INFORM_PLANNER_ERROR
    assert requests[0].target_node is nodes[1]


def test_router_prioritizes_bad_call_over_suboptimal() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            _make_summary(
                ToolErrorFlag.NONE,
                result=True,
                stage_success=StageSuccess.FINISH,
                stage_state=StageState.ACCEPTABLE,
            ),
        ],
    )
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FINISH_SUBOPTIMAL, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.BAD_CALL_FIX
    assert requests[0].target_node is nodes[0]


def test_router_prioritizes_explicit_recover_for_exceeded_with_planner_error() -> None:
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

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.RECOVER_PLANNER_ERROR
    assert requests[0].target_node is nodes[-1]


def test_router_allows_generated_terminal_node_when_more_than_one_step_remains() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False),
        ],
    )
    router = _build_router()

    nodes[0].mark_created_by_coaching("format_error:format_fix", "fixed_node")
    request = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})[0]
    assert request is not None

    nodes[-1].mark_created_by_coaching("bad_call:bad_call_fix", "fixed_node")
    allowed = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})
    assert len(allowed) == 1
    assert allowed[0].focus == RepairFocus.GENERIC_DIVERGENCE


def test_router_skips_generated_terminal_node_when_only_one_effective_step_remains() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
        ],
    )
    router = _build_router()

    nodes[-1].mark_created_by_coaching("bad_call:bad_call_fix", "fixed_node")
    blocked = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})
    assert blocked == []


def test_router_extracts_linked_previous_stage_steps_even_with_non_empty_instruction() -> None:
    _, second = _build_cross_stage_chain()
    router = CoachingRouter()
    router.set_descriptions(
        {
            "stages_description": [
                {
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": False,
                    "composite": [],
                    "instruction": "q0",
                    "goal_description": "goal-0",
                },
                {
                    "empty_instruction": False,
                    "linked_to_prev": True,
                    "text_only": False,
                    "composite": [],
                    "instruction": "q1",
                    "goal_description": "goal-1",
                },
            ]
        }
    )

    extracted_steps = router._extract_steps(second)
    requests = router.build_requests(second, CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert extracted_steps is not None
    assert [step.node.get_id() for step in extracted_steps] == [1, 2]
    assert [step.in_current_stage for step in extracted_steps] == [False, True]
    assert requests == []


def test_router_applies_trajectory_diagnostic_boundary_to_suffix() -> None:
    _, nodes = _build_agent_chain(
        actions=[
            {"name": "take"},
            {"name": "place"},
            {"name": "move"},
            {"name": "drop"},
        ],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False),
        ],
    )
    nodes[1].mark_trajectory_diagnostic_applied()
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.GENERIC_DIVERGENCE
    assert [step.in_current_stage for step in requests[0].steps] == [True, True, True, True]
    assert [step.diagnosable for step in requests[0].steps] == [False, False, True, True]
    assert requests[0].traj_id == [1, 2, 3, 4]


def test_router_skips_generic_divergence_when_only_terminal_step_remains_after_boundary() -> None:
    _, nodes = _build_agent_chain(
        actions=[
            {"name": "take"},
            {"name": "place"},
            {"name": "move"},
            {"name": "drop"},
        ],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False),
        ],
    )
    nodes[2].mark_trajectory_diagnostic_applied()
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert requests == []


def test_router_keeps_terminal_bad_call_fix_when_only_terminal_step_remains_after_boundary() -> None:
    _, nodes = _build_agent_chain(
        actions=[
            {"name": "take"},
            {"name": "place"},
            {"name": "move"},
            {"name": "drop"},
        ],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
        ],
    )
    nodes[2].mark_trajectory_diagnostic_applied()
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.BAD_CALL_FIX
    assert requests[0].target_node is nodes[-1]


def test_router_skips_diagnostic_when_current_stage_contains_faulty_node() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    nodes[0].mark_coaching_handled("failure:generic_divergence", True)
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert requests == []


def test_router_keeps_non_diagnostic_bad_call_after_earlier_faulty_node() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.BAD_CALL, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    nodes[0].mark_coaching_handled("failure:generic_divergence", True)
    router = _build_router()

    requests = router.build_requests(nodes[-1], CoachingTerminalEvent.FAILURE, status_dict={"error": "boom"})

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.BAD_CALL_FIX_WITH_RECOVERY
    assert requests[0].target_node is nodes[-1]


def test_complete_request_prunes_waiting_diagnostics_containing_fixed_node() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}, {"name": "drop"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    active_request = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.RECOVER_PLANNER_ERROR,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3],
    )
    waiting_diagnostic = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.GENERIC_DIVERGENCE,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3],
    )
    waiting_non_diagnostic = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 3],
    )
    coach.shared_state.add_novel_trajectory(waiting_diagnostic)
    coach.shared_state.add_novel_trajectory(waiting_non_diagnostic)

    outcome = coach._complete_request(
        active_request,
        fixed_node=nodes[1],
        main=None,
    )

    remaining = coach.shared_state.get_waiting_ids_view()
    answers = coach.shared_state.get_waiting_answer()

    assert outcome.waiting_before == 2
    assert outcome.pruned_waiting == 1
    assert outcome.traj_solved == 2
    assert remaining == [waiting_non_diagnostic]
    assert len(answers) == 1
    assert answers[0].traj_solved == 2


def test_complete_request_prunes_waiting_request_targeting_same_fixed_node() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}, {"name": "drop"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    active_request = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[1],
        focus=RepairFocus.BAD_CALL_FIX_WITH_RECOVERY,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3],
    )
    waiting_same_target = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 2, 3],
    )
    waiting_other_target = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 3],
    )
    coach.shared_state.add_novel_trajectory(waiting_same_target)
    coach.shared_state.add_novel_trajectory(waiting_other_target)

    outcome = coach._complete_request(
        active_request,
        fixed_node=nodes[1],
        main=None,
    )

    remaining = coach.shared_state.get_waiting_ids_view()
    answers = coach.shared_state.get_waiting_answer()

    assert outcome.waiting_before == 2
    assert outcome.pruned_waiting == 1
    assert outcome.traj_solved == 2
    assert remaining == [waiting_other_target]
    assert len(answers) == 1
    assert answers[0].traj_solved == 2


def test_complete_request_prunes_same_coaching_type_when_target_parent_matches() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}, {"name": "drop"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    active_request = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 2, 3],
    )

    _, other_nodes = _build_agent_chain(
        actions=[{"name": "scan"}],
        summaries=[_make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED)],
    )
    _shift_node_ids(other_nodes, 100)
    waiting_same_parent = _make_request(
        terminal_node=other_nodes[-1],
        target_node=other_nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 2, 101],
    )
    waiting_other_parent = _make_request(
        terminal_node=other_nodes[-1],
        target_node=other_nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 102],
    )
    coach.shared_state.add_novel_trajectory(waiting_same_parent)
    coach.shared_state.add_novel_trajectory(waiting_other_parent)

    outcome = coach._complete_request(
        active_request,
        fixed_node=nodes[-1],
        main=None,
    )

    remaining = coach.shared_state.get_waiting_ids_view()
    answers = coach.shared_state.get_waiting_answer()

    assert outcome.waiting_before == 2
    assert outcome.pruned_waiting == 1
    assert outcome.traj_solved == 2
    assert remaining == [waiting_other_parent]
    assert len(answers) == 1
    assert answers[0].traj_solved == 2


def test_complete_request_logs_prune_decisions_with_traj_ids() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}, {"name": "drop"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    active_request = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.RECOVER_PLANNER_ERROR,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3],
    )
    waiting_removed = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.GENERIC_DIVERGENCE,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3],
    )
    waiting_kept = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 3],
    )
    coach.shared_state.add_novel_trajectory(waiting_removed)
    coach.shared_state.add_novel_trajectory(waiting_kept)

    captured_messages: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_messages.append(record.getMessage())

    logger = logging.getLogger("COACHING.STATE")
    handler = _ListHandler(level=logging.INFO)
    previous_level = logger.level
    try:
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        coach._complete_request(
            active_request,
            fixed_node=nodes[1],
            main=None,
        )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)

    decision_messages = [
        message
        for message in captured_messages
        if message.startswith("Prune candidate")
    ]

    assert len(decision_messages) == 2
    assert any(
        "candidate_traj_id=[1, 2, 3]" in message
        and "keep=False" in message
        and "reason=trajectory_diagnostic_contains_fixed_node" in message
        for message in decision_messages
    )
    assert any(
        "candidate_traj_id=[1, 3]" in message
        and "keep=True" in message
        for message in decision_messages
    )


def test_shared_state_dispatches_fifo_requests_up_to_capacity() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}, {"name": "drop"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    first_terminal = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[0],
        focus=RepairFocus.BAD_CALL_FIX,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3],
    )
    second_same_terminal = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[1],
        focus=RepairFocus.GENERIC_DIVERGENCE,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3],
    )

    root_b, nodes_b = _build_agent_chain(
        actions=[{"name": "move"}],
        summaries=[_make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED)],
    )
    assert root_b is not None
    other_terminal = _make_request(
        terminal_node=nodes_b[-1],
        target_node=nodes_b[-1],
        focus=RepairFocus.GENERIC_DIVERGENCE,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1],
    )

    coach.shared_state.add_novel_trajectory(first_terminal)
    coach.shared_state.add_novel_trajectory(second_same_terminal)
    coach.shared_state.add_novel_trajectory(other_terminal)

    first_dispatched = coach.shared_state.take_next_request(2)
    second_dispatched = coach.shared_state.take_next_request(2)
    third_dispatched = coach.shared_state.take_next_request(2)

    assert first_dispatched is first_terminal
    assert second_dispatched is second_same_terminal
    assert third_dispatched is None
    assert coach.shared_state.get_waiting_ids_view() == [other_terminal]
    assert set(coach.shared_state.get_running_requests_view().keys()) == {
        first_terminal.request_id,
        second_same_terminal.request_id,
    }


def test_shared_state_skips_waiting_diagnostic_request_that_overlaps_running_one() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}, {"name": "drop"}, {"name": "scan"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    running_diagnostic = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.GENERIC_DIVERGENCE,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3, 4],
    )
    blocked_diagnostic = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[1],
        focus=RepairFocus.INJECTION_DIVERGENCE,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3, 4],
    )

    _, other_nodes = _build_agent_chain(
        actions=[{"name": "move"}, {"name": "drop"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    _shift_node_ids(other_nodes, 100)
    dispatchable_other = _make_request(
        terminal_node=other_nodes[-1],
        target_node=other_nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[101, 102],
    )

    coach.shared_state.add_novel_trajectory(running_diagnostic)
    coach.shared_state.add_novel_trajectory(blocked_diagnostic)
    coach.shared_state.add_novel_trajectory(dispatchable_other)

    first_running = coach.shared_state.take_next_request(2)
    second_running = coach.shared_state.take_next_request(2)

    assert first_running is running_diagnostic
    assert second_running is dispatchable_other
    assert coach.shared_state.get_waiting_ids_view() == [blocked_diagnostic]
    assert set(coach.shared_state.get_running_requests_view().keys()) == {
        running_diagnostic.request_id,
        dispatchable_other.request_id,
    }


def test_shared_state_blocks_same_coaching_type_on_same_target_until_running_finishes() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}, {"name": "drop"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    running_request = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 2, 3],
    )
    blocked_same_target = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 2, 3],
    )

    coach.shared_state.add_novel_trajectory(running_request)
    coach.shared_state.add_novel_trajectory(blocked_same_target)

    first_running = coach.shared_state.take_next_request(2)
    blocked_while_running = coach.shared_state.take_next_request(2)

    assert first_running is running_request
    assert blocked_while_running is None
    assert coach.shared_state.get_waiting_ids_view() == [blocked_same_target]

    coach.shared_state.discard_request(running_request)

    released_after_finish = coach.shared_state.take_next_request(2)

    assert released_after_finish is blocked_same_target


def test_shared_state_blocks_same_coaching_type_when_target_parent_matches() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    running_request = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[1],
        focus=RepairFocus.BAD_CALL_FIX,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2],
    )

    _, other_nodes = _build_agent_chain(
        actions=[{"name": "scan"}],
        summaries=[_make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED)],
    )
    _shift_node_ids(other_nodes, 100)
    blocked_same_parent = _make_request(
        terminal_node=other_nodes[-1],
        target_node=other_nodes[-1],
        focus=RepairFocus.BAD_CALL_FIX,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 101],
    )

    coach.shared_state.add_novel_trajectory(running_request)
    coach.shared_state.add_novel_trajectory(blocked_same_parent)

    first_running = coach.shared_state.take_next_request(2)
    blocked_while_running = coach.shared_state.take_next_request(2)

    assert first_running is running_request
    assert blocked_while_running is None
    assert coach.shared_state.get_waiting_ids_view() == [blocked_same_parent]


def test_coach_callback_failure_aborts_active_request() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(_ImmediateWorker()))  # type: ignore[arg-type]
    request = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[-1],
        focus=RepairFocus.GENERIC_DIVERGENCE,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2],
    )
    coach._set_request(request)
    coach.shared_state.running_requests[request.request_id] = request
    coach.shared_state.running_started_at[request.request_id] = 0.0

    def broken_callback(_: Future) -> None:
        raise RuntimeError("boom")

    coach._submit_payload(SimpleNamespace(), broken_callback)  # type: ignore[arg-type]

    answers = coach.shared_state.get_waiting_answer()

    assert not coach.shared_state.has_request(request.request_id)
    assert len(answers) == 1
    assert answers[0].fixed_node is nodes[-1]
    assert answers[0].traj_solved == 1


def test_complete_request_keeps_other_running_requests_alive() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}, {"name": "drop"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    coach = _TestCoach(SharedCoachingState(None))  # type: ignore[arg-type]
    winner = _make_request(
        terminal_node=nodes[-1],
        target_node=nodes[1],
        focus=RepairFocus.BAD_CALL_FIX_WITH_RECOVERY,
        terminal_event=CoachingTerminalEvent.FAILURE,
        traj_id=[1, 2, 3],
    )
    _, nodes_b = _build_agent_chain(
        actions=[{"name": "scan"}, {"name": "move"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE),
            _make_summary(ToolErrorFlag.NONE, result=False, stage_success=StageSuccess.FAILED),
        ],
    )
    losing_running = _make_request(
        terminal_node=nodes_b[-1],
        target_node=nodes_b[-1],
        focus=RepairFocus.MISSING_ACTION_FIX,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        traj_id=[1, 2],
    )

    coach.shared_state.add_novel_trajectory(winner)
    coach.shared_state.add_novel_trajectory(losing_running)

    first_running = coach.shared_state.take_next_request(2)
    second_running = coach.shared_state.take_next_request(2)

    assert first_running is winner
    assert second_running is losing_running

    winner_outcome = coach._complete_request(
        winner,
        fixed_node=nodes[1],
        main=None,
    )
    buffered_after_winner = coach.shared_state.get_waiting_answer()
    remaining_running = coach.shared_state.get_running_requests_view()

    other_outcome = coach._complete_request(
        losing_running,
        fixed_node=nodes_b[-1],
        main=None,
    )
    buffered_after_other = coach.shared_state.get_waiting_answer()

    assert winner_outcome.pruned_waiting == 0
    assert winner_outcome.traj_solved == 1
    assert len(buffered_after_winner) == 1
    assert buffered_after_winner[0].traj_solved == 1
    assert set(remaining_running.keys()) == {losing_running.request_id}

    assert other_outcome.pruned_waiting == 0
    assert other_outcome.traj_solved == 1
    assert len(buffered_after_other) == 1
    assert buffered_after_other[0].traj_solved == 1


# CoachingManager forwarding: enqueueing should preserve the number of produced
# requests once the router made its decision.

def test_coaching_manager_enqueues_missing_action_request() -> None:
    _, nodes = _build_agent_chain(
        actions=[{}],
        summaries=[_make_summary(ToolErrorFlag.NONE, result=True)],
    )
    manager = CoachingManager(None)  # type: ignore[arg-type]
    manager.set_descriptions(
        {
            "task_description": "goal",
            "stages_description": [
                {
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": False,
                    "composite": [],
                    "instruction": "constraint",
                    "goal_description": "goal",
                }
            ],
        },
        [{"name": "take"}],
    )
    manager.thread_running = True

    assert manager.enqueue_terminal_node(nodes[-1], CoachingTerminalEvent.NO_ACTION, status_dict=None) == 1


# Generic end-manager behavior: attach step summaries, classify terminal events
# and update coaching counters.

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


def test_generic_end_does_not_block_generated_terminal_node_before_router_policy() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[_make_summary(ToolErrorFlag.NONE)],
    )
    nodes[0].mark_created_by_coaching("bad_call:bad_call_fix", "fixed_node")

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
        error_flags=[ToolErrorFlag.NONE],
        stage_id=0,
        error_descriptions=["failure"],
        mess="boom",
    )
    status.stage_success = StageSuccess.FAILED
    status.stage_state = StageState.OPTIMAL

    manager.node_ended(nodes[0].get_id(), status)

    assert coaching_manager.events[0][1] == CoachingTerminalEvent.FAILURE


def test_generic_end_allows_diagnosed_node_that_was_not_generated_by_coaching() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[_make_summary(ToolErrorFlag.NONE)],
    )
    nodes[0].mark_coaching_handled("failure:generic_divergence", True)
    nodes[0].mark_trajectory_diagnostic_applied()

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
        error_flags=[ToolErrorFlag.NONE],
        stage_id=0,
        error_descriptions=["failure"],
        mess="boom",
    )
    status.stage_success = StageSuccess.FAILED
    status.stage_state = StageState.OPTIMAL

    manager.node_ended(nodes[0].get_id(), status)

    assert coaching_manager.events[0][1] == CoachingTerminalEvent.FAILURE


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


def test_generic_end_forces_exceeded_on_consecutive_planner_errors() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "take"}],
        summaries=[
            _make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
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
        error_flags=[ToolErrorFlag.PLANNER_ERROR],
        stage_id=0,
        error_descriptions=["planner error"],
        mess="boom",
    )
    status.stage_success = StageSuccess.FAILED
    status.stage_state = StageState.OPTIMAL

    manager.node_ended(nodes[-1].get_id(), status)

    assert coaching_manager.events[0][1] == CoachingTerminalEvent.EXCEEDED
    assert nodes[-1].step_summary is not None
    assert nodes[-1].step_summary.stage_state == StageState.EXCEEDED


def test_generic_end_skips_suboptimal_coaching_after_planner_error() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
            _make_summary(ToolErrorFlag.NONE),
        ],
    )
    nodes[0].mark_a_planning_error()
    coaching_manager = _FakeCoachingManager()
    graph_manager = _FakeGraphManager(nodes[-1], status_dict={"infos": "done", "previous_tool_call": {"name": "place"}})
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
        error_descriptions=["planner error"],
        mess="done",
    )
    status.stage_success = StageSuccess.FINISH
    status.stage_state = StageState.ACCEPTABLE

    manager.node_ended(nodes[-1].get_id(), status)

    assert coaching_manager.events == []
    assert nodes[-1].stage_end == 2
    assert counter_manager.added_finished[0][0].optimal is True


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
        (
            {},
            StageSuccess.ONGOING,
            StageState.EXCEEDED_OPTIMAL,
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
        CoachingTerminalEvent.NO_ACTION,
    ]
