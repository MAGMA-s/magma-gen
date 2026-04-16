# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from magma_core.base.data_structures import (
    Situation,
    ToolErrorFlag,
    StageState,
    StageSuccess,
    UserInstruction,
)
from magma_gen.data_generator.coaching.coach_structure import (
    CoachingTerminalEvent,
    RepairFocus,
    StepStatusSummary,
)
from magma_gen.data_generator.coaching.debug import (
    CoachingDebugCase,
    CoachingDebugRunner,
    DebugNodeCoachingState,
)
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode, CompleteSituationNode


def _make_situation(query: str) -> Situation:
    return Situation(
        memory=[f"memory::{query}"],
        preserved_memory_indices=[],
        attributes={},
        instruction=UserInstruction(query),
        flag_answer_to_user=False,
        user_scenario="none",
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


def _make_case(
    *,
    terminal_node: AgentNode,
    terminal_event: CoachingTerminalEvent,
    initial_node_coaching: list[DebugNodeCoachingState],
) -> CoachingDebugCase:
    return CoachingDebugCase(
        descriptions={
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
        tools=[],
        terminal_node=terminal_node,
        terminal_event=terminal_event,
        status_dict={"error": "boom", "previous_tool_call": {"name": "take"}},
        initial_node_coaching=initial_node_coaching,
    )


def _build_runner() -> CoachingDebugRunner:
    return CoachingDebugRunner(None)  # type: ignore[arg-type]


def test_debug_auto_marks_handled_trajectory_diagnostic_boundary() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE, result=True),
            _make_summary(ToolErrorFlag.NONE, result=True, stage_success=StageSuccess.FAILED),
        ],
    )
    case = _make_case(
        terminal_node=nodes[-1],
        terminal_event=CoachingTerminalEvent.FAILURE,
        initial_node_coaching=[
            DebugNodeCoachingState(
                node_id=nodes[0].get_id(),
                diagnostic_types=["failure:generic_divergence"],
                diagnosed_as_faulty=True,
            )
        ],
    )
    runner = _build_runner()

    runner._apply_initial_node_coaching(case)

    assert nodes[0].is_faulty() is True
    assert nodes[0].has_trajectory_diagnostic_applied() is True
    assert runner.build_requests(case) == []


def test_debug_auto_marks_created_fixed_node_from_diagnostic_as_boundary() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE, result=True),
            _make_summary(ToolErrorFlag.NONE, result=True, stage_success=StageSuccess.FAILED),
        ],
    )
    case = _make_case(
        terminal_node=nodes[-1],
        terminal_event=CoachingTerminalEvent.FAILURE,
        initial_node_coaching=[
            DebugNodeCoachingState(
                node_id=nodes[0].get_id(),
                created_by_coaching="failure:generic_divergence",
                created_node_role="fixed_node",
            )
        ],
    )
    runner = _build_runner()

    runner._apply_initial_node_coaching(case)

    assert nodes[0].is_generated_by_coaching() is True
    assert nodes[0].get_coaching_info().coaching_role == "fixed_node"
    assert nodes[0].has_trajectory_diagnostic_applied() is True
    assert runner.build_requests(case) == []


def test_debug_keeps_created_recovery_node_without_diagnostic_boundary() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "fetch_objects_state"}, {}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE, result=True),
            _make_summary(ToolErrorFlag.NONE, result=True),
        ],
    )
    case = _make_case(
        terminal_node=nodes[-1],
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        initial_node_coaching=[
            DebugNodeCoachingState(
                node_id=nodes[0].get_id(),
                created_by_coaching="failure:recover_planner_error",
                created_node_role="recovery_node",
            )
        ],
    )
    runner = _build_runner()

    runner._apply_initial_node_coaching(case)
    requests = runner.build_requests(case)

    assert nodes[0].is_generated_by_coaching() is True
    assert nodes[0].has_trajectory_diagnostic_applied() is False
    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.MISSING_ACTION_FIX
    assert requests[0].traj_id == [1, 2]


def test_debug_allows_explicit_override_of_created_fixed_boundary() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE, result=True),
            _make_summary(ToolErrorFlag.NONE, result=True, stage_success=StageSuccess.FAILED),
        ],
    )
    case = _make_case(
        terminal_node=nodes[-1],
        terminal_event=CoachingTerminalEvent.FAILURE,
        initial_node_coaching=[
            DebugNodeCoachingState(
                node_id=nodes[0].get_id(),
                created_by_coaching="failure:generic_divergence",
                created_node_role="fixed_node",
                trajectory_diagnostic_applied=False,
            )
        ],
    )
    runner = _build_runner()

    runner._apply_initial_node_coaching(case)
    requests = runner.build_requests(case)

    assert nodes[0].has_trajectory_diagnostic_applied() is False
    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.GENERIC_DIVERGENCE
    assert requests[0].traj_id == [1, 2]


def test_debug_captures_router_logs_when_no_request_is_produced() -> None:
    _, nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.NONE, result=True),
            _make_summary(ToolErrorFlag.NONE, result=True, stage_success=StageSuccess.FAILED),
        ],
    )
    case = _make_case(
        terminal_node=nodes[-1],
        terminal_event=CoachingTerminalEvent.FAILURE,
        initial_node_coaching=[
            DebugNodeCoachingState(
                node_id=nodes[0].get_id(),
                created_by_coaching="failure:generic_divergence",
                created_node_role="fixed_node",
            )
        ],
    )
    runner = _build_runner()

    requests = runner.build_requests(case)
    logs = runner.get_last_build_logs()

    assert requests == []
    assert any(entry.logger_name == "COACHING.ROUTER" for entry in logs)
    assert any(
        "previous trajectory diagnostic already consumed the prefix" in entry.message
        for entry in logs
    )
