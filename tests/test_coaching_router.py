# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from magma_core.base.data_structures import (
    Situation,
    StageState,
    StageSuccess,
    ToolErrorFlag,
    UserInstruction,
)
from magma_gen.data_generator.coaching.coach_structure import (
    CoachingTerminalEvent,
    RepairFocus,
    StepStatusSummary,
)
from magma_gen.data_generator.coaching.router import CoachingRouter
from magma_gen.data_generator.data_graph.single_agent_node import (
    AgentNode,
    CompleteSituationNode,
)


def _make_situation(query: str) -> Situation:
    return Situation(
        memory=[f"memory::{query}"],
        preserved_memory_indices=[],
        attributes={},
        instruction=UserInstruction(query),
        flag_answer_to_user=False,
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

    return nodes


def _build_router(*, text_only: bool = False, allow_tools_before_answer: bool = False) -> CoachingRouter:
    router = CoachingRouter()
    router.set_descriptions(
        {
            "stages_description": [
                {
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": text_only,
                    "allow_tools_before_answer": allow_tools_before_answer,
                    "composite": [],
                    "instruction": "instruction",
                    "goal_description": "goal",
                }
            ]
        }
    )
    return router


def test_router_queues_bad_call_recovery_for_failed_tool_chain() -> None:
    nodes = _build_agent_chain(
        actions=[{"name": "take"}, {"name": "place"}],
        summaries=[
            _make_summary(ToolErrorFlag.BAD_CALL, result=False),
            _make_summary(
                ToolErrorFlag.NONE,
                result=False,
                stage_success=StageSuccess.FAILED,
            ),
        ],
    )

    requests = _build_router().build_requests(
        nodes[-1],
        CoachingTerminalEvent.FAILURE,
        status_dict={"error": "failed"},
    )

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.BAD_CALL_FIX_WITH_RECOVERY
    assert requests[0].target_node is nodes[0]
    assert requests[0].traj_id == [1, 2]


def test_router_routes_planner_errors_to_recovery() -> None:
    nodes = _build_agent_chain(
        actions=[{"name": "take"}],
        summaries=[
            _make_summary(
                ToolErrorFlag.PLANNER_ERROR,
                result=False,
                stage_success=StageSuccess.FAILED,
            )
        ],
    )

    requests = _build_router().build_requests(
        nodes[-1],
        CoachingTerminalEvent.FAILURE,
        status_dict={"error": "planner failed"},
    )

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.RECOVER_PLANNER_ERROR
    assert requests[0].target_node is nodes[0]


def test_router_routes_text_only_failure_to_text_rewrite() -> None:
    nodes = _build_agent_chain(
        actions=[{}],
        summaries=[
            _make_summary(
                ToolErrorFlag.BAD_CALL,
                result=False,
                stage_success=StageSuccess.FAILED,
            )
        ],
    )

    requests = _build_router(text_only=True).build_requests(
        nodes[-1],
        CoachingTerminalEvent.FAILURE,
        status_dict={"error": "bad answer"},
    )

    assert len(requests) == 1
    assert requests[0].focus == RepairFocus.TEXT_ONLY_REWRITE
    assert requests[0].target_node is nodes[0]


def test_router_skips_unsupported_multi_tool_trajectory() -> None:
    nodes = _build_agent_chain(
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

    requests = _build_router().build_requests(
        nodes[-1],
        CoachingTerminalEvent.FAILURE,
        status_dict={"error": "failed"},
    )

    assert requests == []
