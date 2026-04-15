# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

"""
Coverage map for this file:

- End-to-end coach execution with a fake LLM client.
- Payload chaining inside each coach (diagnostic -> fix / recovery).
- The FixedAnswer objects emitted by the coaching layer.

These tests intentionally stop before graph reinjection. Structural insertion
into the single-agent graph is covered by ``test_format_coaching.py`` and
router/focus selection is covered by
``test_coaching_router_and_end_manager.py``.
"""

import json
import time

import pytest

from magma_core._clients import LLMClientBase
from magma_core.base.data_structures import (
    Situation,
    StageState,
    StageSuccess,
    ToolErrorFlag,
    UserInstruction,
)
from magma_core.configs import BackendConfig
from magma_gen.data_generator.coaching.coach_structure import CoachingTerminalEvent
from magma_gen.data_generator.coaching.debug import (
    CoachingDebugCase,
    CoachingDebugRunner,
    TracingLMWorker,
)
from magma_gen.data_generator.data_graph import StepStatusSummary
from magma_gen.data_generator.data_graph.single_agent_node import (
    AgentNode,
    CompleteSituationNode,
)


def _make_situation(query: str) -> Situation:
    return Situation(
        memory=[f"memory::{query}"],
        preserved_memory_indices=[],
        attributes={"room": "kitchen"},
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


def _base_descriptions():
    return {
        "task_description": "Complete the task safely.",
        "stages_description": [
            {
                "goal_description": "Take the cube without invalid tool calls.",
                "instruction": "Take the cube.",
                "empty_instruction": False,
                "linked_to_prev": False,
                "text_only": False,
                "composite": [],
            }
        ],
    }


def _base_tools():
    return [
        {"name": "take", "description": "Take an object."},
        {"name": "place", "description": "Place the held object."},
    ]


class _FakeClient(LLMClientBase):
    def __init__(self, responses, *, delay_s: float = 0.0):
        super().__init__(
            BackendConfig(
                type="ollama",
                endpoint="http://unused",
                default_model="debug-model",
                headers={},
            )
        )
        self.responses = list(responses)
        self.delay_s = delay_s

    def send_prompt(self, model, prompt, max_tokens):
        return "ok"

    def send_messages(self, model, messages, max_tokens, keep_messages=False):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if len(self.responses) == 0:
            raise RuntimeError("No fake response configured")
        return {
            "role": "assistant",
            "content": self.responses.pop(0),
        }


def _build_format_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    bad_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I should take it.",
        say="Trying to take it.",
        action="bad-action",
    )
    root.add_child(bad_node)
    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=bad_node,
        terminal_event=None,
        format_entrypoint=True,
    )


def _build_failure_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="Look at the cube.",
        say="I will inspect it first.",
        action={"name": "place", "arguments": {"target": "table"}},
    )
    first_node.set_step_summary(_make_summary(ToolErrorFlag.NONE))
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation("Now take the cube."),
        parent=first_node,
        reset_step=False,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="Take the cube now.",
        say="Trying to take it.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    second_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.BAD_CALL,
            result=False,
            stage_success=StageSuccess.FAILED,
        )
    )
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The tool call was invalid.",
            "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
        },
    )


def _build_bad_call_recovery_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="Try the first call.",
        say="First bad call.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    first_node.set_step_summary(_make_summary(ToolErrorFlag.BAD_CALL, result=False))
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation("Try again."),
        parent=first_node,
        reset_step=False,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="Retry the same call.",
        say="Second bad call.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    second_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.BAD_CALL,
            result=False,
            stage_success=StageSuccess.FAILED,
        )
    )
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The trajectory failed after repeated invalid tool calls.",
            "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
        },
    )


def _build_linked_bad_call_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="Move toward the cube.",
        say="I will move it.",
        action={"name": "place", "arguments": {"target": "tray"}},
    )
    first_node.set_step_summary(_make_summary(ToolErrorFlag.NONE, result=True))
    first_node.mark_as_optimal()
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation("Now put it in the box."),
        parent=first_node,
        reset_step=True,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=1,
        id=2,
        think="I should place it now.",
        say="Placing it.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    second_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.BAD_CALL,
            result=False,
            stage_success=StageSuccess.FAILED,
        )
    )
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions={
            "task_description": "Complete the task safely.",
            "stages_description": [
                {
                    "goal_description": "Move the cube near the box.",
                    "instruction": "Take the cube.",
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": False,
                    "composite": [],
                },
                {
                    "goal_description": "Finish placing the cube in the box.",
                    "instruction": "Now put it in the box.",
                    "empty_instruction": False,
                    "linked_to_prev": True,
                    "text_only": False,
                    "composite": [],
                },
            ],
        },
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The tool call was invalid.",
            "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
        },
    )


def _build_generic_failure_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Clean the cubes."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I will take a cube first.",
        say="Taking the blue cube.",
        action={"name": "take", "arguments": {"target": "blue_cube"}},
    )
    first_node.set_step_summary(_make_summary(ToolErrorFlag.NONE))
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation("The blue cube is now in hand."),
        parent=first_node,
        reset_step=False,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="Now place it in the red box.",
        say="Placing the held cube in the red box.",
        action={"name": "place", "arguments": {"target": "red_box"}},
    )
    second_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        )
    )
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The wrong cube was placed in the red box.",
            "previous_tool_call": {"name": "place", "arguments": {"target": "red_box"}},
        },
    )


def _build_suboptimal_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Clean the cubes."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I will inspect the workspace first.",
        say="Looking around first.",
        action={"name": "place", "arguments": {"target": "table"}},
    )
    first_node.set_step_summary(_make_summary(ToolErrorFlag.NONE, result=True))
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation("The cube is still on the table."),
        parent=first_node,
        reset_step=False,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="Now take the cube.",
        say="Taking the cube.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    second_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FINISH,
            stage_state=StageState.ACCEPTABLE,
        )
    )
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.FINISH_SUBOPTIMAL,
    )


def _build_text_only_failure_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Answer the user directly."))
    node = AgentNode(
        parent=root,
        stage_id=1,
        id=1,
        think="I should answer with the remembered tone.",
        say="Vous pouvez le ranger sur l'etagere.",
        action={},
    )
    node.set_step_summary(
        _make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        )
    )
    root.add_child(node)

    return CoachingDebugCase(
        descriptions={
            "task_description": "Complete the task safely.",
            "stages_description": [
                {
                    "goal_description": "Remember the speaking constraint.",
                    "instruction": "Always answer using tutoiement.",
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": True,
                    "has_constraints": True,
                    "composite": [],
                },
                {
                    "goal_description": "Answer the user directly.",
                    "instruction": "Answer the user directly.",
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": True,
                    "composite": [],
                },
            ],
        },
        tools=_base_tools(),
        terminal_node=node,
        terminal_event=CoachingTerminalEvent.FAILURE,
    )


def _build_recovery_failure_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I should take the cube.",
        say="Taking it now.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    first_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.PLANNER_ERROR,
            result=False,
        )
    )
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation(json.dumps({
            "error": "take fails : The planner could not compute a valid trajectory.",
            "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
        })),
        parent=first_node,
        reset_step=False,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="I will try something else.",
        say="Trying a different move.",
        action={"name": "place", "arguments": {"target": "tray"}},
    )
    second_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        )
    )
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The full trajectory still failed.",
            "previous_tool_call": {"name": "place", "arguments": {"target": "tray"}},
        },
        error_descriptions=["The motion planner failed to compute a path."],
    )


def _build_recovery_no_action_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I should take the cube.",
        say="Taking it now.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    first_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.PLANNER_ERROR,
            result=False,
        )
    )
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation(json.dumps({
            "error": "take fails : The planner could not compute a valid trajectory.",
            "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
        })),
        parent=first_node,
        reset_step=False,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="I cannot proceed.",
        say="I could not take the cube.",
        action={},
    )
    second_node.set_step_summary(_make_summary(ToolErrorFlag.NONE, result=True))
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        error_descriptions=["The motion planner failed to compute a path."],
    )


def _build_recovery_inform_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I should take the cube.",
        say="Taking it now.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    first_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.PLANNER_ERROR,
            result=False,
        )
    )
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation(json.dumps({
            "error": "take fails : The planner could not compute a valid trajectory.",
            "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
        })),
        parent=first_node,
        reset_step=False,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="I will retry the same action.",
        say="Trying to take it again.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    second_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.PLANNER_ERROR,
            result=False,
            stage_success=StageSuccess.FAILED,
        )
    )
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The second retry also failed.",
            "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
        },
        error_descriptions=["The motion planner failed twice in a row."],
    )


def _build_missing_action_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I should wait.",
        say="I am checking first.",
        action={},
    )
    node.set_step_summary(_make_summary(ToolErrorFlag.NONE, result=True))
    root.add_child(node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=node,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
    )


def _build_linked_missing_action_case() -> CoachingDebugCase:
    root = CompleteSituationNode(_make_situation("Take the cube."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I should take it first.",
        say="I am taking the cube.",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    first_node.set_step_summary(_make_summary(ToolErrorFlag.NONE, result=True))
    root.add_child(first_node)

    second_situation = CompleteSituationNode(
        _make_situation("Now put it in the box."),
        parent=first_node,
        reset_step=False,
    )
    first_node.add_child(second_situation)

    second_node = AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="I have already done enough.",
        say="I have taken the cube.",
        action={},
    )
    second_node.set_step_summary(_make_summary(ToolErrorFlag.NONE, result=True))
    second_situation.add_child(second_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
    )


# End-to-end coach execution: payload chains, selected fixed node and
# FixedAnswer content.

def test_debug_runner_executes_format_case_and_collects_trace() -> None:
    client = _FakeClient(['{"think":"new-think","say":"new-say","action":{}}'])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("format_case", _build_format_case(), timeout_s=1.0)

    assert len(result.requests) == 1
    assert result.selected_request.terminal_event == CoachingTerminalEvent.FORMAT_ERROR
    assert [trace.payload_class for trace in result.traces] == ["FormatFixPayload"]
    assert result.fixed_answers[0].main is not None
    assert result.fixed_answers[0].main.answer == {
        "think": "new-think",
        "say": "new-say",
        "action": {},
    }
    assert result.fixed_answers[0].coaching_type == "format_error:format_fix"
    assert result.fixed_answers[0].applies_trajectory_diagnostic is False


def test_debug_runner_executes_failure_case_with_fix_and_recovery_payloads() -> None:
    client = _FakeClient([
        '{"error_step": 1, "error_description": "The call uses bad arguments."}',
        '{"think":"fixed-think","say":"fixed-say","action":{}}',
        '{"think":"recover-think","say":"recover-say","action":{}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("failure_case", _build_failure_case(), timeout_s=1.0)

    assert [trace.payload_class for trace in result.traces] == [
        "BadCallDiagnosticPayload",
        "BadCallFixPayload",
        "BadCallRecoveryPayload",
    ]
    assert result.fixed_answers[0].main is not None
    assert result.fixed_answers[0].main.answer == {
        "think": "fixed-think",
        "say": "fixed-say",
        "action": {},
    }
    assert result.fixed_answers[0].fixed_node.get_id() == 2
    assert result.fixed_answers[0].extras[0].answer == {
        "think": "recover-think",
        "say": "recover-say",
        "action": {},
    }
    assert result.fixed_answers[0].extras[0].anchor.value == "recovery_node"
    assert result.fixed_answers[0].extras[0].send_to_execution is True
    assert result.fixed_answers[0].extras[0].status_dict == {
        "error": "The tool call was invalid.",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }
    assert result.fixed_answers[0].coaching_type == "failure:bad_call_fix_with_recovery"
    assert result.fixed_answers[0].applies_trajectory_diagnostic is False


def test_debug_runner_failure_diagnostic_trace_includes_queries() -> None:
    client = _FakeClient([
        '{"error_step": 1, "error_description": "The wrong cube was selected."}',
        '{"think":"fixed-think","say":"fixed-say","action":{}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("generic_failure_case", _build_generic_failure_case(), timeout_s=1.0)

    assert [trace.payload_class for trace in result.traces] == [
        "FailureDiagnosticPayload",
        "FailureFixPayload",
    ]
    trajectory = result.traces[0].payload_dict["trajectory"]
    assert "QUERY 1: Clean the cubes." in trajectory
    assert "ACTION 1: {'name': 'take', 'arguments': {'target': 'blue_cube'}}" in trajectory
    assert "QUERY 2: The blue cube is now in hand." in trajectory
    assert "ACTION 2: {'name': 'place', 'arguments': {'target': 'red_box'}}" in trajectory
    assert result.fixed_answers[0].fixed_node.get_id() == 1


def test_debug_runner_suboptimal_diagnostic_reinjects_selected_step() -> None:
    client = _FakeClient([
        '{"error_step": 1}',
        'CORRECTED_ANSWER {"think":"fixed-think","say":"fixed-say","action":{"name":"take","arguments":{"target":"cube"}}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("suboptimal_case", _build_suboptimal_case(), timeout_s=1.0)

    assert result.selected_request.focus.value == "generic_divergence"
    assert [trace.payload_class for trace in result.traces] == [
        "SubOptimalDiagnosticPayload",
        "SubOptimalFixPayload",
    ]
    assert result.fixed_answers[0].fixed_node.get_id() == 1
    assert result.fixed_answers[0].main is not None
    assert result.fixed_answers[0].main.answer == {
        "think": "fixed-think",
        "say": "fixed-say",
        "action": {"name": "take", "arguments": {"target": "cube"}},
    }
    assert result.fixed_answers[0].coaching_type == "finish_suboptimal:generic_divergence"
    assert result.fixed_answers[0].applies_trajectory_diagnostic is True


def test_debug_runner_text_only_failure_uses_text_constraints_as_memory_for_single_agent() -> None:
    client = _FakeClient(['{"think":"fixed-think","say":"Tu peux le ranger sur l etagere."}'])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("text_only_failure_case", _build_text_only_failure_case(), timeout_s=1.0)

    assert [trace.payload_class for trace in result.traces] == [
        "FailureTextOnlyFixPayload",
    ]
    memory = result.traces[0].payload_dict["memory"]
    assert "- Always answer using tutoiement.\n" == memory
    assert "memory::Answer the user directly." not in memory


def test_debug_runner_executes_explicit_recovery_case() -> None:
    client = _FakeClient([
        '{"think":"fixed-think","say":"I am trying to take the cube again.","action":{"name":"take","arguments":{"target":"cube"}}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("recovery_failure_case", _build_recovery_failure_case(), timeout_s=1.0)

    assert result.selected_request.focus.value == "recover_planner_error"
    assert result.selected_request.target_node.get_id() == 1
    assert [trace.payload_class for trace in result.traces] == ["PlannerRecoveryPayload"]
    assert result.traces[0].payload_dict["tool_call"]["name"] == "take"
    assert result.fixed_answers[0].main is not None
    assert result.fixed_answers[0].main.answer == {
        "think": "fixed-think",
        "say": "I am trying to take the cube again.",
        "action": {"name": "take", "arguments": {"target": "cube"}},
    }
    assert result.fixed_answers[0].fixed_node.get_id() == 1
    assert result.fixed_answers[0].main.anchor.value == "recovery_node"
    assert result.fixed_answers[0].main.send_to_execution is True
    assert result.fixed_answers[0].main.status_dict == {
        "error": "take fails : The planner could not compute a valid trajectory.",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }


def test_debug_runner_prioritizes_recovery_over_missing_action_after_planner_error() -> None:
    client = _FakeClient([
        '{"think":"fixed-think","say":"I am trying to take the cube again.","action":{"name":"take","arguments":{"target":"cube"}}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("recovery_no_action_case", _build_recovery_no_action_case(), timeout_s=1.0)

    assert result.selected_request.terminal_event == CoachingTerminalEvent.NO_ACTION
    assert result.selected_request.focus.value == "recover_planner_error"
    assert result.selected_request.target_node.get_id() == 1
    assert [trace.payload_class for trace in result.traces] == ["PlannerRecoveryPayload"]
    assert result.fixed_answers[0].main is not None
    assert result.fixed_answers[0].main.answer == {
        "think": "fixed-think",
        "say": "I am trying to take the cube again.",
        "action": {"name": "take", "arguments": {"target": "cube"}},
    }
    assert result.fixed_answers[0].fixed_node.get_id() == 1


def test_debug_runner_executes_inform_planner_error_case() -> None:
    client = _FakeClient([
        '{"think":"inform-think","say":"I cannot continue because taking the cube failed again."}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("recovery_inform_case", _build_recovery_inform_case(), timeout_s=1.0)

    assert result.selected_request.focus.value == "inform_planner_error"
    assert result.selected_request.target_node.get_id() == 2
    assert [trace.payload_class for trace in result.traces] == ["InformUserPayload"]
    assert result.fixed_answers[0].main is not None
    assert result.fixed_answers[0].main.answer == {
        "think": "inform-think",
        "say": "I cannot continue because taking the cube failed again.",
        "action": {},
    }
    assert result.fixed_answers[0].fixed_node.get_id() == 2
    assert result.fixed_answers[0].main.anchor.value == "recovery_node"
    assert result.fixed_answers[0].main.send_to_execution is False
    assert result.fixed_answers[0].main.status_dict == {
        "error": "The second retry also failed.",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }


def test_debug_runner_executes_missing_action_case() -> None:
    client = _FakeClient([
        "APPLICABLE CONSTRAINTS:\n- an action is required\nMISSING ACTION ANALYSIS:\n- the answer should not stop here\nEXPECTED TOOL INTENT:\n- tool: take\nNOTES FOR FINAL ANSWER:\n- keep it direct",
        '{"think":"fixed-think","say":"I am taking the cube now.","action":{"name":"take","arguments":{"target":"cube"}}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("missing_action_case", _build_missing_action_case(), timeout_s=1.0)

    assert result.selected_request.focus.value == "missing_action_fix"
    assert [trace.payload_class for trace in result.traces] == [
        "MissingActionDiagnosticPayload",
        "MissingActionFixPayload",
    ]
    assert result.fixed_answers[0].main is not None
    assert result.fixed_answers[0].main.answer == {
        "think": "fixed-think",
        "say": "I am taking the cube now.",
        "action": {"name": "take", "arguments": {"target": "cube"}},
    }
    assert result.fixed_answers[0].fixed_node.get_id() == 1


def test_debug_runner_missing_action_diagnostic_uses_stage_history_and_description() -> None:
    client = _FakeClient([
        "APPLICABLE CONSTRAINTS:\n- the object is already in hand\nMISSING ACTION ANALYSIS:\n- placing is still required\nEXPECTED TOOL INTENT:\n- tool: place\nNOTES FOR FINAL ANSWER:\n- continue the task",
        '{"think":"fixed-think","say":"I am placing the cube in the box.","action":{"name":"place","arguments":{"target":"box"}}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("linked_missing_action_case", _build_linked_missing_action_case(), timeout_s=1.0)

    payload_dict = result.traces[0].payload_dict
    assert payload_dict["description"] == "Take the cube without invalid tool calls."
    interaction_history = payload_dict["interaction_history"]
    assert "USER 1: Take the cube." in interaction_history
    assert "ROBOT 1 ACTION: {'name': 'take', 'arguments': {'target': 'cube'}}" in interaction_history
    assert "USER 2: Now put it in the box." in interaction_history
    assert "ROBOT 2 SAY: I have taken the cube." not in interaction_history
    assert result.fixed_answers[0].fixed_node.get_id() == 2


def test_debug_runner_executes_bad_call_fix_with_recovery_case() -> None:
    client = _FakeClient([
        "APPLICABLE CONSTRAINTS:\n- use the take tool\nERROR IN REJECTED ANSWER:\n- invalid arguments\nREQUIRED CORRECTION:\n- retry with the same tool and valid arguments\nEXPECTED TOOL INTENT:\n- tool: take\nNOTES FOR FINAL ANSWER:\n- none",
        '{"think":"fixed-think","say":"fixed-say","action":{"name":"take","arguments":{"target":"cube"}}}',
        '{"think":"recover-think","say":"recover-say","action":{"name":"take","arguments":{"target":"cube"}}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("bad_call_recovery_case", _build_bad_call_recovery_case(), timeout_s=1.0)

    assert len(result.requests) == 1
    assert [trace.payload_class for trace in result.traces] == [
        "BadCallDiagnosticPayload",
        "BadCallFixPayload",
        "BadCallRecoveryPayload",
    ]
    assert result.fixed_answers[0].main is not None
    assert result.fixed_answers[0].main.answer == {
        "think": "fixed-think",
        "say": "fixed-say",
        "action": {"name": "take", "arguments": {"target": "cube"}},
    }
    assert result.fixed_answers[0].fixed_node.get_id() == 1
    assert result.fixed_answers[0].extras[0].answer == {
        "think": "recover-think",
        "say": "recover-say",
        "action": {"name": "take", "arguments": {"target": "cube"}},
    }
    assert result.fixed_answers[0].extras[0].anchor.value == "recovery_node"
    assert result.fixed_answers[0].extras[0].send_to_execution is True


def test_debug_runner_bad_call_diagnostic_uses_full_linked_history() -> None:
    client = _FakeClient([
        "APPLICABLE CONSTRAINTS:\n- use the place tool\nERROR IN REJECTED ANSWER:\n- invalid tool\nREQUIRED CORRECTION:\n- place the cube in the box\nEXPECTED TOOL INTENT:\n- tool: place\nNOTES FOR FINAL ANSWER:\n- none",
        '{"think":"fixed-think","say":"fixed-say","action":{"name":"place","arguments":{"target":"box"}}}',
        '{"think":"recover-think","say":"recover-say","action":{"name":"place","arguments":{"target":"box"}}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("linked_bad_call_case", _build_linked_bad_call_case(), timeout_s=1.0)

    interaction_history = result.traces[0].payload_dict["interaction_history"]
    assert "USER 1: Take the cube." in interaction_history
    assert "ROBOT 1 ACTION: {'name': 'place', 'arguments': {'target': 'tray'}}" in interaction_history
    assert "USER 2: Now put it in the box." in interaction_history
    assert "ROBOT 2 ACTION: {'name': 'take', 'arguments': {'target': 'cube'}}" not in interaction_history


def test_debug_runner_bad_call_diagnostic_stops_at_target_bad_call() -> None:
    client = _FakeClient([
        "APPLICABLE CONSTRAINTS:\n- use the take tool\nERROR IN REJECTED ANSWER:\n- repeated invalid call\nREQUIRED CORRECTION:\n- fix the first call before retrying\nEXPECTED TOOL INTENT:\n- tool: take\nNOTES FOR FINAL ANSWER:\n- none",
        '{"think":"fixed-think","say":"fixed-say","action":{"name":"take","arguments":{"target":"cube"}}}',
        '{"think":"recover-think","say":"recover-say","action":{"name":"take","arguments":{"target":"cube"}}}',
    ])
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    result = runner.run_case("bad_call_recovery_case", _build_bad_call_recovery_case(), timeout_s=1.0)

    assert result.selected_request.target_node.get_id() == 1
    interaction_history = result.traces[0].payload_dict["interaction_history"]
    assert "USER 1: Take the cube." in interaction_history
    assert "ROBOT 1 ACTION: {'name': 'take', 'arguments': {'target': 'cube'}}" not in interaction_history
    assert "USER 2: Try again." not in interaction_history
    assert "ROBOT 2 ACTION: {'name': 'take', 'arguments': {'target': 'cube'}}" not in interaction_history


# Debug runner utility behavior, independent from any specific coach branch.

def test_debug_runner_raises_timeout_clearly() -> None:
    client = _FakeClient(['{"think":"late","say":"late","action":{}}'], delay_s=0.1)
    runner = CoachingDebugRunner(TracingLMWorker(client=client), poll_interval_s=0.01)

    with pytest.raises(TimeoutError, match="Timed out"):
        runner.run_case("format_timeout_case", _build_format_case(), timeout_s=0.01)
