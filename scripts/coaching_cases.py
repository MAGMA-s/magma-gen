# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple, Union

from magma_core.base.data_structures import (
    Situation,
    StageState,
    StageSuccess,
    StatusReturn,
    ToolErrorFlag,
    UserInstruction,
)
from magma_gen.data_generator.coaching.coach_structure import CoachingTerminalEvent
from magma_gen.data_generator.coaching.debug import CoachingDebugCase, DebugNodeCoachingState
from magma_gen.data_generator.data_graph import StepStatusSummary
from magma_gen.data_generator.data_graph.single_agent_node import (
    AgentNode,
    CompleteSituationNode,
)

# -----------------------------------------------------------------------------
# HOW TO EDIT THIS FILE
# -----------------------------------------------------------------------------
# This file is intentionally "code-first": the easiest way to debug a routing
# or coaching case is to directly edit one of the case builders below.
#
# In practice, the main things you will usually modify are:
# 1. `_base_descriptions()`
#    Change the stage/task text seen by the coach.
# 2. `_base_tools()`
#    Change the tool schema exposed to the coach.
# 3. `_make_situation(...)`
#    Change memory / attributes / user instruction for a given step.
# 4. `_append_step(...)`
#    Change the actual model answer for a step:
#    - `think`
#    - `say`
#    - `action`
#    - `summary` (this is what the router reads)
# 5. The final `CoachingDebugCase(...)`
#    Change `terminal_event`, `status_dict`, `error_descriptions`, or choose
#    which node is the terminal node sent to the router.
#
# Important: the debug runner uses the real router:
# - normal cases -> `router.build_requests(...)`
# - format cases -> `router.build_format_requests(...)`
# So if you edit the summaries/events here, you are really testing the current
# routing logic of magma_gen, not a separate fake path.


InstructionSeed = Union[str, Dict[str, Any]]


def _make_situation(query: InstructionSeed) -> Situation:
    instruction = UserInstruction(query) if isinstance(query, str) else StatusReturn(query)
    return Situation(
        memory=[],
        preserved_memory_indices=[],
        attributes={"objects": "[red_cube,blue_cube]"},
        instruction=instruction,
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


def _base_descriptions(error_list : list[str] = []) -> Dict:
    t_d = ""
    if error_list:
        t_d = "Active Errors :\n" + '\n-'.join(error_list) + "\n"
    return {
        "task_description": "Help the robot complete the user task safely and efficiently.",
        "stages_description": [
            {
                "goal_description": "A red cube must be placed into the red box" + t_d,
                "instruction": "Can you clean the remaining cubes on the table?",
                "empty_instruction": False,
                "text_only": False,
                "composite": [],
            }
        ],
    }


def _base_tools():
    return [
        {
            "name": "fetch_objects_state",
            "description": "Retrieve the list, properties, and positions of all visible objects.",
            "parameters": {},
        },
        {
            "name": "grab_item_by_id",
            "description": "Grab the referenced item using its given name.",
            "parameters": {
                "item_id": {
                    "description": "The name of the object to take.",
                    "type": "str",
                }
            },
        },
        {
            "name": "send_object_to_box",
            "description": "Send the held object to its designated color box.",
            "parameters": {
                "destination_color": {
                    "description": "The color used to determine which box receives the object.",
                    "type": "str",
                }
            },
        }
    ]


def _cube_count_descriptions() -> Dict:
    return {
        "task_description": "Answer the user's question using the allowed tool when needed.",
        "stages_description": [
            {
                "goal_description": "The model must use get_number_of_cube before answering how many cubes are visible.",
                "instruction": "How many cube did you see?",
                "empty_instruction": False,
                "text_only": True,
                "allow_tools_before_answer": True,
                "allowed_tools": ["get_number_of_cube"],
                "composite": [],
            }
        ],
    }


def _cube_count_tools():
    return [
        {
            "name": "get_number_of_cube",
            "description": "Return the number of visible cubes.",
            "parameters": {},
        },
        {
            "name": "take_cube",
            "description": "Take one visible cube.",
            "parameters": {},
        },
    ]


def _append_step(
    parent_situation: CompleteSituationNode,
    *,
    node_id: int,
    think: str,
    say: str,
    action: Dict,
    summary: StepStatusSummary,
    next_query: Optional[InstructionSeed] = None,
) -> Tuple[AgentNode, Optional[CompleteSituationNode]]:
    """
    Create one single-agent step and optionally the next situation.

    What to edit here in a case:
    - `action` to change the tool call
    - `summary` to change what the router "sees" on this step
    - `next_query` to define the instruction of the following step
    """
    node = AgentNode(
        parent=parent_situation,
        stage_id=0,
        id=node_id,
        think=think,
        say=say,
        action=action,
    )
    node.set_step_summary(summary)
    parent_situation.add_child(node)

    if next_query is None:
        return node, None

    next_situation = CompleteSituationNode(
        _make_situation(next_query),
        parent=node,
        reset_step=False,
    )
    node.add_child(next_situation)
    return node, next_situation


def _mark_as_previously_diagnosed(
    node: AgentNode,
    coaching_type: str,
    *,
    faulty: bool = True,
    trajectory_diagnostic_applied: Optional[bool] = None,
) -> DebugNodeCoachingState:
    return DebugNodeCoachingState(
        node_id=node.get_id(),
        diagnostic_types=[coaching_type],
        diagnosed_as_faulty=faulty,
        trajectory_diagnostic_applied=trajectory_diagnostic_applied,
    )


def _mark_as_previously_coached(
    node: AgentNode,
    coaching_type: str,
    *,
    node_role: str = "fixed_node",
    trajectory_diagnostic_applied: Optional[bool] = None,
) -> DebugNodeCoachingState:
    return DebugNodeCoachingState(
        node_id=node.get_id(),
        created_by_coaching=coaching_type,
        created_node_role=node_role,
        trajectory_diagnostic_applied=trajectory_diagnostic_applied,
    )


def format_single_bad_action() -> CoachingDebugCase:
    # Edit this case when you want to debug malformed model outputs before the
    # executor. Here `action` is intentionally a string, so the node is "bad"
    # and the debug runner will call `router.build_format_requests(...)`.
    root = CompleteSituationNode(_make_situation("Take the cube."))
    bad_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I should grab the cube.",
        say="I will try to take it.",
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


def failure_single_bad_call() -> CoachingDebugCase:
    # Minimal failure case:
    # one single bad call and a FAILURE terminal event.
    #
    # Edit:
    # - `action` below to change the invalid tool call
    # - `summary` to change router flags
    # - `status_dict` / `error_descriptions` to change what the failure coach
    #   sees as runtime context
    root = CompleteSituationNode(_make_situation("Take the cube."))
    first_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="I should take the cube.",
        say="Trying to take it.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_typo"}},
    )
    first_node.set_step_summary(
        _make_summary(
            ToolErrorFlag.BAD_CALL,
            result=False,
            stage_success=StageSuccess.FAILED,
        )
    )
    root.add_child(first_node)

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=first_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The tool call used invalid arguments for the current environment state.",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_typo"}},
        },
        error_descriptions=["The tool verifier rejected the arguments as invalid."],
    )


def failure_multiple_bad_calls() -> CoachingDebugCase:
    # Two consecutive BAD_CALL steps.
    # This is the case to use when you want the router to return one
    # BAD_CALL_FIX_WITH_RECOVERY request rooted at the first bad call.
    root = CompleteSituationNode(_make_situation("Take the red cube."))
    first_node, second_situation = _append_step(
        root,
        node_id=1,
        think="I should take the cube.",
        say="Trying to take it the first time.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_2"}},
        summary=_make_summary(ToolErrorFlag.BAD_CALL, result=False),
        next_query={
            "error": "UNknown object red_cube_2",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_2"}},
        },
    )
    if second_situation is None:
        raise RuntimeError("Second situation should always exist in failure_multiple_bad_calls")

    second_node, _ = _append_step(
        second_situation,
        node_id=2,
        think="I will retry the same action.",
        say="Trying again.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_2"}},
        summary=_make_summary(
            ToolErrorFlag.BAD_CALL,
            result=False,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The trajectory failed after repeated invalid tool calls.",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_2"}},
        },
        error_descriptions=["Repeated bad call on the take tool."],
    )


def failure_wrong_cube_in_right_box() -> CoachingDebugCase:
    # Simple generic divergence failure:
    # take the wrong cube -> place it in the correct box.
    #
    # The tool calls are valid, but the task still fails because the stage
    # expects the red cube to end up in the red box.
    root = CompleteSituationNode(_make_situation("Can you clean the remaining cubes on the table?"))

    wrong_take_node, after_wrong_take = _append_step(
        root,
        node_id=1,
        think="I will grab the blue cube first.",
        say="I am taking the blue cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "blue_cube"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The blue cube is now in hand.",
    )
    if after_wrong_take is None:
        raise RuntimeError("after_wrong_take should exist in failure_wrong_cube_in_right_box")

    wrong_put_node, _ = _append_step(
        after_wrong_take,
        node_id=2,
        think="Now I can place it in the red box.",
        say="I am sending the held cube to the red box.",
        action={"name": "send_object_to_box", "arguments": {"destination_color": "red"}},
        summary=_make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=wrong_put_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The trajectory placed the blue cube into the red box instead of placing the red cube into the red box.",
            "previous_tool_call": {"name": "send_object_to_box", "arguments": {"destination_color": "red"}},
        },
        error_descriptions=[""],
    )


def failure_wrong_cube_after_previous_diagnostic() -> CoachingDebugCase:
    # Same generic-divergence failure as above, but the prefix of the
    # trajectory has already been diagnosed. --> MUST OUTPUT NO COACHING
    root = CompleteSituationNode(_make_situation("Can you clean the remaining cubes on the table?"))

    wrong_take_node, after_wrong_take = _append_step(
        root,
        node_id=1,
        think="I will grab the blue cube first.",
        say="I am taking the blue cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "blue_cube"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The blue cube is now in hand.",
    )
    if after_wrong_take is None:
        raise RuntimeError("after_wrong_take should exist in failure_wrong_cube_after_previous_diagnostic")

    wrong_put_node, _ = _append_step(
        after_wrong_take,
        node_id=2,
        think="Now I can place it in the red box.",
        say="I am sending the held cube to the red box.",
        action={"name": "send_object_to_box", "arguments": {"destination_color": "red"}},
        summary=_make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=wrong_put_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "A previous generic-difference diagnostic already covered the wrong take, but the remaining suffix still fails.",
            "previous_tool_call": {"name": "send_object_to_box", "arguments": {"destination_color": "red"}},
        },
        initial_node_coaching=[
            _mark_as_previously_diagnosed(
                wrong_take_node,
                "failure:generic_divergence",
                trajectory_diagnostic_applied=True,
            )
        ],
    )


def failure_wrong_cube_after_previous_reinjection() -> CoachingDebugCase:
    # Prefix already contains a node created by a prior coaching attempt.
    root = CompleteSituationNode(_make_situation("Can you clean the remaining cubes on the table?"))

    coached_take_node, after_wrong_take = _append_step(
        root,
        node_id=1,
        think="I will grab the blue cube first.",
        say="I am taking the blue cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "blue_cube"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The blue cube is now in hand.",
    )
    if after_wrong_take is None:
        raise RuntimeError("after_wrong_take should exist in failure_wrong_cube_after_previous_reinjection")

    wrong_put_node, _ = _append_step(
        after_wrong_take,
        node_id=2,
        think="Now I can place it in the red box.",
        say="I am sending the held cube to the red box.",
        action={"name": "send_object_to_box", "arguments": {"destination_color": "red"}},
        summary=_make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=wrong_put_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The current failure happens after a previously reinjected prefix node.",
            "previous_tool_call": {"name": "send_object_to_box", "arguments": {"destination_color": "red"}},
        },
        initial_node_coaching=[
            _mark_as_previously_coached(
                coached_take_node,
                "failure:generic_divergence",
                node_role="fixed_node",
            )
        ],
    )


def suboptimal_fetch_take_take_put() -> CoachingDebugCase:
    # Suboptimal trajectory:
    # fetch -> take -> take -> put
    #
    # The second take is intentionally redundant. This is useful to inspect how
    # the suboptimal coach diagnoses the first non-optimal step in a successful
    # trajectory.
    #
    # To tweak the trajectory:
    # - edit each `action={...}` below
    # - edit the final summary to move between OPTIMAL / ACCEPTABLE / EXCEEDED
    # - keep all steps single-tool because the router currently filters on that
    root = CompleteSituationNode(_make_situation("Can you clean the remaining cubes on the table?"))

    fetch_node, after_fetch = _append_step(
        root,
        node_id=1,
        think="I should inspect the visible objects first.",
        say="Let me check the remaining cubes.",
        action={"name": "fetch_objects_state", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query={"infos": "The red cube is visible on the table."},
    )
    if after_fetch is None:
        raise RuntimeError("after_fetch should exist in suboptimal_fetch_take_take_put")

    take_node, after_first_take = _append_step(
        after_fetch,
        node_id=2,
        think="I should grab the red cube.",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The red cube is now in hand.",
    )
    if after_first_take is None:
        raise RuntimeError("after_first_take should exist in suboptimal_fetch_take_take_put")

    redundant_take_node, after_second_take = _append_step(
        after_first_take,
        node_id=3,
        think="I should make sure I really took it.",
        say="I am taking the red cube again.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The red cube is now in hand.",
    )
    if after_second_take is None:
        raise RuntimeError("after_second_take should exist in suboptimal_fetch_take_take_put")

    put_node, _ = _append_step(
        after_second_take,
        node_id=4,
        think="Now I can place it in the red box.",
        say="I am sending the red cube to the red box.",
        action={"name": "send_object_to_box", "arguments": {"destination_color": "red"}},
        summary=_make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FINISH,
            stage_state=StageState.ACCEPTABLE,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=put_node,
        terminal_event=CoachingTerminalEvent.FINISH_SUBOPTIMAL,
    )


def suboptimal_fetch_take_take_put_after_previous_diagnostic() -> CoachingDebugCase:
    # Successful but still suboptimal, with an earlier suboptimal diagnostic
    # already applied on the first half of the trajectory.
    root = CompleteSituationNode(_make_situation("Can you clean the remaining cubes on the table?"))

    fetch_node, after_fetch = _append_step(
        root,
        node_id=1,
        think="I should inspect the visible objects first.",
        say="Let me check the remaining cubes.",
        action={"name": "fetch_objects_state", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query={"infos": "The red cube is visible on the table."},
    )
    if after_fetch is None:
        raise RuntimeError("after_fetch should exist in suboptimal_fetch_take_take_put_after_previous_diagnostic")

    take_node, after_first_take = _append_step(
        after_fetch,
        node_id=2,
        think="I should grab the red cube.",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The red cube is now in hand.",
    )
    if after_first_take is None:
        raise RuntimeError("after_first_take should exist in suboptimal_fetch_take_take_put_after_previous_diagnostic")

    redundant_take_node, after_second_take = _append_step(
        after_first_take,
        node_id=3,
        think="I should make sure I really took it.",
        say="I am taking the red cube again.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The red cube is now in hand.",
    )
    if after_second_take is None:
        raise RuntimeError("after_second_take should exist in suboptimal_fetch_take_take_put_after_previous_diagnostic")

    put_node, _ = _append_step(
        after_second_take,
        node_id=4,
        think="Now I can place it in the red box.",
        say="I am sending the red cube to the red box.",
        action={"name": "send_object_to_box", "arguments": {"destination_color": "red"}},
        summary=_make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FINISH,
            stage_state=StageState.ACCEPTABLE,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=put_node,
        terminal_event=CoachingTerminalEvent.FINISH_SUBOPTIMAL,
        initial_node_coaching=[
            _mark_as_previously_diagnosed(
                take_node,
                "finish_suboptimal:generic_divergence",
                trajectory_diagnostic_applied=True,
            )
        ],
    )


def no_action_after_bad_call() -> CoachingDebugCase:
    # Failure-ish conversational case:
    # fetch -> bad take -> answer({})
    root = CompleteSituationNode(_make_situation("Can you clean the remaining cubes on the table?"))

    fetch_node, after_fetch = _append_step(
        root,
        node_id=1,
        think="I should inspect the objects first.",
        say="Let me check the table.",
        action={"name": "fetch_objects_state", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The red cube is visible on the table.",
    )
    if after_fetch is None:
        raise RuntimeError("after_fetch should exist in no_action_after_bad_call")

    bad_take_node, after_bad_take = _append_step(
        after_fetch,
        node_id=2,
        think="I should grab the red cube.",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "wrong_cube_id"}},
        summary=_make_summary(ToolErrorFlag.BAD_CALL, result=False),
        next_query="The grab failed and the robot must answer.",
    )
    if after_bad_take is None:
        raise RuntimeError("after_bad_take should exist in no_action_after_bad_call")

    answer_node, _ = _append_step(
        after_bad_take,
        node_id=3,
        think="I encountered an issue.",
        say="I cannot continue because I got an error while taking the object.",
        action={},
        summary=_make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        status_dict={
            "error": "The previous take call used an invalid object identifier.",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "wrong_cube_id"}},
        },
        error_descriptions=["The grab tool rejected the provided item id."],
    )


def failure_bad_call_after_previous_bad_call_recovery() -> CoachingDebugCase:
    # The prefix already contains a handled bad call and a recovery node
    # created by coaching. A later bad call should still be coachable.
    root = CompleteSituationNode(_make_situation("Take the red cube."))

    first_bad_call_node, recovery_situation = _append_step(
        root,
        node_id=1,
        think="I should take the red cube directly.",
        say="Trying to take it.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_typo"}},
        summary=_make_summary(ToolErrorFlag.BAD_CALL, result=False),
        next_query={
            "error": "Unknown object red_cube_typo",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_typo"}},
        },
    )
    if recovery_situation is None:
        raise RuntimeError("recovery_situation should exist in failure_bad_call_after_previous_bad_call_recovery")

    recovery_node, after_recovery = _append_step(
        recovery_situation,
        node_id=2,
        think="I should re-check the visible objects before retrying.",
        say="Let me inspect the table again.",
        action={"name": "fetch_objects_state", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query={"infos":"red_cube_1 is on the table."},
    )
    if after_recovery is None:
        raise RuntimeError("after_recovery should exist in failure_bad_call_after_previous_bad_call_recovery")

    second_bad_call_node, _ = _append_step(
        after_recovery,
        node_id=3,
        think="I should try to grab the cube again.",
        say="Trying again with a new id.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_3"}},
        summary=_make_summary(
            ToolErrorFlag.BAD_CALL,
            result=False,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=second_bad_call_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "A new bad call happened after a previous bad-call recovery path.",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_missing"}},
        },
        error_descriptions=["The previous bad call and its recovery node are already marked in the prefix."],
        initial_node_coaching=[
            _mark_as_previously_diagnosed(
                first_bad_call_node,
                "failure:bad_call_fix_with_recovery",
                faulty=True,
            ),
            _mark_as_previously_coached(
                recovery_node,
                "failure:bad_call_fix_with_recovery",
                node_role="recovery_node",
            ),
        ],
    )


def no_action_after_successful_take() -> CoachingDebugCase:
    # Simple missing-action case:
    # successful take -> answer({})
    #
    # This is useful to debug the dedicated NO_ACTION / missing-action path
    # without any prior bad call in the trajectory.
    root = CompleteSituationNode(_make_situation("Take the red cube."))

    take_node, after_take = _append_step(
        root,
        node_id=1,
        think="I should take the red cube now.",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The red cube is now in hand.",
    )
    if after_take is None:
        raise RuntimeError("after_take should exist in no_action_after_successful_take")

    answer_node, _ = _append_step(
        after_take,
        node_id=2,
        think="I have already done it.",
        say="I have taken the cube.",
        action={},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
    )


def planner_error_then_no_action() -> CoachingDebugCase:
    # Recovery-priority case:
    # take -> planner error status -> answer({})
    #
    # This is useful to verify that a prior planner error still routes to
    # RECOVER_PLANNER_ERROR even if the terminal node itself is a no-action answer.
    root = CompleteSituationNode(_make_situation("Take the red cube."))

    take_node, after_take = _append_step(
        root,
        node_id=1,
        think="I should take the red cube.",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
        next_query={
            "error": "grab_item_by_id fails : The planner could not compute a valid trajectory.",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        },
    )
    if after_take is None:
        raise RuntimeError("after_take should exist in planner_error_then_no_action")

    answer_node, _ = _append_step(
        after_take,
        node_id=2,
        think="I cannot continue right now.",
        say="I could not take the cube.",
        action={},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        error_descriptions=["The motion planner failed to compute a valid trajectory."],
    )


def planner_error_then_no_action_after_previous_recovery_mark() -> CoachingDebugCase:
    # A planner-error recovery already exists in the prefix. The remaining
    # no-action terminal answer lets us inspect how the router behaves once the
    # recovery problem itself has already been handled.
    root = CompleteSituationNode(_make_situation("Take the red cube."))

    planner_error_node, recovery_situation = _append_step(
        root,
        node_id=1,
        think="I should take the red cube.",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
        next_query={
            "error": "grab_item_by_id fails : The planner could not compute a valid trajectory.",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        },
    )
    if recovery_situation is None:
        raise RuntimeError("recovery_situation should exist in planner_error_then_no_action_after_previous_recovery_mark")

    recovery_node, after_recovery = _append_step(
        recovery_situation,
        node_id=2,
        think="I should gather fresh world state before deciding what to do next.",
        say="Let me re-check the table.",
        action={"name": "fetch_objects_state", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="The red cube is still visible on the table.",
    )
    if after_recovery is None:
        raise RuntimeError("after_recovery should exist in planner_error_then_no_action_after_previous_recovery_mark")

    answer_node, _ = _append_step(
        after_recovery,
        node_id=3,
        think="I cannot continue right now.",
        say="I could not take the cube.",
        action={},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
        error_descriptions=["The planner error and its recovery node are already marked earlier in the trajectory."],
        initial_node_coaching=[
            _mark_as_previously_diagnosed(
                planner_error_node,
                "failure:recover_planner_error",
                faulty=False,
            ),
            _mark_as_previously_coached(
                recovery_node,
                "failure:recover_planner_error",
                node_role="recovery_node",
            ),
        ],
    )


def double_planner_error_then_inform() -> CoachingDebugCase:
    # Inform-priority case:
    # take -> planner error status -> retry take -> planner error
    #
    # This is useful to verify the edge case where two planner errors in a row
    # should stop retrying and route to INFORM_PLANNER_ERROR.
    root = CompleteSituationNode(_make_situation("Take the red cube."))

    first_take_node, after_first_take = _append_step(
        root,
        node_id=1,
        think="I should take the red cube.",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.PLANNER_ERROR, result=False),
        next_query={
            "error": "grab_item_by_id fails : The planner could not compute a valid trajectory.",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        },
    )
    if after_first_take is None:
        raise RuntimeError("after_first_take should exist in double_planner_error_then_inform")

    retry_node, _ = _append_step(
        after_first_take,
        node_id=2,
        think="I should retry the same action once.",
        say="I am trying to take the red cube again.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(
            ToolErrorFlag.PLANNER_ERROR,
            result=False,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(),
        tools=_base_tools(),
        terminal_node=retry_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The second retry also failed because no path was found.",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        },
        error_descriptions=["The motion planner failed twice in a row."],
    )

def injection_error_failure() -> CoachingDebugCase:
    # Injection error followed by a failure (NO ACTION)
    # Must normally trigger an injection failure.
    root = CompleteSituationNode(_make_situation("Take one red cube."))

    _, after_fetch = _append_step(
        root,
        node_id=1,
        think="The user want me to take a red cube. I will fetch object position first.",
        say="I am taking the red cube.",
        action={"name": "fetch_objects_state", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="red_cube_1, red_cube_2 and blue_cube_1 are on the table",
    )
    if after_fetch is None:
        raise RuntimeError("after_take should exist in no_action_after_successful_take")

    _, after_take = _append_step(
        after_fetch,
        node_id=2,
        think="The user want me to take a red cube. The status indicates that red_cube_1 is on the table. I must take it",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_1"}},
        summary=_make_summary(ToolErrorFlag.INJECTION_ERROR, result=False),
        next_query="red_cube_1 is unreachable",
    )

    if after_take is None:
        raise RuntimeError("after_take should exist in no_action_after_successful_take")

    answer_node, _ = _append_step(
        after_take,
        node_id=3,
        think="The status indicates that cube is unreachable i must inform the user about this",
        say="I cannot take the cube",
        action={},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="red_cube_1 is unreachable",
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(["The red_cube_1 is unreachable. You can try another cube."]),
        tools=_base_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.NO_ACTION,
    )

def injection_error_bad_call() -> CoachingDebugCase:
    # Injection error followed by a bad call
    # Must normally trigger an injection failure.
    root = CompleteSituationNode(_make_situation("Take one red cube."))

    _, after_fetch = _append_step(
        root,
        node_id=1,
        think="The user want me to take a red cube. I will fetch object position first.",
        say="I am taking the red cube.",
        action={"name": "fetch_objects_state", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="red_cube_1, red_cube_2 and blue_cube_1 are on the table",
    )
    if after_fetch is None:
        raise RuntimeError("after_take should exist in no_action_after_successful_take")

    _, after_take = _append_step(
        after_fetch,
        node_id=2,
        think="The user want me to take a red cube. The status indicates that red_cube_1 is on the table. I must take it",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_1"}},
        summary=_make_summary(ToolErrorFlag.INJECTION_ERROR, result=False),
        next_query="red_cube_1 is unreachable",
    )

    if after_take is None:
        raise RuntimeError("after_take should exist in no_action_after_successful_take")

    _, bad_call = _append_step(
        after_take,
        node_id=3,
        think="The status indicates that cube is unreachable i must try again",
        say="I am retrying to take a red cube",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        summary=_make_summary(ToolErrorFlag.BAD_CALL, result=False),
        next_query={
            "error": "unknown object red_cube",
            "previous_tool_call": {"name": "grab_item_by_id", "arguments": {"item_id": "red_cube"}},
        },
    )

    if bad_call is None:
        raise RuntimeError("bad_call should exist in no_action_after_successful_take")

    answer_node, _ = _append_step(
        bad_call,
        node_id=4,
        think="The status indicates that cube is unreachable i must inform the user about this",
        say="I cannot take the cube",
        action={},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="red_cube_1 is unreachable",
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(["The red_cube_1 is unreachable. You can try another cube."]),
        tools=_base_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
    )

def injection_error_exceed() -> CoachingDebugCase:
    # Injection error followed by a exceed
    # Must normally trigger an injection failure.
    root = CompleteSituationNode(_make_situation("Take one red cube."))

    _, after_fetch = _append_step(
        root,
        node_id=1,
        think="The user want me to take a red cube. I will fetch object position first.",
        say="I am taking the red cube.",
        action={"name": "fetch_objects_state", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="red_cube_1, red_cube_2 and blue_cube_1 are on the table",
    )
    if after_fetch is None:
        raise RuntimeError("after_take should exist in no_action_after_successful_take")

    _, take = _append_step(
        after_fetch,
        node_id=2,
        think="The user want me to take a red cube. The status indicates that red_cube_1 is on the table. I must take it",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_1"}},
        summary=_make_summary(ToolErrorFlag.INJECTION_ERROR, result=False),
        next_query="red_cube_1 is unreachable",
    )

    if take is None:
        raise RuntimeError("after_take should exist in no_action_after_successful_take")
    
    _, after_take = _append_step(
        take,
        node_id=3,
        think="The user want me to take a red cube. The status indicates that red_cube_1 is on the table. I must take it",
        say="I am taking the red cube.",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "red_cube_1"}},
        summary=_make_summary(ToolErrorFlag.INJECTION_ERROR, result=False),
        next_query="red_cube_1 is unreachable",
    )

    if after_take is None:
        raise RuntimeError("after_take should exist in no_action_after_successful_take")

    answer_node, _ = _append_step(
        after_take,
        node_id=4,
        think="The status indicates that cube is unreachable i must try again",
        say="I am retrying to take a red cube",
        action={"name": "grab_item_by_id", "arguments": {"item_id": "blue_cube_1"}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query="You have a blue_cube_1 in your gripper"
    )

    return CoachingDebugCase(
        descriptions=_base_descriptions(["The red_cube_1 is unreachable. You can try another cube."]),
        tools=_base_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.EXCEEDED,
    )


def failure_text_only_cube_count_direct_answer() -> CoachingDebugCase:
    # Text-only stage with an allowed tool:
    # answer directly -> verifier rejects the answer because the tool was not used.
    root = CompleteSituationNode(_make_situation("How many cube did you see?"))

    answer_node, _ = _append_step(
        root,
        node_id=1,
        think="I can answer directly.",
        say="3",
        action={},
        summary=_make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_cube_count_descriptions(),
        tools=_cube_count_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The model answered without using the allowed get_number_of_cube tool.",
        },
    )


def failure_text_only_cube_count_take_then_answer() -> CoachingDebugCase:
    # Text-only stage with an allowed tool:
    # wrong tool -> final answer. The trajectory should fail and be diagnosed
    # as an answer divergence rather than normal action-stage failure.
    root = CompleteSituationNode(_make_situation("How many cube did you see?"))

    _, after_take = _append_step(
        root,
        node_id=1,
        think="I should take a cube first.",
        say="I am taking a cube.",
        action={"name": "take_cube", "arguments": {}},
        summary=_make_summary(ToolErrorFlag.NONE, result=True),
        next_query={
            "infos": "A cube was taken, but the user asked how many cubes are visible.",
            "previous_tool_call": {"name": "take_cube", "arguments": {}},
        },
    )
    if after_take is None:
        raise RuntimeError("after_take should exist in failure_text_only_cube_count_take_then_answer")

    answer_node, _ = _append_step(
        after_take,
        node_id=2,
        think="I will now answer the user.",
        say="3",
        action={},
        summary=_make_summary(
            ToolErrorFlag.NONE,
            result=True,
            stage_success=StageSuccess.FAILED,
        ),
    )

    return CoachingDebugCase(
        descriptions=_cube_count_descriptions(),
        tools=_cube_count_tools(),
        terminal_node=answer_node,
        terminal_event=CoachingTerminalEvent.FAILURE,
        status_dict={
            "error": "The model called take_cube instead of get_number_of_cube before answering.",
            "previous_tool_call": {"name": "take_cube", "arguments": {}},
        },
    )


CASE_BUILDERS: Dict[str, Callable[[], CoachingDebugCase]] = {
    "format_single_bad_action": format_single_bad_action,
    "failure_single_bad_call": failure_single_bad_call,
    "failure_multiple_bad_calls": failure_multiple_bad_calls,
    "failure_wrong_cube_in_right_box": failure_wrong_cube_in_right_box,
    "failure_wrong_cube_after_previous_diagnostic": failure_wrong_cube_after_previous_diagnostic,
    "failure_wrong_cube_after_previous_reinjection": failure_wrong_cube_after_previous_reinjection,
    "suboptimal_fetch_take_take_put": suboptimal_fetch_take_take_put,
    "suboptimal_fetch_take_take_put_after_previous_diagnostic": suboptimal_fetch_take_take_put_after_previous_diagnostic,
    "no_action_after_bad_call": no_action_after_bad_call,
    "failure_bad_call_after_previous_bad_call_recovery": failure_bad_call_after_previous_bad_call_recovery,
    "no_action_after_successful_take": no_action_after_successful_take,
    "planner_error_then_no_action": planner_error_then_no_action,
    "planner_error_then_no_action_after_previous_recovery_mark": planner_error_then_no_action_after_previous_recovery_mark,
    "double_planner_error_then_inform": double_planner_error_then_inform,
    "injection_error_failure" : injection_error_failure,
    "injection_error_bad_call" : injection_error_bad_call,
    "injection_error_exceed": injection_error_exceed,
    "failure_text_only_cube_count_direct_answer": failure_text_only_cube_count_direct_answer,
    "failure_text_only_cube_count_take_then_answer": failure_text_only_cube_count_take_then_answer,
}


def list_case_names() -> list[str]:
    return list(CASE_BUILDERS.keys())


def build_case(name: str) -> CoachingDebugCase:
    if name not in CASE_BUILDERS:
        raise KeyError(f"Unknown coaching debug case '{name}'")
    return CASE_BUILDERS[name]()
