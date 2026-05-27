# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

"""
Coverage map for this file:

- Format-coaching request creation and queueing.
- Bad model outputs being redirected to format coaching instead of execution.
- Single-agent reinjection semantics after coaching:
  invalid proposals, executed recovery, non-executed inform recovery, and
  fix + recovery branching.

This file keeps the structural graph assertions for reinjection. Coach payload
selection itself is covered by ``test_coaching_debug_runner.py``.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest
from magma_core.base.data_structures import Situation, StatusReturn, UserInstruction
from magma_gen.builders.dual.sft_dual_builder import SFT_DUAL_Builder
from magma_gen.builders.single.sft_single_agent_builder import SFT_SA_Builder
from magma_gen.data_generator.coaching.coach_format import FormatCoaching
from magma_gen.data_generator.coaching.coaching import CoachingManager
from magma_gen.data_generator.coaching.coach_structure import (
    CoachingTerminalEvent,
    RepairFocus,
)
from magma_gen.data_generator.coaching.router import CoachingRouter
from magma_gen.data_generator.data_graph import (
    FixedAnswer,
    NodeInjection,
    NodeResult,
    ReinjectionAnchor,
    StageStat,
)
from magma_gen.data_generator.data_graph.single_agent_node import (
    AgentNode,
    CompleteSituationNode as SingleSituationNode,
)
from magma_gen.data_generator.data_graph.dual_agent_node import (
    CommanderNode,
    CompleteSituationNode as DualSituationNode,
    MemorizerNode,
)

_MANAGERS_PATH = Path(__file__).resolve().parents[1] / "src/magma_gen/data_generator/managers"
_EXECUTOR_PATH = Path(__file__).resolve().parents[1] / "src" / "magma_gen" / "executor"

_executor_stub = types.ModuleType("magma_gen.executor")
_executor_stub.__path__ = [str(_EXECUTOR_PATH)]


class _ToolsGenExecutor:
    pass


_executor_stub.ToolsGenExecutor = _ToolsGenExecutor
sys.modules.setdefault("magma_gen.executor", _executor_stub)

_managers_pkg = types.ModuleType("magma_gen.data_generator.managers")
_managers_pkg.__path__ = [str(_MANAGERS_PATH)]
sys.modules.setdefault("magma_gen.data_generator.managers", _managers_pkg)

for package_name, package_path in (
    ("magma_gen.data_generator.managers.single_agent", _MANAGERS_PATH / "single_agent"),
    ("magma_gen.data_generator.managers.dual_agent", _MANAGERS_PATH / "dual_agent"),
):
    package = types.ModuleType(package_name)
    package.__path__ = [str(package_path)]
    sys.modules.setdefault(package_name, package)


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module {module_name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


BaseNodeEndManager = _load_module(
    "magma_gen.data_generator.managers.generic_end",
    _MANAGERS_PATH / "generic_end.py",
).BaseNodeEndManager
_single_end_module = _load_module(
    "magma_gen.data_generator.managers.single_agent.end",
    _MANAGERS_PATH / "single_agent" / "end.py",
)
SingleNodeEndManager = _single_end_module.SingleNodeEndManager
SingleAgentManager = _load_module(
    "magma_gen.data_generator.managers.single_agent.single_agent",
    _MANAGERS_PATH / "single_agent" / "single_agent.py",
).SingleAgentManager
DualAgentManager = _load_module(
    "magma_gen.data_generator.managers.dual_agent.dual_agent",
    _MANAGERS_PATH / "dual_agent" / "dual_agent.py",
).DualAgentManager
single_export_data_from_graph = _load_module(
    "magma_gen.data_generator.managers.single_agent.exporter",
    _MANAGERS_PATH / "single_agent" / "exporter.py",
).export_data_from_graph
dual_export_data_from_graph = _load_module(
    "magma_gen.data_generator.managers.dual_agent.exporter",
    _MANAGERS_PATH / "dual_agent" / "exporter.py",
).export_data_from_graph


@pytest.fixture(autouse=True)
def _reexecute_coached_nodes_by_default(monkeypatch):
    monkeypatch.setattr(_single_end_module, "REEXECUTE_COACHED_NODES", True)


def _make_situation(query: str) -> Situation:
    return Situation(
        memory=[f"memory::{query}"],
        preserved_memory_indices=[],
        attributes={"room": "kitchen"},
        instruction=UserInstruction(query),
        flag_answer_to_user=False,
        user_scenario="none",
    )


def _attach_recovery_child(
    parent: AgentNode,
    *,
    status_dict: dict,
    query: str = "status-q1",
) -> SingleSituationNode:
    recovery_situation = SingleSituationNode(
        Situation(
            memory=[f"memory::{query}"],
            preserved_memory_indices=[],
            attributes={"room": "kitchen"},
            instruction=StatusReturn(status_dict),
            flag_answer_to_user=False,
            user_scenario="none",
            history=[],
        ),
        parent=parent,
        reset_step=False,
    )
    parent.add_child(recovery_situation)
    return recovery_situation


def _make_score(*, optimal: int = 1, non_optimal: int = 0, total: int = 1) -> NodeResult:
    score = NodeResult()
    score.add_stage(0, StageStat(total=total, optimal=optimal, non_optimal=non_optimal))
    return score


def _build_single_bad_node(with_parent: bool = False) -> AgentNode:
    root = SingleSituationNode(_make_situation("q0"))
    if not with_parent:
        return AgentNode(
            parent=root,
            stage_id=0,
            id=1,
            think="think-1",
            say="say-1",
            action="bad-action",
        )

    first = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={},
    )
    root.add_child(first)
    second_situation = SingleSituationNode(
        _make_situation("q1"),
        parent=first,
        reset_step=False,
    )
    first.add_child(second_situation)
    return AgentNode(
        parent=second_situation,
        stage_id=0,
        id=2,
        think="think-2",
        say="say-2",
        action="bad-action",
    )


def _build_router() -> CoachingRouter:
    router = CoachingRouter()
    router.set_descriptions(
        {
            "task_description": "task",
            "stages_description": [
                {
                    "goal_description": "goal",
                    "empty_instruction": False,
                    "linked_to_prev": False,
                    "text_only": False,
                    "composite": [],
                }
            ],
        }
    )
    return router


class _FakeWorker:
    def submit(self, payload, callback):
        return None


class _FakeCounterManager:
    def __init__(self) -> None:
        self.coaching_count = 0
        self.registered = []
        self.deleted = []

    def get_coaching_budget(self, stage_id):
        return SimpleNamespace(pending=0, unproven=0, completed=0, success=0)

    def count_coaching_per_stage(self, stage_id, nb=1):
        self.coaching_count += nb

    def register_completed_coaching(self, stage_id, track_future_success):
        self.registered.append((stage_id, track_future_success))
        return None

    def del_coaching_per_stage(self, stage_id, nb):
        self.deleted.append((stage_id, nb))


class _FakeGraphManager:
    def __init__(self) -> None:
        self.running_added = []
        self.additional_added = []
        self.pending_nodes = []
        self.next_node_id = 100

    def extract_pending_nodes(self, max_update_size):
        out = self.pending_nodes[:max_update_size]
        self.pending_nodes = self.pending_nodes[max_update_size:]
        return out

    def add_new_running_nodes(self, running_nodes):
        self.running_added.extend(running_nodes)

    def add_additionals_nodes(self, nodes):
        self.additional_added.extend(nodes)

    def get_nb_remaining(self):
        return len(self.pending_nodes) + len(self.running_added)

    def get_new_node_id(self):
        node_id = self.next_node_id
        self.next_node_id += 1
        return node_id


class _FakeToolExecutor:
    def get_tools(self):
        return [
            {"name": "take", "description": "Take an object."},
            {"name": "place", "description": "Place the held object."},
        ]


class _FakeNodeManager:
    def __init__(self) -> None:
        self.queued = []

    def try_enqueue_format_coaching(self, node):
        self.queued.append(node)
        return 1

    def has_coaching_pending(self):
        return False

    def extract_coaching_pending_nodes(self, max_update_size):
        return []


class _FakeGraphForEnd:
    def __init__(self) -> None:
        self.next_node_id = 200

    def get_new_node_id(self):
        node_id = self.next_node_id
        self.next_node_id += 1
        return node_id

    def _build_history(self, *args, **kwargs):
        return []


class _FakeFormatCoachingManager:
    def __init__(self, queued_requests: int) -> None:
        self.queued_requests = queued_requests
        self.events = []

    def enqueue_format_node(self, node):
        self.events.append(node)
        return self.queued_requests


class _FormatEndManager(BaseNodeEndManager):
    def has_coaching_pending(self) -> bool:
        return False

    def extract_coaching_pending_nodes(self, max_update_size: int):
        return []

    def add_coaching_nodes(self, coaching_answers):
        return None


def _drain_queue(queue: Queue) -> None:
    while not queue.empty():
        queue.get()


# Format request creation and enqueue plumbing.

def test_router_builds_format_request_without_step_summary() -> None:
    bad_node = _build_single_bad_node(with_parent=True)
    router = _build_router()

    requests = router.build_format_requests(bad_node)

    assert len(requests) == 1
    request = requests[0]
    assert request.terminal_event == CoachingTerminalEvent.FORMAT_ERROR
    assert request.focus == RepairFocus.FORMAT_FIX
    assert request.invalid_answer == bad_node.get_data()["bad_answer"]
    assert request.steps == []
    assert request.traj_id == [1, 2]


def test_router_skips_format_request_for_single_generated_terminal_node() -> None:
    bad_node = _build_single_bad_node()
    bad_node.mark_created_by_coaching("format_error:format_fix", "fixed_node")
    router = _build_router()

    requests = router.build_format_requests(bad_node)

    assert requests == []


def test_coaching_manager_enqueue_format_node_builds_requests() -> None:
    bad_node = _build_single_bad_node()
    manager = CoachingManager(ollama_worker=_FakeWorker())  # type: ignore[arg-type]
    manager.set_descriptions(
        {
            "task_description": "task",
            "stages_description": [{"goal_description": "goal", "composite": [], "linked_to_prev": False}],
        },
        [{"name": "take"}],
    )

    captured = []

    def _capture(requests):
        captured.extend(requests)
        return len(requests)

    manager._add_requests = _capture  # type: ignore[method-assign]

    queued = manager.enqueue_format_node(bad_node)

    assert queued == 1
    assert len(captured) == 1
    assert captured[0].focus == RepairFocus.FORMAT_FIX
    assert captured[0].terminal_event == CoachingTerminalEvent.FORMAT_ERROR


def test_try_enqueue_format_coaching_counts_stage_budget() -> None:
    bad_node = _build_single_bad_node()
    counter_manager = _FakeCounterManager()
    coaching_manager = _FakeFormatCoachingManager(queued_requests=2)
    manager = _FormatEndManager(
        graph_manager=SimpleNamespace(),
        coaching_manager=coaching_manager,  # type: ignore[arg-type]
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )

    queued = manager.try_enqueue_format_coaching(bad_node)

    assert queued == 2
    assert counter_manager.coaching_count == 2
    assert coaching_manager.events == [bad_node]


# Model outputs that fail formatting should be redirected to coaching instead of
# being sent to the executor.

def test_single_agent_bad_output_queues_format_coaching_and_not_executor() -> None:
    graph_manager = _FakeGraphManager()
    node_manager = _FakeNodeManager()
    root = SingleSituationNode(_make_situation("q0"))
    graph_manager.pending_nodes = [root]

    manager = SingleAgentManager(
        server_address="http://unused",
        number_of_branch=1,
        graph_manager=graph_manager,  # type: ignore[arg-type]
        node_end_manager=node_manager,  # type: ignore[arg-type]
        tool_executor=_FakeToolExecutor(),  # type: ignore[arg-type]
    )
    manager.send_to_container = lambda payload, mode="chat": {  # type: ignore[method-assign]
        "think": ["think"],
        "say": ["say"],
        "action": ["bad-action"],
    }

    out = manager._send_pending_to_model()

    assert out == {}
    assert len(node_manager.queued) == 1
    assert node_manager.queued[0].is_bad()
    assert graph_manager.running_added == []


def test_dual_agent_bad_output_queues_format_coaching_and_not_executor() -> None:
    graph_manager = _FakeGraphManager()
    node_manager = _FakeNodeManager()
    root = DualSituationNode(_make_situation("q0"))
    graph_manager.pending_nodes = [root]

    manager = DualAgentManager(
        server_address="http://unused",
        number_of_branch=1,
        graph_manager=graph_manager,  # type: ignore[arg-type]
        node_end_manager=node_manager,  # type: ignore[arg-type]
        tool_executor=_FakeToolExecutor(),  # type: ignore[arg-type]
    )
    manager.send_to_container = lambda payload, mode="chat": {  # type: ignore[method-assign]
        "think": ["think"],
        "say": ["say"],
        "action": ["bad-action"],
    }

    out = manager._send_pending_to_model()

    assert out == {}
    assert len(node_manager.queued) == 1
    assert node_manager.queued[0].is_bad()
    assert graph_manager.running_added == []


# Single-agent reinjection semantics after coaching.

def test_single_end_invalid_reinjection_is_not_queued() -> None:
    fixed_node = _build_single_bad_node()
    counter_manager = _FakeCounterManager()
    graph_manager = _FakeGraphForEnd()
    manager = SingleNodeEndManager(
        graph_manager=graph_manager,  # type: ignore[arg-type]
        coaching_manager=None,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )
    _drain_queue(manager.coaching_pending)

    manager.add_coaching_nodes([
        FixedAnswer(
            fixed_node=fixed_node,
            traj_solved=1,
            coaching_type="format_error:format_fix",
            main=NodeInjection(
                answer={"think": "new-think", "say": "new-say", "action": "bad-action"},
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
        )
    ])

    assert manager.coaching_pending.empty()
    assert counter_manager.registered == [(0, False)]
    assert counter_manager.deleted == [(0, 1)]


def test_single_end_save_only_reinjection_is_attached_without_queueing(monkeypatch) -> None:
    monkeypatch.setattr(_single_end_module, "REEXECUTE_COACHED_NODES", False)
    root = SingleSituationNode(_make_situation("q0"))
    fixed_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="old-think",
        say="old-say",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    root.add_child(fixed_node)

    counter_manager = _FakeCounterManager()
    graph_manager = _FakeGraphForEnd()
    manager = SingleNodeEndManager(
        graph_manager=graph_manager,  # type: ignore[arg-type]
        coaching_manager=None,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )
    _drain_queue(manager.coaching_pending)

    manager.add_coaching_nodes([
        FixedAnswer(
            fixed_node=fixed_node,
            traj_solved=1,
            coaching_type="failure:recover_planner_error",
            main=NodeInjection(
                answer={
                    "think": "coach-think",
                    "say": "coach-say",
                    "action": {"name": "take", "arguments": {"target": "cube"}},
                },
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
        )
    ])

    assert manager.coaching_pending.empty()
    assert len(root.childs) == 2
    coached_node = root.childs[1]
    assert coached_node.get_data()["say"] == "coach-say"
    assert coached_node.stage_end == 0
    assert coached_node.get_coaching_dict()["type_coaching"] == "failure:recover_planner_error"
    assert coached_node.get_coaching_dict()["coaching_role"] == "fixed_node"
    assert fixed_node.get_coaching_dict()["diagnosed_as_faulty"] is True
    assert counter_manager.registered == [(0, False)]
    assert counter_manager.deleted == [(0, 1)]


def test_single_end_recovery_reinjection_uses_existing_child_situation() -> None:
    status_dict = {
        "error": "take fails : planner error",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }
    root = SingleSituationNode(_make_situation("q0"))
    fixed_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    root.add_child(fixed_node)
    existing_situation = _attach_recovery_child(fixed_node, status_dict=status_dict)

    counter_manager = _FakeCounterManager()
    graph_manager = _FakeGraphForEnd()
    manager = SingleNodeEndManager(
        graph_manager=graph_manager,  # type: ignore[arg-type]
        coaching_manager=None,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )
    _drain_queue(manager.coaching_pending)

    manager.add_coaching_nodes([
        FixedAnswer(
            fixed_node=fixed_node,
            traj_solved=1,
            coaching_type="failure:recover_planner_error",
            main=NodeInjection(
                answer={
                    "think": "recover-think",
                    "say": "recover-say",
                    "action": {"name": "take", "arguments": {"target": "cube"}},
                },
                anchor=ReinjectionAnchor.RECOVERY_NODE,
                status_dict=status_dict,
            ),
        )
    ])

    assert not manager.coaching_pending.empty()
    queued_node = manager.coaching_pending.get()
    recovery_situation = queued_node.get_parent()
    assert recovery_situation is existing_situation
    assert recovery_situation.get_parent() is fixed_node
    assert fixed_node.child is existing_situation
    assert len(fixed_node.alternatives) == 0
    assert queued_node.get_parent() is not root
    assert counter_manager.registered == [(0, True)]
    assert counter_manager.deleted == [(0, 1)]


def test_single_end_recovery_reuses_existing_child_without_matching_status_dict() -> None:
    existing_status_dict = {
        "error": "take fails : planner error",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }
    injected_status_dict = {
        "error": "take fails : a different planner error",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }
    root = SingleSituationNode(_make_situation("q0"))
    fixed_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    root.add_child(fixed_node)
    existing_situation = _attach_recovery_child(
        fixed_node,
        status_dict=existing_status_dict,
        query="existing-status-q1",
    )
    original_child = AgentNode(
        parent=existing_situation,
        stage_id=0,
        id=2,
        think="think-2",
        say="say-2",
        action={"name": "place", "arguments": {"target": "box"}},
    )
    existing_situation.add_child(original_child)

    counter_manager = _FakeCounterManager()
    graph_manager = _FakeGraphForEnd()
    manager = SingleNodeEndManager(
        graph_manager=graph_manager,  # type: ignore[arg-type]
        coaching_manager=None,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )
    _drain_queue(manager.coaching_pending)

    manager.add_coaching_nodes([
        FixedAnswer(
            fixed_node=fixed_node,
            traj_solved=1,
            coaching_type="failure:recover_planner_error",
            main=NodeInjection(
                answer={
                    "think": "recover-think",
                    "say": "recover-say",
                    "action": {"name": "take", "arguments": {"target": "cube"}},
                },
                anchor=ReinjectionAnchor.RECOVERY_NODE,
                status_dict=injected_status_dict,
            ),
        )
    ])

    assert not manager.coaching_pending.empty()
    queued_node = manager.coaching_pending.get()
    assert queued_node.get_parent() is existing_situation
    assert len(existing_situation.childs) == 2
    assert existing_situation.childs[-1] is queued_node
    assert len(fixed_node.alternatives) == 0
    assert counter_manager.registered == [(0, True)]
    assert counter_manager.deleted == [(0, 1)]


def test_single_end_inform_recovery_is_added_without_queueing() -> None:
    status_dict = {
        "error": "take fails : planner error",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }
    root = SingleSituationNode(_make_situation("q0"))
    fixed_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    root.add_child(fixed_node)
    recovery_situation = _attach_recovery_child(fixed_node, status_dict=status_dict)

    counter_manager = _FakeCounterManager()
    graph_manager = _FakeGraphForEnd()
    manager = SingleNodeEndManager(
        graph_manager=graph_manager,  # type: ignore[arg-type]
        coaching_manager=None,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )
    _drain_queue(manager.coaching_pending)

    manager.add_coaching_nodes([
        FixedAnswer(
            fixed_node=fixed_node,
            traj_solved=1,
            coaching_type="failure:inform_planner_error",
            main=NodeInjection(
                answer={
                    "think": "inform-think",
                    "say": "inform-say",
                    "action": {},
                },
                anchor=ReinjectionAnchor.RECOVERY_NODE,
                status_dict=status_dict,
                send_to_execution=False,
            ),
        )
    ])

    assert manager.coaching_pending.empty()
    assert fixed_node.child is recovery_situation
    assert len(fixed_node.alternatives) == 0
    assert recovery_situation.get_parent() is fixed_node
    assert len(recovery_situation.childs) == 1
    assert recovery_situation.childs[0].get_data()["say"] == "inform-say"
    assert recovery_situation.childs[0].stage_end == 2
    assert counter_manager.registered == [(0, False)]
    assert counter_manager.deleted == [(0, 1)]


def test_single_end_fix_and_recovery_attach_recovery_to_original_fixed_node() -> None:
    status_dict = {
        "error": "take fails : planner error",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }
    root = SingleSituationNode(_make_situation("q0"))
    fixed_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    root.add_child(fixed_node)
    original_recovery_situation = _attach_recovery_child(fixed_node, status_dict=status_dict)

    counter_manager = _FakeCounterManager()
    graph_manager = _FakeGraphForEnd()
    manager = SingleNodeEndManager(
        graph_manager=graph_manager,  # type: ignore[arg-type]
        coaching_manager=None,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )
    _drain_queue(manager.coaching_pending)

    manager.add_coaching_nodes([
        FixedAnswer(
            fixed_node=fixed_node,
            traj_solved=1,
            coaching_type="failure:bad_call_fix_with_recovery",
            main=NodeInjection(
                answer={
                    "think": "fixed-think",
                    "say": "fixed-say",
                    "action": {"name": "take", "arguments": {"target": "cube"}},
                },
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
            extras=[
                NodeInjection(
                    answer={
                        "think": "recover-think",
                        "say": "recover-say",
                        "action": {"name": "take", "arguments": {"target": "cube"}},
                    },
                    anchor=ReinjectionAnchor.RECOVERY_NODE,
                    status_dict=status_dict,
                    send_to_execution=True,
                )
            ],
        )
    ])

    assert not manager.coaching_pending.empty()
    fixed_reinjected = manager.coaching_pending.get()
    recovery_reinjected = manager.coaching_pending.get()
    assert fixed_reinjected.get_parent() is root
    assert recovery_reinjected.get_parent() is original_recovery_situation
    assert original_recovery_situation.get_parent() is fixed_node
    assert fixed_node.child is original_recovery_situation
    assert len(fixed_node.alternatives) == 0
    assert recovery_reinjected.get_parent() is not fixed_reinjected.get_parent()
    assert counter_manager.registered == [(0, True)]
    assert counter_manager.deleted == [(0, 1)]


def test_single_end_marks_diagnosed_node_and_preserves_only_trajectory_boundary_on_fixed_reinjection() -> None:
    status_dict = {
        "error": "take failed",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }
    root = SingleSituationNode(_make_situation("q0"))
    fixed_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    root.add_child(fixed_node)
    _attach_recovery_child(fixed_node, status_dict=status_dict)

    counter_manager = _FakeCounterManager()
    graph_manager = _FakeGraphForEnd()
    manager = SingleNodeEndManager(
        graph_manager=graph_manager,  # type: ignore[arg-type]
        coaching_manager=None,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )
    _drain_queue(manager.coaching_pending)

    manager.add_coaching_nodes([
        FixedAnswer(
            fixed_node=fixed_node,
            traj_solved=1,
            main=NodeInjection(
                answer={
                    "think": "fixed-think",
                    "say": "fixed-say",
                    "action": {"name": "take", "arguments": {"target": "cube"}},
                },
                anchor=ReinjectionAnchor.FIXED_NODE,
            ),
            extras=[
                NodeInjection(
                    answer={
                        "think": "recover-think",
                        "say": "recover-say",
                        "action": {"name": "take", "arguments": {"target": "cube"}},
                    },
                    anchor=ReinjectionAnchor.RECOVERY_NODE,
                    status_dict=status_dict,
                    send_to_execution=True,
                )
            ],
            coaching_type="failure:generic_divergence",
            applies_trajectory_diagnostic=True,
        )
    ])

    fixed_reinjected = manager.coaching_pending.get()
    recovery_reinjected = manager.coaching_pending.get()

    assert fixed_node.get_coaching_dict() == {
        "type_coaching": None,
        "coaching_role": None,
        "diagnosed_as_faulty": True,
        "diagnostic_types": ["failure:generic_divergence"],
        "trajectory_diagnostic_applied": True,
    }
    assert fixed_reinjected.get_coaching_dict() == {
        "type_coaching": "failure:generic_divergence",
        "coaching_role": "fixed_node",
        "diagnosed_as_faulty": False,
        "diagnostic_types": [],
        "trajectory_diagnostic_applied": True,
    }
    assert recovery_reinjected.get_coaching_dict() == {
        "type_coaching": "failure:generic_divergence",
        "coaching_role": "recovery_node",
        "diagnosed_as_faulty": False,
        "diagnostic_types": [],
        "trajectory_diagnostic_applied": False,
    }


def test_single_end_recovery_builds_situation_when_child_is_missing() -> None:
    root = SingleSituationNode(_make_situation("q0"))
    fixed_node = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    root.add_child(fixed_node)

    counter_manager = _FakeCounterManager()
    graph_manager = _FakeGraphForEnd()
    manager = SingleNodeEndManager(
        graph_manager=graph_manager,  # type: ignore[arg-type]
        coaching_manager=None,
        ollama_worker=None,  # type: ignore[arg-type]
        counter_manager=counter_manager,  # type: ignore[arg-type]
    )
    _drain_queue(manager.coaching_pending)

    status_dict = {
        "error": "take fails : planner error",
        "previous_tool_call": {"name": "take", "arguments": {"target": "cube"}},
    }
    manager.add_coaching_nodes([
        FixedAnswer(
            fixed_node=fixed_node,
            traj_solved=1,
            coaching_type="failure:recover_planner_error",
            main=NodeInjection(
                answer={
                    "think": "recover-think",
                    "say": "recover-say",
                    "action": {"name": "take", "arguments": {"target": "cube"}},
                },
                anchor=ReinjectionAnchor.RECOVERY_NODE,
                status_dict=status_dict,
            ),
        )
    ])

    assert not manager.coaching_pending.empty()
    queued_node = manager.coaching_pending.get()
    recovery_situation = queued_node.get_parent()
    assert recovery_situation.get_parent() is fixed_node
    assert fixed_node.child is recovery_situation
    assert len(fixed_node.alternatives) == 0
    assert recovery_situation.get_situation().instruction.get_content() == json.dumps(status_dict)
    assert counter_manager.registered == [(0, True)]
    assert counter_manager.deleted == [(0, 1)]


def test_single_export_serializes_coaching_dict_without_legacy_bool(tmp_path: Path) -> None:
    root = SingleSituationNode(_make_situation("q0"))
    child = AgentNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    child.mark_created_by_coaching("format_error:format_fix", "fixed_node")
    child.mark_trajectory_diagnostic_applied()
    child.add_node_result(_make_score())
    root.add_child(child)

    single_export_data_from_graph([root], str(tmp_path))

    exported = json.loads((tmp_path / "0.json").read_text())
    answer = exported["answers"][0]

    assert "is_coached" not in answer
    assert answer["coaching"] == {
        "type_coaching": "format_error:format_fix",
        "coaching_role": "fixed_node",
        "diagnosed_as_faulty": False,
        "diagnostic_types": [],
        "trajectory_diagnostic_applied": True,
    }


def test_dual_export_serializes_coaching_dict_for_commander_and_memorizer(tmp_path: Path) -> None:
    root = DualSituationNode(_make_situation("q0"))
    commander = CommanderNode(
        parent=root,
        stage_id=0,
        id=1,
        think="think-1",
        say="say-1",
        action={"name": "take", "arguments": {"target": "cube"}},
    )
    commander.mark_created_by_coaching("failure:generic_divergence", "fixed_node")
    commander.add_node_result(_make_score())
    root.add_child(commander)

    memorizer = MemorizerNode(
        parent=commander,
        output={"add": ["note"], "remove": []},
    )
    memorizer.mark_created_by_coaching("system:clean_memory", "fixed_node")
    memorizer.add_node_result(_make_score())
    commander.add_child(memorizer)

    commander_dir = tmp_path / "commander"
    memorizer_dir = tmp_path / "memorizer"
    commander_dir.mkdir()
    memorizer_dir.mkdir()

    dual_export_data_from_graph([root], str(commander_dir), str(memorizer_dir))

    commander_answer = json.loads((commander_dir / "c0.json").read_text())["answers"][0]
    memorizer_answer = json.loads((memorizer_dir / "m0.json").read_text())["answers"][0]

    assert "is_coached" not in commander_answer
    assert "is_coached" not in memorizer_answer
    assert commander_answer["coaching"]["type_coaching"] == "failure:generic_divergence"
    assert memorizer_answer["coaching"]["type_coaching"] == "system:clean_memory"


def test_single_sft_builder_does_not_force_export_coached_answers_by_default() -> None:
    def _run_builder(answer_coaching, answer_type=2, force_export=False):
        builder = SFT_SA_Builder.__new__(SFT_SA_Builder)
        builder.nb_of_augment = 1
        builder.force_export_coached_answers = force_export
        builder.c_datas = Queue()
        builder._record_step_seen = lambda count=1: None
        builder._record_step_with_data = lambda count=1: None
        builder._load_file = lambda folder, filename: {
            "situation": {},
            "answers": [
                {
                    "data": {"action": {"name": "take"}},
                    "type": answer_type,
                    "file": "leaf",
                    "score": {"stage_0": {"optimal": 0, "non-optimal": 0, "total_child": 1}},
                    "coaching": answer_coaching,
                }
            ],
        }
        builder._randomize_situation = lambda tools, situation, answer: [answer]
        builder._send_to_workers = lambda payload: None
        builder._recursive_commander_scoring({"commander_folder": "", "tools": []}, "0.json", 0)
        return list(builder.c_datas.queue)

    coached = _run_builder({
        "type_coaching": "format_error:format_fix",
        "diagnosed_as_faulty": False,
        "diagnostic_types": [],
        "trajectory_diagnostic_applied": False,
    })
    coached_but_faulty = _run_builder({
        "type_coaching": "format_error:format_fix",
        "diagnosed_as_faulty": True,
        "diagnostic_types": ["failure:generic_divergence"],
        "trajectory_diagnostic_applied": True,
    })
    coached_but_catastrophic = _run_builder({
        "type_coaching": "format_error:format_fix",
        "diagnosed_as_faulty": False,
        "diagnostic_types": [],
        "trajectory_diagnostic_applied": False,
    }, answer_type=-1)
    diagnosed_only = _run_builder({
        "type_coaching": None,
        "diagnosed_as_faulty": True,
        "diagnostic_types": ["failure:generic_divergence"],
        "trajectory_diagnostic_applied": True,
    })

    forced_coached = _run_builder({
        "type_coaching": "format_error:format_fix",
        "diagnosed_as_faulty": False,
        "diagnostic_types": [],
        "trajectory_diagnostic_applied": False,
    }, force_export=True)

    assert coached == []
    assert forced_coached == [{"action": {"name": "take"}}]
    assert coached_but_faulty == []
    assert coached_but_catastrophic == []
    assert diagnosed_only == []


def test_single_sft_builder_skips_coached_answers_when_requested() -> None:
    builder = SFT_SA_Builder.__new__(SFT_SA_Builder)
    builder.nb_of_augment = 1
    builder.force_export_coached_answers = True
    builder.skip_coached_answers = True
    builder.c_datas = Queue()
    builder._record_step_seen = lambda count=1: None
    builder._record_step_with_data = lambda count=1: None
    builder._load_file = lambda folder, filename: {
        "situation": {},
        "answers": [
            {
                "data": {"action": {"name": "coached-best"}},
                "type": 2,
                "file": "leaf",
                "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                "coaching": {
                    "type_coaching": "format_error:format_fix",
                    "diagnosed_as_faulty": False,
                    "diagnostic_types": [],
                    "trajectory_diagnostic_applied": False,
                },
            },
            {
                "data": {"action": {"name": "kept-uncoached"}},
                "type": 2,
                "file": "leaf",
                "score": {"stage_0": {"optimal": 0, "non-optimal": 1, "total_child": 1}},
                "coaching": {
                    "type_coaching": None,
                    "diagnosed_as_faulty": False,
                    "diagnostic_types": [],
                    "trajectory_diagnostic_applied": False,
                },
            },
        ],
    }
    builder._randomize_situation = lambda tools, situation, answer: [answer]
    builder._send_to_workers = lambda payload: None

    builder._recursive_commander_scoring({"commander_folder": "", "tools": []}, "0.json", 0)

    assert list(builder.c_datas.queue) == [{"action": {"name": "kept-uncoached"}}]


def test_single_sft_builder_only_first_child_follows_first_success_path() -> None:
    builder = SFT_SA_Builder.__new__(SFT_SA_Builder)
    builder.nb_of_augment = 1
    builder.only_first_child = True
    builder.c_datas = Queue()
    builder._record_step_seen = lambda count=1: None
    builder._record_step_with_data = lambda count=1: None

    files = {
        "0.json": {
            "situation": {"step": 0},
            "answers": [
                {
                    "data": {"action": {"name": "first-root"}},
                    "type": 0,
                    "file": "1.json",
                    "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                    "coaching": {},
                },
                {
                    "data": {"action": {"name": "ignored-root"}},
                    "type": 2,
                    "file": "leaf",
                    "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                    "coaching": {},
                },
            ],
        },
        "1.json": {
            "situation": {"step": 1},
            "answers": [
                {
                    "data": {"action": {}},
                    "type": 3,
                    "file": "2.json",
                    "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                    "coaching": {},
                },
            ],
        },
        "2.json": {
            "situation": {"step": 2},
            "answers": [
                {
                    "data": {"action": {"name": "first-terminal"}},
                    "type": 2,
                    "file": "leaf",
                    "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                    "coaching": {},
                },
            ],
        },
    }
    builder._load_file = lambda folder, filename: files[filename]
    builder._randomize_situation = lambda tools, situation, answer: [
        {"step": situation["step"], "action": answer["action"].get("name", {})}
    ]

    builder._recursive_commander_scoring({"commander_folder": "", "tools": []}, "0.json", 0)

    assert list(builder.c_datas.queue) == [
        {"step": 0, "action": "first-root"},
        {"step": 1, "action": {}},
        {"step": 2, "action": "first-terminal"},
    ]


def test_single_sft_builder_only_first_child_stops_on_first_failure() -> None:
    builder = SFT_SA_Builder.__new__(SFT_SA_Builder)
    builder.nb_of_augment = 1
    builder.only_first_child = True
    builder.c_datas = Queue()
    builder._record_step_seen = lambda count=1: None
    builder._record_step_with_data = lambda count=1: None

    files = {
        "0.json": {
            "situation": {"step": 0},
            "answers": [
                {
                    "data": {"action": {"name": "first-fails"}},
                    "type": -1,
                    "file": "leaf",
                    "score": {"stage_0": {"optimal": 0, "non-optimal": 0, "total_child": 1}},
                    "coaching": {},
                },
                {
                    "data": {"action": {"name": "ignored-success"}},
                    "type": 2,
                    "file": "leaf",
                    "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                    "coaching": {},
                },
            ],
        },
    }
    builder._load_file = lambda folder, filename: files[filename]
    builder._randomize_situation = lambda tools, situation, answer: [answer]

    builder._recursive_commander_scoring({"commander_folder": "", "tools": []}, "0.json", 0)

    assert list(builder.c_datas.queue) == []


def test_single_sft_builder_discards_faulty_and_catastrophic_before_ranking() -> None:
    builder = SFT_SA_Builder.__new__(SFT_SA_Builder)
    builder.nb_of_augment = 1
    builder.c_datas = Queue()
    builder._record_step_seen = lambda count=1: None
    builder._record_step_with_data = lambda count=1: None
    builder._load_file = lambda folder, filename: {
        "situation": {},
        "answers": [
            {
                "data": {"action": {"name": "faulty-best"}},
                "type": 2,
                "file": "leaf",
                "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                "coaching": {
                    "type_coaching": "failure:generic_divergence",
                    "diagnosed_as_faulty": True,
                    "diagnostic_types": ["failure:generic_divergence"],
                    "trajectory_diagnostic_applied": True,
                },
            },
            {
                "data": {"action": {"name": "kept"}},
                "type": 2,
                "file": "leaf",
                "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                "coaching": {
                    "type_coaching": None,
                    "diagnosed_as_faulty": False,
                    "diagnostic_types": [],
                    "trajectory_diagnostic_applied": False,
                },
            },
            {
                "data": {"action": {"name": "catastrophic"}},
                "type": -1,
                "file": "leaf",
                "score": {"stage_0": {"optimal": 1, "non-optimal": 0, "total_child": 1}},
                "coaching": {
                    "type_coaching": None,
                    "diagnosed_as_faulty": False,
                    "diagnostic_types": [],
                    "trajectory_diagnostic_applied": False,
                },
            },
        ],
    }
    builder._randomize_situation = lambda tools, situation, answer: [answer]
    builder._send_to_workers = lambda payload: None

    builder._recursive_commander_scoring({"commander_folder": "", "tools": []}, "0.json", 0)

    assert list(builder.c_datas.queue) == [{"action": {"name": "kept"}}]


def test_dual_sft_builder_edge_case_uses_type_coaching_only() -> None:
    def _run_builder(answer_coaching):
        builder = SFT_DUAL_Builder.__new__(SFT_DUAL_Builder)
        builder.nb_of_augment = 1
        builder.c_datas = Queue()
        builder._load_file = lambda folder, filename: {
            "situation": {},
            "answers": [
                {
                    "data": {"action": {"name": "take"}},
                    "type": 2,
                    "file": "leaf",
                    "score": {"stage_0": {"optimal": 0, "non-optimal": 0, "total_child": 1}},
                    "coaching": answer_coaching,
                }
            ],
        }
        builder._randomize_commander = lambda tools, situation, answer: [answer]
        builder._send_to_workers = lambda payload: None
        builder._recursive_commander_scoring({"commander_folder": "", "tools": []}, "c0.json", 0)
        return list(builder.c_datas.queue)

    coached = _run_builder({
        "type_coaching": "failure:generic_divergence",
        "diagnosed_as_faulty": False,
        "diagnostic_types": [],
        "trajectory_diagnostic_applied": True,
    })
    diagnosed_only = _run_builder({
        "type_coaching": None,
        "diagnosed_as_faulty": True,
        "diagnostic_types": ["failure:generic_divergence"],
        "trajectory_diagnostic_applied": True,
    })

    assert coached == [{"action": {"name": "take"}}]
    assert diagnosed_only == []


# Small parser unit check for the format coach itself.

def test_format_coach_parses_valid_and_invalid_answers() -> None:
    coach = FormatCoaching(shared_state=SimpleNamespace())  # type: ignore[arg-type]

    valid = coach._parse_corrected_answer('{"think":"t","say":"s","action":[{}]}')
    invalid = coach._parse_corrected_answer('{"think":"t","say":"s","action":"bad"}')

    assert valid == {"think": "t", "say": "s", "action": {}}
    assert invalid is None
