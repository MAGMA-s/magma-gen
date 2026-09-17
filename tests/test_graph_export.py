"""Portable graph versions and local export delegation."""
import argparse
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from magma_core.protocol.agent import (
    AgentDecision,
    AgentInput,
    AgentInstruction,
    AgentOutput,
    ToolCall,
)
from magma_core.protocol.agent_export import ExportRecord, ExportResult
from magma_core.protocol.graph import CandidateRecord, SituationRecord, SAVE_VERSION
from magma_core.simulation.agents import BadAgentAnswer
from magma_gen import launch_export
from magma_gen.graph import AgentNode
from magma_gen.storage.reader import SavedGraph


@pytest.fixture
def saved_graph(tmp_path):
    candidate = CandidateRecord(id=1, parent_id=None, stage_id=0, kind='agent',
        response_status='completed', output=AgentDecision(say='done'), status='optimal',
        execution_finished=True, origin='model', score={'stage_0': {'total_child': 1, 'optimal': 1}})
    situation = SituationRecord(id=0, stage_id=0, parent_id=None,
        input=AgentInput(id=0, instruction=AgentInstruction(type='user', content='Keep original names'),
                         tools=[{'name': str(index)} for index in range(8)],
                         attributes={str(index): [index] for index in range(8)},
                         memory={'memory_list': [str(index) for index in range(8)]}),
        candidates=[candidate])
    (tmp_path / 'config.json').write_text(json.dumps({'schema_version': SAVE_VERSION,
        'export_complete': True, 'roots': [0], 'agent_id': 'example', 'agent_version': '1'}))
    (tmp_path / '0.json').write_text(situation.model_dump_json())
    return tmp_path


def test_export_reads_graph_and_calls_local_provider(saved_graph, monkeypatch):
    export = Mock(return_value=[ExportResult(example_id='0:1', status='exported', records=[
        ExportRecord(record_id='one', dataset='commander', data={'instruction': 'Keep original names'})])])
    provider = SimpleNamespace(agent_id='example', agent_version='1', export=export,
                               renderer=SimpleNamespace(filenames={'commander': 'agent_data.json'}))
    loader = Mock(return_value=provider)
    monkeypatch.setattr(launch_export, 'load_exporter', loader)
    args = argparse.Namespace(folder_name=saved_graph, agent='example', options=None,
                              skip_pre_made=False, validation_ratio=.05, split_seed=42, shuffle_seed=42)
    launch_export.main(args)
    assert loader.call_args.args[:2] == ('magma.export.gen', 'example')
    examples = export.call_args.args[0]
    assert len(examples) == 1
    assert examples[0].input.instruction.content == 'Keep original names'
    original = SavedGraph(saved_graph).situations[0].input
    shuffled = examples[0].input
    assert shuffled.tools != original.tools
    assert sorted(shuffled.tools, key=lambda tool: tool['name']) == original.tools
    assert list(shuffled.attributes) != list(original.attributes)
    assert shuffled.attributes == original.attributes
    assert shuffled.memory['memory_list'] != original.memory['memory_list']
    assert sorted(shuffled.memory['memory_list']) == original.memory['memory_list']
    assert json.loads((saved_graph / 'datasets/agent_data.json').read_text()) == [
        {'instruction': 'Keep original names'}]
    args.skip_pre_made = True
    launch_export.main(args)
    assert export.call_count == 1


@pytest.mark.parametrize('change', [{'schema_version': 'unsupported'}, {'export_complete': False}])
def test_reader_rejects_incompatible_or_incomplete_saves(saved_graph, change):
    path = saved_graph / 'config.json'
    config = json.loads(path.read_text())
    path.write_text(json.dumps({**config, **change}))
    with pytest.raises(ValueError):
        SavedGraph(saved_graph)


def test_mixed_message_and_tool_calls_are_bad_agent_answer():
    parent = SimpleNamespace(
        get_situation=lambda: SimpleNamespace(memory={}),
        get_id=lambda: 7,
        get_step_level=lambda: 3,
    )
    node = AgentNode(parent, 8, Mock())
    output = AgentOutput(
        request_id="request",
        source_id=0,
        candidate_index=0,
        status="completed",
        memory={},
        output=AgentDecision(
            say="I will pick it.",
            tool_calls=[ToolCall(
                name="pick",
                target_robot_name="left",
            )],
        ),
    )

    node.apply_agent_output(output)

    assert isinstance(node.get_answer(), BadAgentAnswer)
    assert node.get_answer().reason == (
        "The agent returned both a message and tool calls."
    )
