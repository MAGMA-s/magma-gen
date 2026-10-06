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
from magma_core.protocol.graph import CandidateRecord, SituationRecord
from magma_core.simulation.agents import BadAgentAnswer
from magma_gen import launch_export
from magma_gen import __version__
from magma_gen.version import validate_generator_version
from magma_gen.graph import AgentNode
from magma_gen.graph.node_info import NodeResult, StageStat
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
    (tmp_path / 'config.json').write_text(json.dumps({'generator_version': __version__,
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
    manifest = json.loads((saved_graph / 'datasets/export_manifest.json').read_text())
    assert manifest['producer'] == {'package': 'magma_gen', 'version': __version__}
    assert manifest['settings']['agent_version'] == '1'
    assert 'format_version' not in manifest

    # A producer upgrade invalidates the completed export without changing the rows.
    monkeypatch.setattr(launch_export, '__version__', '2.0.1')
    launch_export.main(args)
    assert export.call_count == 2
    newer = json.loads((saved_graph / 'datasets/export_manifest.json').read_text())
    assert newer['signature'] != manifest['signature']

    # A legacy manifest must be regenerated even if its stored signature matches.
    newer['format_version'] = '2.0'
    (saved_graph / 'datasets/export_manifest.json').write_text(json.dumps(newer))
    launch_export.main(args)
    assert export.call_count == 3

    # Corruption also invalidates the export.
    (saved_graph / 'datasets/agent_data.json').write_text('[]')
    launch_export.main(args)
    assert export.call_count == 4


@pytest.mark.parametrize('change', [
    {'schema_version': '2.0'}, {'schema_version': 'unsupported'}, {'export_complete': False},
    {'generator_version': None}, {'generator_version': 'invalid'},
    {'generator_version': '1.9.0'}, {'generator_version': '999.0.0'},
])
def test_reader_rejects_incompatible_or_incomplete_saves(saved_graph, change):
    path = saved_graph / 'config.json'
    config = json.loads(path.read_text())
    path.write_text(json.dumps({**config, **change}))
    with pytest.raises(ValueError):
        SavedGraph(saved_graph)


@pytest.mark.parametrize('producer', ['2.0.0b1', '2.0.0b2', '2.0.0', '2.1.0', '2.2.0'])
def test_compatible_package_versions_read_graphs(saved_graph, producer, monkeypatch):
    monkeypatch.setattr('magma_gen.version.__version__', '2.2.0')
    path = saved_graph / 'config.json'
    metadata = json.loads(path.read_text())
    metadata['generator_version'] = producer
    path.write_text(json.dumps(metadata))
    assert SavedGraph(saved_graph).candidates[1].output.say == 'done'


@pytest.mark.parametrize('producer', ['1.9.0', '3.0.0', '2.2.1', '2.3.0b1', None, 2, 'invalid'])
def test_incompatible_package_versions_are_rejected(producer, monkeypatch):
    monkeypatch.setattr('magma_gen.version.__version__', '2.2.0')
    with pytest.raises(ValueError, match='generator_version'):
        validate_generator_version(producer)


def test_reader_rejects_legacy_situation_fields(saved_graph):
    path = saved_graph / '0.json'
    record = json.loads(path.read_text())
    assert 'schema_version' not in record
    record['schema_version'] = '2.0'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='schema_version'):
        SavedGraph(saved_graph)


def test_viewer_lists_legacy_graphs_with_explanation(saved_graph):
    from magma_gen_gui.catalog import RunCatalog

    path = saved_graph / 'config.json'
    metadata = json.loads(path.read_text())
    metadata['schema_version'] = '2.0'
    path.write_text(json.dumps(metadata))
    catalog = RunCatalog(saved_graph.parent)
    run = next(item for item in catalog.listing() if item['name'] == saved_graph.name)
    assert run['status'] == 'unsupported'
    assert 'Legacy graph saves' in run['reason']
    with pytest.raises(ValueError, match='Legacy graph saves'):
        catalog.graph(run['id'], 0)


@pytest.fixture
def branched_saved_graph(saved_graph):
    path = saved_graph / '0.json'
    root = json.loads(path.read_text())
    root['candidates'][0]['links'] = [
        {'situation_id': 2, 'kind': 'next'}, {'situation_id': 3, 'kind': 'alternative'},
    ]
    path.write_text(json.dumps(root))
    for situation_id, candidate_id, stage_id in [(2, 2, 1), (3, 3, 0)]:
        child = SituationRecord.model_validate(root).model_copy(deep=True)
        child.id = situation_id
        child.parent_id = 1
        child.stage_id = stage_id
        candidate, = child.candidates
        candidate.id = candidate_id
        candidate.parent_id = 1
        candidate.stage_id = stage_id
        candidate.links = []
        if situation_id == 3:
            candidate.origin = 'coaching'
            candidate.coaching_source = {'origin': 'human', 'node_id': 2, 'command_id': 'manual',
                'diagnosis': {'decision_index': 1, 'reason': 'Wrong choice', 'expected_decision': 'Correct choice'}}
        (saved_graph / f'{situation_id}.json').write_text(child.model_dump_json())
    return saved_graph


def test_reader_preserves_branches_and_human_provenance(branched_saved_graph):
    graph = SavedGraph(branched_saved_graph)
    assert set(graph.situations) == {0, 2, 3}
    assert set(graph.candidates) == {1, 2, 3}
    assert [link.kind for link in graph.candidates[1].links] == ['next', 'alternative']
    assert graph.situations[2].stage_id == 1
    assert graph.candidates[3].coaching_source['command_id'] == 'manual'
    assert graph.candidates[3].coaching_source['diagnosis']['reason'] == 'Wrong choice'
    assert graph.candidate_inputs[3].memory == graph.situations[0].input.memory


@pytest.mark.parametrize('invalid', [
    'situation_id', 'parent', 'candidate_id', 'candidate_parent', 'stage',
    'cycle', 'repeated_link', 'missing', 'symlink', 'invalid_output', 'roots',
])
def test_reader_rejects_malformed_graph_topology(branched_saved_graph, invalid):
    folder = branched_saved_graph
    path = folder / '2.json'
    data = json.loads(path.read_text())
    candidate = data['candidates'][0]
    if invalid == 'situation_id':
        data['id'] = 99
    elif invalid == 'parent':
        data['parent_id'] = 99
    elif invalid == 'candidate_id':
        candidate['id'] = 1
    elif invalid == 'candidate_parent':
        candidate['parent_id'] = 99
    elif invalid == 'stage':
        candidate['stage_id'] = 99
    elif invalid == 'cycle':
        candidate['links'] = [{'situation_id': 0, 'kind': 'next'}]
    elif invalid == 'repeated_link':
        candidate['links'] = [{'situation_id': 3, 'kind': 'next'}]
    elif invalid == 'invalid_output':
        candidate['output'] = None
    elif invalid == 'roots':
        metadata = json.loads((folder / 'config.json').read_text())
        metadata['roots'] = [0, 0]
        (folder / 'config.json').write_text(json.dumps(metadata))
    if invalid == 'missing':
        path.unlink()
    elif invalid == 'symlink':
        path.unlink()
        path.symlink_to(folder / '0.json')
    else:
        path.write_text(json.dumps(data))
    with pytest.raises((ValueError, OSError)):
        SavedGraph(folder)


@pytest.mark.parametrize('identity', [('other-agent', '1'), ('example', '2')])
def test_export_rejects_incompatible_agent_identity(saved_graph, monkeypatch, identity):
    provider = SimpleNamespace(agent_id=identity[0], agent_version=identity[1], export=Mock())
    monkeypatch.setattr(launch_export, 'load_exporter', Mock(return_value=provider))
    args = argparse.Namespace(folder_name=saved_graph, agent='example', options=None,
        skip_pre_made=False, validation_ratio=.05, split_seed=42, shuffle_seed=42)
    with pytest.raises(ValueError, match='No compatible generation graphs'):
        launch_export.main(args)
    provider.export.assert_not_called()


def test_runner_writes_installed_package_version(tmp_path):
    from magma_gen.runners.base_gen_runner import GenerationRunner

    graph = Mock()
    graph.root_nodes = []
    runner = SimpleNamespace(run_metadata={'run_id': 'test', 'generator_version': 'stale-value'},
        agent_info=SimpleNamespace(agent_id='example', agent_version='1'),
        data_manager=graph, tools_executor=Mock(), _task_description={'stages_description': []})
    runner.tools_executor.get_env_options.return_value = {}
    runner.tools_executor.get_error_statistics.return_value = {}
    GenerationRunner.export(runner, str(tmp_path))
    metadata = json.loads((tmp_path / 'config.json').read_text())
    assert metadata['generator_version'] == __version__
    assert metadata['export_complete'] is True
    assert 'schema_version' not in metadata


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


def test_empty_stage_score_is_defined_without_division_by_zero():
    result = NodeResult()
    result.add_stage(0, StageStat())
    assert result.get_stage_score(0) == (0, 0)
    assert result.get_stage_score(1) == (0, 0)
