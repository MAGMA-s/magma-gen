"""Manual coaching, graph reinjection, cache and in-process HTTP integration."""
import json
from concurrent.futures import Future
from importlib import import_module
import logging
from pathlib import Path
from queue import Queue
import sys
from importlib.util import module_from_spec, spec_from_file_location
from dataclasses import replace
from types import SimpleNamespace, ModuleType
from unittest.mock import Mock
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from magma_core.configs import BackendConfig, CoachingConfig, CoachingExamplesConfig, MAGMAConfig
from magma_core.protocol.agent_coaching import CoachingLog, CoachingSessionConfig
from magma_core.protocol.payload.base_payload import BasePayload
from magma_gen.coaching.remote import RemoteCoaching
from magma_gen import __version__
from magma_core.protocol.agent import AgentDecision, AgentRequest, ToolCall
from magma_core.simulation.agents import BadAgentAnswer, ValidAgentAnswer
from magma_core.simulation.data_structures import Situation, StageState, StageSuccess, UserInstruction
from magma_core.simulation.skills import SkillStateRef
from magma_gen.agents.base.agent_coaching import BaseAgentCoachingManager
from magma_gen.coaching.coach_structure import CoachingTerminalEvent
from magma_gen.coaching.examples import CoachingExampleRegistry
from magma_gen.graph import AgentNode, CompleteSituationNode, StepStatusSummary
from magma_gen.managers import GraphManager
from magma_gen.managers.coaching.coaching import CoachingManager
from magma_gen.managers.node_termination import NodeEndManager
from magma_gen.managers.counter import BaseCounterManager
from magma_gen.managers.counter.trajectories import FinishedTrajectory
from magma_gen.observation.client import ViewerClient
from magma_gen.observation.control import CommandResult, ControlStatus, ViewerCommand
from magma_gen.runners.base_gen_runner import GenerationRunner
from magma_gen.storage.records import candidate_record
from magma_gen.storage.reader import SavedGraph
from magma_gen_gui.control import RunControl
from magma_gen_gui.server import create_app


@pytest.mark.parametrize('version, legacy_session', [('2.0', False), ('1.0', False), (None, False), ('2.0', True)])
def test_runner_checks_unified_http_protocol_with_server_details(tmp_path, monkeypatch, version, legacy_session):
    config = MAGMAConfig(
        backends={'test': BackendConfig('ollama', 'http://llm.example', 'model', {})},
        coaching=CoachingConfig(enabled=True),
        generate={'nb_branch': 2, 'nb_env': 2, 'nb_max_update': 2},
        benchmark={}, magma_agent_address='http://agent.example:9000',
        magma_planner_address='http://planner.example',
    )
    info = {'agent_id': 'full-history-agent', 'agent_version': 'test',
            'capabilities': {'inference': True, 'coaching': True},
            'specialized_coaching': ['failure'], 'coaching_resume': True}
    # Missing metadata must be rejected too.
    if version is not None:
        info['protocol_version'] = version
    if legacy_session:
        info['coaching_session_version'] = '2'
    response = Mock()
    response.json.return_value = info
    monkeypatch.setattr('magma_gen.runners.base_gen_runner.requests.get', Mock(return_value=response))

    class SessionConfigured(Exception):
        """Stop after negotiation, before constructing simulation managers."""

    class NegotiationRunner(GenerationRunner):
        def run(self):
            raise AssertionError('This test only negotiates the coaching session')

    remote = Mock(side_effect=SessionConfigured)
    monkeypatch.setattr('magma_gen.runners.base_gen_runner.RemoteCoaching', remote)
    if version == '2.0' and not legacy_session:
        with pytest.raises(SessionConfigured):
            NegotiationRunner(config, str(tmp_path), run_metadata={'run_id': 'test-run'})
        assert remote.call_args.args[:3] == (config.magma_agent_address, ['failure'], 'test-run')
        session = remote.call_args.args[3]
        assert session.capture_logs is True
        assert session.backends['test'].endpoint == 'http://llm.example'
    else:
        with pytest.raises(ValueError) as error:
            NegotiationRunner(config, str(tmp_path))
        message = str(error.value)
        assert config.magma_agent_address in message
        assert 'full-history-agent' in message
        if legacy_session:
            assert 'coaching_session_version' in message
            assert 'invalid metadata' in message
        else:
            assert f'protocol_version={version!r}' in message
            assert "expected '2.0'" in message
        assert 'restart' in message
        remote.assert_not_called()


def test_remote_coaching_configures_and_closes_its_session(monkeypatch):
    response = SimpleNamespace(raise_for_status=lambda: None)
    put = Mock(return_value=response)
    delete = Mock(return_value=response)
    monkeypatch.setattr('magma_gen.coaching.remote.requests.put', put)
    monkeypatch.setattr('magma_gen.coaching.remote.requests.delete', delete)
    config = CoachingSessionConfig(backends={'default': {'type': 'ollama', 'endpoint': 'http://llm.example', 'default_model': 'model'}})
    coaching = RemoteCoaching('http://agent.example/', ['failure'], 'run/a', config, Mock())
    try:
        assert put.call_args.args == ('http://agent.example/v1/coaching/sessions/run%2Fa',)
        assert CoachingSessionConfig.model_validate(put.call_args.kwargs['json']) == config
        assert not coaching.submit('format', None, None, None)
    finally:
        coaching.close()
    coaching.close()
    delete.assert_called_once_with('http://agent.example/v1/coaching/sessions/run%2Fa', timeout=360)


@pytest.mark.parametrize('service, connected', [('magma-gen-viewer', True), ('other-service', False)])
def test_viewer_connection_checks_service_identity_without_protocol(monkeypatch, service, connected):
    metadata = {'run_id': 'test', 'path': '/tmp/generation', 'scenario': 'manual',
                'target': 'simple', 'target_kind': 'task', 'generator_version': __version__}
    response = Mock(status_code=200)
    response.json.return_value = {'service': service, 'status': 'ready'}
    monkeypatch.setattr('magma_gen.observation.client.requests.get', Mock(return_value=response))
    post = Mock(return_value=response)
    monkeypatch.setattr('magma_gen.observation.client.requests.post', post)
    monkeypatch.setattr(ViewerClient, '_send', Mock())
    client = ViewerClient.connect(metadata)
    assert (client is not None) is connected
    if connected:
        client.thread.join(timeout=2)
        assert not client.thread.is_alive()
        assert post.call_args.kwargs['json'] == metadata
    else:
        post.assert_not_called()


@pytest.mark.parametrize('module, settings, available', [
    ('full_history_agent', {'model': {'path': 'unused', 'format': 'magma'}}, True),
    ('full_history_agent', {'model': {'path': 'unused', 'format': 'llama'}}, False),
    ('history_summarized_agent', {'commander': {'path': 'unused'}, 'summarizer': {'path': 'unused'}}, False),
    ('tsr_agent', {'tsm': {'path': 'unused'}, 'dispatcher': {'path': 'unused'}}, False),
])
def test_agents_advertise_unified_http_contract_without_models(module, settings, available, monkeypatch):
    pool = Mock(side_effect=AssertionError('Unavailable coaching must not create workers'))
    monkeypatch.setattr('magma_core.workers.coaching_sessions.LMWorkerPool', pool)
    config = import_module(f'{module}.config').Settings.model_validate(settings)
    app = import_module(f'{module}.server').create_app(config)
    # TestClient without a lifespan context does not initialize inference models.
    client = TestClient(app)
    try:
        info = client.get('/v1/info').json()
        assert info['protocol_version'] == '2.0'
        assert 'coaching_session_version' not in info
        assert info['coaching_resume'] is available
        assert bool(info['specialized_coaching']) is available
        assert info['capabilities']['coaching'] is available
        if not available:
            assert info['coaching_unavailable_reason']
            session = {'backends': {'test': {'type': 'ollama', 'endpoint': 'http://unused', 'default_model': 'test'}}}
            configured = client.put('/v1/coaching/sessions/run', json=session)
            if module == 'full_history_agent':
                assert configured.status_code == 503
                assert client.post('/v1/coaching', json={}).status_code == 503
            else:
                assert configured.status_code == 204
                request = {
                    'run_id': 'run', 'request_id': 'disabled', 'kind': 'failure',
                    'stage': {'id': 0, 'goal': 'Finish'}, 'target_step_id': 1,
                    'trajectory': [{'id': 1, 'input': {'id': 1, 'instruction': {'type': 'user', 'content': 'Task'}}}],
                    'reinjection_points': [{'id': 'input', 'input_step_id': 1}],
                }
                refused = client.post('/v1/coaching', json=request)
                assert refused.status_code == 503
                assert refused.json()['detail'] == info['coaching_unavailable_reason']
                assert client.delete('/v1/coaching/sessions/run').status_code == 204
        pool.assert_not_called()
    finally:
        client.close()


@pytest.mark.parametrize('kind', ['failure', 'suboptimal', 'format'])
def test_full_history_http_corrections_preserve_context_and_logs(monkeypatch, kind):
    from full_history_agent.config import Settings
    from full_history_agent.server import create_app as create_agent_app

    submitted: list[BasePayload] = []

    class DeterministicLMWorker:
        def __init__(self, backend_config: BackendConfig, backend_name: str | None = None) -> None:
            assert backend_config.endpoint == 'http://unused'

        def run_payload(self, payload: BasePayload, future: Future) -> None:
            submitted.append(payload)
            assert payload.log_sink is not None
            raw = (json.dumps([{'robot': 'left', 'name': 'pick', 'arguments': {'object': 'cup'}}])
                   if kind == 'failure' else json.dumps({'say': 'Corrected', 'action': {}}))
            payload.log_sink(CoachingLog(coaching_type=kind, content='Deterministic correction'))
            future.set_result((payload.id, raw))

    monkeypatch.setattr('magma_core.workers.pool.LMWorker', DeterministicLMWorker)
    client = TestClient(create_agent_app(Settings(model={'path': 'unused', 'format': 'magma'})))
    session = {'backends': {'test': {'type': 'ollama', 'endpoint': 'http://unused', 'default_model': 'test'}}, 'capture_logs': True}
    request = {
        'run_id': 'run', 'request_id': f'correct-{kind}', 'kind': kind,
        'stage': {'id': 0, 'goal': 'Pick up the cup', 'hint': 'Use the left robot'},
        'active_errors': [{'code': 'unpicked', 'description': 'Cup is still on the table'}],
        'diagnosis': {'explanation': 'Wrong decision', 'expected_decision': 'Pick the cup'},
        'target_step_id': 3,
        'trajectory': [{'id': 3, 'input': {
            'id': 3, 'instruction': {'type': 'user', 'content': 'Pick the cup'},
            'attributes': {'cup': 'table'}, 'tools': [{'name': 'pick', 'robot': 'left'}],
            'memory': {'memory_list': ['Keep the cup intact']},
        }, 'output': {'say': 'Original'}, 'error': {'code': 'format', 'message': 'Invalid format'},
            'internal_steps': [{'output_raw': 'Malformed original'}],
            'execution': {'diagnosable': True, 'input_type': 'INSTRUCTION',
                          'input_content': 'Pick the cup', 'answer': 'Original', 'execution_results': []}}],
        'reinjection_points': [{'id': 'original-input', 'input_step_id': 3}],
        'additional_info': {'other_coach_context': 'preserved'},
    }
    try:
        assert client.put('/v1/coaching/sessions/run', json=session).status_code == 204
        response = client.post('/v1/coaching', json=request)
        assert response.status_code == 200
        answer = response.json()
        assert answer['status'] == 'corrected'
        assert answer['request_id'] == request['request_id']
        proposal, = answer['proposals']
        assert proposal['reinjection_point_id'] == 'original-input'
        assert proposal['extra_keys']['kind'] == 'replace_decision'
        decision = proposal['extra_keys']['decision']
        if kind == 'failure':
            assert decision['tool_calls'] == [{'name': 'pick', 'target_robot_name': 'left', 'arguments': {'object': 'cup'}}]
        else:
            assert decision['say'] == 'Corrected'
        assert answer['logs'] == [{'coaching_type': kind, 'content': 'Deterministic correction'}]
        payload, = submitted
        assert payload.task_attributes == {'cup': 'table'}
        assert payload.trajectory_steps == [request['trajectory'][0]['execution']]
        assert 'Cup is still on the table' in payload.stage_goal
        if kind != 'format':
            assert payload.tools_api == request['trajectory'][0]['input']['tools']
            assert payload.constraint_list == ['Keep the cup intact']
            assert payload.bad_answer == {'say': 'Original', 'action': {}}
        if kind == 'failure':
            assert payload.coach_diagnose == {'reason': 'Wrong decision', 'expected_decision': 'Pick the cup'}
        assert client.delete('/v1/coaching/sessions/run').status_code == 204
        assert client.post('/v1/coaching', json=request).status_code == 404
    finally:
        client.delete('/v1/coaching/sessions/run')
        client.close()


@pytest.mark.parametrize('metadata, accepted', [
    ({'generator_version': __version__}, True),
    ({'generator_version': '2.0.0b1'}, True),
    ({'schema_version': 6}, True),
    ({'schema_version': 5}, False),
    ({'schema_version': 6, 'generator_version': __version__}, False),
    ({'generator_version': '1.9.0'}, False),
    ({'generator_version': '999.0.0'}, False),
    ({'generator_version': 'invalid'}, False),
    ({}, False),
])
def test_fewshot_cache_reads_known_legacy_and_compatible_producers(tmp_path, metadata, accepted, caplog):
    registry = CoachingExampleRegistry(CoachingExamplesConfig(use_for_automatic=True, cache_dir=str(tmp_path)),
                                       agent_type='full-history-agent')
    folder = registry.cache_dir / 'manual'
    folder.mkdir(parents=True)
    data = {**metadata, 'key': {'agent_type': 'full-history-agent', 'scenario_id': 'manual',
        'request_type': 'simple', 'stage_name': 'First', 'terminal_event': 'failure'},
        'case': {'stage_goal': 'Finish', 'trajectory': [{'answer': 'Corrected'}],
                 'diagnosis': {'decision_index': 1, 'reason': 'Wrong choice', 'expected_decision': 'Use this choice'}}}
    path = folder / 'example.json'
    original = json.dumps(data)
    path.write_text(original)
    registry.configure_scenario('manual', ['First'])
    assert bool(registry._buckets) is accepted
    assert path.read_text() == original
    if not accepted:
        assert 'Ignoring invalid coaching example' in caplog.text


@pytest.mark.parametrize('metadata, accepted', [
    ({'generator_version': __version__}, True),
    ({'generator_version': '2.0.0b1'}, True),
    ({'schema_version': 1}, True),
    ({'schema_version': 2}, False),
    ({'schema_version': 1, 'generator_version': __version__}, False),
    ({'generator_version': '999.0.0'}, False),
    ({}, False),
])
def test_suboptimal_cache_reads_known_legacy_and_compatible_producers(tmp_path, metadata, accepted, caplog):
    registry = CoachingExampleRegistry(CoachingExamplesConfig(register_successful=True, use_for_automatic=True,
                                       cache_dir=str(tmp_path)), agent_type='full-history-agent')
    registry.configure_scenario('manual', ['First'])
    trajectory = [{'answer': 'Corrected'}]
    registry.register_optimal_trajectory(0, 'simple', trajectory)
    path, = registry.optimal_cache_dir.rglob('*.json')
    data = json.loads(path.read_text())
    assert data == {'generator_version': __version__, 'trajectory': trajectory}
    data.pop('generator_version')
    data.update(metadata)
    original = json.dumps(data)
    path.write_text(original)
    registry.configure_scenario('manual', ['First'])
    assert bool(registry._optimal_examples) is accepted
    assert path.read_text() == original
    if not accepted:
        assert 'Ignoring invalid optimal trajectory' in caplog.text


@pytest.fixture
def manual_run(tmp_path):
    counters = BaseCounterManager.create(nb_branch=1, max_launch=3)
    worker = Mock()
    worker.get_capacity.return_value = 1
    manager = CoachingManager(worker, coaching_resume=True, agent_type='full-history-agent',
        examples_config=CoachingExamplesConfig(register_successful=True, use_for_automatic=True,
                                              cache_dir=str(tmp_path)))
    manager.set_descriptions({'stages_description': [{'stage_name': 'First',
        'goal_description': 'Finish the instruction', 'request_type': 'simple'}]}, [], scenario_id='manual')
    graph = GraphManager(counters, None)
    nodes = []
    parent = None
    for index in range(3):
        situation = CompleteSituationNode(Situation(memory={'history': [], 'memory_list': ['rule']},
            attributes={'original': index}, instruction=UserInstruction(f'Instruction {index}')),
            stage_id=0, parent=parent, skill_state_ref=SkillStateRef(index + 1))
        if parent is None:
            graph.root_nodes.append(situation)
        else:
            parent.add_child(situation)
        node = AgentNode(situation, graph.get_new_node_id(),
            ValidAgentAnswer(say=f'Original {index}', calls=[], source_node_id=situation.get_id(),
                             agent_step_id=situation.get_step_level()))
        situation.add_child(node)
        node.set_step_summary(StepStatusSummary([], StageSuccess.ONGOING, StageState.OPTIMAL, 0, 0))
        graph.add_new_running_nodes([node])
        graph.node_ended(node.id)
        nodes.append(node)
        parent = node
    end_manager = SimpleNamespace(counter_manager=counters, coaching_manager=manager, coaching_pending=Queue())
    reinjection = BaseAgentCoachingManager(graph, end_manager, logging.getLogger('TEST'))
    counters.set_coaching_success_callback(manager.example_registry.register_successful_attempts)
    try:
        yield SimpleNamespace(manager=manager, counters=counters, graph=graph, nodes=nodes,
                              worker=worker, reinjection=reinjection, end_manager=end_manager, cache=tmp_path)
    finally:
        graph.thread_running = False
        counters.trajectory_available.set()
        graph.thread.join(timeout=2)


@pytest.mark.parametrize('decision', [
    AgentDecision(say='Corrected message'),
    AgentDecision(tool_calls=[ToolCall(name='pick', target_robot_name='left', arguments={'object': 'cup'})]),
    AgentDecision(tool_calls=[ToolCall(name='pick', target_robot_name='left'),
                             ToolCall(name='place', target_robot_name='right', arguments={'target': 'table'})]),
])
def test_manual_intervention_reuses_input_and_agent_materialization(manual_run, decision, monkeypatch):
    run = manual_run
    node = run.nodes[-1]
    request_id = run.manager.submit_manual_intervention(node, decision, 'Wrong choice', 'Use this choice',
                                                       'manual-command', run.counters)
    assert run.manager.shared_state.get_pending_summary() == (0, 0, 1)
    assert run.counters.get_stage_progress(0).coaching == 1
    run.worker.submit.assert_not_called()
    answer, = run.manager.shared_state.get_waiting_answer()
    assert answer.coaching_request_id == request_id
    assert answer.source_metadata['diagnosis']['decision_index'] == 3
    run.reinjection.add_coaching_nodes([answer])
    alternative = run.end_manager.coaching_pending.get_nowait()
    assert alternative.parent.situation.memory == node.parent.situation.memory
    assert alternative.parent.situation.memory is not node.parent.situation.memory
    assert alternative.parent.situation.attributes == node.parent.situation.attributes
    assert alternative.parent.get_skill_state_ref() == node.parent.get_skill_state_ref()
    assert alternative.parent.situation.instruction.get_content() == node.parent.situation.instruction.get_content()
    assert alternative.parent in run.nodes[-2].alternatives
    assert node in node.parent.childs
    assert run.counters.get_stage_progress(0).coaching == 0
    assert run.counters.get_stage_progress(0).pending == 1

    # Use the actual agent correction path without loading model weights.
    agent_source = Path(__file__).resolve().parents[2] / 'agents/full-history-agent/src'
    monkeypatch.syspath_prepend(str(agent_source))
    # These model clients are not used by the correction path and need optional
    # model dependencies. Keep those imports isolated from this integration test.
    for model, name in [('harmony', 'HarmonyCommander'), ('magma', 'MagmaCommander'),
                        ('llama', 'LlamaCommander'), ('qwen', 'QwenCommander')]:
        module = ModuleType(f'full_history_agent.runtime.clients.{model}')
        module.__path__ = [str(agent_source / 'full_history_agent/runtime/clients' / model)]
        setattr(module, name, type(name, (), {}))
        monkeypatch.setitem(sys.modules, module.__name__, module)
    loading = ModuleType('full_history_agent.runtime.clients.loading')
    loading.detect_format = Mock(side_effect=AssertionError('No model loading during correction'))
    monkeypatch.setitem(sys.modules, loading.__name__, loading)
    spec = spec_from_file_location('full_history_agent.runtime.correction_test', agent_source / 'full_history_agent/runtime/agent.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime = module.Runtime.__new__(module.Runtime)
    runtime.commander = Mock()
    runtime.commander.exchanges = []
    runtime.commander.input_elements = [{}]
    runtime.commander._format_batch.return_value = ['prompt']
    runtime.commander.format_coached_response.side_effect = lambda answer: (answer, json.dumps(answer))
    request = AgentRequest(request_id='materialize', inputs=[alternative.parent.agent_input()])
    runtime.validate_request(request)
    output, = runtime.process(request)
    assert output.status == 'completed'
    assert output.output == decision
    runtime.commander.process_batched_entry.assert_not_called()
    alternative.apply_agent_output(output)
    run.graph.add_new_running_nodes([alternative])
    alternative.set_step_summary(StepStatusSummary([], StageSuccess.FINISH, StageState.OPTIMAL,
                                                  len(decision.tool_calls), 0))
    run.graph.node_ended(alternative.id)
    assert candidate_record(alternative).coaching_source == {
        'origin': 'human', 'command_id': 'manual-command', 'node_id': node.id, 'request_id': request_id,
        'diagnosis': {'decision_index': 3, 'reason': 'Wrong choice', 'expected_decision': 'Use this choice'},
    }
    assert not list(run.cache.rglob('*.json'))
    run.counters.add_finished_node(FinishedTrajectory(None, alternative, optimal=True))
    paths = list(run.cache.rglob('*.json'))
    assert len(paths) == 1
    cache_data = json.loads(paths[0].read_text())
    assert cache_data['generator_version'] == __version__
    assert 'schema_version' not in cache_data
    registry = CoachingExampleRegistry(run.manager.example_registry.config, agent_type='full-history-agent')
    registry.configure_scenario('manual', ['First'])
    requests = run.manager.router.build_requests(node, CoachingTerminalEvent.FAILURE, None, [])
    # An old boundary does not prevent the cache from being reloaded by a later request.
    assert requests == []  # Original node was diagnosed by reinjection.
    assert len(registry._buckets) == 1
    assert len(next(iter(registry._buckets.values())).cases) == 1
    exported = run.cache / 'graph'
    exported.mkdir()
    run.graph.export(str(exported))
    (exported / 'config.json').write_text(json.dumps({'generator_version': __version__, 'export_complete': True,
        'roots': [root.storage_id for root in run.graph.root_nodes]}))
    saved = SavedGraph(exported)
    assert saved.candidates[alternative.id].coaching_source == alternative.coaching_source
    assert saved.candidate_inputs[alternative.id].memory == node.parent.situation.memory

    # The viewer matches the submitted command to its alternative in both projections.
    from magma_gen.observation.observer import GraphObserver
    from magma_gen_gui.store import GraphStore
    from magma_gen_gui.catalog import ExportIndex, Run

    store = GraphStore()
    observer = GraphObserver(store.apply)
    observer.publish(alternative)
    observer.tick(force=True)
    assert store.graph()['nodes'][0]['coaching_command_id'] == 'manual-command'
    index = ExportIndex(Run('manual-run', exported, {}, 'finished'))
    assert index.nodes[alternative.id]['coaching_command_id'] == 'manual-command'
    assert index.nodes[node.id]['coaching_command_id'] is None


@pytest.mark.parametrize('boundary', [False, True])
def test_manual_index_respects_previous_diagnostic_boundary(manual_run, boundary):
    if boundary:
        manual_run.nodes[1].mark_trajectory_diagnostic_applied()
    manual_run.manager.submit_manual_intervention(manual_run.nodes[-1], AgentDecision(say='fix'),
        'reason', 'expected', 'index', manual_run.counters)
    answer, = manual_run.manager.shared_state.get_waiting_answer()
    assert answer.source_metadata['diagnosis']['decision_index'] == (2 if boundary else 3)
    # A replacement decision itself can be corrected again.
    manual_run.nodes[-1].mark_created_by_coaching('failure:diagnosis', 'fixed_node')
    manual_run.manager.submit_manual_intervention(manual_run.nodes[-1], AgentDecision(say='again'),
        'reason', 'expected', 'second', manual_run.counters)
    assert manual_run.manager.shared_state.get_pending_summary() == (0, 0, 1)


def test_manual_pruning_preserves_running_requests_and_completed_answers(manual_run):
    run = manual_run
    node = run.nodes[-1]
    waiting, = run.manager.router.build_requests(node, CoachingTerminalEvent.FAILURE, None, [])
    running, = run.manager.router.build_requests(node, CoachingTerminalEvent.FAILURE, None, [])
    run.manager.shared_state.add_novel_trajectory(running)
    assert run.manager.shared_state.take_next_request(1) == running
    run.manager.shared_state.add_novel_trajectory(waiting)
    run.counters.count_coaching_per_stage(0, 2)
    run.manager.submit_manual_intervention(node, AgentDecision(say='first'), 'r', 'e', 'first', run.counters)
    run.manager.submit_manual_intervention(node, AgentDecision(say='second'), 'r', 'e', 'second', run.counters)
    assert run.manager.shared_state.get_pending_summary() == (0, 1, 2)
    assert run.manager.shared_state.running_requests[running.request_id] is running
    answers = run.manager.shared_state.get_waiting_answer()
    assert [answer.traj_solved for answer in answers] == [2, 1]
    run.reinjection.add_coaching_nodes(answers)
    assert run.counters.get_stage_progress(0).coaching == 1
    run.manager.shared_state.abort_request(running, fixed_node=node)
    run.reinjection.add_coaching_nodes(run.manager.shared_state.get_waiting_answer())
    assert run.counters.get_stage_progress(0).coaching == 0


@pytest.mark.parametrize('config, limit', [
    (CoachingConfig(enabled=True), 5),
    (CoachingConfig(enabled=True, max_pending_per_stage=2, max_unproven_per_stage=7), 2),
])
def test_automatic_terminal_and_format_coaching_share_configured_pending_budget(manual_run, config, limit):
    run = manual_run
    coaching = Mock()
    coaching.enqueue_terminal_node.return_value = 1
    coaching.enqueue_format_node.return_value = 1
    end = NodeEndManager(run.graph, coaching, run.worker, run.counters, config)
    node = run.nodes[-1]
    for _ in range(limit):
        assert end._try_enqueue_terminal_coaching(node, CoachingTerminalEvent.FAILURE, 0, None, []) == 1
    assert run.counters.get_coaching_budget(0).pending == limit
    assert end._try_enqueue_terminal_coaching(node, CoachingTerminalEvent.FAILURE, 0, None, []) == 0
    assert end.try_enqueue_format_coaching(node) == 0
    assert coaching.enqueue_terminal_node.call_count == limit
    coaching.enqueue_format_node.assert_not_called()


def test_unproven_budget_blocks_completed_attempts_until_coaching_produces_success(manual_run):
    run = manual_run
    coaching = Mock()
    coaching.enqueue_format_node.return_value = 1
    config = CoachingConfig(enabled=True, max_unproven_per_stage=2)
    end = NodeEndManager(run.graph, coaching, run.worker, run.counters, config)
    attempt_id = run.counters.register_completed_coaching(0, track_future_success=True)
    run.counters.register_completed_coaching(0, track_future_success=False)
    assert run.counters.get_coaching_budget(0).pending == 0
    assert end.try_enqueue_format_coaching(run.nodes[-1]) == 0
    coaching.enqueue_format_node.assert_not_called()

    # An unrelated stage success does not prove either coaching attempt.
    run.counters.add_finished_node(FinishedTrajectory(None, run.nodes[0], optimal=True))
    assert end.try_enqueue_format_coaching(run.nodes[-1]) == 0
    run.nodes[1].add_coaching_attempt_id(attempt_id)
    run.counters.add_finished_node(FinishedTrajectory(None, run.nodes[1], optimal=True))
    assert run.counters.get_coaching_budget(0).unproven == 1
    assert end.try_enqueue_format_coaching(run.nodes[-1]) == 1
    assert run.counters.get_coaching_budget(0).unproven == 2
    assert end.try_enqueue_format_coaching(run.nodes[-1]) == 0
    coaching.enqueue_format_node.assert_called_once()


def test_manual_intervention_is_accepted_when_automatic_coaching_budget_is_exhausted(manual_run):
    run = manual_run
    config = CoachingConfig(enabled=True)
    run.counters.count_coaching_per_stage(0, config.max_pending_per_stage)
    end = NodeEndManager(run.graph, run.manager, run.worker, run.counters, config)
    assert end.try_enqueue_format_coaching(run.nodes[-1]) == 0
    request_id = run.manager.submit_manual_intervention(run.nodes[-1], AgentDecision(say='manual'),
        'reason', 'expected', 'budget-exempt', run.counters)
    answer, = run.manager.shared_state.get_waiting_answer()
    assert answer.coaching_request_id == request_id
    assert run.counters.get_coaching_budget(0).pending == config.max_pending_per_stage + 1
    run.worker.submit.assert_not_called()


@pytest.mark.parametrize('invalid', ['running', 'bad', 'internal', 'missing_summary', 'empty', 'mixed', 'reason', 'expected'])
def test_manual_rejects_invalid_input_before_reservation(manual_run, invalid):
    node = manual_run.nodes[-1]
    decision = AgentDecision(say='fix')
    reason, expected = 'r', 'e'
    if invalid == 'running':
        node.execution_finished = False
    elif invalid == 'bad':
        node.answer = BadAgentAnswer('', '', 'invalid', 0, 0)
    elif invalid == 'internal':
        node.mark_internal_execution()
    elif invalid == 'missing_summary':
        node.step_summary = None
    elif invalid == 'empty':
        decision = AgentDecision(say=' ')
    elif invalid == 'mixed':
        decision = AgentDecision(say=' ', tool_calls=[ToolCall(name='pick', target_robot_name='left')])
    elif invalid == 'reason':
        reason = ' '
    elif invalid == 'expected':
        expected = ' '
    with pytest.raises(ValueError):
        manual_run.manager.submit_manual_intervention(node, decision, reason, expected, 'invalid', manual_run.counters)
    assert manual_run.counters.get_stage_progress(0).coaching == 0
    assert manual_run.manager.shared_state.get_pending_summary() == (0, 0, 0)
    assert not manual_run.manager.example_registry._request_states


def test_manual_rolls_back_candidate_and_counter_on_publication_failure(manual_run, monkeypatch):
    monkeypatch.setattr(manual_run.manager.shared_state, 'complete_request', Mock(side_effect=RuntimeError('publication')))
    with pytest.raises(RuntimeError, match='publication'):
        manual_run.manager.submit_manual_intervention(manual_run.nodes[-1], AgentDecision(say='fix'),
            'r', 'e', 'rollback', manual_run.counters)
    assert manual_run.counters.get_stage_progress(0).coaching == 0
    assert not manual_run.manager.example_registry._request_states


@pytest.mark.parametrize('register', [False, True])
def test_manual_cache_requires_success_and_respects_bucket_limit(manual_run, register):
    run = manual_run
    run.manager.example_registry.config = replace(run.manager.example_registry.config, register_successful=register)
    for index in range(7):
        request_id = run.manager.submit_manual_intervention(run.nodes[-1], AgentDecision(say=f'fix {index}'),
            f'reason {index}', f'expected {index}', str(index), run.counters)
        run.manager.example_registry.bind_attempt(index, request_id)
        if index != 0:  # Failed first attempt must never be saved.
            run.manager.example_registry.register_successful_attempts({index})
        assert len(list(run.cache.rglob('*.json'))) == (min(index, 5) if register else 0)


def test_graph_index_retains_completed_nodes_and_resets(manual_run):
    graph = manual_run.graph
    assert graph.get_node(manual_run.nodes[0].id) is manual_run.nodes[0]
    assert not graph.running
    with pytest.raises(ValueError, match='Unknown agent node'):
        graph.get_node(999)
    graph.reset()
    with pytest.raises(ValueError, match='Unknown agent node'):
        graph.get_node(manual_run.nodes[0].id)


def test_control_ownership_expiration_idempotency_and_shutdown(monkeypatch):
    now = [100.0]
    monkeypatch.setattr('magma_gen_gui.control.monotonic', lambda: now[0])
    control = RunControl()
    control.exchange(ControlStatus(available=True), [])
    enable = ViewerCommand(command_id='enable', session_id='tab', kind='coach_mode', enabled=True)
    assert control.submit(enable)['status'] == 'pending'
    assert control.exchange(ControlStatus(available=True), []).commands == [enable]
    with pytest.raises(ValueError, match='Another tab'):
        control.submit(enable.model_copy(update={'command_id': 'other', 'session_id': 'other'}))
    control.exchange(ControlStatus(available=True, coach_mode_active=True, session_id='tab'),
                     [CommandResult(command_id='enable', status='accepted')])
    assert control.submit(enable)['status'] == 'accepted'
    with pytest.raises(ValueError, match='different content'):
        control.submit(enable.model_copy(update={'enabled': False}))
    now[0] = 119.0
    control.presence('tab')
    now[0] = 138.0
    control.expire_presence()
    assert control.status.coach_mode_active
    now[0] = 139.0
    control.expire_presence()
    assert not control.status.coach_mode_active
    with pytest.raises(ValueError, match='no longer active'):
        control.presence('tab')
    control.close()
    control.exchange(ControlStatus(available=True, coach_mode_active=True, session_id='tab'), [])
    assert not control.status.accepting
    with pytest.raises(ValueError, match='stopped accepting'):
        control.submit(enable.model_copy(update={'command_id': 'late'}))


def test_runner_confirmed_hold_expires_and_closed_transport_rejects(manual_run, monkeypatch):
    now = [100.0]
    monkeypatch.setattr('magma_gen.runners.base_gen_runner.time', SimpleNamespace(monotonic=lambda: now[0]))
    client = ViewerClient('http://unused', {'run_id': 'run'})
    client.session_id, client.present_until = 'tab', 120.0
    client.commands.append(ViewerCommand(command_id='on', session_id='tab', kind='coach_mode', enabled=True))
    runner = SimpleNamespace(viewer_client=client, manual_coaching_available=True, coach_mode_active=False,
        coach_session_id=None, coach_present_until=0.0, coaching_manager=manual_run.manager,
        data_manager=manual_run.graph, counter_manager=manual_run.counters,
        agent_manager=SimpleNamespace(still_running=lambda: True, has_coaching_pending=lambda: False),
        progress_logger=Mock(), _task_description={'stages_description': [{}]})
    monkeypatch.setattr(manual_run.graph, 'keep_alive', lambda: False)
    monkeypatch.setattr(manual_run.counters, 'all_stage_done', lambda stages: True)
    assert GenerationRunner._process_viewer_commands(runner)
    assert client.results['on'].status == 'accepted'
    assert client.control_status.coach_mode_active
    assert GenerationRunner.keep_alive(runner)
    manual_run.manager.shared_state.set_fatal_error(RuntimeError('fatal manager'))
    with pytest.raises(RuntimeError, match='fatal manager'):
        GenerationRunner.keep_alive(runner)
    manual_run.manager.shared_state.fatal_error = None
    now[0] = 120.0
    assert GenerationRunner._process_viewer_commands(runner)
    assert not GenerationRunner.keep_alive(runner)
    client.commands.append(ViewerCommand(command_id='late', session_id='tab', kind='coach_mode', enabled=True))
    client.stop_accepting()
    assert client.results['late'].status == 'rejected'
    assert client.take_commands()[0] == []
    assert not client.control_status.accepting


def test_viewer_http_commands_wait_for_ack_and_reject_other_runs(tmp_path):
    app = create_app(tmp_path)
    with TestClient(app) as client:
        assert client.get('/api/health').json() == {'service': 'magma-gen-viewer'}
        metadata = {'run_id': 'run', 'path': str(tmp_path / 'generation'), 'scenario': 'manual',
                    'target': 'simple', 'target_kind': 'task', 'generator_version': __version__}
        assert client.post('/api/runs', json=metadata).status_code == 200
        batch = {'sequence': 1, 'events': [], 'control_status': ControlStatus(available=True).model_dump(), 'results': []}
        assert client.post('/api/runs/run/events', json=batch).status_code == 200
        command = ViewerCommand(command_id='on', session_id='tab', kind='coach_mode', enabled=True).model_dump()
        assert client.post('/api/runs/run/commands', json=command).json()['status'] == 'pending'
        assert client.post('/api/runs/foreign/commands', json=command).status_code == 409
        batch['sequence'] = 2
        delivered = client.post('/api/runs/run/events', json=batch).json()
        assert delivered['commands'] == [command]
        batch['sequence'] = 3
        assert client.post('/api/runs/run/events', json=batch).json()['commands'] == [command]
        batch['control_status'] = ControlStatus(available=True, coach_mode_active=True, session_id='tab').model_dump()
        batch['results'] = [CommandResult(command_id='on', status='accepted').model_dump()]
        batch['sequence'] = 4
        assert not client.post('/api/runs/run/events', json=batch).json()['commands']
        assert client.get('/api/runs/run/commands/on').json()['status'] == 'accepted'
        assert client.post('/api/runs/run/commands', json=command).json()['status'] == 'accepted'
        assert client.post('/api/runs/run/coach-presence', json={'session_id': 'tab'}).status_code == 200
        assert client.post('/api/runs/run/coach-presence', json={'session_id': 'foreign'}).status_code == 409
        batch['control_status'] = ControlStatus(available=True, accepting=False).model_dump()
        batch['sequence'] = 5
        client.post('/api/runs/run/events', json=batch)
        command['command_id'] = 'late'
        assert client.post('/api/runs/run/commands', json=command).status_code == 409


@pytest.mark.parametrize('node_kind', ['valid', 'unknown', 'running', 'internal', 'invalid', 'missing_snapshot'])
def test_runner_authoritatively_validates_manual_commands(manual_run, node_kind):
    run = manual_run
    node = run.nodes[-1]
    client = ViewerClient('http://unused', {'run_id': 'run'})
    client.session_id, client.present_until = 'tab', monotonic() + 20
    if node_kind == 'running':
        node.execution_finished = False
    elif node_kind == 'internal':
        node.mark_internal_execution()
    elif node_kind == 'invalid':
        node.answer = BadAgentAnswer('', '', 'invalid', 0, 0)
    snapshots = Mock()
    if node_kind == 'missing_snapshot':
        snapshots.get_saved_node_dict.side_effect = RuntimeError('Snapshot unavailable')
    runner = SimpleNamespace(viewer_client=client, manual_coaching_available=True, coach_mode_active=True,
        coach_session_id='tab', coach_present_until=client.present_until, data_manager=run.graph,
        coaching_manager=run.manager, counter_manager=run.counters,
        tools_executor=SimpleNamespace(env_execution_manager=snapshots),
        agent_manager=SimpleNamespace(skill_manager=Mock()))
    client.commands.append(ViewerCommand(command_id='correct', session_id='tab', kind='intervention',
        node_id=999 if node_kind == 'unknown' else node.id,
        decision=AgentDecision(say='corrected'), reason='reason', expected_decision='expected'))
    GenerationRunner._process_viewer_commands(runner)
    assert client.results['correct'].status == ('accepted' if node_kind == 'valid' else 'rejected')
    assert run.counters.get_stage_progress(0).coaching == (1 if node_kind == 'valid' else 0)


def test_http_transport_retransmission_creates_only_one_intervention(manual_run, monkeypatch):
    run = manual_run
    app = create_app(run.cache)
    viewer = ViewerClient('http://testserver', {'run_id': 'run'})
    runner = SimpleNamespace(viewer_client=viewer, manual_coaching_available=True,
        coach_mode_active=False, coach_session_id=None, coach_present_until=0.0,
        data_manager=run.graph, coaching_manager=run.manager, counter_manager=run.counters,
        tools_executor=SimpleNamespace(env_execution_manager=Mock()),
        agent_manager=SimpleNamespace(skill_manager=Mock()))
    with TestClient(app) as http:
        http.post('/api/runs', json={'run_id': 'run', 'path': str(run.cache / 'generation'),
            'scenario': 'manual', 'target': 'simple', 'target_kind': 'task', 'generator_version': __version__})
        monkeypatch.setattr('magma_gen.observation.client.requests.post', http.post)
        viewer.set_control_status(ControlStatus(available=True))
        viewer.apply([])
        viewer.thread.start()
        try:
            deadline = monotonic() + 10
            while not app.state.catalog.controls['run'].status.available:
                assert monotonic() < deadline
                sleep(.01)
            mode = ViewerCommand(command_id='enable', session_id='tab', kind='coach_mode', enabled=True)
            assert http.post('/api/runs/run/commands', json=mode.model_dump()).status_code == 202
            while http.get('/api/runs/run/commands/enable').json()['status'] == 'pending':
                assert monotonic() < deadline
                GenerationRunner._process_viewer_commands(runner)
                sleep(.01)
            command = ViewerCommand(command_id='human', session_id='tab', kind='intervention',
                node_id=run.nodes[-1].id, decision=AgentDecision(say='fixed'), reason='r', expected_decision='e')
            assert http.post('/api/runs/run/commands', json=command.model_dump()).json()['status'] == 'pending'
            assert http.post('/api/runs/run/commands', json=command.model_dump()).json()['status'] == 'pending'
            while http.get('/api/runs/run/commands/human').json()['status'] == 'pending':
                assert monotonic() < deadline
                GenerationRunner._process_viewer_commands(runner)
                sleep(.01)
            assert http.post('/api/runs/run/commands', json=command.model_dump()).json()['status'] == 'accepted'
            assert run.manager.shared_state.get_pending_summary() == (0, 0, 1)
            assert run.counters.get_stage_progress(0).coaching == 1
            run.worker.submit.assert_not_called()
        finally:
            viewer.stop_accepting()
            viewer.close(completed=False)
        assert not viewer.thread.is_alive()
        assert not viewer.failed.is_set()


@pytest.mark.parametrize('flag', ['--coaching-provider', '--coaching-endpoint'])
def test_cli_rejects_retired_human_provider_flags(monkeypatch, flag):
    from magma_gen.launch import parse_args
    monkeypatch.setattr(sys, 'argv', ['magma-gen', flag, 'old'])
    with pytest.raises(SystemExit):
        parse_args()


def test_viewer_receives_execution_summary_when_tool_node_finishes(manual_run):
    from magma_core.domain import Call
    from magma_gen.observation.observer import GraphObserver
    from magma_gen_gui.store import GraphStore

    run = manual_run
    node = run.nodes[-1]
    node.answer = ValidAgentAnswer(node.parent.get_id(), node.get_step_level(), '',
                                  [Call('pick', {'object': 'cup'}, 'left')])
    node.execution_finished = False
    node.step_summary = None
    store = GraphStore()
    observer = GraphObserver(store.apply)
    observer.publish(node)
    observer.tick(force=True)
    running = store.node(node.id)
    assert running['status'] == 'ongoing'
    assert not running['execution_finished']

    run.graph.add_new_running_nodes([node])
    run.graph.node_ended(node.id)
    node.set_executed_answer(node.answer)
    observer.tick(force=True)
    finished = store.node(node.id)
    assert finished['status'] == 'finished'
    assert finished['execution_finished']
    assert finished['execution'] == {}

    # Node termination adds the summary after removing the node from running.
    # Even an ongoing stage must publish this update; no stage success is needed.
    node.set_step_summary(StepStatusSummary([], StageSuccess.ONGOING, StageState.OPTIMAL, 1, 0))
    observer.tick(force=True)
    ready = store.node(node.id)
    assert ready['revision'] > finished['revision']
    assert ready['execution']['tool_calls'] == 1
    assert ready['execution_finished']
    assert ready['kind'] == 'agent'
    assert ready['response_status'] == 'completed'
    assert ready['output']['tool_calls'][0]['name'] == 'pick'
    assert not ready['coaching']['type_coaching']
    request_id = run.manager.submit_manual_intervention(node, AgentDecision(say='corrected'),
        'Wrong tool', 'Use the corrected decision', 'completed-tool', run.counters)
    answer, = run.manager.shared_state.get_waiting_answer()
    assert answer.coaching_request_id == request_id
