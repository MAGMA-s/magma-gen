"""Manual coaching, graph reinjection, cache and in-process HTTP integration."""
import json
import logging
from queue import Queue
from threading import Condition, Event
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from magma_core.configs import BackendConfig, CoachingConfig, CoachingExamplesConfig, MAGMAConfig
from magma_core.protocol.agent_coaching import CoachingLog, CoachingSessionConfig, SpecializedCoachingRequest
from magma_gen.coaching.remote import RemoteCoaching
from magma_gen import __version__
from magma_core.protocol.agent import AgentDecision, AgentOutput, AgentRequest, ToolCall
from magma_core.simulation.agents import BadAgentAnswer, ValidAgentAnswer
from magma_core.simulation.data_structures import Situation, StageState, StageSuccess, UserInstruction
from magma_core.simulation.skills import SkillStateRef
from magma_gen.agents.base.agent_coaching import BaseAgentCoachingManager
from magma_gen.agents.base.generic_agent import BaseAgentManager
from magma_gen.coaching.coach_base import CoachingBuildContext
from magma_gen.coaching.coach_structure import CoachingTerminalEvent, DiagnosisResult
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


@pytest.mark.parametrize('failed_component', ['LMWorkerPool', 'GraphManager', 'CoachingManager', 'ToolsGenExecutor', 'BaseAgentManager'])
def test_runner_initialization_failure_closes_already_created_resources(tmp_path, monkeypatch, failed_component):
    config = MAGMAConfig(backends={'test': BackendConfig('ollama', 'http://llm.example', 'model', {})},
        generate={'nb_branch': 1, 'nb_env': 1, 'nb_max_update': 2,
                  'max_start_per_stage': 1, 'randomized': False}, benchmark={},
        coaching=CoachingConfig(enabled=True), magma_agent_address='http://agent.example',
        magma_planner_address='http://planner.example')
    response = Mock()
    response.json.return_value = {'protocol_version': '2.0', 'agent_id': 'full-history-agent',
        'agent_version': 'test', 'capabilities': {'inference': True, 'coaching': True},
        'coaching_resume': True, 'specialized_coaching': ['failure']}
    monkeypatch.setattr('magma_gen.runners.base_gen_runner.requests.get', Mock(return_value=response))
    monkeypatch.setattr('magma_gen.runners.base_gen_runner.setup_logging', Mock())
    remote, worker, graph, coaching, executor, agent = [Mock() for _ in range(6)]
    graph.thread.is_alive.return_value = False
    coaching.thread.is_alive.return_value = False
    coaching.shared_state.dispatch_condition = Condition()
    components = {'RemoteCoaching': remote, 'LMWorkerPool': worker, 'GraphManager': graph,
        'CoachingManager': coaching, 'ToolsGenExecutor': executor, 'BaseAgentManager': agent}
    failure = RuntimeError(f'Failed {failed_component}')
    factories = {}
    for name, component in components.items():
        factories[name] = Mock(side_effect=failure) if name == failed_component else Mock(return_value=component)
        monkeypatch.setattr(f'magma_gen.runners.base_gen_runner.{name}', factories[name])

    class InitializationRunner(GenerationRunner):
        def run(self):
            raise AssertionError('Initialization only')

    viewer = Mock()
    with pytest.raises(RuntimeError) as error:
        InitializationRunner(config, str(tmp_path), viewer_client=viewer, run_metadata={'run_id': 'test'})
    assert error.value is failure
    remote.close.assert_called_once()
    viewer.stop_accepting.assert_called_once()
    if failed_component != 'LMWorkerPool':
        worker.close.assert_called_once()
    else:
        worker.close.assert_not_called()
    if failed_component in {'CoachingManager', 'ToolsGenExecutor', 'BaseAgentManager'}:
        assert graph.thread_running is False
    if failed_component in {'ToolsGenExecutor', 'BaseAgentManager'}:
        assert coaching.thread_running is False
        coaching.example_registry.clear_pending.assert_called_once()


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


@pytest.mark.parametrize('kind', ['failure', 'suboptimal', 'format'])
@pytest.mark.parametrize('outcome', ['corrected', 'abandoned', 'error', 'wrong_request', 'wrong_anchor', 'connection_error'])
def test_remote_correction_preserves_context_and_rejects_invalid_replies(manual_run, monkeypatch, kind, outcome):
    run = manual_run
    request, = run.manager.router.build_requests(run.nodes[-1], CoachingTerminalEvent.FAILURE, None, ['Cup not picked'])
    context = CoachingBuildContext('Pick the cup', [], [], coaching_hint='Use the left robot')
    diagnosis = DiagnosisResult(2, 'Wrong decision', 'Pick the cup') if kind == 'failure' else None
    selected = run.nodes[1] if diagnosis else run.nodes[-1]
    transmitted: list[SpecializedCoachingRequest] = []
    correction = AgentDecision(tool_calls=[ToolCall(name='pick', target_robot_name='left', arguments={'object': 'cup'})])

    def respond(url: str, *, json: dict, timeout: float):
        assert url == 'http://agent.example/v1/coaching'
        assert timeout == 360
        wire = SpecializedCoachingRequest.model_validate(json)
        transmitted.append(wire)
        if outcome == 'connection_error':
            from requests import ConnectionError
            raise ConnectionError('Agent disconnected')
        status = outcome if outcome in {'abandoned', 'error'} else 'corrected'
        data = {'request_id': 'other-request' if outcome == 'wrong_request' else wire.request_id,
                'status': status, 'logs': [{'coaching_type': kind, 'content': 'Deterministic coaching'}]}
        if status == 'corrected':
            data['proposals'] = [{'reinjection_point_id': 'unknown' if outcome == 'wrong_anchor' else 'replacement',
                                 'extra_keys': {'kind': 'replace_decision', 'decision': correction.model_dump(mode='json')}}]
        else:
            data['reason'] = 'No valid correction'
        response = Mock()
        response.json.return_value = data
        return response

    monkeypatch.setattr('magma_gen.coaching.remote.requests.put', Mock())
    monkeypatch.setattr('magma_gen.coaching.remote.requests.delete', Mock())
    monkeypatch.setattr('magma_gen.coaching.remote.requests.post', respond)
    finished = Event()
    coach = Mock()
    coach.shared_state.has_request.return_value = True
    coach._complete_request.side_effect = lambda *args, **kwargs: finished.set()
    coach._abort_request.side_effect = lambda *args, **kwargs: finished.set()
    logs = Mock()
    config = CoachingSessionConfig(backends={'test': {'type': 'ollama', 'endpoint': 'http://llm.example', 'default_model': 'model'}})
    remote = RemoteCoaching('http://agent.example', [kind], 'run', config, logs)
    try:
        assert remote.submit(kind, request, context, coach, diagnosis)
        assert finished.wait(2), 'Coaching callback did not complete'
    finally:
        remote.close()
    wire, = transmitted
    assert wire.kind == kind
    assert wire.stage.goal == context.goal_description
    assert wire.stage.hint == context.coaching_hint
    assert wire.active_errors[0].description == 'Cup not picked'
    assert [step.id for step in wire.trajectory] == [node.id for node in run.nodes]
    assert wire.target_step_id == selected.id
    for step, node in zip(wire.trajectory, run.nodes):
        assert step.input.memory == node.parent.situation.memory
        assert step.input.attributes == node.parent.situation.attributes
        assert step.input.instruction.content == node.parent.situation.instruction.get_content()
        assert step.output.say == node.answer.say
        assert step.execution
    if diagnosis:
        assert wire.diagnosis.explanation == diagnosis.explanation
        assert wire.diagnosis.expected_decision == diagnosis.recommended_repair
    if outcome == 'corrected':
        coach._abort_request.assert_not_called()
        coach._complete_request.assert_called_once()
        injection = coach._complete_request.call_args.kwargs['main']
        assert injection.input_situation is selected.parent
        assert injection.extra_keys['decision'] == correction.model_dump(mode='json')
        logs.assert_called_once_with(CoachingLog(coaching_type=kind, content='Deterministic coaching'))
    else:
        coach._complete_request.assert_not_called()
        coach._abort_request.assert_called_once_with(request, fixed_node=selected)
        assert logs.called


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

    # Exercise Gen's HTTP response validation, graph registration and skill
    # handoff with a deterministic agent response; no agent package is imported.
    def materialize(url: str, *, json: dict, timeout: float):
        assert url == 'http://agent.example/v1/responses'
        request = AgentRequest.model_validate(json)
        original_input, = request.inputs
        assert original_input.memory == node.parent.situation.memory
        assert original_input.attributes == node.parent.situation.attributes
        assert original_input.extra_keys['coaching']['kind'] == 'replace_decision'
        output = AgentOutput(request_id=request.request_id, source_id=original_input.id,
            candidate_index=0, status='completed', memory=original_input.memory,
            output=AgentDecision.model_validate(original_input.extra_keys['coaching']['decision']))
        response = Mock()
        response.json.return_value = [output.model_dump(mode='json')]
        return response

    monkeypatch.setattr('magma_gen.agents.base.generic_agent.requests.post', materialize)
    agent = BaseAgentManager('http://agent.example', 1, run.graph, run.end_manager, skill_types=[])
    agent.skill_manager = Mock()
    answers = agent._send_coaching_pending([alternative])
    agent._register_agent_answers(answers)
    agent.agent_coaching_manager.complete_coaching_pending_nodes([alternative])
    assert run.counters.get_stage_progress(0).pending == 0
    assert run.counters.get_stage_progress(0).running == 1
    assert alternative.answer.say == decision.say
    assert [call.name for call in alternative.answer.get_action()] == [call.name for call in decision.tool_calls]
    registrations = agent.skill_manager.register.call_args.args[0]
    assert registrations[alternative.id].state_ref == node.parent.get_skill_state_ref()
    assert registrations[alternative.id].execution_context.attributes == node.parent.situation.attributes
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


@pytest.mark.parametrize('duplicate', ['within_batch', 'running', 'completed'])
def test_graph_rejects_duplicate_nodes_before_changing_counters(manual_run, duplicate):
    run = manual_run
    node = AgentNode(run.nodes[-1].parent, run.graph.get_new_node_id(), run.nodes[-1].answer)
    if duplicate == 'within_batch':
        batch = [node, node]
    elif duplicate == 'running':
        run.graph.add_new_running_nodes([node])
        batch = [node]
    else:
        batch = [run.nodes[-1]]
    before = run.counters.get_stage_progress(0)
    registered = dict(run.graph.nodes_by_id)
    with pytest.raises(ValueError, match='unique'):
        run.graph.add_new_running_nodes(batch)
    assert run.counters.get_stage_progress(0) == before
    assert run.graph.nodes_by_id == registered
    if duplicate == 'running':
        run.graph.node_ended(node.id)
        with pytest.raises(KeyError):
            run.graph.node_ended(node.id)
        assert run.counters.get_stage_progress(0).running == 0


def test_graph_batch_runs_only_valid_agent_candidates(manual_run, monkeypatch):
    run = manual_run
    run.end_manager.try_enqueue_format_coaching = Mock(return_value=1)
    agent = BaseAgentManager('http://agent.example', 4, run.graph, run.end_manager, skill_types=[])
    agent.skill_manager = Mock()
    agent.skill_manager.get_api.return_value = []
    run.graph.start_root_nodes([run.nodes[0].parent.situation.copy_with()], [SkillStateRef(10)])
    run.graph.start_pending_updates()
    work, = run.graph.extract_pending_work(1)
    assert run.counters.get_stage_progress(0).pending == 1

    def respond(url: str, *, json: dict, timeout: float):
        request = AgentRequest.model_validate(json)
        entry, = request.inputs
        assert entry.num_outputs == 4
        common = {'request_id': request.request_id, 'source_id': entry.id, 'memory': entry.memory}
        outputs = [
            {**common, 'candidate_index': 0, 'status': 'completed', 'output': {'say': 'Done'}},
            {**common, 'candidate_index': 1, 'status': 'completed', 'output': {'tool_calls': [
                {'name': 'pick', 'target_robot_name': 'left', 'arguments': {'object': 'cup'}}]}},
            {**common, 'candidate_index': 2, 'status': 'completed', 'output': {'say': 'Mixed', 'tool_calls': [
                {'name': 'pick', 'target_robot_name': 'left'}]}},
            {**common, 'candidate_index': 3, 'status': 'error', 'error': {'code': 'format', 'message': 'Malformed output'}},
        ]
        response = Mock()
        response.json.return_value = outputs
        return response

    monkeypatch.setattr('magma_gen.agents.base.generic_agent.requests.post', respond)
    answers = agent._send_pending_to_model([work.situation_node])
    agent._register_agent_answers(answers)
    run.graph.end_pending_updates()
    assert len(work.situation_node.childs) == 4
    assert len(answers) == 2
    assert all(isinstance(answer, ValidAgentAnswer) for answer in answers.values())
    assert run.counters.get_stage_progress(0).running == 2
    assert run.counters.get_stage_progress(0).pending == 0
    assert run.end_manager.try_enqueue_format_coaching.call_count == 2
    assert set(agent.skill_manager.register.call_args.args[0]) == set(answers)
    invalid = work.situation_node.childs[2:]
    assert all(isinstance(node.answer, BadAgentAnswer) for node in invalid)
    assert all(node.id not in run.graph.nodes_by_id for node in invalid)
    for node_id in answers:
        run.graph.node_ended(node_id)
    assert run.counters.get_stage_progress(0).running == 0


@pytest.mark.parametrize('invalid', ['request_id', 'source_id', 'candidate_index', 'missing', 'duplicate', 'extra', 'json', 'connection'])
def test_invalid_agent_http_response_fails_before_graph_mutation(manual_run, monkeypatch, invalid):
    from requests import ConnectionError

    run = manual_run
    agent = BaseAgentManager('http://agent.example', 1, run.graph, run.end_manager, skill_types=[])
    agent.skill_manager = Mock()
    agent.skill_manager.get_api.return_value = []
    situation = run.nodes[-1].parent
    before = list(situation.childs)
    registered = dict(run.graph.nodes_by_id)

    def respond(url: str, *, json: dict, timeout: float):
        request = AgentRequest.model_validate(json)
        if invalid == 'connection':
            raise ConnectionError('Server unavailable')
        output = AgentOutput(request_id=request.request_id, source_id=request.inputs[0].id,
            candidate_index=0, status='completed', output=AgentDecision(say='Done')).model_dump(mode='json')
        if invalid in {'request_id', 'source_id', 'candidate_index'}:
            output[invalid] = 'wrong-request' if invalid == 'request_id' else 99
        if invalid == 'extra':
            output['unknown_field'] = True
        data = [] if invalid == 'missing' else [output, output] if invalid == 'duplicate' else [output]
        response = Mock()
        if invalid == 'json':
            response.json.side_effect = ValueError('Invalid JSON')
        else:
            response.json.return_value = data
        return response

    monkeypatch.setattr('magma_gen.agents.base.generic_agent.requests.post', respond)
    with pytest.raises((ValueError, RuntimeError)):
        agent._send_pending_to_model([situation])
    assert situation.childs == before
    assert run.graph.nodes_by_id == registered
    assert run.counters.get_stage_progress(0).running == 0
    agent.skill_manager.register.assert_not_called()


def test_agent_background_failure_is_reported_to_runner_without_starting_thread(manual_run, monkeypatch):
    run = manual_run
    agent = BaseAgentManager('http://agent.example', 1, run.graph, run.end_manager, skill_types=[])
    agent.skill_manager = Mock()
    agent.skill_manager.get_api.return_value = []
    run.graph.start_root_nodes([run.nodes[0].parent.situation.copy_with()], [SkillStateRef(10)])
    failure = RuntimeError('Transport failed')
    monkeypatch.setattr(agent, 'send_to_container', Mock(side_effect=failure))
    agent._periodic_computing_of_actions(interval=0)
    assert not agent.thread_running
    assert not agent.thread.is_alive()
    with pytest.raises(RuntimeError, match='Transport failed') as error:
        agent.still_running()
    assert error.value is failure
    assert not run.graph.running


def test_graph_background_failure_overrides_pending_work(manual_run):
    graph = manual_run.graph
    graph.thread_running = False
    manual_run.counters.trajectory_available.set()
    graph.thread.join(timeout=2)
    graph.enqueue_model_work(manual_run.nodes[0].parent)
    graph.thread_exception = RuntimeError('Trajectory release failed')
    with pytest.raises(RuntimeError, match='Trajectory release failed'):
        graph.keep_alive()


@pytest.mark.parametrize('invalid', ['cycle', 'duplicate_root', 'duplicate_candidate', 'parent'])
def test_runtime_graph_export_rejects_invalid_topology_before_writing(manual_run, invalid):
    run = manual_run
    root = run.graph.root_nodes[0]
    if invalid == 'cycle':
        run.nodes[-1].alternatives.append(root)
    elif invalid == 'duplicate_root':
        run.graph.root_nodes.append(root)
    elif invalid == 'duplicate_candidate':
        run.nodes[-1].id = run.nodes[0].id
    else:
        run.nodes[-1].parent = root
    folder = run.cache / 'export'
    folder.mkdir()
    with pytest.raises(ValueError):
        run.graph.export(str(folder))
    assert not list(folder.iterdir())


def test_graph_reset_clears_pending_update_batches(manual_run):
    graph = manual_run.graph
    graph.enqueue_model_work(manual_run.nodes[0].parent)
    graph.start_pending_updates()
    graph.extract_pending_work(1)
    assert graph.updating_env
    graph.reset()
    assert not graph.updating_env
    assert not graph.update
    assert not graph.root_nodes
    assert not graph.has_pending()
    assert not graph.nodes_by_id
    assert graph.get_new_node_id() == 1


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


@pytest.mark.parametrize('flag', ['--coaching-provider', '--coaching-endpoint', '--scenarios', '-s'])
def test_cli_rejects_retired_or_unimplemented_options(monkeypatch, flag):
    from magma_gen.launch import parse_args
    monkeypatch.setattr(sys, 'argv', ['magma-gen', flag, 'old'])
    with pytest.raises(SystemExit):
        parse_args()


def test_viewer_receives_execution_summary_when_tool_node_finishes(manual_run):
    from magma_core.domain import Call
    from magma_gen.observation.observer import GraphObserver
    from magma_gen_gui.store import GraphStore

    run = manual_run
    parent = run.nodes[-1].parent
    node = AgentNode(parent, run.graph.get_new_node_id(),
        ValidAgentAnswer(parent.get_id(), parent.get_step_level(), '',
                         [Call('pick', {'object': 'cup'}, 'left')]))
    parent.add_child(node)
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
