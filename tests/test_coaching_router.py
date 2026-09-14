"""Coaching session wiring; no backend or HTTP server is started."""
from types import SimpleNamespace
from unittest.mock import Mock

from magma_core.protocol.agent_coaching import CoachingSessionConfig
from magma_gen.coaching.remote import RemoteCoaching


def test_remote_coaching_configures_and_closes_its_session(monkeypatch):
    response = SimpleNamespace(raise_for_status=lambda: None)
    put = Mock(return_value=response)
    delete = Mock(return_value=response)
    monkeypatch.setattr('magma_gen.coaching.remote.requests.put', put)
    monkeypatch.setattr('magma_gen.coaching.remote.requests.delete', delete)
    config = CoachingSessionConfig(provider='human', endpoint='http://human.example')
    coaching = RemoteCoaching('http://agent.example/', ['failure'], 'run/a', config, Mock())
    try:
        assert put.call_args.args == ('http://agent.example/v1/coaching/sessions/run%2Fa',)
        assert CoachingSessionConfig.model_validate(put.call_args.kwargs['json']) == config
        assert not coaching.submit('format', None, None, None)
    finally:
        coaching.close()
    coaching.close()
    delete.assert_called_once_with('http://agent.example/v1/coaching/sessions/run%2Fa', timeout=360)
