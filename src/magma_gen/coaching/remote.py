"""Queue specialized coaching with bounded HTTP concurrency."""
from __future__ import annotations
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Literal
import logging
from uuid import uuid4
from urllib.parse import quote
from magma_core.workers.coaching_logs import CoachingLogWriter
import requests

from magma_core.protocol.agent import AgentDecision, ToolCall
from magma_core.protocol.agent_coaching import (
    CoachingDiagnosis, CoachingError, CoachingStage, CoachingStep, CoachingSessionConfig, CoachingLog,
    ReinjectionPoint, SpecializedCoachingRequest, SpecializedCoachingResponse,
)
from magma_core.simulation.data_structures import StatusReturn, ToolErrorFlag
from magma_gen.graph import CompleteSituationNode, NodeInjection, ReinjectionAnchor, SituationNode


if TYPE_CHECKING:
    from .coach_base import BaseCoach, CoachingBuildContext
    from .coach_structure import CoachingRequest, DiagnosisResult, SuboptimalDiagnosisResult


class RemoteCoaching:
    def __init__(self, endpoint: str, kinds: list[str], run_id: str,
                 config: CoachingSessionConfig, log_writer: CoachingLogWriter,
                 capacity: int | None = None, timeout: float = 360) -> None:
        self.endpoint = endpoint.rstrip('/')
        self.kinds = set(kinds)
        self.run_id = run_id
        self.log_writer = log_writer
        self.session_url = self.endpoint + '/v1/coaching/sessions/' + quote(run_id, safe='')
        self.timeout = timeout
        # Match the session's worker pool. Waiting work has no explicit limit;
        # max_workers limits only requests currently executing over HTTP.
        if capacity is None:
            capacity = len(config.backends) if config.provider == "llm" else 1
        self.executor = ThreadPoolExecutor(max_workers=capacity, thread_name_prefix="agent-coaching-http")
        self.closed = False
        self.session_deleted = False
        try:
            response = requests.put(self.session_url, json=config.model_dump(mode='json'), timeout=timeout)
            response.raise_for_status()
        except BaseException as error:
            # PUT may have created the session even if its response was lost.
            try:
                self.close()
            except Exception:
                logging.getLogger("COACHING.REMOTE").exception(
                    "Unable to delete remote coaching session after configuration failed"
                )
            if isinstance(error, requests.RequestException):
                raise RuntimeError(
                    "Unable to configure specialized coaching on the agent; "
                    "check protocol compatibility and backend connectivity"
                ) from error
            raise

    def close(self) -> None:
        """Stop submissions, drain callbacks, then delete the server session.

        A failed DELETE is reported to the caller and can be retried by close().
        """
        self.closed = True
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            if not self.session_deleted:
                response = requests.delete(self.session_url, timeout=self.timeout)
                response.raise_for_status()
                self.session_deleted = True

    def submit(
        self,
        kind: Literal['failure', 'suboptimal', 'format'],
        request: CoachingRequest,
        context: CoachingBuildContext,
        coach: BaseCoach,
        diagnosis: DiagnosisResult | SuboptimalDiagnosisResult | None = None,
    ) -> bool:
        if self.closed or kind not in self.kinds:
            return False
        steps = [step for step in request.steps if step.diagnosable]
        selected = request.target_node
        if diagnosis is not None:
            if diagnosis.root_cause_step is None:
                return False
            index = diagnosis.root_cause_step - 1
            if index < 0 or index >= len(steps):
                return False
            selected = steps[index].node
        trajectory: list[CoachingStep] = []
        for step in request.steps:
            node = step.node
            answer = node.get_answer()
            decision = None
            if not node.is_bad():
                decision = AgentDecision(say=answer.get_say(), tool_calls=[
                    ToolCall(name=call.name, arguments=call.arguments, target_robot_name=call.target_robot_name)
                    for call in answer.get_action()
                ])
            trajectory.append(CoachingStep(
                id=node.id, input=node.parent.agent_input(), output=decision,
                error=node.agent_error, internal_steps=node.internal_steps,
                execution=step.to_diagnose_format(),
            ))
        if not any(step.id == selected.id for step in trajectory):
            trajectory.append(CoachingStep(id=selected.id, input=selected.parent.agent_input(),
                                          error=selected.agent_error, internal_steps=selected.internal_steps))
        # Keep graph anchors local; only their portable inputs cross HTTP.
        sources: dict[str, SituationNode] = {'replacement': selected.parent}
        points: list[ReinjectionPoint] = [ReinjectionPoint(id='replacement', input_step_id=selected.id)]
        selected_step = next((step for step in steps if step.node is selected), None)
        if (kind == 'failure' and selected_step is not None
                and selected_step.has_error_flag(ToolErrorFlag.BAD_CALL) and not selected_step.is_multi_tool):
            recovery = selected.child
            if recovery is None and selected is request.terminal_node and request.status_dict:
                recovery = CompleteSituationNode(
                    situation=selected.get_input_situation().copy_with(
                        memory=selected.output_memory, history=[], instruction=StatusReturn(request.status_dict)),
                    parent=selected, stage_id=selected.get_stage_id(),
                    skill_state_ref=selected.get_output_skill_state_ref(),
                )
                recovery.tools = selected.parent.tools
                recovery.extra_keys = {key: value for key, value in selected.parent.extra_keys.items() if key != 'coaching'}
            if recovery is not None:
                sources['recovery'] = recovery
                points.append(ReinjectionPoint(id='recovery', input=recovery.agent_input()))
        wire = SpecializedCoachingRequest(
            run_id=self.run_id, request_id=uuid4().hex, kind=kind,
            stage=CoachingStage(id=request.stage_id, goal=context.goal_description, hint=context.coaching_hint),
            active_errors=[CoachingError(code='environment', description=text) for text in (request.error_descriptions or [])],
            diagnosis=None if diagnosis is None else CoachingDiagnosis(
                explanation=diagnosis.explanation,
                expected_decision=getattr(diagnosis, 'recommended_repair', None)),
            target_step_id=selected.id, trajectory=trajectory, reinjection_points=points,
        )

        def perform() -> SpecializedCoachingResponse:
            # A queued request may have been finalized while waiting for HTTP.
            if self.closed or not coach.shared_state.has_request(request.request_id):
                raise CancelledError()
            response = requests.post(self.endpoint + '/v1/coaching', json=wire.model_dump(mode='json'), timeout=self.timeout)
            response.raise_for_status()
            result = SpecializedCoachingResponse.model_validate(response.json())
            result.validate_request(wire)
            for log in result.logs:
                self.log_writer(log)
            if result.status != 'corrected' and not result.logs:
                self.log_writer(CoachingLog(coaching_type=kind, content=(
                    f"# Coaching {result.status}\n\nRequest: {wire.request_id}\nNode: {selected.id}\n\n{result.reason}\n"
                )))
            return result
        try:
            future = self.executor.submit(perform)
        except RuntimeError:
            if self.closed:
                return False
            raise

        def completed(future: Future[SpecializedCoachingResponse]) -> None:
            try:
                result = future.result()
                if not coach.shared_state.has_request(request.request_id):
                    return
                if result.status != 'corrected':
                    coach.logger.info('Specialized coaching status=%s reason=%s', result.status, result.reason)
                if self.closed or result.status != 'corrected':
                    coach._abort_request(request, fixed_node=selected)
                    return
                injections = [NodeInjection(
                    extra_keys=proposal.extra_keys,
                    anchor=ReinjectionAnchor.FIXED_NODE if proposal.reinjection_point_id == 'replacement' else ReinjectionAnchor.RECOVERY_NODE,
                    input_situation=sources[proposal.reinjection_point_id],
                ) for proposal in result.proposals]
                coach._complete_request(request, fixed_node=selected, main=injections[0], extras=injections[1:])
            except CancelledError:
                if coach.shared_state.has_request(request.request_id):
                    coach._abort_request(request, fixed_node=selected)
            except Exception as error:
                self.log_writer(CoachingLog(coaching_type=kind, content=(
                    f"# Specialized coaching transport error\n\nRun: {self.run_id}\n"
                    f"Request: {wire.request_id}\nNode: {selected.id}\n\n{type(error).__name__}: {error}\n"
                )))
                coach.logger.exception('Specialized coaching failed; request will not be retried')
                if coach.shared_state.has_request(request.request_id):
                    coach._abort_request(request, fixed_node=selected)
        future.add_done_callback(completed)
        return True
