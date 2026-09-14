"""Single projection from runtime nodes to portable records."""
from __future__ import annotations
from typing import TYPE_CHECKING
from pydantic import TypeAdapter
from magma_core.protocol.agent import JsonObject
from magma_core.protocol.agent import AgentDecision, AgentError, ToolCall
from magma_core.protocol.graph import CandidateRecord, SituationLink, SituationRecord
if TYPE_CHECKING:
    from magma_gen.graph import AgentNode, SituationNode


def candidate_record(node: AgentNode) -> CandidateRecord:
    invalid = node.is_bad()
    answer = node.get_answer()
    output = None if invalid else AgentDecision(say=answer.get_say(), tool_calls=[
        ToolCall(name=call.name, arguments=call.arguments, target_robot_name=call.target_robot_name)
        for call in answer.get_action()
    ])
    error = node.agent_error
    if invalid and error is None:
        error = AgentError(code='invalid_response', message=answer.to_string())
    links = []
    if node.child is not None:
        links.append(SituationLink(situation_id=node.child.storage_id, kind='next'))
    links.extend(SituationLink(situation_id=child.storage_id, kind='alternative') for child in node.alternatives)
    score = node.get_node_result()
    status = 'invalid' if invalid else node.stage_end.name.lower()
    if status == 'ongoing' and node.execution_finished:
        status = 'finished'
    execution = {}
    if node.step_summary is not None:
        execution = TypeAdapter(type(node.step_summary)).dump_python(node.step_summary, mode="json")
        execution = TypeAdapter(JsonObject).validate_python(execution)
    return CandidateRecord(
        id=node.id, parent_id=None if node.parent.parent is None else node.parent.parent.id,
        stage_id=node.get_stage_id(), kind='simulation_resume' if node.internal_execution else 'agent',
        response_status='error' if invalid else 'completed', output=output, error=error,
        internal_steps=node.internal_steps, execution=execution, status=status,
        execution_finished=node.execution_finished, score={} if score is None else score.to_dict(),
        coaching=node.get_coaching_dict(), coaching_source=node.coaching_source, coaching_attempt_ids=sorted(node.coaching_attempt_ids),
        origin='simulation' if node.internal_execution else 'coaching' if node.is_generated_by_coaching() else 'model',
        links=links,
    )


def situation_record(node: SituationNode) -> SituationRecord:
    return SituationRecord(id=node.storage_id, stage_id=node.stage_id,
                           parent_id=None if node.parent is None else node.parent.id,
                           input=node.agent_input(), candidates=[candidate_record(child) for child in node.childs])
