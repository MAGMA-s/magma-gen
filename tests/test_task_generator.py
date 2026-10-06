"""Small integration check between public scenarios, core and gen."""
import random
import pytest

from magma_core.simulation.data_structures import SituationInit, StageInput, UserInstruction
from magma_core.simulation.requests import BaseRequest
from magma_core.simulation.stage import BaseTaskStage
from magma_core.simulation.state import TaskState
from magma_core.simulation.tasks import TaskDefinition
from magma_core.simulation.tools import BaseToolsAPI
from magma_scenarios import load_definition
from magma_gen.task_generator.generator import TaskGenerator


def test_scenario_builds_a_generation_task_without_an_agent():
    random_state = random.getstate()
    try:
        random.seed(7)
        definition = load_definition('make_coffee.SimpleDefinition')()
        task = TaskGenerator(max_total_target_tool_calls=4).generate(definition)
        assert task.stages
        assert all(stage.get_target_tool_calls() is not None for stage in task.stages)
        assert all(stage.get_stage_input() is not None for stage in task.stages)
    finally:
        random.setstate(random_state)


class SampleStage(BaseTaskStage):
    def __init__(self, target: int | None) -> None:
        self.target_tool_calls = target
        self.max_tool_calls = max(1, target or 0)
        super().__init__([], 'Finish the request', StageInput(UserInstruction('Task'), False))


class SampleRequest(BaseRequest[None]):
    def __init__(self, targets: list[int | None], weight: float = 1.0) -> None:
        self.targets = targets
        self.weight = weight

    def sampling_weight(self, state: TaskState) -> float:
        return self.weight

    def sample_parameters(self, state: TaskState) -> None:
        return None

    def create_stages(self, state: TaskState, parameters: None) -> list[BaseTaskStage]:
        return [SampleStage(target) for target in self.targets]


@pytest.mark.parametrize('targets, message', [
    ([], 'positive total'), ([0], 'positive total'), ([0, 0], 'positive total'),
    ([None], 'exact target_tool_calls'),
])
def test_invalid_generated_requests_fail_without_looping(targets, message):
    definition = TaskDefinition(SituationInit({}), maniskill_env_id='unused',
        Tools_cls=BaseToolsAPI, active_requests=[SampleRequest(targets)])
    with pytest.raises(ValueError, match=message):
        TaskGenerator(max_total_target_tool_calls=4).generate(definition)


@pytest.mark.parametrize('targets, weight, expected', [
    ([2], 1.0, [2, 2]), ([0, 2], 1.0, [0, 2, 0, 2]),
    ([5], 1.0, [5]), ([2], 0.0, []),
])
def test_generated_tasks_obey_sampling_and_budget_without_mutating_definition(targets, weight, expected):
    definition = TaskDefinition(SituationInit({}), maniskill_env_id='unused',
        Tools_cls=BaseToolsAPI, active_requests=[SampleRequest(targets, weight)])
    original_properties = definition.starting_state.clone().properties
    task = TaskGenerator(max_total_target_tool_calls=4).generate(definition)
    assert [stage.get_target_tool_calls() for stage in task.stages] == expected
    assert all(stage.get_request_type() == 'SampleRequest' for stage in task.stages)
    assert definition.starting_state.properties == original_properties
