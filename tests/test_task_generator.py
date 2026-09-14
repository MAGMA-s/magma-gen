"""Small integration check between public scenarios, core and gen."""
import random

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
