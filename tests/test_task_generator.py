# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from magma_core.base.data_structures import Situation, UserInstruction
from magma_core.base.errors import BaseError
from magma_core.base.stage import BaseTaskStage
from magma_core.base.state import TaskState
from magma_core.base.tasks import TaskDefinition
from magma_core.base.tools import BaseToolsAPI
from magma_core.base.user_request import BaseRequest

from magma_gen.task_generator import TaskGenerator


class DummyTools(BaseToolsAPI):
    pass


class FixedStepStage(BaseTaskStage):
    acceptance_steps = 0

    def __init__(self, target_steps: int, instruction: str) -> None:
        self.target_steps = target_steps
        super().__init__([], True, "Fixed-step stage")
        self.situation = Situation(
            instruction=UserInstruction(instruction),
            memory=[],
            preserved_memory_indices=[],
            attributes={},
            flag_answer_to_user=False,
        )
        self.verification_prompt = "ok"


class FirstGeneratedError(BaseError):
    def initialize(self, obs, env_id):
        return {"env_id": env_id, "name": self.get_name()}

    def get_description(self, arguments):
        return ""


class SecondGeneratedError(BaseError):
    def initialize(self, obs, env_id):
        return {"env_id": env_id, "name": self.get_name()}

    def get_description(self, arguments):
        return ""


class ErrorSamplingStage(FixedStepStage):
    def __init__(self) -> None:
        super().__init__(1, "sample an error")
        self.possible_errors = [FirstGeneratedError(), SecondGeneratedError()]


class FixedRequest(BaseRequest):
    def __init__(self, stage_target_steps: list[int]) -> None:
        super().__init__()
        self.stage_target_steps = list(stage_target_steps)
        self.apply_count = 0

    def create_stages(self, state: TaskState):
        return [
            FixedStepStage(step_count, f"stage-{idx}")
            for idx, step_count in enumerate(self.stage_target_steps)
        ]

    def apply_request(self, state: TaskState) -> TaskState:
        self.apply_count += 1
        return state


class ErrorSamplingRequest(BaseRequest):
    def create_stages(self, state: TaskState):
        return [ErrorSamplingStage()]

    def apply_request(self, state: TaskState) -> TaskState:
        return state


class DummyDefinition(TaskDefinition):
    starting_state = TaskState()
    env_id = "dummy_env"
    Tools_cls = DummyTools
    active_requests = []


def test_task_generator_stops_before_exceeding_target_step_budget():
    request = FixedRequest([4, 3])
    definition = DummyDefinition()
    definition.active_requests = [request]

    task = TaskGenerator(max_total_target_steps=15).generate(definition)

    assert sum(stage.target_steps for stage in task.stages) == 14
    assert len(task.stages) == 4
    assert request.apply_count == 2


def test_task_generator_keeps_first_request_even_if_it_exceeds_budget():
    request = FixedRequest([16])
    definition = DummyDefinition()
    definition.active_requests = [request]

    task = TaskGenerator(max_total_target_steps=15).generate(definition)

    assert sum(stage.target_steps for stage in task.stages) == 16
    assert len(task.stages) == 1
    assert request.apply_count == 1


def test_generated_stages_sample_from_possible_errors(monkeypatch):
    def choose_last(errors):
        return errors[-1]

    monkeypatch.setattr("magma_core.base.stage.base_stage.random.choice", choose_last)

    definition = DummyDefinition()
    definition.active_requests = [ErrorSamplingRequest()]

    task = TaskGenerator(max_total_target_steps=15).generate(definition)
    task.validate()

    error_state = task.initialize_stage_errors(stage_id=0, obs={}, env_id=7)

    assert error_state == {
        "SecondGeneratedError": {"env_id": 7, "name": "SecondGeneratedError"}
    }
