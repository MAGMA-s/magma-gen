import random
from typing import List

from magma_core.simulation.tasks import BaseTask, TaskDefinition
from magma_core.simulation.requests import BaseRequest

from .completion import materialize_completion_answer_stages

class TaskGenerator:
    def __init__(
        self,
        max_total_target_tool_calls: int = 40,
    ) -> None:
        self.max_total_target_tool_calls = max_total_target_tool_calls

    # on y ajoutera après un moyen de gérer la difficultée
    def generate(self, definition: TaskDefinition) -> BaseTask:
        task = definition.build_default_task()
        task.stages = []
        detection_tool_names = sorted(
            name
            for name, tool in task.Tools_cls.registry.items()
            if tool.is_detection
        )
        base_state = definition.starting_state.clone()
        state = base_state.clone()
        state.properties.setdefault("_generator_request_index", 0)
        state.properties.setdefault("_generator_tool_call_index", 0)
        total_target_tool_calls = 0

        while total_target_tool_calls < self.max_total_target_tool_calls:
            request_index = state.properties.get("_generator_request_index", 0)
            tool_call_index = state.properties.get("_generator_tool_call_index", 0)
            # print("state : ", state)
            requests: List[BaseRequest] = []
            weights = []
            for r in definition.active_requests:
                w = r.sampling_weight(state)
                if w > 0:
                    requests.append(r)
                    weights.append(w)

            if len(requests) == 0:
                break

            req = random.choices(requests, weights=weights, k=1)[0]
            
            # print(f"sampling : {req.__class__.__name__}")
            # print("--------")
            parameters = req.sample_parameters(state)
            stages = req.create_stages(state, parameters)
            request_type = type(req).__name__
            for stage in stages:
                stage.set_request_type(request_type)
            sampled_targets = [
                stage.get_target_tool_calls()
                for stage in stages
            ]
            if any(target is None for target in sampled_targets):
                unknown_stages = [
                    stage.__class__.__name__
                    for stage, target in zip(stages, sampled_targets)
                    if target is None
                ]
                raise ValueError(
                    "TaskGenerator requires an exact target_tool_calls value for "
                    f"every generated stage. Missing for: {unknown_stages}"
                )
            sampled_target_tool_calls = sum(
                target for target in sampled_targets if target is not None
            )

            if (
                task.stages
                and total_target_tool_calls + sampled_target_tool_calls
                > self.max_total_target_tool_calls
            ):
                break

            stages = materialize_completion_answer_stages(
                stages,
                detection_tool_names,
            )

            # print([f"{st.__class__.__name__} -> {st.get_stage_input().instruction.get_content()} "for st in s])
            # print("----------")
            task.stages.extend(stages)
            total_target_tool_calls += sampled_target_tool_calls
            state = req.apply_request(state, parameters)

            if req.force_state_recompute():
                state = state.recompute_from_base(base_state)
            state.properties["_generator_request_index"] = request_index + 1
            state.properties["_generator_tool_call_index"] = (
                tool_call_index + sampled_target_tool_calls
            )

        return task
