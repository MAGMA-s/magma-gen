import random
from typing import List

from magma_core.base.tasks import TaskDefinition, BaseTask
from magma_core.base.user_request import BaseRequest

class TaskGenerator:
    def __init__(self, max_total_target_steps: int = 15) -> None:
        self.max_total_target_steps = max_total_target_steps

    # on y ajoutera après un moyen de gérer la difficultée
    def generate(self, definition : TaskDefinition) -> BaseTask:
        task = definition.build_default_task()
        task.stages = []
        base_state = definition.starting_state.clone()
        state = base_state.clone()
        total_target_steps = 0

        while total_target_steps < self.max_total_target_steps:
            # print("state : ", state)
            requests : List[BaseRequest] = []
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
            s = req.create_stages(state)
            sampled_target_steps = sum(stage.target_steps for stage in s)

            if task.stages and total_target_steps + sampled_target_steps > self.max_total_target_steps:
                break

            # print([f"{st.__class__.__name__} -> {st.situation.instruction.get_content()} "for st in s])
            # print("----------")
            task.stages.extend(s)
            total_target_steps += sampled_target_steps
            state = req.apply_request(state)

            if req.force_state_recompute():
                state = state.recompute_from_base(base_state)

        return task
