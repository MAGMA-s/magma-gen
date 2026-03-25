import random
from typing import List

from magma_core.base.tasks import TaskDefinition, BaseTask
from magma_core.base.user_request import BaseRequest

class TaskGenerator:

    # on y ajoutera après un moyen de gérer la difficultée
    def generate(self, definition : TaskDefinition) -> BaseTask:
        task = definition.build_default_task()
        task.stages = []
        base_state = definition.starting_state.clone()
        state = base_state.clone()
        for i in range(5): # plus tard on loop sur autre chose
            # print("state : ", state)
            requests : List[BaseRequest] = []
            weights = []
            for r in definition.active_requests:
                w = r.sampling_weight(state)
                if w > 0:
                    requests.append(r)
                    weights.append(w)

            req = random.choices(requests, weights=weights, k=1)[0]
            
            # print(f"sampling : {req.__class__.__name__}")
            # print("--------")
            s = req.create_stages(state)
            # print([f"{st.__class__.__name__} -> {st.situation.instruction.get_content()} "for st in s])
            # print("----------")
            task.stages.extend(s)
            state = req.apply_request(state)

            if req.force_state_recompute():
                state = state.recompute_from_base(base_state)

        return task
