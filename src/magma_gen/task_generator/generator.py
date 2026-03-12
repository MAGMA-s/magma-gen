import random

from magma_core.base.tasks import TaskDefinition, BaseTask

class TaskGenerator:

    # on y ajoutera après un moyen de gérer la difficultée
    def generate(self, definition : TaskDefinition) -> BaseTask:
        task = definition.build_default_task()
        task.stages = []
        state = definition.starting_state
        for i in range(5): # plus tard on loop sur autre chose
            # print("state : ", state)
            valid_requests = [r for r in definition.active_requests if r.pre_condition(state)]
            req = random.choice(valid_requests) #plus tard on sample au propre
            # print(f"sampling : {req.__class__.__name__}")
            # print("--------")
            s = req.create_stages(state)
            # print([f"{st.__class__.__name__} -> {st.situation.instruction.get_content()} "for st in s])
            # print("----------")
            task.stages.extend(s)
            state = req.apply_request(state)


        return task