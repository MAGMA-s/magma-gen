# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from .base_gen_runner import GenerationRunner

import os, time

class GenerationTaskRunner(GenerationRunner):

    def __init__(self, task_name : str, task_arguments : dict, **args) -> None:
        super().__init__(**args)

        self._env_ref = self.tools_executor.initialize(task_name, task_arguments)

    def run(self):
        
        c_path = os.path.join(self.output_path, "commander_datas")
        m_path = os.path.join(self.output_path, "memorizer_datas")

        os.makedirs(c_path)
        os.makedirs(m_path)
        start_time = time.time()
        result = self._single_task_run(c_path, m_path)
        end_time = time.time() - start_time
        print(result.to_dict())
        print("Duration of the generation : ", end_time)
        self.end_process()

    