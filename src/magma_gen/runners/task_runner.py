# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from typing import Optional
import json
from .base_gen_runner import GenerationRunner

from magma_scenarios import load_preset, load_definition

import os, time

class GenerationTaskRunner(GenerationRunner):

    def __init__(
            self, 
            task_preset : Optional[str] = None,
            task_definition : Optional[str] = None,
            task_arguments : dict = {}, 
            **args
        ) -> None:

        if task_preset is None and task_definition is None:
            raise ValueError("You must specify either a task_preset class or a task_definition class")

        if task_preset is not None and task_definition is not None:
            raise ValueError("You must specify either a task preset class or a task definition class. Not both.")

        super().__init__(**args)

        if task_preset:
            Task_class = load_preset(task_preset)
            task_ref = Task_class(**task_arguments)
        else:
            Task_class = load_definition(task_definition)
            task_def = Task_class(**task_arguments)
            task_ref = self.task_generator.generate(task_def)

        self._env_ref = self.tools_executor.initialize(task_ref)

    def run(self):
        
        c_path = os.path.join(self.output_path, "commander_datas")
        m_path = os.path.join(self.output_path, "memorizer_datas")

        os.makedirs(c_path)
        os.makedirs(m_path)
        start_time = time.time()
        result = self._single_task_run(c_path, m_path)
        end_time = time.time() - start_time
        self.progress_logger.info("RESULT | %s", json.dumps(result.to_dict()))
        self.progress_logger.info("RUN | duration_seconds=%.2f", end_time)
        self.end_process()

    
