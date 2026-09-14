# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
import json
import sys
from typing import List, Optional
from .base_gen_runner import GenerationRunner

from magma_scenarios import load_preset, load_definition, load_skills

import time

class GenerationTaskRunner(GenerationRunner):

    def __init__(
            self, 
            task_preset : Optional[str] = None,
            task_definition : Optional[str] = None,
            task_arguments : dict = {},
            skill_names: Optional[List[str]] = None,
            **args
        ) -> None:

        if task_preset is None and task_definition is None:
            raise ValueError("You must specify either a task_preset class or a task_definition class")

        if task_preset is not None and task_definition is not None:
            raise ValueError("You must specify either a task preset class or a task definition class. Not both.")

        target_name = task_preset if task_preset is not None else task_definition
        if target_name is None:
            raise RuntimeError("Missing task target while loading skills")
        self.scenario_id = target_name.split(".", 1)[0]
        skill_types = load_skills(target_name, skill_names or [])

        super().__init__(skill_types=skill_types, **args)

        try:
            if task_preset:
                Task_class = load_preset(task_preset)
                task_ref = Task_class(**task_arguments)
            else:
                Task_class = load_definition(task_definition)
                task_def = Task_class(**task_arguments)
                task_ref = self.task_generator.generate(task_def)
    
            self._env_ref = self.tools_executor.initialize(task_ref)
        except BaseException:
            try:
                self.end_process()
            except Exception:
                self.logger.exception("Cleanup failed after task initialization error")
            raise

    def run(self) -> None:
        try:
            start_time = time.time()
            result = self._single_task_run(self.output_path)
            end_time = time.time() - start_time
            self.progress_logger.info("RESULT | %s", json.dumps(result.to_dict()))
            error_statistics = self.tools_executor.get_error_statistics()
            self.progress_logger.info(
                "ERRORS | sampled=%d | applied=%d | encountered=%d | by_type=%s",
                error_statistics["sampled_error_count"],
                error_statistics["applied_injection_count"],
                error_statistics["encountered_injection_error_count"],
                json.dumps(error_statistics["encountered_injection_errors_by_type"]),
            )
            self.progress_logger.info("RUN | duration_seconds=%.2f", end_time)
        finally:
            # Also close resources when run() is called directly, outside the CLI.
            failing = sys.exc_info()[0] is not None
            try:
                self.end_process()
            except Exception:
                if not failing:
                    raise
                self.logger.exception("Cleanup failed after generation error")
