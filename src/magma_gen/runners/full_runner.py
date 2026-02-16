# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import os, random
from typing import List

from .base_gen_runner import GenerationRunner

class GenerationScenarioRunner(GenerationRunner):

    def __init__(self, scenarios : List[str], **args) -> None:
        super().__init__(**args)
        
        raise NotImplementedError("To do in future release")
    
    def run(self):
        raise NotImplementedError()