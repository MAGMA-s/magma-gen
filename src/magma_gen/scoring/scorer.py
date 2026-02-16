# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from abc import ABC, abstractmethod
from typing import List, Dict

from magma_core.protocol.payload import BasePayload

class SpecificScorer(ABC):

    _task_description : Dict

    def __init__(self, task_description : Dict) -> None:
        self._task_description = task_description
        

    # def compute_score(self, answers : List[Dict], situation : Dict, ollama_url : str) -> List:
    #     raise NotImplementedError("This function must be overridde in child class")
    
    @abstractmethod
    def extract_selection(self, model_output : str, original_payload : BasePayload) -> List:
        """
        Take the text outputted by the model and return the associated list.
        Raise Exception if the text is not valid.
        """
        raise NotImplementedError("This method must be overridde in child class")
    
    @abstractmethod
    def build_leaf_comparison(self, answers : List[Dict], situations : List[Dict], stage : int, success : bool) -> BasePayload:
        raise NotImplementedError("This method must be overridde in child class")

    @abstractmethod
    def build_leaf_evaluation(self, answer : Dict, situations : List[Dict], stage : int, success : bool) -> BasePayload:
        raise NotImplementedError("This method must be overridde in child class")