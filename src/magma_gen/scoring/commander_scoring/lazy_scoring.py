# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Dict
import json

from magma_core.protocol.payload.dataset_build_payload import EvaluateLeafPayload, CompareLeafPayload, BasePayload
from ..scorer import SpecificScorer

class LazyCommanderScorer(SpecificScorer):

    def extract_selection(self, model_output: str, original_payload: BasePayload) -> List:
        out = []
        try:
            out_dict = json.loads(model_output)
        except:
            out_dict = {}
        verdict = out_dict.get("verdict", None)
        best = out_dict.get("best", None)
        if verdict is not None:
            if verdict == "KEEP":
                full = original_payload.get_data()
                for situation in full["situations"]:
                    data = situation.copy()
                    data["answers"] = json.dumps(full["answers"])
                    out.append(data)
            return out

        elif best == "NONE":
            return []

        elif best is not None:
            full = original_payload.get_data()
            try:
                best = int(best)
            except (TypeError, ValueError):
                best = None

            if isinstance(best, int) and 0 <= best < len(full["answers"]):
                for situation in full["situations"]:
                    data = situation.copy()
                    data["answers"] = json.dumps(full["answers"][best])
                    out.append(data)
            return out
        
        print("[COM-SCORER] Failed to extract data from the payload")
        return []
    
    def build_leaf_comparison(self, answers : List[Dict], situations : List[Dict], stage : int, success : bool) -> BasePayload:
        ins_stage = stage
        while ins_stage > 0 and self._task_description["stages_description"][ins_stage].get("linked_to_prev", False):
            ins_stage-=1

        return CompareLeafPayload(
            user_instruction=self._task_description["stages_description"][ins_stage]["instruction"],
            stage_description=self._task_description["stages_description"][stage]["goal_description"],
            task_description=self._task_description["task_description"],
            situations=situations,
            success=success,
            answers=answers,
            id=0
        )

    def build_leaf_evaluation(self, answer : Dict, situations : List[Dict], stage : int, success : bool) -> BasePayload:
        ins_stage = stage
        while ins_stage > 0 and self._task_description["stages_description"][ins_stage].get("linked_to_prev", False):
            ins_stage-=1

        return EvaluateLeafPayload(
            user_instruction=self._task_description["stages_description"][ins_stage]["instruction"],
            stage_description=self._task_description["stages_description"][stage]["goal_description"],
            task_description=self._task_description["task_description"],
            situations=situations,
            success=success,
            answer=answer,
            id=0
        )
