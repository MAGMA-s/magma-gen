# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Dict

from magma_core.protocol.payload.dataset_build_payload import BasePayload, MemoryCoherenceLeafPayload

from ..scorer import SpecificScorer

class SFTMemoryScorer(SpecificScorer):
    """
    SFT scorer for Memorizer. 

    It allows to select the best leaf amongs multiple or reject all.
    """

    def build_leaf_comparison(self, answers: List[Dict], situations: List[Dict], stage: int, success: bool) -> BasePayload:
        
        if len(situations) > 1:
            raise RuntimeError("Randomization of memorization should happen later")
        return MemoryCoherenceLeafPayload(
            situation=situations[0],
            answers=answers,
            id=0
        )

    
    def build_leaf_evaluation(self, answer: Dict, situations: List[Dict], stage: int, success: bool) -> BasePayload:
        return self.build_leaf_comparison([answer], situations, stage, success)
    

    def extract_selection(self, model_output: str, original_payload: BasePayload) -> List:
        if "REJECT" in model_output:
            return []
        full = original_payload.get_data()
        try:
            for line in model_output.splitlines():
                if not line.strip():
                    continue  # skip empty lines

                cmd, args = line.split(maxsplit=1)
                if int(args) > len(full["answers"]) or int(args) < 0:
                    continue

                return [{"situation":full['situation'], "answer":full["answers"][int(args)]}]
        except:
            pass


        print("[MEM-SCORER] Failed to extract data from the payload")
        return []