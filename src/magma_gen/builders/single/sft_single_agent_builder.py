# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat


from typing import List, Dict
from . import SingleAgentDatasetBuilder

class SFT_SA_Builder(SingleAgentDatasetBuilder):
    """
    Single Agent version of the SFT builder
    """
    def _compute_score(self, score : Dict, gamma : float, non_optimal_penality : float = 0.5) -> float:
        depth = 1
        s = 0
        for i, stage in score.items():
            cur_s = (stage["optimal"] / stage["total_child"]) + (1-non_optimal_penality)*( stage["non-optimal"]/ stage["total_child"])
            s += (gamma**depth) * cur_s
            depth+=1
        return s

    def _recursive_commander_scoring(self, config : Dict, filename: str, stage : int):
        data = self._load_file(config["commander_folder"], filename)
        out = []
        scores = []
        scored_data = []
        delta = 0.1

        compare = []
        for answer in data["answers"]:

            if isinstance(answer["data"],str) or "bad_answer" in answer["data"]: #bad format
                continue

            if answer["score"] == {}: 
                if answer["type"] != 3:
                    raise RuntimeError("An empty score which is not additional was found")
                if answer["data"]["action"] == {}: compare.append(answer['data']) #We do not want additional data with some actions
            else:     
                scores.append(self._compute_score(answer["score"], gamma=0.4))
                scored_data.append(answer['data'])

            if answer["type"] == 1 or answer["type"]==2:
                precedent_sucess = True
            else:
                precedent_sucess = False
            
            childs = answer["file"].split("+")

            for file_path in childs:
                if not file_path == "leaf":
                    if precedent_sucess:
                        self._recursive_commander_scoring(config, file_path, stage=stage+1)
                    else:
                        self._recursive_commander_scoring(config, file_path, stage=stage)

        if len(compare) == 1:
            base_data = self._randomize_situation(config['tools'], data['situation'],{})
            payload = self._com_scorer.build_leaf_evaluation(compare[0], base_data, stage-1, True)
            self._send_to_workers(payload)
        elif len(compare) > 1: # TO DO Implement to handle answer in case of errors.
            base_data = self._randomize_situation(config['tools'], data['situation'],{})
            payload = self._com_scorer.build_leaf_comparison(compare, base_data, stage-1, True)
            self._send_to_workers(payload)

        if len(scores) != 0:

            max_score = max(scores)

            coaching = data["answers"][0].get("coaching", {}) if len(data["answers"]) == 1 else {}
            if len(data["answers"]) == 1 and coaching.get("type_coaching") is not None:
                # Edge case with coached data
                new = self._randomize_situation(config['tools'], data['situation'],data["answers"][0]["data"])
                out.extend(new)
            elif max_score > delta:
                valid_data = [
                    scored_data[i] for i, s in enumerate(scores)
                    if max_score - s <= delta
                ]

                for d in valid_data:
                    new = self._randomize_situation(config['tools'], data['situation'],d)
                    out.extend(new)
            else:
                # print("[BUILDER] Skipping a commander data due to low score : ", max_score)
                return

        for data in out:
            self.c_datas.put(data)
