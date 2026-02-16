# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat


from typing import List, Dict, Optional, Union
from . import SingleAgentDatasetBuilder
from copy import deepcopy
from itertools import combinations

import json

class DPO_SA_Builder(SingleAgentDatasetBuilder):
    """
    Single Agent version of the DPO builder
    """
    def _compute_score(self, score : Dict, gamma : float, non_optimal_penality : float = 0.5) -> float:
        depth = 1
        s = 0
        for i, stage in score.items():
            cur_s = (stage["optimal"] / stage["total_child"]) + (1-non_optimal_penality)*( stage["non-optimal"]/ stage["total_child"])
            s += (gamma**depth) * cur_s
            depth+=1
        return s
    
    def _pairs_into_randomized(self, base_data : List[Dict], bad : Union[Dict, str], good : Optional[str]) -> List[Dict]:
        if isinstance(bad, Dict):
            bad = json.dumps(bad)
        b = deepcopy(base_data)
        for i in range(len(b)):
            if good is None:
                b[i]["chosen"] = b[i].pop("answers")
            else:
                b[i]["chosen"] = good
            b[i]["rejected"] = bad
        return b
    
    def _build_dpo_pair(self, tools : List, situation : Dict, positives : List[Dict], negatives : List[Dict]) -> List[Dict]:
        out = []
        for p in positives:
            base_data = self._randomize_situation(tools, situation, p)
            for bad_ans in negatives: 
                out.extend(self._pairs_into_randomized(base_data,bad_ans,p))
        return out

    def _recursive_commander_scoring(self, config : Dict, filename: str, stage : int):
        data = self._load_file(config["commander_folder"], filename)
        out = []
        scores = []
        scored_data = []
        delta = 0.1

        bad_answer = []

        compare = []
        for answer in data["answers"]:

            if answer["score"] == {}: 
                if answer["type"] != 3:
                    raise RuntimeError("An empty score which is not additional was found")
                if answer["data"]["action"] == {}: compare.append(answer['data']) #We do not want additional data with some actions
                else: bad_answer.append(answer['data'])
            else:     
                scores.append(self._compute_score(answer["score"], gamma=0.4))
                scored_data.append(answer['data'])

            if answer["type"] == -1:
                bad_answer.append(answer['data'])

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
            if len(bad_answer) > 1:
                out.extend(self._build_dpo_pair(config['tools'], data['situation'], [compare[0]], bad_answer))
        elif len(compare) > 1: # TO DO Implement to handle answer in case of errors.
            print("Not Implemented yet")

        if len(scores) != 0:

            max_score = max(scores)

            if len(bad_answer) > 1:
                out.extend(self._build_dpo_pair(
                    config['tools'], data['situation'], 
                    [scored_data[i] for i in range(len(scores)) if scores[i] > delta], 
                    bad_answer
                ))  

            elif max_score > delta:

                sorted_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                sorted_datas = [scored_data[i] for i in sorted_idx]
                base_data = self._randomize_situation(config['tools'], data['situation'],{})
                pairs = []

                for i, j in combinations(range(len(sorted_datas)), 2):
                    better = sorted_datas[i]
                    worse = sorted_datas[j]

                    action_i = better.get("action", None)
                    action_j = worse.get("action", None)

                    # condition
                    if action_i != action_j or (action_i == {} and action_j == {}):
                        pairs.append({
                            "chosen": json.dumps(better),
                            "rejected": json.dumps(worse),
                        })
                
                for p in pairs:
                   out.extend(self._pairs_into_randomized(base_data, p['rejected'],p['chosen']))

            else:
                print("[BUILDER] Skipping a commander data due to low score : ", max_score)
                return

        for data in out:
            self.c_datas.put(data)