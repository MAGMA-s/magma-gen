# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat


from typing import List, Dict
from . import DualAgentDatasetBuilder

class SFT_DUAL_Builder(DualAgentDatasetBuilder):

    def _compute_score(self, score : Dict, gamma : float, non_optimal_penality : float = 0.5) -> float:
        depth = 1
        s = 0
        for i, stage in score.items():
            cur_s = (stage["optimal"] / stage["total_child"]) + (1-non_optimal_penality)*( stage["non-optimal"]/ stage["total_child"])
            s += (gamma**depth) * cur_s
            depth+=1
        return s

    def _recursive_memorizer_scoring(self, config : Dict, filename: str, stage: int, precedent_sucess : bool = False):
        data = self._load_file(config["memorizer_folder"], filename)
        out = []
        delta = 0.1
        scores = []
        scored_data = []

        compare = []
        for answer in data["answers"]:
            if "bad_answer" in answer["data"]:
                continue

            if answer["file"] != "leaf":
                self._recursive_commander_scoring(config,answer["file"], stage+1 if precedent_sucess else stage)

            if answer["score"] != {}:
                scores.append(self._compute_score(answer["score"],0.8,non_optimal_penality=0.7))
                scored_data.append(answer['data'])
            else:
                compare.append(answer['data'])

        if self.MEM_SCORER_CLS is not None:
            if len(scores) != 0:
                max_score = max(scores)

                if max_score <= delta:
                    ans = [d['data'] for d in data["answers"]]
                    payload = self._mem_scorer.build_leaf_comparison(
                        ans,
                        [data['situation']], #in list because leaf comparison also allows to send multiple situation
                        stage+1 if precedent_sucess else stage,
                        success=True
                    )
                    self._send_to_workers(payload)
                    return

                maximal_datas = [
                    scored_data[i] for i, s in enumerate(scores)
                    if max_score == s
                ]

                for answer in maximal_datas:
                    new = self._randomize_memorizer_data(
                        data['situation']['memory'],
                        data['situation']['think'],
                        data['situation']['preserved_memory_indices'],
                        [answer]
                    )
                    out.extend(new)

            elif len(compare) > 0:
                payload = self._mem_scorer.build_leaf_comparison(
                    compare,
                    [data['situation']],
                    stage+1 if precedent_sucess else stage,
                    success=True
                )
                self._send_to_workers(payload)
                return

        for d in out:
            self.m_datas.put(d)


    def _recursive_commander_scoring(self, config : Dict, filename: str, stage : int):
        data = self._load_file(config["commander_folder"], filename)
        out = []
        scores = []
        scored_datas = []
        delta = 0.1

        compare = []
        cur_stage = stage
        for answer in data["answers"]:
            if "bad_answer" in answer["data"]:
                continue
            
            precedent_sucess = False
            if answer["type"] == 3:
                cur_stage = stage - 1 #Additional still count as the previous stage   
            elif answer["type"] == 1 or answer["type"] == 2:
                precedent_sucess = True
                
            if answer["score"] == {}:
                if answer["type"] != 3:
                    print(f"[WARN] An empty score on a non additional data was found. File : {filename}")
                if answer["data"]["action"] == {}: compare.append(answer['data'])
            else:
                scores.append(self._compute_score(answer["score"], gamma=0.4))
                scored_datas.append(answer['data'])
  
            if answer["file"].startswith("m"): #memorizer file
                self._recursive_memorizer_scoring(config, answer["file"], stage=stage, precedent_sucess=precedent_sucess)
            elif not answer["file"] == "leaf":
                raise RuntimeError(f"Unknown next file : {answer['file']}. Normally must be 'leaf'")

        if len(compare) == 1:
            base_data = self._randomize_commander(config['tools'], data['situation'],{})
            payload = self._com_scorer.build_leaf_evaluation(compare[0], base_data, cur_stage, True)
            self._send_to_workers(payload)
        elif len(compare) > 1:
            base_data = self._randomize_commander(config['tools'], data['situation'],{})
            payload = self._com_scorer.build_leaf_comparison(compare, base_data, stage-1, True)
            self._send_to_workers(payload)

        if len(scores) != 0:       
            coaching = data["answers"][0].get("coaching", {}) if len(data["answers"]) == 1 else {}
            if len(data["answers"]) == 1 and coaching.get("type_coaching") is not None:
                # Edge case when a data is coached
                new = self._randomize_commander(config['tools'], data['situation'], data['answers'][0]["data"])
                out.extend(new)
            else:       
                max_score = max(scores)

                if max_score > delta:
                    valid_data = [
                        scored_datas[i] for i, s in enumerate(scores)
                        if max_score - s <= delta
                    ]

                    for d in valid_data:
                        new = self._randomize_commander(config['tools'], data['situation'],d)
                        out.extend(new)
                else:
                    # print("[BUILDER] Skipping a commander data due to low score : ", max_score)
                    return


        for d in out:
            self.c_datas.put(d)       
