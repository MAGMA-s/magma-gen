# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Dict, Tuple
import math, json

from ..scorer import SpecificScorer

def _compute_global_score(sucess_score : float, integrity_score : float, efficiency_score : float, brevity_score : float) -> float:
    return 0.3 * sucess_score + 0.25 * integrity_score + 0.25 * efficiency_score + 0.2 * brevity_score

integrity_prompt = """
You are evaluating memory-management models. Each model receives a reasoning process and must update a memory by adding and removing statements.

You will be given:
- the original memory
- the model’s updated memory
- the reasoning process used by the model

Your task is to score each model on two criteria:

---

1) Critical Information Preservation (0–10)
Measures whether the model keeps important information and only deletes content that is truly obsolete.

- 10 = All essential information is preserved; only irrelevant or completed information is removed
- 0 = Critical information is lost or deleted without justification

2) Accuracy of Additions (0–10)
Measures whether the model adds only correct, relevant, and necessary information to complete tasks. The model should not add useless information.

- 10 = All required new information is added and nothing irrelevant is introduced
- 0 = No necessary information is added, or additions are incorrect or irrelevant

---

Output Format must be valid JSON only, with numeric values. No text outside the JSON.
{"1": {"CIP":X,"ACC":X}, "2": {...}...} with "CIP" the score for Critical Information Preservation and "ACC" for Accuracy of Additions.

Do not make up information that is not provided.
Only evaluate based on the given memory and reasoning.
"""

efficiency_prompt = """
You are evaluating memory-management models. Each model receives a reasoning process and produces an updated memory. Your task is to compare multiple updated memory versions and score each answer on two criteria:

---

1) Redundancy (0–10)
Evaluates whether the model avoids repeating information already present in memory and does not introduce conflicting statements unless explicitly replacing them.

- 10 = No redundant or contradictory statements
- 0 = Multiple redundant or conflicting statements

---

2) Semantic Precision (0–10)
Evaluates clarity and fidelity of the new statements. Statements must preserve meaning, key details, and operational context from the reasoning process. High-quality statements remain specific about conditions, parameters, objects, and user intent. They do not become vague, incomplete, or ambiguous.

- 10 = All new statements are precise, clear, and fully preserve meaning
- 0 = Statements are vague, lack detail, or distort meaning

---

Output Format must be valid JSON only, with numeric values. No text outside the JSON.
{"1": {"RE":X,"SP":X}, "2": {...}...} with "RE" the score for Redundancy and "SP" for Semantic Precision.

Do not make up information that is not provided.
Only evaluate based on the given memory and reasoning.
Compare the answers to each other and to the context.
"""

class BaseMemoryScorer(SpecificScorer):
    pass

    # def _extract_data(self, answer : Dict, memory : List) -> Dict:
    #     data = {"additions":[],"removals":[]}
    #     for func in answer['data']['output']:
    #         if func['name'] == "remove":
    #             id_list = func["arguments"]["ids"]
    #             for id in id_list:
    #                 data["removals"].append(memory[int(id)])
    #         if func['name'] == "add":
    #             data["additions"] = func["arguments"]["statements"]

    #     return data
                

    # def compute_score(self, answers : List[Dict], situation : Dict, ollama_url : str) -> List:
    #     """Allows to compute a score based on the hierarchical reward function."""
        
    #     datas = []
    #     success_score = []
        
    #     equivalence = {}   
    #     seen = {}          
    #     bad_format = []

    #     for idx, a in enumerate(answers):
    #         try :
    #             if isinstance(a,str):
    #                 bad_format.append(idx)
    #             d = self._extract_data(a, situation["memory"])

    #             data_key = (
    #                 tuple(d["additions"]),
    #                 tuple(d["removals"]),
    #             )
    #         except KeyboardInterrupt:
    #             raise KeyboardInterrupt
    #         except:
    #             bad_format.append(idx)
    #             continue

    #         if data_key not in seen:
    #             unique_idx = len(datas)
    #             seen[data_key] = unique_idx
    #             equivalence[idx] = unique_idx

    #             datas.append(d)
    #             success_score.append(float(a['success_score']))
    #         else:
    #             equivalence[idx] = seen[data_key]
    #             if success_score[seen[data_key]] < float(a['success_score']):
    #                 success_score[seen[data_key]] = float(a["success_score"])

    #     integrity_score = self._compute_integrity(datas, situation, ollama_url)
    #     efficiency_score = self._compute_efficiency(datas, situation, ollama_url)
    #     brevity_score = self._compute_brevety(datas, situation['memory'])

    #     for i in range(len(answers)):
    #         if i in bad_format:
    #             answers[i]["global_score"] = -1
    #             continue
    #         score_id = equivalence[i]
    #         answers[i]["int"] = integrity_score[score_id]
    #         answers[i]["eff"] = efficiency_score[score_id]
    #         answers[i]["brevety"] = brevity_score[score_id]
    #         answers[i]["success_score"] = success_score[score_id]
    #         answers[i]["global_score"] = _compute_global_score(success_score[score_id], integrity_score[score_id], efficiency_score[score_id], brevity_score[score_id])
    
    #     return answers

    # def _compute_integrity(self, answers : List[Dict], situation : Dict, ollama_url : str)-> List:
    #     mem = situation.get("memory", [])
    #     situation_prompt = "Original Memory:\n"
    #     if len(mem) == 0:
    #         situation_prompt += "empty\n"
    #     else:
    #         for m in mem:
    #             situation_prompt += f"- {m}\n"
        
    #     situation_prompt += "\n" + "Reasoning process:\n" + situation.get("think","") + "\n" + situation.get("say","") + "\n"

        
    #     for i, answer in enumerate(answers):
    #         remove_str = "Removals:\n"
    #         addition_str = "Additions:\n"
    #         if len(answer["removals"]) == 0:
    #             remove_str += "(none)_n"
    #         for m in answer["removals"]:
    #             remove_str += f"- {m}\n"

    #         if len(answer["additions"]) == 0:
    #             addition_str += "(none)\n"
    #         for statement in answer["additions"]:
    #             addition_str += f"- {statement}\n"
            
    #         situation_prompt+= f"Answer {i}:\n{remove_str}{addition_str}\n"

        
    #     full_prompt = integrity_prompt + "\n" + situation_prompt

    #     res = self._send_to_ollama(full_prompt, len(answers), ollama_url)

    #     return res


    # def _compute_efficiency(self, answers : List[Dict], situation : Dict, ollama_url : str) -> List:
    #     memory : List = situation.get("memory", [])

    #     situation_prompt = "Reasoning process:\n" + situation.get("think","") + "\n" + situation.get("say","") + "\n"

    #     for i, answer in enumerate(answers):
    #         mem = memory.copy()
            
    #         for remove_m in answer["removals"]:
    #             mem.remove(remove_m)
            
    #         situation_prompt += "Memory " + str(i) + ":\n"
    #         for m in mem:
    #             situation_prompt += f"- \"{m}\"\n"

    #         for add_m in answer["additions"]:
    #             situation_prompt += f"- [NEW] \"{add_m}\"\n"

    #     full_prompt = efficiency_prompt + "\n" + situation_prompt

    #     res = self._send_to_ollama(full_prompt, len(answers), ollama_url)

    #     return res
    

    # def _compute_brevety(self, answers : List[Dict], memory : List):
    #     out = []
    #     for i, answer in enumerate(answers):
    #         mem = memory.copy()
            
    #         for remove_m in answer["removals"]:
    #             mem.remove(remove_m)

    #         for add_m in answer["additions"]:
    #             mem.append(add_m)

    #         N = len(mem)
            
    #         S_N = math.exp(-0.5 * max(N - 4, 0))

    #         S_L = sum([math.exp(-0.01 * max(len(m) - 110, 0)) for m in mem]) / max(N, 1)

    #         score = S_N * S_L
    #         out.append(10 * score)
        
    #     return out
    

    # def _extract_scores_per_answer(self, text: str) -> List:
    #     score_dict = json.loads(text)
    #     out = []
    #     for key in sorted(score_dict, key=int):
    #         values = score_dict[key].values()
    #         avg = sum(values) / len(values)
    #         out.append(avg)
    #     return out