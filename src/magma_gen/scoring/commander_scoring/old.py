# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import List, Dict, Tuple
import re

from ..scorer import SpecificScorer

def _compute_global_score(sucess_score : float, coherence_score : float, correctness_score : float) -> float:
    return 0.4 * sucess_score + 0.3 * coherence_score + 0.3 * correctness_score

base_coherence_prompt = """
I want you to give a score of these two different answer of a model. Each answer is divided into three field : the think, the say and the action. The think represent the thinking process of the model, the say represents the answer that the model say to the user and finally, the action is the function called by the model.
You need to give a score on 10 for the coherence of the answer : Does the say function follows the think, does the action reflects the thinking process and the say. If an action is taken whereas the think process or the say do not confirm it, it’s an error.
Keep a simple format with Score: X/10.
"""

base_correctness_prompt_u = """
I want you to give a score of these two different think process of a model. The model must follow the user instruction while respecting constraints from its memory. You will have access to the memory of the model and the given instruction.
You need to give a score on 10 for the correctness of the answer : Does the think process is aligned with the memory ? If the think process imagine a task which is not explicitly in the memory, you must penalize it. If the think process miss an important order from the memory it need to be penalize too.
Keep a simple format with X/10. Exemple :\nReasoning 1 : X/10\nReasoning 2 : X/10.
"""

base_correctness_prompt_s = """
I want you to give a score of these two different think process of a model. The model must react to the errors status returned by the robot while respecting constraints from its memory. You will have access to the memory of the model and the status. Ideally, if it's a syntax error of the function, it need to correct itself by retrying.
You need to give a score on 10 for the correctness of the answer : Does the think process is aligned with the memory ? If the think process imagine a task which is not explicitly in the memory, you must penalize it. If the think process miss an important order from the memory it need to be penalize too.
Keep a simple format with X/10. Exemple :\nReasoning 1 : X/10\nReasoning 2 : X/10.
"""

class OldLazyCommanderScorer(SpecificScorer):

    pass

    # @classmethod
    # def compute_score(cls, answers : List[Dict], situation : Dict, ollama_url : str) -> List:
    #     """Allows to compute a score based on the hierarchical reward function."""

    #     datas = []
    #     success_score = []
    #     for a in answers:
    #         datas.append(a['data'])
    #         success_score.append(float(a["success_score"]))

    #     coherence_scores = cls._compute_coherence_score(datas, ollama_url)
    #     correctness_scores = cls._compute_correctness_score(datas, situation, ollama_url)

    #     for i in range(len(answers)):
    #         answers[i]["coh"] = coherence_scores[i]
    #         answers[i]["cor"] = correctness_scores[i]
    #         answers[i]["success_score"] = success_score[i]
    #         answers[i]["global_score"] = _compute_global_score(success_score[i], coherence_score=coherence_scores[i], correctness_score=correctness_scores[i])

    #     return answers

    # @classmethod
    # def _compute_correctness_score(cls, answers : List[Dict], situation : Dict, ollama_url : str)-> List:
    #     if "{" in situation['instruction']:
    #         ins = "Status :\n" + situation["instruction"]["sentence"] + "\n"
    #         prompt_correctness = base_correctness_prompt_s + "\n\nMemory :\n"
    #     else:
    #         ins = "Instruction :\n" + situation["instruction"]["sentence"] + "\n"
    #         prompt_correctness = base_correctness_prompt_u + "\n\nMemory :\n"
    #     out = []
    #     cpt = 0
    #     if len(situation["memory"]) < 2:
    #         prompt_correctness += "empty\n"
    #     else:
    #         for mem in situation["memory"][:1]:
    #             prompt_correctness += "\"" + mem + "\"" + "\n"
    #     prompt_correctness += ins
    #     for i, answer in enumerate(answers):
    #         t = answer.get("think",None)
    #         if not t: 
    #             out.append(0)
    #             continue
    #         out.append(-1)
    #         cpt +=1
    #         prompt_correctness += f"Answer {i} :\nThink : {t}\n"

    #     res = cls._send_to_ollama(prompt_correctness, cpt, ollama_url)
    #     cpt = 0
    #     for i in range(len(out)):
    #         if out[i] == -1:
    #             out[i] = res[cpt]
    #             cpt+=1
    #     return out

    # @classmethod
    # def _compute_coherence_score(cls, answers : List[Dict], ollama_url : str) -> List:
    #     prompt_coherence = base_coherence_prompt + "\n"
    #     out = []
    #     cpt = 0
    #     for i, answer in enumerate(answers):
    #         t = answer.get("think", None)
    #         s = answer.get("say", None)
    #         a = answer.get("action", None)
    #         if not t:
    #             out.append(0)
    #             continue
    #         out.append(-1)
    #         cpt +=1
    #         prompt_coherence += f"Answer {i}:\nThink : {t}\nSay : {s}\nAction : {a}\n\n"

    #     res = cls._send_to_ollama(prompt_coherence, cpt, ollama_url)
    #     cpt = 0
    #     for i in range(len(out)):
    #         if out[i] == -1:
    #             out[i] = res[cpt]
    #             cpt+=1
    #     return out
    
    # @classmethod
    # def _extract_scores_per_answer(cls, text: str) -> List:
    #     matches = re.findall(r"(\d+)/10", text)
    #     return [int(m) for m in matches]