# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat


from typing import List, Dict
import json
from magma_core.configs import BackendConfig
from . import SingleAgentDatasetBuilder

class SFT_SA_Builder(SingleAgentDatasetBuilder):
    """
    Single Agent version of the SFT builder
    """
    EXPORT_STATS_ENABLED = True

    def __init__(
        self,
        commander_scoring_mode: str,
        nb_of_augment: int,
        backends: Dict[str, BackendConfig],
        force_export_coached_answers: bool = False,
        skip_coached_answers: bool = False,
        only_first_child: bool = False,
    ) -> None:
        super().__init__(commander_scoring_mode, nb_of_augment, backends)
        self.force_export_coached_answers = force_export_coached_answers
        self.skip_coached_answers = skip_coached_answers
        self.only_first_child = only_first_child

    def _is_faulty_answer(self, answer: Dict) -> bool:
        coaching = answer.get("coaching") or {}
        return coaching.get("diagnosed_as_faulty", False)

    def _is_catastrophic_answer(self, answer: Dict) -> bool:
        return answer.get("type") == -1

    def _is_export_candidate(self, answer: Dict) -> bool:
        if self._is_faulty_answer(answer) or self._is_catastrophic_answer(answer):
            return False
        if self._should_skip_coached_answers() and self._is_coached_answer(answer):
            return False
        return True

    def _is_coached_answer(self, answer: Dict) -> bool:
        coaching = answer.get("coaching") or {}
        return coaching.get("type_coaching") is not None

    def _should_force_export_coached_answers(self) -> bool:
        return bool(getattr(self, "force_export_coached_answers", False))

    def _should_skip_coached_answers(self) -> bool:
        return bool(getattr(self, "skip_coached_answers", False))

    def _should_only_first_child(self) -> bool:
        return bool(getattr(self, "only_first_child", False))

    def _compute_score(self, score : Dict, gamma : float, non_optimal_penality : float = 0.5) -> float:
        depth = 1
        s = 0
        for i, stage in score.items():
            cur_s = (stage["optimal"] / stage["total_child"]) + (1-non_optimal_penality)*( stage["non-optimal"]/ stage["total_child"])
            s += (gamma**depth) * cur_s
            depth+=1
        return s

    def _action_signature(self, answer_data: Dict) -> str:
        return json.dumps(answer_data.get("action", None), sort_keys=True)

    def _select_best_scored_answers(self, scored_answers: List[Dict], delta: float) -> List[Dict]:
        if len(scored_answers) == 0:
            return []

        max_score = max(answer["score"] for answer in scored_answers)
        if max_score <= delta:
            return []

        candidates = [
            answer for answer in scored_answers
            if max_score - answer["score"] <= delta
        ]
        candidates.sort(key=lambda answer: (-answer["score"], answer["index"]))

        out = []
        seen_actions = set()
        for answer in candidates:
            action_signature = self._action_signature(answer["data"])
            if action_signature in seen_actions:
                continue
            seen_actions.add(action_signature)
            out.append(answer["data"])

        return out

    def _first_child_file(self, answer: Dict) -> str:
        return answer.get("file", "leaf").split("+")[0]

    def _is_well_formed_answer(self, answer: Dict) -> bool:
        answer_data = answer.get("data")
        return isinstance(answer_data, dict) and "bad_answer" not in answer_data

    def _is_stage_success_answer(self, answer: Dict) -> bool:
        return answer.get("type") == 1 or answer.get("type") == 2

    def _is_additional_success_answer(self, answer: Dict) -> bool:
        return answer.get("type") == 3 and answer["data"].get("action") == {}

    def _collect_only_first_child_answers(
        self,
        config: Dict,
        filename: str,
        stage: int,
    ) -> tuple[bool, List[Dict]]:
        data = self._load_file(config["commander_folder"], filename)
        answers = data.get("answers", [])
        if len(answers) == 0:
            return False, []

        answer = answers[0]
        self._record_step_seen()

        if not self._is_well_formed_answer(answer) or not self._is_export_candidate(answer):
            return False, []

        if self._is_stage_success_answer(answer):
            selected = [{"situation": data["situation"], "answer": answer["data"]}]
            first_file = self._first_child_file(answer)
            if first_file != "leaf":
                _, child_selected = self._collect_only_first_child_answers(
                    config,
                    first_file,
                    stage=stage + 1,
                )
                selected.extend(child_selected)
            return True, selected

        if self._is_additional_success_answer(answer):
            selected = [{"situation": data["situation"], "answer": answer["data"]}]
            first_file = self._first_child_file(answer)
            if first_file != "leaf":
                _, child_selected = self._collect_only_first_child_answers(
                    config,
                    first_file,
                    stage=stage,
                )
                selected.extend(child_selected)
            return True, selected

        first_file = self._first_child_file(answer)
        if first_file == "leaf":
            return False, []

        child_success, child_selected = self._collect_only_first_child_answers(
            config,
            first_file,
            stage=stage,
        )
        if not child_success:
            return False, []

        return True, [{"situation": data["situation"], "answer": answer["data"]}] + child_selected

    def _recursive_first_child_scoring(self, config: Dict, filename: str, stage: int):
        _, selected_answers = self._collect_only_first_child_answers(config, filename, stage)
        for selected in selected_answers:
            randomized = self._randomize_situation(
                config["tools"],
                selected["situation"],
                selected["answer"],
            )
            self._record_step_with_data()
            for data in randomized:
                self.c_datas.put(data)

    def _recursive_commander_scoring(self, config : Dict, filename: str, stage : int):
        if self._should_only_first_child():
            self._recursive_first_child_scoring(config, filename, stage)
            return

        data = self._load_file(config["commander_folder"], filename)
        out = []
        forced_export_answers = []
        scored_answers = []
        delta = 0.1
        force_export_coached_answers = self._should_force_export_coached_answers()

        compare = []
        cur_stage = stage
        for idx, answer in enumerate(data["answers"]):
            self._record_step_seen()
            export_candidate = self._is_export_candidate(answer)
            force_export = (
                force_export_coached_answers
                and export_candidate
                and self._is_coached_answer(answer)
            )

            if isinstance(answer["data"],str) or "bad_answer" in answer["data"]: #bad format
                continue

            if answer["type"] == 3:
                cur_stage = max(stage - 1, 0)

            if answer["score"] == {}: 
                if answer["type"] != 3:
                    raise RuntimeError("An empty score which is not additional was found")
                if force_export:
                    forced_export_answers.append(answer["data"])
                elif export_candidate and answer["data"]["action"] == {}:
                    compare.append(answer['data']) #We do not want additional data with some actions
            elif force_export:
                forced_export_answers.append(answer["data"])
            elif export_candidate:
                scored_answers.append({
                    "score": self._compute_score(answer["score"], gamma=0.4),
                    "data": answer["data"],
                    "index": idx,
                })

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
            payload = self._com_scorer.build_leaf_evaluation(compare[0], base_data, cur_stage, True)
            self._mark_payload_step_with_data_on_success(payload)
            self._send_to_workers(payload)
        elif len(compare) > 1: # TO DO Implement to handle answer in case of errors.
            base_data = self._randomize_situation(config['tools'], data['situation'],{})
            payload = self._com_scorer.build_leaf_comparison(compare, base_data, cur_stage, True)
            self._mark_payload_step_with_data_on_success(payload)
            self._send_to_workers(payload)

        self._record_step_with_data(len(forced_export_answers))
        for d in forced_export_answers:
            new = self._randomize_situation(config['tools'], data['situation'],d)
            out.extend(new)

        if len(scored_answers) != 0:
            selected_data = self._select_best_scored_answers(scored_answers, delta)
            if len(selected_data) != 0:
                self._record_step_with_data(len(selected_data))
                for d in selected_data:
                    new = self._randomize_situation(config['tools'], data['situation'],d)
                    out.extend(new)

        for data in out:
            self.c_datas.put(data)
