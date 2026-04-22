# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from concurrent.futures import Future
from typing import Type, List, Dict, Optional
from queue import Queue
import random, json

from magma_gen.builders.base_builder import DatasetBuilder
from magma_gen.scoring import SpecificScorer
from magma_gen.scoring.memorizer_scoring import SFTMemoryScorer
from magma_core.configs import BackendConfig
from magma_core.protocol.payload.dataset_build_payload import MemoryCoherenceLeafPayload
from magma_core.utils.text_utils import transform_json_to_memorizer_output

class DualAgentDatasetBuilder(DatasetBuilder):

    MEM_SCORER_CLS : Optional[Type[SpecificScorer]]
    _mem_scorer : SpecificScorer

    m_datas : Queue

    def __init__(
            self, 
            commander_scoring_mode: str,
            memorizer_scoring_mode : str,
            nb_of_augment: int,
            backends: Dict[str, BackendConfig]
        ) -> None:
        super().__init__(commander_scoring_mode, nb_of_augment, backends)

        if memorizer_scoring_mode == "base":
            self.MEM_SCORER_CLS = SFTMemoryScorer
        elif memorizer_scoring_mode == "no":
            self.MEM_SCORER_CLS = None
        else:
            raise ValueError(f"The memorizer scoring mode {memorizer_scoring_mode} is unknown")
        
    def _randomize_memorizer_data(
        self,
        memory: List[str],
        think: str,
        preserved_indice: List[int],
        datas: List[Dict]
    ) -> List[Dict]:
        if len(memory) <= 1:
            return [{
                "memory": memory,
                "think": think,
                "preserved_memory_indices": preserved_indice,
                "output": transform_json_to_memorizer_output(data),
            } for data in datas]

        outputs = []
        n = len(memory)

        for _ in range(min(len(memory), self.nb_of_augment)):
            # ---- 1) generate ONE shuffle ----
            perm = list(range(n))
            random.shuffle(perm)


            idx_map = {old: new for new, old in enumerate(perm)}
            shuffled_memory = [memory[i] for i in perm]
            new_preserved = [idx_map[i] for i in preserved_indice]


            # ---- 2) apply it to ALL datas ----
            for data in datas:
                new_data = dict(data)

                if "remove" in new_data:
                    new_data["remove"] = [str(idx_map[int(i)]) for i in new_data["remove"]]

                outputs.append({
                    "memory": shuffled_memory,
                    "think": think,
                    "preserved_memory_indices": new_preserved,
                    "output": transform_json_to_memorizer_output(new_data),
                })


        return outputs
    
    def _randomize_commander(self, tools: List, situation: Dict, answer: Dict) -> List[Dict]:
        """
        Taking a base situation. Apply some basic randomization on it such as randomizing tools orders, attributes orders and robot names.
        """
        out = []
        histo = []
        if situation["history"] is not None:
            for i in range(0, len(situation["history"]), 2):
                if situation["history"][i]["author"] not in {"USER", "SYSTEM"}:
                    raise RuntimeError
                if situation["history"][i+1]["author"] != "MODEL":
                    raise RuntimeError  
                histo.append({
                    situation["history"][i]["author"]: situation["history"][i].get("content", situation["history"][i].get("sentence", "")),
                    situation["history"][i+1]["author"]: situation["history"][i+1].get("content", situation["history"][i+1].get("sentence", "")),
                })
        for _ in range(self.nb_of_augment):
            random.shuffle(tools)
            shuffled_memory = situation['memory'].copy()
            random.shuffle(shuffled_memory)
            items = list(situation["attributes"].items())
            random.shuffle(items)
            shuffled_attributes = dict(items)
            new_robot = random.choice(self.ROBOT_NAME_POOL)
            shuffled_attributes["known_robots"] = [new_robot]

            out.append({
                "query" : situation["instruction"]["content"].replace("panda",new_robot),
                "short_memory" : json.dumps(histo),
                "long_memory" : json.dumps(shuffled_memory),
                "attributes" : json.dumps(shuffled_attributes),
                "tool" : json.dumps(tools),
                "answers": json.dumps(answer).replace("panda", new_robot)
            })
        
        return out
    
    def _on_eval_recieve(self, fut: Future):
        i, result = fut.result()
        p = self._update_pending_payload(i)

        if isinstance(p, MemoryCoherenceLeafPayload):
            if self._mem_scorer is None:
                raise RuntimeError("The mem_scorer was not initialized")
            data_list = self._mem_scorer.extract_selection(result, p)
            ext = []
            for select_data in data_list:
                ext.extend(self._randomize_memorizer_data(
                    select_data["situation"]["memory"],
                    select_data["situation"]["think"],
                    select_data["situation"]["preserved_memory_indices"],
                    [select_data['answer']]
                ))

            for data in ext:
                self.m_datas.put(data)
        else:
            ext = self._com_scorer.extract_selection(result, p)

            for data in ext:
                self.c_datas.put(data)

    def read(self, config: Dict):
        if self.MEM_SCORER_CLS is not None:
            self._mem_scorer = self.MEM_SCORER_CLS(config["task_description"])
        self._com_scorer = self.COM_SCORER_CLS(config["task_description"])

        self._recursive_commander_scoring(config, "c0.json", 0)

        #wait for 
        with self.payload_condition:
            self.payload_condition.wait_for(
                lambda: self.pending_payloads.empty() and all(len(sub) == 0 for sub in self.sended_payloads)
            )
