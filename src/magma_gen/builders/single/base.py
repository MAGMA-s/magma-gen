# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List
import random, json

from ..base_builder import DatasetBuilder


class SingleAgentDatasetBuilder(DatasetBuilder):

    def read(self, config: Dict):
        if config['mode'] == "dual":
            raise RuntimeError("You are reading a dual agent output folder with a single agent dataset builder")
        return super().read(config)
    
    def _recursive_memorizer_scoring(self, config: Dict, filename: str, stage: int):
        raise RuntimeError("Memorizer do not exist in single agent mode")
    
    def _randomize_situation(self, tools : List, situation : Dict, answer : Dict) -> List[Dict]:
        """
        Taking a base situation. Apply some basic randomization on it such as randomizing tools orders, attributes orders and robot names.
        You can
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
            items = list(situation["attributes"].items())
            random.shuffle(items)
            shuffled_attributes = dict(items)
            new_robot = random.choice(self.ROBOT_NAME_POOL)
            shuffled_attributes["known_robots"] = [new_robot]

            out.append({
                "query" : situation["instruction"]["content"].replace("panda",new_robot),
                "short_memory" : json.dumps(histo),
                "attributes" : json.dumps(shuffled_attributes),
                "tool" : json.dumps(tools),
                "answers": json.dumps(answer).replace("panda", new_robot)
            })
        
        return out
