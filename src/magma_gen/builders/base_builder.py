# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Type, List, Dict
import json, os, threading, random
from queue import Queue
from concurrent.futures import Future

from ..scoring.scorer import SpecificScorer
from ..scoring.commander_scoring import LazyCommanderScorer

from magma_core.configs import BackendConfig
from magma_core.workers import LMWorker
from magma_core.protocol.payload import BasePayload


@dataclass
class ExportStats:
    total_steps_seen: int = 0
    steps_with_data: int = 0

    @property
    def steps_discarded(self) -> int:
        return max(0, self.total_steps_seen - self.steps_with_data)

    def to_dict(self) -> Dict[str, int]:
        return {
            "nb_total_steps_parcouru": self.total_steps_seen,
            "steps_avec_une_donnee": self.steps_with_data,
            "steps_discard": self.steps_discarded,
        }


class DatasetBuilder(ABC):
    """
    Base class to export data to form a DATASET from an output folder of the generation pipeline.
    Handles score computing, analytics and formatting.

    You can define your own Builder by overriding this base class.
    """
    COMMANDER_DATA_FILENAME = "commander_data.json"
    MEMORIZER_DATA_FILENAME = "memorizer_data.json"
    STATS_FILENAME = "stats.json"
    EXPORT_STATS_ENABLED = False
    PRE_MADE_MARKER_FILENAME = COMMANDER_DATA_FILENAME

    COM_SCORER_CLS : Type[SpecificScorer]
    _com_scorer : SpecificScorer

    workers : List[LMWorker]

    pending_payloads : Queue[BasePayload]
    sended_payloads : List[List[BasePayload]]
    payload_lock = threading.Lock()
    payload_condition = threading.Condition(payload_lock)
    PAYLOAD_ID = 0

    c_datas : Queue
    nb_of_augment : int

    ROBOT_NAME_POOL = [
        "panda",
        "franka",
        "ur5",
        "ur10",
        "iiwa",
        "sawyer",
        "fetch",
        "tiago",
        "pepper",
        "hsr",
        "stretch",
        "pr2",
        "baxter",
        "xarm7",
        "xarm6",
    ]

    def __init__(
            self,
            commander_scoring_mode : str,
            nb_of_augment : int, # Recommended between 1 and 4
            backends : Dict[str, BackendConfig],
        ) -> None:
        if commander_scoring_mode == "lazy":
            self.COM_SCORER_CLS = LazyCommanderScorer
        elif commander_scoring_mode == "per_constraint":
            raise NotImplementedError()
        else:
            raise ValueError(f"The commander scoring mode {commander_scoring_mode} is unknown")
        
        self.pending_payloads = Queue()
        self.c_datas = Queue()
        self.m_datas = Queue()
        self.export_stats = ExportStats()
        self.export_stats_lock = threading.Lock()
        self.workers = []
        for _, backend_config in backends.items():
            print(f"[BUILDER] Creating a worker to {backend_config.endpoint}")
            self.workers.append(LMWorker(backend_config))

        if len(self.workers) == 0:
            raise ValueError("There is no active backend specified for the dataset export builder.")

        self.sended_payloads = [[] for _ in range(len(self.workers))]
        self.nb_of_augment = nb_of_augment

    def _load_file(self, overall_path : str, filename : str) -> Dict:
        with open(os.path.join(overall_path, filename), "r") as f:
            out = json.load(f)
        return out

    def _reset_export_stats(self):
        with self.export_stats_lock:
            self.export_stats = ExportStats()

    def _record_step_seen(self, count: int = 1):
        with self.export_stats_lock:
            self.export_stats.total_steps_seen += count

    def _record_step_with_data(self, count: int = 1):
        with self.export_stats_lock:
            self.export_stats.steps_with_data += count

    def _mark_payload_step_with_data_on_success(self, payload: BasePayload, count: int = 1):
        payload.export_stats_step_with_data_on_success = count

    @classmethod
    def has_pre_made_export(cls, folder_path : str) -> bool:
        return os.path.isfile(os.path.join(folder_path, cls.PRE_MADE_MARKER_FILENAME))
    
    def _update_pending_payload(self, payload_id : int):
        """
        If a pending is available, sending it to one of the worker available
        """
        id = None
        saved_payload = None
        for i, worker_list in enumerate(self.sended_payloads):
            for old_payload in worker_list:
                if old_payload.id == payload_id:
                    saved_payload = old_payload
                    id = i
                    break
            if id is not None:
                break
        if id is None or saved_payload is None:
            raise RuntimeError("Trying to remove an ID that is not pending")
        self.sended_payloads[id].remove(saved_payload)
        if not self.pending_payloads.empty():
            with self.payload_lock:
                payload = self.pending_payloads.get()
                payload.id = self.PAYLOAD_ID
                self.PAYLOAD_ID+=1
                self.sended_payloads[id].append(payload)
                self.workers[id].submit(payload, callback=self._on_eval_recieve)

        with self.payload_condition:
            print(f"[RUNNER] Remaining {self.pending_payloads.qsize()} + {[len(s) for s in self.sended_payloads]}")
            self.payload_condition.notify_all()
        return saved_payload

    def _send_to_workers(self, payload : BasePayload):
        """
        Allows to send the payload to one of the workers available
        """
        with self.payload_lock:
            id = None
            for i, payload_list in enumerate(self.sended_payloads):
                if len(payload_list) < 3:
                    id = i
                    break
            if id is not None:
                payload.id = self.PAYLOAD_ID
                self.PAYLOAD_ID+=1
                self.sended_payloads[id].append(payload)
                self.workers[id].submit(payload, callback=self._on_eval_recieve)
            else:
                self.pending_payloads.put(payload)

    def _on_eval_recieve(self, fut : Future):
        i, result = fut.result()
        p = self._update_pending_payload(i)

        ext = self._com_scorer.extract_selection(result, p)
        if len(ext) != 0:
            self._record_step_with_data(
                getattr(p, "export_stats_step_with_data_on_success", 0)
            )

        for data in ext:
            self.c_datas.put(data)

    @abstractmethod
    def _recursive_commander_scoring(self, config : Dict, filename : str, stage : int):
        raise NotImplementedError

    @abstractmethod
    def _recursive_memorizer_scoring(self, config : Dict, filename : str, stage : int):
        raise NotADirectoryError

    @abstractmethod
    def read(self, config : Dict):
        self._reset_export_stats()
        self._com_scorer = self.COM_SCORER_CLS(config["task_description"])

        if config["mode"] == "single":
            self._recursive_commander_scoring(config, "0.json", 0)
        else:
            self._recursive_commander_scoring(config, "c0.json", 0)

        #wait for 
        with self.payload_condition:
            self.payload_condition.wait_for(
                lambda: self.pending_payloads.empty() and all(len(sub) == 0 for sub in self.sended_payloads)
            )
    
    def export(self, folder_path : str):
        if self.EXPORT_STATS_ENABLED:
            with open(os.path.join(folder_path, self.STATS_FILENAME), "w+") as f:
                json.dump(self.export_stats.to_dict(), f, indent=2)

        if not self.c_datas.empty():  
            with open(os.path.join(folder_path,self.COMMANDER_DATA_FILENAME), "w+") as f:
                f.write("[\n")
                while True:
                    item = self.c_datas.get()
                    f.write(json.dumps(item))
                    if not self.c_datas.empty():
                        f.write(",\n")
                    else:
                        break
                f.write(']')
        else:
            print("[RUNNER] Warn : Empty commander data list found")

        if not self.m_datas.empty():
            with open(os.path.join(folder_path,self.MEMORIZER_DATA_FILENAME), "w+") as f:
                f.write("[\n")
                while True:
                    item = self.m_datas.get()
                    f.write(json.dumps(item))
                    if not self.m_datas.empty():
                        f.write(",\n")
                    else:
                        break
                f.write(']')
