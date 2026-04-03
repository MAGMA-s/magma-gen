# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, Optional
import time, requests, os
import threading, logging
from requests.exceptions import ConnectionError, RequestException
from abc import ABC, abstractmethod
from urllib.parse import urlparse, urlunparse

from magma_core.base.data_structures import Situation, CommanderAnswer
from magma_gen.executor import ToolsGenExecutor
from .generic_end import BaseNodeEndManager

from .generic_graph import BaseGraphManager

class BaseAgentManager(ABC):

    max_update_size : int

    batch_actions : Dict[int, CommanderAnswer]
    logger : logging.Logger
    progress_logger : logging.Logger

    # Reference
    tool_executor_ref : ToolsGenExecutor
    graph_manager : BaseGraphManager
    node_manager : BaseNodeEndManager

    def __init__(
            self,
            server_address : str,
            number_of_branch: int, # Branch number per nodes.
            graph_manager : BaseGraphManager,
            node_end_manager : BaseNodeEndManager,
            tool_executor : ToolsGenExecutor,
            llm_min_interval_time : float = 5.0, # in seconds,
            max_update_size : int = 10,
        ):        
        self.logger = logging.getLogger("MANAGER")
        self.progress_logger = logging.getLogger("PROGRESS")
        self.tool_executor_ref = tool_executor
        self.nb_branch = number_of_branch
        self.agents_container_url = server_address
        self.max_update_size = max_update_size

        self.graph_manager = graph_manager
        self.node_manager = node_end_manager

        self.batch_actions = {}
        self.batch_action_lock = threading.Lock()

        self.thread_exception = None
        self.exception_lock = threading.Lock()

        self.thread_running = False
        self.thread = threading.Thread(target=self._periodic_computing_of_actions, args=(llm_min_interval_time,), daemon=True)

    def still_running(self) -> bool:
        """Allows to verify that there is still running or pending envs"""
        with self.exception_lock:
            if self.thread_exception != None:
                raise self.thread_exception
        return self.thread_running
     
    def send_to_container(self, payload : Dict, mode : str = "chat") -> Dict:
        # for k, v in payload.items():
        #     print(f"{k}: {type(v)}")
        try:
            ti = time.time()
            response = requests.post(f"{self.agents_container_url}/{mode}", json=payload, timeout=360)
            ti = time.time() - ti
            response.raise_for_status()
        except ConnectionError as e:
            raise Exception(f"[MagmaLLM] Connection error: {e}") from e
        except RequestException as e:
            raise Exception(f"[MagmaLLM] Request failed: {e}") from e

        payload_size = 0
        if len(payload) > 0:
            first_value = next(iter(payload.values()))
            if isinstance(first_value, list):
                payload_size = len(first_value)
            else:
                payload_size = 1
        self.logger.info(
            "Container call mode=%s completed in %.2fs with payload_size=%d",
            mode,
            ti,
            payload_size,
        )
        return response.json()

    def _format_node_ref(self, node) -> str:
        suffix = ""
        if node.__class__.__name__ == "AdditionalSituationNode":
            suffix = "-add"
        return f"{node.get_id()}@s{node.get_stage_id()}#step{node.get_level()}{suffix}"
     
    def _periodic_computing_of_actions(self, interval : float = 5.0):
        self.thread_running = True
        try:
            while self.thread_running:
                start_time = time.time()
                
                # Check if there is some coaching pending nodes
                if self.node_manager.has_coaching_pending():
                    self.graph_manager.start_pending_updates()
                    tmp = self._send_coaching_pending()
                    with self.batch_action_lock:
                        self.batch_actions.update(tmp)

                # Check if there is some pending nodes
                if self.graph_manager.has_pending():
                    self.graph_manager.start_pending_updates()        
                    tmp = self._send_pending_to_model()  # run the task
                    with self.batch_action_lock:
                        self.batch_actions.update(tmp)
                else:
                    nodes = self.graph_manager.get_running_nodes_id()
                    if len(nodes) > 0:
                        self.logger.info("Skipping model call because nodes are still running: %s", nodes)
                    else:
                        self.logger.info("Skipping model call because coaching/counter updates are still in progress")

                self.graph_manager.end_pending_updates()
                elapsed = time.time() - start_time
                sleep_time = max(0, interval - elapsed)
                time.sleep(sleep_time)

        except Exception as e:
            with self.exception_lock:
                self.thread_exception = e
        
        self.thread_running = False

    @abstractmethod
    def _send_coaching_pending(self) -> Dict[int, CommanderAnswer]:
        raise NotImplementedError()
    
    @abstractmethod
    def _send_pending_to_model(self) -> Dict[int, CommanderAnswer]:
        raise NotImplementedError()

    def start(
            self,
            situation : Situation
        ):
        """This allows to create original env nodes from the base situation and launch the llm thread."""

        self.graph_manager.start_root_nodes([situation])
        if not self.thread_running:
            self.thread_running = True
            self.thread.start()


    def get_next_actions(self):
        """
        THis functions return the current dict of tools to execute on each env with sources env and targets env to set the state_env
        correctly for newer env.
        """
        out = {}
        with self.batch_action_lock:
            if self.batch_actions:
                out = self.batch_actions.copy()
                self.batch_actions = {}
        return out
