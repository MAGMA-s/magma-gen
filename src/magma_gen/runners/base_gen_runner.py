# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from abc import ABC, abstractmethod
from typing import Dict, Optional
import os, json, logging

from ..data_generator.data_graph import NodeResult
from ..data_generator.managers import CoachingManager, CounterManager, BaseGraphManager, BaseNodeEndManager
from magma_gen.executor import ToolsGenExecutor
from ..data_generator.managers import BaseAgentManager
from .logger import setup_logging
# Specific
from ..data_generator.managers.dual_agent import DualAgentManager, DualGraphManager, DualNodeEndManager
from ..data_generator.managers.single_agent import SingleAgentManager, SingleGraphManager, SingleNodeEndManager
from ..task_generator import TaskGenerator

from magma_core.base.envs import DefaultEnv
from magma_core.configs import MAGMAConfig
from magma_core.workers import LMWorker
from magma_core.base.data_structures import CommanderAnswer

class GenerationRunner(ABC):

    tools_executor : ToolsGenExecutor

    # Managers
    agent_manager : BaseAgentManager
    data_manager : BaseGraphManager
    node_end_manager : BaseNodeEndManager
    coaching_manager : Optional[CoachingManager]
    counter_manager : CounterManager

    # Task Generator
    task_generator : TaskGenerator

    _env_ref : DefaultEnv
    _model_infos : Dict

    _task_description : Dict # The current task description

    output_path : str

    def __init__(
        self,
        config : MAGMAConfig,
        output_folder : str,
        open_gui : bool = False,
    ) -> None:
        super().__init__()
        
        config.verify()
        dual_mode = config.generate["mode"] == "dual"

        if dual_mode:
            AgentCLS, GraphCLS, EndCLS = DualAgentManager, DualGraphManager, DualNodeEndManager
        else:
            AgentCLS, GraphCLS, EndCLS = SingleAgentManager, SingleGraphManager, SingleNodeEndManager

        setup_logging("output/debug.log",level=logging.INFO)

        self.task_generator = TaskGenerator()

        #hardcoded for now
        # TODO: make a meta-worker which can allows multiple worker instance and queue in parrallel
        k = list(config.backends.keys())[0]
        print(f"[MAGMA-GEN] Creating a worker to {config.backends[k].endpoint}")
        worker = LMWorker(config.backends[k])

        self.counter_manager = CounterManager(
            nb_branch=config.generate["nb_branch"],
            max_launch=config.generate["max_start_per_stage"],
            dual_mode=dual_mode
        )
        self.data_manager = GraphCLS(
            counter_manager=self.counter_manager,
            ollama_worker=worker,
            max_history_length=config.generate["history_length"]
        )
        if config.generate["coaching"]:
            self.coaching_manager = CoachingManager(ollama_worker=worker)
        else:
            self.coaching_manager = None

        self.node_end_manager = EndCLS(
            ollama_worker=worker,
            graph_manager=self.data_manager,
            coaching_manager=self.coaching_manager, #could be none to deactivate coaching
            counter_manager=self.counter_manager
        )
        self.tools_executor = ToolsGenExecutor(
            nb_env = config.generate["nb_env"],
            planner_endpoint= config.magma_planner_address,
            ollama_worker=worker,
            gui=open_gui,
            randomized= config.generate["randomized"]
        )
    
        self.agent_manager = AgentCLS(
            number_of_branch = config.generate["nb_branch"],
            server_address = config.magma_agent_address,
            tool_executor=self.tools_executor,
            graph_manager=self.data_manager,
            node_end_manager=self.node_end_manager,
            max_update_size= config.generate["nb_max_update"],
        )

        self.output_path = output_folder

        self._model_infos = self.agent_manager.send_to_container({},mode="get_infos")
        # model_infos = {"debug":"debug"}
        if not self._model_infos:
            raise ValueError("Impossible to get the model infos from the magma_agent. Is the container running?")

    @abstractmethod
    def run(self):
        raise NotImplementedError()

    def _single_task_run(self, c_path : str, m_path : str) -> NodeResult:
        o = self.tools_executor.get_env_options(0)

        self._task_description = self.tools_executor.get_loaded_task_descriptions()

        if self.coaching_manager is not None:
            self.coaching_manager.set_descriptions(self._task_description, self.tools_executor.get_tools())

        obs, _ = self._env_ref.reset(seed=0,options=o)
        situation = self.tools_executor.get_init_situation(0)

        self.agent_manager.start(situation)

        update_waiting_env = False
        tool_calls = {}

        print(f"[DATA-GENERATOR] Starting! ")
        try:
            while True:
                if update_waiting_env:
                    if self.tools_executor._gui:
                        self._env_ref.render_human()

                    self.tools_executor.compute_actions(
                        tools_call=tool_calls,
                    )
                    update_waiting_env = False
                    tool_calls = {}

                action = self.tools_executor.step() # this will return the action to take for each env
                obs, _, _, _, _ = self._env_ref.step(action)
                
                tools_ended = self.tools_executor.verif_ended_tool(obs)
                if tools_ended is not None and len(tools_ended) > 0:
                    for node_id, tool_status in list(tools_ended.items()):
                        out = self.node_end_manager.node_ended(node_id,tool_status)
                        update_waiting_env = True
                else:
                    if not self.keep_alive():
                        break

                if self.coaching_manager is not None and self.coaching_manager.has_pending_answer():
                    coaching_hints = self.coaching_manager.get_recent_coaching()
                    self.node_end_manager.add_coaching_nodes(coaching_hints)

                tool_calls = self.agent_manager.get_next_actions()
                # print(manager.running[0:10])
                
                if tool_calls:
                    # tool_calls = self._build_debug_tool_call({"default_system":{"press_button"}})
                    update_waiting_env = True

                if self.tools_executor._gui:
                    self._env_ref.render_human()
        except KeyboardInterrupt as e:
            print("[RUNNER] Interupted by User.")

        return self.export(c_path,m_path)
    
    def export(self, c_path : str, m_path : str) -> NodeResult:
        
        headers = {
            "tools" : self.tools_executor.get_tools(),
            "env_options" : self.tools_executor.get_env_options(0),
            "commander_folder" : c_path,
            "task_description" : self._task_description
        }

        if self.counter_manager.DUAL_MODE:
            headers["mode"] = "dual"
            headers["memorizer_folder"] = m_path
        else:
            headers["mode"] = "single" 

        with open(os.path.join(self.output_path, "config.json"), "w+") as f:
            json.dump(headers, f, indent=2)

        return self.data_manager.export(c_path,m_path)

    
    def end_process(self):
        """Launch the end process Stopping all threads."""
        self._env_ref.close()
        # Stop the thread
        self.agent_manager.thread_running = False

    def keep_alive(self) -> bool:
        """
        Return True if we need to keep all the managers alive to finish the task
        """

        # Verify that dual agent is still running
        if not self.agent_manager.still_running():
            print("[RUNNER] The dual agent system is not running anymore.")
            return False
        
        # graph + (dual agent - if the dual agent is doing an update we will see it here)
        graph_updating = self.data_manager.keep_alive()

        if graph_updating:
            return True

        # coaching
        if self.coaching_manager is not None:
            coaching = self.coaching_manager.is_coaching() or self.node_end_manager.has_coaching_pending()
            # There is one node in coaching or multiple node that are waiting to be coached or nodes waiting to be added to graph
            if coaching:
                return True
        
        # counter
        all_done = self.counter_manager.all_stage_done(len(self._task_description["stages_description"]))

        if all_done:
            print("[RUNNER] All stages marked as completed and finish. Exiting")
            return False # All stages are completed
        
        # verifying how long the graph has failed to fetch novel datas
        if self.data_manager.get_number_of_empty_get() > 3: # At least 30s without successfull get
            print("[RUNNER] No more possible trajectory to release after 3 attempt. Exiting")
            return False
        

        return True
    
    def reset_managers(self):
        """
        Reset all managers to start a new generation process
        """
        # Nothing to do with agent manager and end manager
        self.data_manager.reset()
        self.counter_manager.reset()
        if self.coaching_manager is not None:
            self.coaching_manager.reset()

    def _build_debug_tool_call(self, inp : Dict) -> Dict[int,CommanderAnswer]:
        return {1 : CommanderAnswer("","",inp,0,0)}