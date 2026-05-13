# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from abc import ABC, abstractmethod
from typing import Dict, Optional
import os, json, logging, time, random
from collections import defaultdict

from ..data_generator.data_graph import NodeResult
from ..data_generator.managers import CoachingManager, BaseCounterManager, BaseGraphManager, BaseNodeEndManager
from magma_gen.executor import ToolsGenExecutor
from ..data_generator.managers import BaseAgentManager
from .logger import setup_logging
# Specific
from ..data_generator.managers.dual_agent import DualAgentManager, DualGraphManager, DualNodeEndManager
from ..data_generator.managers.single_agent import SingleAgentManager, SingleGraphManager, SingleNodeEndManager
from ..task_generator import TaskGenerator

from magma_core.base.envs import DefaultEnv
from magma_core.configs import BackendConfig, MAGMAConfig
from magma_core.workers import LMWorkerPool
from magma_core.base.data_structures import CommanderAnswer


def _build_submit_worker(backends: Dict[str, BackendConfig]) -> LMWorkerPool:
    return LMWorkerPool(backends)


class GenerationRunner(ABC):

    tools_executor : ToolsGenExecutor

    # Managers
    agent_manager : BaseAgentManager
    data_manager : BaseGraphManager
    node_end_manager : BaseNodeEndManager
    coaching_manager : Optional[CoachingManager]
    counter_manager : BaseCounterManager

    # Task Generator
    task_generator : TaskGenerator

    _env_ref : DefaultEnv
    _model_infos : Dict

    _task_description : Dict # The current task description

    output_path : str
    logger : logging.Logger
    progress_logger : logging.Logger

    def __init__(
        self,
        config : MAGMAConfig,
        output_folder : str,
        open_gui : bool = False,
        max_total_target_steps : Optional[int] = None,
    ) -> None:
        super().__init__()
        
        config.verify()
        self.generation_seed = config.generate.get("seed", None)
        if self.generation_seed is not None:
            random.seed(self.generation_seed)

        dual_mode = config.generate["mode"] == "dual"

        if dual_mode:
            AgentCLS, GraphCLS, EndCLS = DualAgentManager, DualGraphManager, DualNodeEndManager
        else:
            AgentCLS, GraphCLS, EndCLS = SingleAgentManager, SingleGraphManager, SingleNodeEndManager

        setup_logging("output/debug.log", level=logging.DEBUG)
        self.logger = logging.getLogger("RUNNER")
        self.progress_logger = logging.getLogger("PROGRESS")

        self.task_generator = TaskGenerator(
            max_total_target_steps=15 if max_total_target_steps is None else max_total_target_steps
        )

        endpoints = [backend.endpoint for backend in config.backends.values()]
        if len(endpoints) == 1:
            self.progress_logger.info(
                "RUN | worker=%s | mode=%s | branches=%d | max_launch_per_stage=%d",
                endpoints[0],
                config.generate["mode"],
                config.generate["nb_branch"],
                config.generate["max_start_per_stage"],
            )
        else:
            self.progress_logger.info(
                "RUN | worker=%s | backends=%d | mode=%s | branches=%d | max_launch_per_stage=%d",
                endpoints,
                len(endpoints),
                config.generate["mode"],
                config.generate["nb_branch"],
                config.generate["max_start_per_stage"],
            )
        worker = _build_submit_worker(config.backends)

        self.counter_manager = BaseCounterManager.create(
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
            self.progress_logger.info("Starting Coaching Manager")
            self.coaching_manager = CoachingManager(ollama_worker=worker)
        else:
            self.progress_logger.info("Coaching Deactivated")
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
            randomized= config.generate["randomized"],
            random_seed=self.generation_seed,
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
        self.stall_timeout_s = self._read_float_env("MAGMA_GEN_STALL_TIMEOUT_SECONDS", 600.0)
        self.stall_warning_interval_s = self._read_float_env(
            "MAGMA_GEN_STALL_WARNING_INTERVAL_SECONDS",
            120.0,
        )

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
        self._log_task_overview()

        if self.coaching_manager is not None:
            self.coaching_manager.set_descriptions(self._task_description, self.tools_executor.get_tools())

        obs, _ = self._env_ref.reset(seed=0,options=o)
        situation = self.tools_executor.get_init_situation(0)

        self.agent_manager.start(situation)

        update_waiting_env = False
        tool_calls = {}
        last_progress_log = time.time()
        progress_log_interval = 30.0
        last_progress_at = time.time()
        last_progress_reason = "generation_started"
        last_watchdog_log_at = last_progress_at

        self.progress_logger.info("RUN | generation_started")
        if self.stall_timeout_s > 0:
            self.progress_logger.info(
                "RUN | stall_watchdog=enabled | timeout_seconds=%.1f | warning_interval_seconds=%.1f",
                self.stall_timeout_s,
                self.stall_warning_interval_s,
            )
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
                    self._log_grouped_completion_events()
                    last_progress_at = time.time()
                    last_progress_reason = f"tools_ended:{len(tools_ended)}"
                    last_watchdog_log_at = last_progress_at
                else:
                    if not self.keep_alive():
                        break

                if self.coaching_manager is not None and self.coaching_manager.has_pending_answer():
                    coaching_hints = self.coaching_manager.get_recent_coaching()
                    self.node_end_manager.add_coaching_nodes(coaching_hints)
                    if coaching_hints:
                        last_progress_at = time.time()
                        last_progress_reason = f"coaching_answers:{len(coaching_hints)}"
                        last_watchdog_log_at = last_progress_at

                tool_calls = self.agent_manager.get_next_actions()
                # print(manager.running[0:10])
                
                if tool_calls:
                    # tool_calls = self._build_debug_tool_call({"default_system":{"press_button"}})
                    update_waiting_env = True
                    last_progress_at = time.time()
                    last_progress_reason = f"model_actions:{len(tool_calls)}"
                    last_watchdog_log_at = last_progress_at

                now = time.time()
                if now - last_progress_log >= progress_log_interval:
                    self.progress_logger.info(
                        "STATUS | %s",
                        self.counter_manager.format_all_stage_progress(
                            len(self._task_description["stages_description"]),
                            active_only=True,
                        ),
                    )
                    last_progress_log = now

                should_stop, last_watchdog_log_at = self._check_stall_watchdog(
                    now=now,
                    last_progress_at=last_progress_at,
                    last_progress_reason=last_progress_reason,
                    last_watchdog_log_at=last_watchdog_log_at,
                )
                if should_stop:
                    break

                if self.tools_executor._gui:
                    self._env_ref.render_human()
        except KeyboardInterrupt as e:
            self.progress_logger.info("EXIT | interrupted_by_user")

        return self.export(c_path,m_path)

    @staticmethod
    def _read_float_env(name: str, default: float) -> float:
        raw_value = os.environ.get(name)
        if raw_value is None:
            return default
        try:
            return float(raw_value)
        except ValueError:
            logging.getLogger("RUNNER").warning(
                "Ignoring invalid %s=%r; using %.1f",
                name,
                raw_value,
                default,
            )
            return default

    def _log_task_overview(self):
        task_ref = self.tools_executor.task_ref
        total_stages = len(task_ref.stages)

        self.progress_logger.info(
            "RUN | task=%s | env=%s | total_stages=%d",
            task_ref.name,
            task_ref.env_id,
            total_stages,
        )

        self.logger.info(
            "Task overview name=%s class=%s env=%s total_stages=%d difficulty=%s",
            task_ref.name,
            task_ref.__class__.__name__,
            task_ref.env_id,
            total_stages,
            task_ref.approximal_difficulty,
        )
        self.logger.info(
            "Task description: %s",
            self._task_description.get("task_description", ""),
        )

        for stage_id, stage in enumerate(task_ref.stages):
            stage_description = self._task_description["stages_description"][stage_id]
            instruction = stage_description.get("instruction", "")
            if len(instruction) > 180:
                instruction = instruction[:177] + "..."

            composite_children = []
            if hasattr(stage, "stages"):
                composite_children = [
                    child.stage.__class__.__name__ if hasattr(child, "stage") else child.__class__.__name__
                    for child in getattr(stage, "stages")
                ]

            self.logger.info(
                (
                    "Stage overview id=%d class=%s instruction_class=%s empty_instruction=%s "
                    "text_only=%s composite=%s target_steps=%s acceptance_steps=%s "
                    "goal=%s instruction=%s composite_children=%s"
                ),
                stage_id,
                stage.__class__.__name__,
                stage.situation.instruction.__class__.__name__,
                stage_description.get("empty_instruction"),
                stage_description.get("text_only"),
                len(stage_description.get("composite", [])) > 0,
                getattr(stage, "target_steps", None),
                getattr(stage, "acceptance_steps", None),
                stage_description.get("goal_description", ""),
                instruction,
                composite_children,
            )

    def _log_grouped_completion_events(self):
        completion_events = self.node_end_manager.pop_completion_events()
        if len(completion_events) == 0:
            return

        grouped_events: Dict[tuple[int, str], list[int]] = defaultdict(list)
        for event in completion_events:
            grouped_events[(event.stage_id, event.route)].append(event.node_id)

        for (stage_id, route), node_ids in sorted(grouped_events.items()):
            self.progress_logger.info(
                "DONE | stage=%d | route=%s | nodes=%s",
                stage_id,
                route,
                node_ids,
            )

    def _build_liveness_snapshot(self) -> str:
        graph_snapshot = self.data_manager.format_debug_snapshot()
        end_snapshot = self.node_end_manager.format_debug_snapshot()
        if self.coaching_manager is None:
            coaching_snapshot = "coaching=disabled"
        else:
            coaching_snapshot = self.coaching_manager.format_debug_snapshot()
        counter_snapshot = self.counter_manager.format_all_stage_progress(
            len(self._task_description["stages_description"]),
            active_only=True,
        )
        return (
            f"{graph_snapshot} | {coaching_snapshot} | {end_snapshot} | "
            f"counter={counter_snapshot}"
        )

    def _check_stall_watchdog(
        self,
        *,
        now: float,
        last_progress_at: float,
        last_progress_reason: str,
        last_watchdog_log_at: float,
    ) -> tuple[bool, float]:
        if self.stall_timeout_s <= 0:
            return False, last_watchdog_log_at

        idle_seconds = now - last_progress_at
        if idle_seconds >= self.stall_timeout_s:
            self.progress_logger.warning(
                "EXIT | reason=stalled_no_progress | idle_seconds=%.1f | last_progress=%s | %s",
                idle_seconds,
                last_progress_reason,
                self._build_liveness_snapshot(),
            )
            return True, now

        if (
            self.stall_warning_interval_s > 0
            and idle_seconds >= self.stall_warning_interval_s
            and now - last_watchdog_log_at >= self.stall_warning_interval_s
        ):
            self.progress_logger.warning(
                "WATCHDOG | no_progress | idle_seconds=%.1f | last_progress=%s | %s",
                idle_seconds,
                last_progress_reason,
                self._build_liveness_snapshot(),
            )
            return False, now

        return False, last_watchdog_log_at
    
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
            self.progress_logger.info("EXIT | reason=agent_manager_stopped")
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
            self.progress_logger.info(
                "EXIT | reason=all_stages_done | %s",
                self.counter_manager.format_all_stage_progress(
                    len(self._task_description["stages_description"])
                ),
            )
            return False # All stages are completed
        
        # verifying how long the graph has failed to fetch novel datas
        if self.data_manager.get_number_of_empty_get() > 3: # At least 30s without successfull get
            self.progress_logger.info(
                "EXIT | reason=no_more_releasable_trajectory | %s",
                self.counter_manager.format_all_stage_progress(
                    len(self._task_description["stages_description"])
                ),
            )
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
