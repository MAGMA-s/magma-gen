# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat
from dataclasses import asdict
from pathlib import Path
from magma_core.protocol.agent_coaching import CoachingSessionConfig
from magma_core.workers.coaching_logs import CoachingLogWriter
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Type
import os, json, logging, time, random
from uuid import uuid4
import requests

from magma_core.simulation.envs import DefaultEnv
from magma_core.configs import MAGMAConfig
from magma_core.simulation.skills import (
    BaseSkill,
    SkillDeferredInputResult,
    SkillExecutionResult,
    SkillStatusResult,
)
from magma_core.workers import LMWorkerPool, PayloadWorker

from magma_gen.executor import ToolsGenExecutor
from magma_gen.graph import NodeResult
from magma_gen.managers import BaseCounterManager, GraphManager, NodeEndManager
from magma_gen.managers.coaching import CoachingManager
from magma_gen.agents.base import BaseAgentManager
from magma_gen.coaching.remote import RemoteCoaching
from magma_core.protocol.agent import PROTOCOL_VERSION, AgentInfo
from magma_gen import __version__
from magma_gen.observation import GraphObserver
from magma_gen.observation.client import ViewerClient
from magma_gen.observation.control import CommandResult, ControlStatus
from .logger import setup_logging
from .progress_reporter import GenerationProgressReporter
from ..task_generator import TaskGenerator


class GenerationRunner(ABC):

    tools_executor : ToolsGenExecutor

    # Managers
    agent_manager : BaseAgentManager
    data_manager : GraphManager
    node_end_manager : NodeEndManager
    coaching_manager : Optional[CoachingManager]
    counter_manager : BaseCounterManager

    # Task Generator
    task_generator : TaskGenerator

    _env_ref : DefaultEnv
    _task_description : Dict # The current task description

    output_path : str
    logger : logging.Logger
    progress_logger : logging.Logger
    progress_reporter : GenerationProgressReporter

    def __init__(
        self,
        config : MAGMAConfig,
        output_folder : str,
        open_gui : bool = False,
        max_total_target_tool_calls: Optional[int] = None,
        skill_types: Optional[List[Type[BaseSkill]]] = None,
        judge: bool = True,
        observer: GraphObserver | None = None,
        viewer_client: ViewerClient | None = None,
        run_metadata: dict | None = None,
    ) -> None:
        super().__init__()
        self.observer = observer
        self.viewer_client = viewer_client
        self.coach_mode_active = False
        self.coach_session_id: str | None = None
        self.coach_present_until = 0.0
        self.manual_coaching_available = False
        self.manual_coaching_unavailable_reason = "Runner initializing"
        self.run_metadata = run_metadata or {"run_id": str(uuid4())}
        self._ended = False

        config.verify(accept_no_backend=not judge)
        try:
            response = requests.get(
                f"{config.magma_agent_address.rstrip('/')}/v1/info",
                timeout=config.magma_agent_timeout,
            )
            response.raise_for_status()
            agent_infos = response.json()
        except (requests.RequestException, ValueError) as error:
            raise RuntimeError(
                f"Impossible to retrieve agent information from "
                f"{config.magma_agent_address!r}: {error}"
            ) from error

        if not isinstance(agent_infos, dict):
            raise RuntimeError(
                f"Agent information from {config.magma_agent_address!r} must be a JSON object."
            )

        self.config = config
        if not hasattr(self, "scenario_id"):
            self.scenario_id = "unknown"
        self.generation_seed = config.generate.get("seed", None)
        if self.generation_seed is not None:
            random.seed(self.generation_seed)

        received_version = agent_infos.get("protocol_version")
        if received_version != PROTOCOL_VERSION:
            raise ValueError(
                f"Agent {agent_infos.get('agent_id', 'unknown')!r} at {config.magma_agent_address!r} "
                f"advertises protocol_version={received_version!r}; expected {PROTOCOL_VERSION!r}. "
                "Update core and the agent in the server environment, then restart that server."
            )
        try:
            info = AgentInfo.model_validate(agent_infos)
        except ValueError as error:
            raise ValueError(
                f"Agent {agent_infos.get('agent_id', 'unknown')!r} at {config.magma_agent_address!r} "
                f"returned invalid metadata for HTTP protocol {PROTOCOL_VERSION!r}: {error}. "
                "Update core and the agent in the server environment, then restart that server."
            ) from error
        self.agent_info = info
        self.manual_coaching_available = (
            config.coaching.enabled and info.agent_id == "full-history-agent" and info.coaching_resume
        )
        if not config.coaching.enabled:
            self.manual_coaching_unavailable_reason = "Coach mode requires coaching.enabled: true"
        elif info.agent_id != "full-history-agent":
            self.manual_coaching_unavailable_reason = "Coach mode currently supports full-history-agent only"
        elif not info.coaching_resume:
            self.manual_coaching_unavailable_reason = (
                info.coaching_unavailable_reason or "The agent does not support correction reinjection"
            )
        else:
            self.manual_coaching_unavailable_reason = ""
        if viewer_client is not None:
            viewer_client.set_control_status(ControlStatus(
                available=self.manual_coaching_available,
                reason=self.manual_coaching_unavailable_reason,
            ))
        self.coaching_log_writer = CoachingLogWriter(Path(output_folder) / "_coaching_logs")
        remote: RemoteCoaching | None = None
        if config.coaching.enabled and info.specialized_coaching:
            session_config = CoachingSessionConfig.model_validate({
                "backends": {name: asdict(backend) for name, backend in config.backends.items()},
                "capture_logs": True,
            })
            remote = RemoteCoaching(config.magma_agent_address, info.specialized_coaching,
                                    self.run_metadata["run_id"], session_config, self.coaching_log_writer)
        try:
            self.remote_coaching = remote
            setup_logging("output/debug.log", level=logging.DEBUG)
            self.logger = logging.getLogger("RUNNER")
            self.progress_logger = logging.getLogger("PROGRESS")
            if config.coaching.enabled and not info.specialized_coaching:
                self.logger.warning("Specialized coaching unavailable for %s: %s", info.agent_id,
                                    info.coaching_unavailable_reason or "No specialized corrections advertised")

            self.task_generator = TaskGenerator(max_total_target_tool_calls) if max_total_target_tool_calls else TaskGenerator()

            endpoints = [backend.endpoint for backend in config.backends.values()]
            if len(endpoints) == 1:
                self.progress_logger.info(
                    "RUN | worker=%s | mode=%s | branches=%d | max_launch_per_stage=%d",
                    endpoints[0],
                    info.agent_id,
                    config.generate["nb_branch"],
                    config.generate["max_start_per_stage"],
                )
            else:
                self.progress_logger.info(
                    "RUN | worker=%s | backends=%d | mode=%s | branches=%d | max_launch_per_stage=%d",
                    endpoints,
                    len(endpoints),
                    info.agent_id,
                    config.generate["nb_branch"],
                    config.generate["max_start_per_stage"],
                )
            general_worker = LMWorkerPool(config.backends, log_sink=self.coaching_log_writer) if config.backends else None
            self.general_worker = general_worker
            coaching_worker: Optional[PayloadWorker] = general_worker
            self.coaching_worker = coaching_worker

            self.counter_manager = BaseCounterManager.create(
                nb_branch=config.generate["nb_branch"],
                max_launch=config.generate["max_start_per_stage"],
            )
            self.data_manager = GraphManager(
                counter_manager=self.counter_manager,
                ollama_worker=general_worker,
                observer=observer
            )
            if config.coaching.enabled:
                self.progress_logger.info("Starting Coaching Manager")
                self.coaching_manager = CoachingManager(
                    ollama_worker=coaching_worker,
                    remote=remote,
                    coaching_resume=info.coaching_resume,
                    examples_config=config.coaching.examples,
                    agent_type=info.agent_id,
                )
                self.counter_manager.set_coaching_success_callback(
                    self.coaching_manager.example_registry.register_successful_attempts
                )
            else:
                self.progress_logger.info("Coaching Deactivated")
                self.coaching_manager = None

            self.node_end_manager = NodeEndManager(
                ollama_worker=general_worker,
                graph_manager=self.data_manager,
                coaching_manager=self.coaching_manager, #could be none to deactivate coaching
                counter_manager=self.counter_manager,
                coaching_config=config.coaching,
            )
            self.tools_executor = ToolsGenExecutor(
                nb_env = config.generate["nb_env"],
                planner_endpoint= config.magma_planner_address,
                ollama_worker=general_worker,
                gui=open_gui,
                randomized= config.generate["randomized"],
                random_seed=self.generation_seed,
                judge=judge,
            )

            self.agent_manager = BaseAgentManager(
                number_of_branch = config.generate["nb_branch"],
                server_address = config.magma_agent_address,
                timeout=config.magma_agent_timeout,
                graph_manager=self.data_manager,
                node_end_manager=self.node_end_manager,
                max_update_size= config.generate["nb_max_update"],
                skill_types=skill_types,
            )

            self.output_path = output_folder
            self.progress_reporter = GenerationProgressReporter(
                data_manager=self.data_manager,
                node_end_manager=self.node_end_manager,
                counter_manager=self.counter_manager,
                coaching_manager=self.coaching_manager,
            )
        except BaseException:
            # Construction can fail before the caller receives a runner to close.
            try:
                self.end_process()
            except Exception:
                logging.getLogger("RUNNER").exception(
                    "Unable to clean up generation after initialization failed"
                )
            raise

    @abstractmethod
    def run(self):
        raise NotImplementedError()

    def _process_viewer_commands(self) -> bool:
        """Only the simulation thread may accept commands or alter the graph."""
        client = self.viewer_client
        if client is None:
            return False
        previous_mode = self.coach_mode_active
        results: list[CommandResult] = []
        commands, session_id, present_until = client.take_commands()
        now = time.monotonic()
        if (self.coach_mode_active and self.coach_session_id == session_id
                and present_until > now):
            self.coach_present_until = present_until
        if self.coach_mode_active and now >= self.coach_present_until:
            self.coach_mode_active = False
            self.coach_session_id = None
        for command in commands:
            with client.control_lock:
                session_id, present_until = client.session_id, client.present_until
            now = time.monotonic()
            if self.coach_mode_active and self.coach_session_id == session_id:
                self.coach_present_until = present_until
            if self.coach_mode_active and now >= self.coach_present_until:
                self.coach_mode_active = False
                self.coach_session_id = None
            try:
                if not self.manual_coaching_available:
                    raise ValueError("Manual coaching is unavailable for this run")
                if command.session_id != session_id or present_until <= now:
                    raise ValueError("Coach session expired")
                request_id = None
                if command.kind == "coach_mode":
                    if not command.enabled and self.coach_session_id != command.session_id:
                        raise ValueError("This tab does not own Coach mode")
                    self.coach_mode_active = bool(command.enabled)
                    self.coach_session_id = command.session_id if command.enabled else None
                    self.coach_present_until = present_until if command.enabled else 0.0
                else:
                    if not self.coach_mode_active or self.coach_session_id != command.session_id:
                        raise ValueError("Coach mode is not active")
                    node = self.data_manager.get_node(command.node_id)
                    # A pre-decision environment and skill snapshot must both still exist.
                    self.tools_executor.env_execution_manager.get_saved_node_dict(node.parent.get_id())
                    self.agent_manager.skill_manager.get_suspended_answer(node.parent.get_skill_state_ref())
                    request_id = self.coaching_manager.submit_manual_intervention(
                        node, command.decision, command.reason, command.expected_decision,
                        command.command_id, self.counter_manager,
                    )
                results.append(CommandResult(
                    command_id=command.command_id, status="accepted", coaching_request_id=request_id,
                ))
            except (ValueError, RuntimeError) as error:
                results.append(CommandResult(command_id=command.command_id, status="rejected", message=str(error)))
        client.set_control_status(ControlStatus(
            available=self.manual_coaching_available, coach_mode_active=self.coach_mode_active,
            session_id=self.coach_session_id,
            reason="" if self.manual_coaching_available else self.manual_coaching_unavailable_reason,
        ), results)
        return previous_mode != self.coach_mode_active or bool(commands)

    def _single_task_run(self, output_path: str) -> NodeResult:
        self.agent_manager.skill_manager.build_api(self.tools_executor)
        o = self.tools_executor.get_env_options()

        self._task_description = self.tools_executor.get_loaded_task_descriptions()
        if self.observer is not None:
            self.observer.stages(self._task_description["stages_description"])
        self.progress_reporter.log_task_overview(
            self.tools_executor.task_ref,
            self._task_description,
        )

        if self.coaching_manager is not None:
            self.coaching_manager.set_descriptions(
                self._task_description,
                self.agent_manager.skill_manager.get_api(),
                scenario_id=self.scenario_id,
            )

        obs, _ = self.tools_executor.reset_environment(
            o,
            seed=0,
            reconfigure=False,
        )
        situation = self.tools_executor.get_init_situation()

        self.agent_manager.start(situation)

        last_progress_log = time.time()
        progress_log_interval = 30.0
        last_progress_at = time.time()
        last_progress_reason = "generation_started"
        last_watchdog_log_at = last_progress_at

        self.progress_logger.info("RUN | generation_started")
        self.progress_reporter.log_stall_watchdog_enabled()
        try:
            while True:
                if self._process_viewer_commands():
                    last_progress_at = time.time()
                    last_progress_reason = "viewer_control"
                    last_watchdog_log_at = last_progress_at
                if self.observer is not None:
                    self.observer.tick()
                action = self.tools_executor.step() # this will return the action to take for each env
                obs, _, _, _, _ = self._env_ref.step(action)

                tools_ended = self.tools_executor.verif_ended_tool(obs)
                # tools_ended may contains a dict with node_id and the tool status associated
                # with the end of the execution

                skill_tick = self.agent_manager.skill_manager.tick(tools_ended)
                has_exe = skill_tick.has_execution()
                has_end = skill_tick.has_ended_status()
                has_deferred_input = any(
                    isinstance(result, SkillDeferredInputResult)
                    for result in skill_tick.results.values()
                )

                for node_id, result in skill_tick.results.items():
                    if node_id not in tools_ended:
                        self.tools_executor.alias_node_state(
                            result.environment_source_node_id,
                            node_id,
                        )

                if not has_exe and not has_end and not has_deferred_input:
                    if not self.keep_alive():
                        break

                if has_exe:
                    # Send Valid Request to the executor
                    requests = {}
                    for node_id, result in skill_tick.results.items():
                        if not isinstance(result, SkillExecutionResult):
                            continue
                        requests[node_id] = result.request
                        self.data_manager.get_running_node(
                            node_id
                        ).set_executed_answer(result.executed_answer)
                    self.tools_executor.compute_actions(
                        tools_call=requests,
                    )

                    last_progress_at = time.time()
                    last_progress_reason = f"model_actions:{len(requests)}"
                    last_watchdog_log_at = last_progress_at

                if has_end:
                    # Process node execution
                    status_results = {
                        node_id: result.status_event
                        for node_id, result in skill_tick.results.items()
                        if isinstance(result, SkillStatusResult)
                    }
                    for node_id, status_event in status_results.items():
                        self.node_end_manager.node_ended(node_id, status_event)

                    self.progress_reporter.log_grouped_completion_events()
                    last_progress_at = time.time()
                    last_progress_reason = f"tools_ended:{len(status_results)}"
                    last_watchdog_log_at = last_progress_at

                if has_deferred_input:
                    deferred_results = {
                        node_id: result.deferred_input
                        for node_id, result in skill_tick.results.items()
                        if isinstance(result, SkillDeferredInputResult)
                    }
                    for node_id, transition in deferred_results.items():
                        self.node_end_manager.publish_deferred_input(
                            node_id,
                            transition,
                        )
                    last_progress_at = time.time()
                    last_progress_reason = (
                        f"deferred_inputs:{len(deferred_results)}"
                    )
                    last_watchdog_log_at = last_progress_at

                if self.coaching_manager is not None and self.coaching_manager.has_pending_answer():
                    # If there is coaching answer that are waiting we reinject them into the agent
                    coaching_hints = self.coaching_manager.get_recent_coaching()
                    self.agent_manager.add_coaching_nodes(coaching_hints)
                    if coaching_hints:
                        last_progress_at = time.time()
                        last_progress_reason = f"coaching_answers:{len(coaching_hints)}"
                        last_watchdog_log_at = last_progress_at

                now = time.time()
                if now - last_progress_log >= progress_log_interval:
                    self.progress_reporter.log_status(self._task_description)
                    last_progress_log = now

                should_stop = False
                if not self.coach_mode_active:
                    should_stop, last_watchdog_log_at = self.progress_reporter.check_stall_watchdog(
                        now=now,
                        last_progress_at=last_progress_at,
                        last_progress_reason=last_progress_reason,
                        last_watchdog_log_at=last_watchdog_log_at,
                        task_description=self._task_description,
                    )
                if should_stop:
                    break

                if self.tools_executor._gui:
                    self._env_ref.unwrapped.render_human()
        except KeyboardInterrupt as e:
            self.progress_logger.info("EXIT | interrupted_by_user")

        if self.viewer_client is not None:
            self.viewer_client.stop_accepting()
        return self.export(output_path)

    def export(self, path: str) -> NodeResult:
        os.makedirs(path, exist_ok=True)

        headers = {
            **self.run_metadata,
            "generator_version": __version__,
            "export_complete": False,
            "agent_id": self.agent_info.agent_id,
            "agent_version": self.agent_info.agent_version,
            "roots": [node.storage_id for node in self.data_manager.root_nodes],
            "env_options" : self.tools_executor.get_env_options(),
            "data_folder" : path,
            "task_description" : self._task_description,
            "error_statistics": self.tools_executor.get_error_statistics(),
        }
        temporary = os.path.join(path, "config.json.tmp")
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(headers, file, indent=2)
        os.replace(temporary, os.path.join(path, "config.json"))
        result = self.data_manager.export(path)
        headers["export_complete"] = True
        temporary = os.path.join(path, "config.json.tmp")
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(headers, file, indent=2)
        os.replace(temporary, os.path.join(path, "config.json"))
        return result



    def end_process(self) -> None:
        """Launch the end process Stopping all threads."""
        if self._ended:
            return
        self._ended = True
        if self.viewer_client is not None:
            self.viewer_client.stop_accepting()
        agent = getattr(self, "agent_manager", None)
        graph = getattr(self, "data_manager", None)
        coaching = getattr(self, "coaching_manager", None)
        if agent is not None:
            agent.stop_requested.set()
        if graph is not None:
            graph.thread_running = False
            self.counter_manager.trajectory_available.set()
        if coaching is not None:
            coaching.thread_running = False
            with coaching.shared_state.dispatch_condition:
                coaching.shared_state.dispatch_condition.notify_all()
        if getattr(self, "remote_coaching", None) is not None:
            try:
                self.remote_coaching.close()
            except Exception:
                # Report cleanup failures without hiding the generation error.
                logging.getLogger("RUNNER").exception("Unable to close remote coaching session during shutdown")
        if agent is not None:
            agent.thread_running = False
        for manager in (agent, graph, coaching):
            if manager is not None and manager.thread.is_alive():
                manager.thread.join(timeout=1.0)
        if getattr(self, "general_worker", None) is not None:
            self.general_worker.close()
        if self.observer is not None:
            self.observer.finish()
        if hasattr(self, "_env_ref"):
            self._env_ref.close()
        if coaching is not None:
            coaching.example_registry.clear_pending()

    def keep_alive(self) -> bool:
        """
        Return True if we need to keep all the managers alive to finish the task
        """

        if self.coaching_manager is not None:
            self.coaching_manager.raise_if_failed()

        # Verify that the agent thread is still running
        if not self.agent_manager.still_running():
            self.progress_logger.info("EXIT | reason=agent_manager_stopped")
            return False

        # graph + agent updates
        graph_updating = self.data_manager.keep_alive()

        if graph_updating:
            return True

        # coaching
        if self.coaching_manager is not None:
            coaching = self.coaching_manager.is_coaching() or self.agent_manager.has_coaching_pending()
            # There is one node in coaching or multiple node that are waiting to be coached or nodes waiting to be added to graph
            if coaching:
                return True

        if self.coach_mode_active:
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
