# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Any, Tuple, cast, Union, Type, Optional
from copy import deepcopy
from collections import OrderedDict, defaultdict
from magma_core.simulation.tasks.base_task import BaseTask
from magma_core.simulation.stage import TextOnlyValidationMode
import torch
from concurrent.futures import Future
import threading
import logging

from magma_core.simulation.data_structures import (
    ActiveStageErrorState,
    Log,
    ToolStatus,
    StageSuccess,
    EnvToolContext,
    EnvCreationInfos,
    RobotToolStatus,
    ToolErrorFlag,
)
from magma_core.domain import EmptyToolCall, ValidExecutionReq
from magma_core.simulation.envs import DefaultEnv
from magma_core.simulation.executor import SingleTaskExecutor
from magma_core.protocol.payload.user_sim_payload import JudgePayload
from magma_core.workers import LMWorker, LMWorkerPool
from magma_core.utils.global_utils import (
    add_batch_dim,
    apply_env_state_updates,
    batch_set_value,
    extract_env_state_val,
    restore_disallowed_actor_states,
)
from .env_execution_manager import EnvExecutionManager
from .judge_utils import (
    JUDGE_MAX_RETRIES,
    build_judge_log_context,
    log_judge_final_failure,
    log_judge_retry,
    log_judge_verdict,
    parse_judge_response,
)
from ..task_generator import materialize_completion_answer_stages


# One initial execution followed by at most three internal retries. The counter
# is scoped to the ValidExecutionReq currently occupying an environment slot
# and is reset whenever compute_actions assigns a new request to that slot.
MAX_PLANNER_RETRIES = 3

class ToolsGenExecutor(SingleTaskExecutor):
    """
    The ToolsGenExecutor class is the interface between the agent and the environment in MAGMA-GEN.
    It is in charge of calling all the underlying mechanism (randomization, dispatch, tool execution..)
    """

    # Only for Generation Mode
    env_execution_manager : EnvExecutionManager # class responsible for managing the environment window only in GENERATION mode.
    req_waiting_list : List[Tuple[int,ValidExecutionReq]] # The list of tool which are waiting for free environment ID

    # Requests currently bound to an environment slot. Generation requests may
    # come directly from an agent answer or from an intermediate skill tick. We
    # keep the exact physical request here so a planner failure can rebuild the
    # complete batch without returning through the skill or graph managers.
    executing_requests: Dict[int, ValidExecutionReq]
    planner_retry_counts: Dict[int, int]
    
    # Allow to handle the agent answer without action (either directly return them or if needed, judge the answer)
    tmp_empty_tool : List[EmptyToolCall]

    tool_in_verif : Dict[int, Tuple[EmptyToolCall, int]] # Stock node that are waiting for the judgement + the number of retry. After 2 retry, just mark as failed.
    verif_lock = threading.Lock()
    tmp_verified_tool : Dict[int, ToolStatus] # Stock node which are received their judgement and waiting to be returned.
    logger : logging.Logger

    def __init__(
            self,
            ollama_worker : Union[LMWorker, LMWorkerPool],
            planner_endpoint : str,
            nb_env : int = 128,
            gui : bool = False,
            randomized : bool = False,
            random_seed: Optional[int] = None,
            judge: bool = True,
        ):
        super().__init__(
            nb_env,
            planner_endpoint=planner_endpoint,
            ollama_worker=ollama_worker,
            gui=gui,
            nb_randomization=int(randomized),
            random_seed=random_seed,
        )

        self.env_execution_manager = EnvExecutionManager(self.nb_env)
        self.req_waiting_list = []
        self.executing_requests = {}
        self.planner_retry_counts = {}
        self.tmp_empty_tool = []
        self.tool_in_verif = {}
        self.tmp_verified_tool = {}
        self.logger = logging.getLogger("EXECUTOR")
        self.judge = judge
        self._reset_error_statistics()

    def initialize(
            self,
            task_ref: BaseTask,
            build_first_stage: bool = True,
            obs_mode: str = "state_dict",
            sim_backend: str = "auto"
        ) -> DefaultEnv:
        self.env_execution_manager = EnvExecutionManager(self.nb_env)
        self.req_waiting_list = []
        self.executing_requests = {}
        self.planner_retry_counts = {}
        self.tmp_empty_tool = []
        self.tool_in_verif = {}
        self.tmp_verified_tool = {}
        self._reset_error_statistics()
        detection_tool_names = sorted(
            name
            for name, tool in task_ref.Tools_cls.registry.items()
            if tool.is_detection
        )
        task_ref.stages = materialize_completion_answer_stages(
            task_ref.stages,
            detection_tool_names,
        )
        out = super().initialize(task_ref, build_first_stage, obs_mode, sim_backend)
        self.env_execution_manager.init_state_dict(
            self.env.unwrapped.get_state_dict(),
            attributes=self.task_ref.get_init_attributes(),
        )
        return out

    def _reset_error_statistics(self) -> None:
        self.sampled_error_count = 0
        self.sampled_stage_count = 0
        self.applied_injection_count = 0
        self.encountered_injection_error_count = 0
        self.sampled_errors_by_type: Dict[str, int] = defaultdict(int)
        self.applied_injections_by_type: Dict[str, int] = defaultdict(int)
        self.encountered_injection_errors_by_type: Dict[str, int] = defaultdict(int)

    def _initialize_stage_error_state(
        self,
        task_ref: BaseTask,
        stage_id: int,
        error_state: ActiveStageErrorState,
        obs: Dict,
        env_id: int,
        attributes: Dict[str, Any],
        agent_id: int = 0,
    ) -> ActiveStageErrorState:
        initialized_state = super()._initialize_stage_error_state(
            task_ref,
            stage_id,
            error_state,
            obs,
            env_id,
            attributes,
            agent_id,
        )
        if not error_state and initialized_state:
            self.sampled_stage_count += 1
            self.sampled_error_count += len(initialized_state)
            for error_name in initialized_state:
                self.sampled_errors_by_type[error_name] += 1
        return initialized_state

    def get_error_statistics(self) -> Dict[str, Any]:
        return {
            "sampled_stage_count": self.sampled_stage_count,
            "sampled_error_count": self.sampled_error_count,
            "sampled_errors_by_type": dict(sorted(self.sampled_errors_by_type.items())),
            "applied_injection_count": self.applied_injection_count,
            "applied_injections_by_type": dict(sorted(self.applied_injections_by_type.items())),
            "encountered_injection_error_count": self.encountered_injection_error_count,
            "encountered_injection_errors_by_type": dict(
                sorted(self.encountered_injection_errors_by_type.items())
            ),
        }
    
    def compute_actions(self, tools_call : Dict[int, ValidExecutionReq]):
        """
        Take a batch of tools_calls. It's a dict where each key is a node_id associate with a dict.
        In case of GENERATION mode, the value dict contains 'tool' (the action dict) and 'src_id' (the parent node_id).
        In case of EVALUATION mode, the value dict contains directly the action dict.
        Transforms this into a batched sequence of steps per environment.
        """

        # print("------- ACTION COMPUTE -------")

        # Verify If there is no waiting env in priority.
        # AND puts empty tool call into the self.empty_tool_call
        news_env_info = self._update_waiting_list(tools_call)
        
        if news_env_info:
            
            # update env state for new tools (reset)
            self._update_env_states(news_env_info)
            obs = self.env.unwrapped.get_obs()

            for env_info in news_env_info:
                # Keep the request for the full lifetime of the occupied env
                # slot. In particular, do not reconstruct a multi-robot retry
                # from the failed RobotToolStatus list: the original request is
                # the only source that still contains every call in the batch.
                self.executing_requests[env_info.env_id] = env_info.request
                self.planner_retry_counts[env_info.env_id] = 0
                tool_infos = self._compute_tool(
                    task_ref=self.task_ref,
                    randomizer=self.randomizer if self.randomized else None,
                    calls= env_info.request.calls,
                    env_id= env_info.env_id,
                    obs = obs,
                    error_state = env_info.saved_data.active_stage_error_state,
                    stage_id= env_info.saved_data.stage_id,
                    current_node_step=env_info.request.agent_step_id,
                    node_id = env_info.node_id,
                    source_node_id=env_info.get_source_node_id(),
                    logs= env_info.saved_data.logs,
                    composite_progress=env_info.saved_data.composite_progress,
                    original_log_length=env_info.saved_data.stage_log_length,
                    attributes=env_info.saved_data.attributes,
                    previous_tool_calls=env_info.saved_data.tool_calls,
                    previous_forgiven_tool_calls=env_info.saved_data.forgiven_tool_calls,
                )
                self.env_execution_manager.add_to_executing_dict(tool_infos, env_info.env_id)

                if tool_infos.is_full_error():
                    # print(f"[FunctionExecutor] No poses returned for {func_name} : {tool_execution.reason}")
                    continue

                self.trajectory_converter.transform_poses_in_actions(
                    tool_infos,
                    env_info.env_id
                )

        # print("tmp added : ", [t.node_id for t in self.tmp_empty_tool])
        # print("current executing : ", [f"{tool.node_id} to {env_id}" for env_id, tool in self.env_execution_manager.get_current_env_execution().items()])

    def alias_node_state(self, source_node_id: int, target_node_id: int) -> None:
        self.env_execution_manager.add_ref_between_nodes_id(
            source_id=source_node_id,
            node_id=target_node_id,
        )

    def step(self) -> Union[torch.Tensor, OrderedDict]:
        """
        Execute the actions in the environment.

        Returns:
            Dict: If SingleAGent env, return a batched tensor of action. For MultiAGent, return an OrderedDict
        """
        return self.trajectory_converter.step(self.env_execution_manager.get_current_env_execution())

    def _log_executor_end(
        self,
        node_id: int,
        env_id: Optional[int],
        current_step: int,
        tool_status: ToolStatus,
        origin: str,
    ) -> None:
        injection_error_indices = {
            index
            for index, robot_status in enumerate(tool_status.robots_status)
            if robot_status.error_flag == ToolErrorFlag.INJECTION_ERROR
        }
        self.encountered_injection_error_count += len(injection_error_indices)

        if env_id is not None:
            env_context = self.env_execution_manager.get_current_env_execution().get(env_id)
            if env_context is not None:
                for index, tool_context in enumerate(env_context.tool_robots):
                    execution = tool_context.tool_execution
                    if not execution.injection_applied:
                        continue
                    self.applied_injection_count += 1
                    error_names = {
                        error.get_name()
                        for error in execution.active_error_instances
                    }
                    for error_name in error_names:
                        self.applied_injections_by_type[error_name] += 1
                        if index in injection_error_indices:
                            self.encountered_injection_errors_by_type[error_name] += 1

        stage_success = tool_status.stage_success.name if tool_status.stage_success is not None else "NONE"
        stage_state = tool_status.stage_state.name if tool_status.stage_state is not None else "NONE"
        self.logger.info(
            (
                "Executor end origin=%s node=%d env=%s stage=%d step=%d "
                "tool_calls=%d forgiven_tool_calls=%d effective_tool_calls=%d "
                "stage_success=%s stage_state=%s reward=%s"
            ),
            origin,
            node_id,
            env_id,
            tool_status.stage_id,
            current_step,
            tool_status.tool_calls,
            tool_status.forgiven_tool_calls,
            tool_status.effective_tool_calls,
            stage_success,
            stage_state,
            tool_status.reward,
        )

    def _compute_stage_state(
        self,
        tool_status: ToolStatus,
        logs: Optional[List[Log]] = None,
    ) -> None:
        tool_status.stage_state = self.task_ref.get_stage_state(
            stage_id=tool_status.stage_id,
            tool_calls=tool_status.tool_calls,
            forgiven_tool_calls=tool_status.forgiven_tool_calls,
            stage_success=tool_status.stage_success,
            optional_log=logs,
        )

    def verif_ended_tool(self, obs : Dict) -> Dict[int,ToolStatus]:

        env_snapshot = self.env_execution_manager.get_current_env_execution()
        # Add empty tool to the return :
        out = self._check_empty_tool()
        
        env_to_remove = []
        env_state_dict : Dict = {}

        # A ToolStatus is built as soon as a physical batch finishes and then
        # reused during stage verification. Besides avoiding duplicate status
        # construction, this lets us detect planner failures before applying
        # state updates, logs, stage completion, or environment release.
        finished_tool_statuses: Dict[int, ToolStatus] = {}

        # Planner failures are retried as complete physical batches. These env
        # slots remain allocated and are deliberately excluded from `groups`,
        # so the normal completion path below cannot verify or release them.
        planner_retry_env_ids: List[int] = []
        planner_exhausted_env_ids: List[int] = []

        # Grouping env per current step
        groups = defaultdict(list)
        # Checking env that are RUNNING (tool is being executed)
        for env_id, env_infos in env_snapshot.items():

            env_infos.compute_tool_results(obs)

            if env_infos.all_finished():
                stage_id = env_infos.current_task_stage
                stage_forbids_tools = (
                    self.task_ref.is_stage_text_only(stage_id)
                    and not self.task_ref.stages[stage_id].allows_tools_before_answer()
                )

                if stage_forbids_tools:
                    next_input = None
                    if stage_id < self.task_ref.get_nb_total_stage() - 1:
                        next_input = self.task_ref.get_stage_input(stage_id + 1)

                    env_to_remove.append(env_id)
                    tool_status = env_infos.build_catastrophic_failure_status(next_input)
                    out[env_infos.node_id] = tool_status
                    self._log_executor_end(
                        env_infos.node_id,
                        env_id,
                        env_infos.current_agent_step,
                        tool_status,
                        origin="text_only_auto_fail",
                    )
                elif env_infos.is_full_error():
                    #All tools have fail (error in processing, bad robot name, full syntax errors)
                    env_to_remove.append(env_id)
                    ts = env_infos.build_tool_status()
                    if env_infos.has_terminal_tool_failure():
                        ts.stage_success = StageSuccess.FAILED
                    self._compute_stage_state(ts)
                    out[env_infos.node_id] = ts
                    self._log_executor_end(
                        env_infos.node_id,
                        env_id,
                        env_infos.current_agent_step,
                        ts,
                        origin="full_error",
                    )
                else:
                    # A planner error is a completed physical execution whose
                    # verifier returned ToolResult(ok=False); it is not covered
                    # by `is_full_error()`, which represents invalid calls or
                    # failures occurring before a physical result exists.
                    tool_status = env_infos.build_tool_status()

                    if (
                        tool_status.should_restore_source_env_state()
                        and self.planner_retry_counts.get(env_id, 0) < MAX_PLANNER_RETRIES
                    ):
                        tool_results = []
                        for tool_context in env_infos.tool_robots:
                            result = tool_context.get_result()
                            tool_results.append({
                                "tool": tool_context.tool_execution.function_name,
                                "robot": tool_context.robot_name,
                                "ok": None if result is None else result.ok,
                                "reason": None if result is None else result.reason,
                            })
                        self.logger.warning(
                            "Planner-error retry requested node=%d env=%d "
                            "next_retry=%d/%d tool_results=%s",
                            env_infos.node_id,
                            env_id,
                            self.planner_retry_counts.get(env_id, 0) + 1,
                            MAX_PLANNER_RETRIES,
                            tool_results,
                        )
                        # Do not expose this intermediate result to skills or to
                        # the graph. A multi-robot batch is transactional: if one
                        # planner result fails, every sibling call is rolled back
                        # and every call from the same request is reconstructed.
                        planner_retry_env_ids.append(env_id)
                    else:
                        if tool_status.should_restore_source_env_state():
                            self.logger.warning(
                                "Planner-error retry limit reached node=%d env=%d "
                                "retries=%d; returning the last status",
                                env_infos.node_id,
                                env_id,
                                self.planner_retry_counts.get(env_id, 0),
                            )
                            planner_exhausted_env_ids.append(env_id)
                        finished_tool_statuses[env_id] = tool_status
                        groups[stage_id].append(env_id)

        if planner_retry_env_ids:
            self._manage_planner_errors(planner_retry_env_ids, env_snapshot)

        if planner_exhausted_env_ids:
            exhausted_env_infos = []
            for env_id in planner_exhausted_env_ids:
                failed_tool_infos = env_snapshot[env_id]
                request = self.executing_requests.get(env_id)
                if request is None:
                    raise RuntimeError(
                        f"Missing execution request for planner failure in env {env_id}"
                    )
                exhausted_env_infos.append(
                    EnvCreationInfos(
                        env_id=env_id,
                        node_id=failed_tool_infos.node_id,
                        saved_data=self.env_execution_manager.get_saved_node_dict(
                            request.source_node_id
                        ),
                        request=request,
                    )
                )
            self._update_env_states(exhausted_env_infos)
            obs = self.env.unwrapped.get_obs()
                
        if groups:
            env_state_dict = self.env.unwrapped.get_state_dict().copy()
            state_was_updated = False
            for env_ids in groups.values():
                for env_id in env_ids:
                    state_was_updated |= apply_env_state_updates(
                        env_state_dict,
                        env_id,
                        env_snapshot[env_id].get_state_updates(),
                    )
                    allowed_actors = env_snapshot[env_id].get_allowed_moving_actors()
                    if allowed_actors is None:
                        continue

                    source_state = self.env_execution_manager.get_saved_node_dict(
                        env_snapshot[env_id].source_id
                    ).env_state
                    restored_actors = restore_disallowed_actor_states(
                        env_state_dict,
                        source_state,
                        env_id,
                        allowed_actors,
                    )
                    if restored_actors is None:
                        self.logger.warning(
                            "Actor movement protection disabled due to an incompatible "
                            "state layout node=%d env=%d allowed=%s",
                            env_snapshot[env_id].node_id,
                            env_id,
                            sorted(allowed_actors),
                        )
                        continue
                    if restored_actors:
                        state_was_updated = True
                        self.logger.info(
                            "Restored disallowed actors node=%d env=%d actors=%s",
                            env_snapshot[env_id].node_id,
                            env_id,
                            restored_actors,
                        )
            if state_was_updated:
                self.env.unwrapped.set_state_dict(env_state_dict)
                obs = self.env.unwrapped.get_obs()

        # Compute return status for finished env (no tool in execution)
        for stage_id, env_ids in groups.items():

            next_input = None
            if not stage_id == self.task_ref.get_nb_total_stage()-1:
                next_input = self.task_ref.get_stage_input(stage_id+1)

            # Text-only stages reaching this point explicitly allow tools.
            if self.task_ref.is_stage_text_only(stage_id):
                for env_id in env_ids:
                    env_infos : EnvToolContext = env_snapshot[env_id]
                    tool_status = finished_tool_statuses[env_id]
                    if env_infos.has_terminal_tool_failure():
                        tool_status.stage_success = StageSuccess.FAILED
                    self._compute_stage_state(tool_status)
                    env_to_remove.append(env_id)
                    out[env_infos.node_id] = tool_status
                    self._log_executor_end(
                        env_infos.node_id,
                        env_id,
                        env_infos.current_agent_step,
                        tool_status,
                        origin="text_only_tool_feedback",
                    )
                continue


            # OTHERWISE CLASSIC VERIFICATION

            # StageComposite rely on this exact order (env verif then iterate on logs in the same orders than env_ids)
            # If change -> Need update in Composite
            env_scores = self.task_ref.verif_stage_env_completion(stage_id, obs, env_ids)
            env_stage_progression = []

            for i, env_id in enumerate(env_ids):
                env_infos : EnvToolContext = env_snapshot[env_id]
                
                # compute log score and combine it with env_ended
                full_logs, stage_logs = self._get_logs(env_id)
                log_score = self.task_ref.verif_stage_log_completion(
                    stage_id,
                    full_log=full_logs,
                    stage_log=stage_logs,
                    composite_progress=env_infos.composite_progress,
                )
                stage_score = self.task_ref.combine_stage_verif_scores(stage_id, env_scores[i].item(), log_score)

                tool_status = finished_tool_statuses[env_id]
                tool_status.next_input = next_input
                tool_status.reward = stage_score

                if stage_score == -1:
                    tool_status.stage_success = StageSuccess.FAILED
                elif stage_score == 1:
                    tool_status.stage_success = StageSuccess.FINISH
                    if next_input is not None: # If there is a next stage
                        env_stage_progression.append(env_id)
                        self.env_execution_manager.pass_to_next_stage(env_id)
                elif self.task_ref.should_reset_same_stage(stage_id):
                    # stage composite special reset case
                    batch_set_value(
                        state_env=env_state_dict,
                        env_ids=torch.tensor([env_id]),
                        template=self.task_ref._default_env_state
                    )
                    self.env_execution_manager.executing_envs[env_id].stage_log_start_idx=len(self.env_execution_manager.executing_envs[env_id].logs)

                self._compute_stage_state(tool_status, full_logs)


                env_to_remove.append(env_id)
                out[env_infos.node_id] = tool_status
                self._log_executor_end(
                    env_infos.node_id,
                    env_id,
                    env_infos.current_agent_step,
                    tool_status,
                    origin="stage_verification",
                )
            
            if env_stage_progression:
                # Here we modify the env state for env which pass to the next stage. 
                # We do not directly set the env stage, we are just changing the env state that will be saved with tools_completed after and reload later.
                env_state_dict = self._pass_to_the_next_stage(
                    self.task_ref,
                    stage_id,
                    env_stage_progression,
                    env_state_dict,
                )

        # print(self.env_execution_manager.current_executing_envs)

        if env_to_remove:
            if env_state_dict == {}:
                env_state_dict = self.env.unwrapped.get_state_dict()
            self.env_execution_manager.tools_completed(
                env_to_remove,
                env_state_dict,
            )

            # Normal completion is now the only path that releases an env slot.
            # Planner retries never enter `env_to_remove`, so their request and
            # retry count must remain available for the following execution.
            for env_id in env_to_remove:
                self.executing_requests.pop(env_id, None)
                self.planner_retry_counts.pop(env_id, None)

        return self.randomizer.traduce_end(out) if self.randomized else out

    ################ private function

    def _manage_planner_errors(self, env_ids : List[int], env_snapshot : Dict[int,EnvToolContext]):
        retry_env_infos: List[EnvCreationInfos] = []

        # Restore every failed slot from the complete state preceding this
        # request. Robot articulations, held objects and scenario state must stay
        # consistent, so retries never mix in initial or post-failure states.
        for env_id in env_ids:
            failed_tool_infos = env_snapshot[env_id]
            request = self.executing_requests.get(env_id)
            if request is None:
                raise RuntimeError(
                    f"Missing execution request for planner retry in env {env_id}"
                )

            source_data = self.env_execution_manager.get_saved_node_dict(
                request.source_node_id
            )
            retry_env_infos.append(
                EnvCreationInfos(
                    env_id=env_id,
                    node_id=failed_tool_infos.node_id,
                    saved_data=source_data,
                    request=request,
                )
            )

        self._update_env_states(retry_env_infos)
        retry_obs = self.env.unwrapped.get_obs()

        for retry_env_info in retry_env_infos:
            env_id = retry_env_info.env_id
            failed_tool_infos = env_snapshot[env_id]
            saved_data = retry_env_info.saved_data
            retry_number = self.planner_retry_counts.get(env_id, 0) + 1

            # Rebuild ToolExecution objects from the original calls. Reusing
            # the old EnvToolContext would reuse consumed latent actions and
            # final ToolResults. All logical data comes from the source node
            # so logs, attributes, counters and composite progress produced
            # by the rolled-back attempt are discarded as well.
            retried_tool_infos = self._compute_tool(
                task_ref=self.task_ref,
                randomizer=self.randomizer if self.randomized else None,
                calls=retry_env_info.request.calls,
                env_id=env_id,
                obs=retry_obs,
                error_state=deepcopy(failed_tool_infos.error_state),
                stage_id=saved_data.stage_id,
                current_node_step=retry_env_info.request.agent_step_id,
                node_id=retry_env_info.node_id,
                source_node_id=retry_env_info.request.source_node_id,
                logs=saved_data.logs,
                composite_progress=saved_data.composite_progress,
                original_log_length=saved_data.stage_log_length,
                attributes=saved_data.attributes,
                previous_tool_calls=saved_data.tool_calls,
                previous_forgiven_tool_calls=saved_data.forgiven_tool_calls,
            )

            # Replace the context in place. The env id stays reserved; only
            # the physical batch associated with it changes.
            with self.env_execution_manager.threading_lock:
                self.env_execution_manager.executing_envs[env_id] = retried_tool_infos

            self.planner_retry_counts[env_id] = retry_number
            self.logger.info(
                "Retrying complete planner-error batch node=%d env=%d "
                "retry=%d/%d calls=%s",
                retry_env_info.node_id,
                env_id,
                self.planner_retry_counts[env_id],
                MAX_PLANNER_RETRIES,
                retry_env_info.request.calls,
            )

            # Planning is rerun for every call, including siblings whose
            # previous execution succeeded but was undone by the reset.
            # Pre-execution call errors require no trajectory and will be
            # collected normally on the next verifier pass.
            if not retried_tool_infos.is_full_error():
                self.trajectory_converter.transform_poses_in_actions(
                    retried_tool_infos,
                    env_id,
                    planner_attempt=retry_number,
                )

    def _check_empty_tool(self) -> Dict[int, ToolStatus]:
        """
        Check all current toolCall from tmp_tool, which are tool call without action. It also check empty tool from tmp_verified 

        If the targetted stage id is a TextOnlyStage, it add it to the verification queue.
        Otherwise, it directly return it to the dual agent manager.
        
        :return: ToolStatus dict with node id as key which are ended (not textonly stage and no action was provided)
        :rtype: Dict[int, ToolStatus]
        """
        out = {}

        for tool_infos in self.tmp_empty_tool:
            # If it's not a textonly stage we just send it back to the system
            if not self.task_ref.is_stage_text_only(tool_infos.current_task_stage):
                out[tool_infos.node_id] = ToolStatus(
                        robots_status=[RobotToolStatus("","",False,ToolErrorFlag.NONE)],
                        error_descriptions=[""],
                        stage_id= tool_infos.current_task_stage,
                        attributes=tool_infos.attributes,
                        tool_calls=tool_infos.tool_calls,
                        forgiven_tool_calls=tool_infos.forgiven_tool_calls,
                    )
                self._compute_stage_state(out[tool_infos.node_id])
                self._log_executor_end(
                    tool_infos.node_id,
                    None,
                    tool_infos.get_step_id(),
                    out[tool_infos.node_id],
                    origin="empty_tool_non_text_stage",
                )
                # print(f"EMPTY CALL RECEIVED {tool_infos.node_id} with {tool_infos.current_agent_step} on stage {tool_infos.current_task_stage}")
                continue

            model_answer = tool_infos.execution_request.get_say()

            if not model_answer.strip():
                out[tool_infos.node_id] = ToolStatus(
                    robots_status=[RobotToolStatus("", "", False, ToolErrorFlag.NONE)],
                    error_descriptions=[""],
                    failure_reason="The judge rejected the empty text-only answer.",
                    stage_id=tool_infos.current_task_stage,
                    stage_success=StageSuccess.FAILED,
                    reward=0,
                    attributes=tool_infos.attributes,
                    tool_calls=tool_infos.tool_calls,
                    forgiven_tool_calls=tool_infos.forgiven_tool_calls,
                )
                self._compute_stage_state(out[tool_infos.node_id])
                self._log_executor_end(
                    tool_infos.node_id,
                    None,
                    tool_infos.get_step_id(),
                    out[tool_infos.node_id],
                    origin="empty_text_answer",
                )
                continue

            if "{" in model_answer or "<" in model_answer:
                out[tool_infos.node_id] = ToolStatus(
                    robots_status=[RobotToolStatus("","",False,ToolErrorFlag.NONE)],
                    error_descriptions=[""],
                    failure_reason=(
                        "The answer was rejected before judging because a text-only stage "
                        "must not contain structured tool or markup-like content."
                    ),
                    stage_id= tool_infos.current_task_stage,
                    stage_success = StageSuccess.FAILED,
                    attributes=tool_infos.attributes,
                    tool_calls=tool_infos.tool_calls,
                    forgiven_tool_calls=tool_infos.forgiven_tool_calls,
                )
                self._compute_stage_state(out[tool_infos.node_id])
                self._log_executor_end(
                    tool_infos.node_id,
                    None,
                    tool_infos.get_step_id(),
                    out[tool_infos.node_id],
                    origin="bad_say_format",
                )
                continue

            validation_mode = self.task_ref.get_stage_text_only_validation(
                tool_infos.current_task_stage
            )
            if validation_mode is TextOnlyValidationMode.SAY_ONLY:
                has_next_stage = (
                    tool_infos.current_task_stage
                    < self.task_ref.get_nb_total_stage() - 1
                )
                next_input = None
                if has_next_stage:
                    next_input = self.task_ref.get_stage_input(
                        tool_infos.current_task_stage + 1
                    )
                tool_status = ToolStatus(
                    robots_status=[
                        RobotToolStatus("", "", False, ToolErrorFlag.NONE)
                    ],
                    error_descriptions=[""],
                    stage_id=tool_infos.current_task_stage,
                    stage_success=StageSuccess.FINISH,
                    next_input=next_input,
                    reward=1,
                    attributes=tool_infos.attributes,
                    tool_calls=tool_infos.tool_calls,
                    forgiven_tool_calls=tool_infos.forgiven_tool_calls,
                )
                self._compute_stage_state(tool_status)
                if has_next_stage:
                    saved_data = self.env_execution_manager.get_saved_node_dict(
                        tool_infos.node_id
                    )
                    batched_env_state = add_batch_dim(saved_data.env_state)
                    new_env_state = self._pass_to_the_next_stage(
                        self.task_ref,
                        tool_infos.current_task_stage,
                        env_ids=[0],
                        env_state=batched_env_state,
                    )
                    self.env_execution_manager.overridde_saved_infos(
                        tool_infos.node_id,
                        extract_env_state_val(new_env_state, 0),
                        new_stage_id=tool_infos.current_task_stage + 1,
                        new_logs=None,
                    )
                out[tool_infos.node_id] = tool_status
                self._log_executor_end(
                    tool_infos.node_id,
                    None,
                    tool_infos.get_step_id(),
                    tool_status,
                    origin="say_only_success",
                )
                continue

            # we need to ask the ollama worker for a verification
            self._send_to_judge(tool_infos)
            
        self.tmp_empty_tool.clear()

        # Clean tools which are verified by the worker
        with self.verif_lock:
            tmp = self.tmp_verified_tool.copy()
            self.tmp_verified_tool.clear()
        
        for node_id, ts in tmp.items():
            out[node_id] = ts

        return self.randomizer.traduce_end(out) if self.randomized else out
    
    def _send_to_judge(self, tool_infos : EmptyToolCall):
        if not self.judge:
            with self.verif_lock:
                self.tool_in_verif[tool_infos.node_id] = (tool_infos, 0)
            future: Future[Tuple[int, str]] = Future()
            future.set_result((tool_infos.node_id, '{"verdict": true}'))
            self._judge_done(future)
            return

        rule = self.task_ref.get_stage_rule(tool_infos.current_task_stage)
        if not rule:
            raise RuntimeError(f"Empty rule whereas the stage is a textonly in {self.task_ref.name} for id {tool_infos.current_task_stage}")
        question = self.task_ref.get_stage_input(tool_infos.current_task_stage).instruction.get_content()
        if self.randomized:
            rule = self.randomizer.traduce_attributes_to_llm(rule)
            question = self.randomizer.traduce_attributes_to_llm(question)
        payload = JudgePayload(
            rule=rule,
            model_answer= tool_infos.execution_request.get_say(),
            id=tool_infos.node_id,
            question=question,
        )
        with self.verif_lock:
            self.tool_in_verif[tool_infos.node_id] = (tool_infos, 0)
        self.worker.submit(payload, callback=self._judge_done)

    
    def _judge_done(self, future : Future[Tuple[int,str]]):
        """
        Callback when a judge has finished evaluate the model answer to a text-only stage
        """
        node_id, str_dict = future.result()
        with self.verif_lock:
            tool_infos, nb_retry = self.tool_in_verif.pop(node_id)
        
        has_next_stage = tool_infos.current_task_stage < self.task_ref.get_nb_total_stage()-1
        next_input = None
        if has_next_stage:
            next_input = self.task_ref.get_stage_input(tool_infos.current_task_stage+1)
        try:
            judge_result = parse_judge_response(str_dict)
        except Exception as err:
            judge_context = build_judge_log_context(self.task_ref, tool_infos, str_dict)
            attempt = nb_retry + 1
            max_attempts = JUDGE_MAX_RETRIES + 1
            if nb_retry >= JUDGE_MAX_RETRIES:
                log_judge_final_failure(
                    self.logger,
                    node_id,
                    tool_infos,
                    err,
                    judge_context,
                    attempt=attempt,
                    max_attempts=max_attempts,
                )
                ts = ToolStatus(
                    robots_status=[RobotToolStatus("","",False,ToolErrorFlag.NONE)],
                    error_descriptions=[""],
                    failure_reason=(
                        "The text-only answer could not be validated because the judge "
                        f"returned an invalid response: {err}"
                    ),
                    stage_id= tool_infos.current_task_stage,
                    stage_success = StageSuccess.FAILED,
                    next_input=next_input,
                    reward=0,
                    attributes=tool_infos.attributes,
                    tool_calls=tool_infos.tool_calls,
                    forgiven_tool_calls=tool_infos.forgiven_tool_calls,
                )
                self._compute_stage_state(ts)
                with self.verif_lock:
                    self.tmp_verified_tool[node_id] = ts
                    self._log_executor_end(
                        node_id,
                        None,
                        tool_infos.get_step_id(),
                        ts,
                        origin="judge_rejected_final_failure",
                    )
                    return

            log_judge_retry(
                self.logger,
                node_id,
                tool_infos,
                err,
                judge_context,
                attempt=attempt,
                max_attempts=max_attempts,
                retry=nb_retry + 1,
                max_retries=JUDGE_MAX_RETRIES,
            )
            self._send_to_judge(tool_infos)
            return

        verdict = judge_result.verdict
        failure_reason = None
        if not verdict:
            failure_reason = str(
                judge_result.payload.get("reason", judge_result.payload.get("explanation", ""))
            ).strip()
            if not failure_reason:
                failure_reason = "The judge rejected the text-only answer."

        ts = ToolStatus(
            robots_status=[RobotToolStatus("","",False,ToolErrorFlag.NONE)],
            error_descriptions=[""],
            failure_reason=failure_reason,
            stage_id= tool_infos.current_task_stage,
            # A text-only judgement is terminal for the current answer:
            # either the reply satisfies the rule, or the stage failed.
            # Because we enter here only if there is no action that follow
            stage_success = StageSuccess.FINISH if verdict else StageSuccess.FAILED,
            next_input=next_input,
            reward=1 if verdict else 0,
            attributes=tool_infos.attributes,
            tool_calls=tool_infos.tool_calls,
            forgiven_tool_calls=tool_infos.forgiven_tool_calls,
        )
        self._compute_stage_state(ts)
        if verdict and has_next_stage:
            saved_data = self.env_execution_manager.get_saved_node_dict(node_id)
            batched_env_state = add_batch_dim(saved_data.env_state)
            new_env_state = self._pass_to_the_next_stage(
                self.task_ref,
                tool_infos.current_task_stage,
                env_ids=[0],
                env_state=batched_env_state,
            )
            self.env_execution_manager.overridde_saved_infos(
                node_id,
                extract_env_state_val(new_env_state, 0),
                new_stage_id=tool_infos.current_task_stage + 1,
                new_logs=None,
            )
        
        with self.verif_lock:
            self.tmp_verified_tool[node_id] = ts
        log_judge_verdict(self.logger, node_id, tool_infos, judge_result)
        self._log_executor_end(
            node_id,
            None,
            tool_infos.get_step_id(),
            ts,
            origin="judge_success",
        )


    def _get_logs(self, env_id: int) -> Tuple[List[Log], List[Log]]:
        """
        Return the log corresponding to the given env_id. First is full log and second is log for the stage
        """
        tool_infos = self.env_execution_manager.get_current_env_execution().get(env_id, None)
        if tool_infos:
            return tool_infos._get_logs()
        return [], []
 
    def _get_node_infos(self, node_id):
        """Allows to retrieve the env information (env_state and logs) from a specific nodes"""
        return self.env_execution_manager.get_saved_node_dict(node_id)


    def _update_env_states(self, envs_infos: List[EnvCreationInfos]):
        """
        Override specific envs in the current state with provided env_state dicts.
        Call env.unwrapped.get_obs() after this when callers need observations from the updated state.
        """

        st = self.env.unwrapped.get_state_dict().copy() #type: ignore

        def _recursive_update_state(main_dict: Dict, env_id: int, update_dict: Dict):
            for key, value in update_dict.items():
                if isinstance(value, dict):
                    _recursive_update_state(main_dict[key], env_id, value)
                else:
                    main_dict[key][env_id] = value.clone()

        for env_info in envs_infos:
            env_id = env_info.env_id
            env_state = env_info.get_env_state()
            _recursive_update_state(st, env_id, env_state)

        self.env.unwrapped.set_state_dict(st)

    def _update_waiting_list(self, tools_call : Dict[int,ValidExecutionReq]) -> List[EnvCreationInfos]:
        """
        Place the newer tools_call behind waiting tool_call and then proceed in a FIFO order. 
        For each available environment, reserve the env_id for a specific tool_call.
        Return the list of tools_call to execute. A dict with "func" the tool action, "node_id" the associate node_id.
        Others are placed into the waiting list.
        Empty tool call (no tool action) are directly placed into the tmp_empty_tool dict to be treated in the next env_ended loop.
        Additionally, if the stage id corresponding to the tool is a textonly - Place it also in the tmp_empty_tool, will be treated as a catastrophic failure.
        """
        out = []

        # print("RECEIVE : ", list(tools_call.keys()))
        # print([k['id'] for k in self.req_waiting_list])

        cpt = 0
        for node_id, waiting_request in self.req_waiting_list:
            if self.env_execution_manager.is_full():
                break
            env_infos = self.env_execution_manager.get_new_env(
                waiting_request,
                node_id,
            )
            if not env_infos:
                raise ValueError("env_infos is empty")

            out.append(env_infos)
            cpt+=1

        self.req_waiting_list = self.req_waiting_list[cpt:]

        # print("Giving priority to first elements")
        # print(out)
        # print(self.req_waiting_list)

        for node_id, execution_request in tools_call.items():           
            source_saved_data = self.env_execution_manager.get_saved_node_dict(
                execution_request.source_node_id
            )
            stage_id = source_saved_data['stage_id']

            if not execution_request.contains_call(): 
                # Meaning its only contains an answer for the user
                self.env_execution_manager.add_ref_between_nodes_id(
                    source_id=execution_request.source_node_id, node_id=node_id
                )
                tool_infos = EmptyToolCall(
                    node_id=node_id,
                    execution_request=execution_request,
                    current_task_stage=stage_id,
                    attributes=source_saved_data.attributes,
                    tool_calls=source_saved_data.tool_calls,
                    forgiven_tool_calls=source_saved_data.forgiven_tool_calls,
                )
                self.tmp_empty_tool.append(tool_infos)
                continue
            
            # if we are here that's mean we have somme tool to execute
            if self.env_execution_manager.is_full():
                self.req_waiting_list.append((node_id, execution_request))
                continue

            env_infos = self.env_execution_manager.get_new_env(execution_request, node_id)
            if env_infos is None:
                raise ValueError("env_infos is empty")

            out.append(env_infos)

        return out
    
    
