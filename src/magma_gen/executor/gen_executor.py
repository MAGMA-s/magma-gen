# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Any, Tuple, cast, Union, Type, Optional
from collections import OrderedDict, defaultdict
from magma_core.base.tasks.base_task import BaseTask
import torch
from concurrent.futures import Future
import threading
import logging

from magma_core.base.data_structures import (
    Log, ToolStatus, EmptyToolCall, StageSuccess, ToolCall,
    ToolInfos, WaitingTool, EnvCreationInfos, CommanderAnswer, ToolErrorFlag,
)
from magma_core.base.envs import DefaultEnv
from magma_core.base.executor import ToolsBaseExecutor
from magma_core.protocol.payload.user_sim_payload import JudgePayload
from magma_core.workers import LMWorker, LMWorkerPool
from magma_core.utils.global_utils import add_batch_dim, batch_set_value

from .env_execution_manager import EnvExecutionManager
from .judge_utils import (
    JUDGE_MAX_RETRIES,
    build_judge_log_context,
    log_judge_final_failure,
    log_judge_retry,
    log_judge_verdict,
    parse_judge_response,
)

class ToolsGenExecutor(ToolsBaseExecutor):
    """
    The ToolsGenExecutor class is the interface between the agent and the environment in MAGMA-GEN.
    It is in charge of calling all the underlying mechanism (randomization, dispatch, tool execution..)
    """

    # Only for Generation Mode
    env_execution_manager : EnvExecutionManager # class responsible for managing the environment window only in GENERATION mode.
    tool_waiting_list : List[WaitingTool] # The list of tool which are waiting for free environment ID
    
    # Allow to handle the commander answer without action (either directly return them or if needed, judge the answer)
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
        self.tool_waiting_list = []
        self.tmp_empty_tool = []
        self.tool_in_verif = {}
        self.tmp_verified_tool = {}
        self.logger = logging.getLogger("EXECUTOR")

    def initialize(self, task_ref: BaseTask, build_first_stage: bool = True, obs_mode: str = "state_dict") -> DefaultEnv:
        self.env_execution_manager = EnvExecutionManager(self.nb_env)
        self.tool_waiting_list = []
        self.tmp_empty_tool = []
        self.tool_in_verif = {}
        self.tmp_verified_tool = {}
        out = super().initialize(task_ref, build_first_stage, obs_mode)
        self.env_execution_manager.init_state_dict(self.env.get_state_dict())
        return out
    
    def compute_actions(self, tools_call : Dict[int,CommanderAnswer]):
        """
        Take a batch of tools_calls. It's a dict where each key is a node_id associate with a dict.
        In case of GENERATION mode, the value dict contains 'tool' (the action dict) and 'src_id' (the parent node_id).
        In case of EVALUATION mode, the value dict contains directly the action dict.
        Transforms this into a batched sequence of steps per environment.
        """

        # print("------- ACTION COMPUTE -------")

        # Verify If there is no waiting env in priority.

        news_env_info = self._update_waiting_list(tools_call) # It puts empty tool call into the self.empty_tool_call
        if news_env_info:
            
            # update env state for new tools (reset)
            self._update_env_states(news_env_info)
            action = self.step()
            obs , _, _, _,_ = self.env.step(action)

            for env_info in news_env_info:
                env_id = env_info.env_id

                if isinstance(env_info.tool_call, ToolCall):
                    fn = env_info.tool_call.name
                    if fn is None:
                        raise RuntimeError("An empty tool call have reached the compute actions function -- Not normal")

                    tool_infos = self._compute_single_tool(
                        func_name = fn,
                        params = env_info.tool_call.arguments,
                        env_id = env_id,
                        obs = obs,
                        error_state = env_info.active_stage_error_state,
                        stage_id = env_info.stage_id,
                        current_node_step = env_info.tool_call.agent_step_id,
                        node_id=env_info.node_id,
                        source_node_id=env_info.tool_call.source_node_id,
                        logs=env_info.logs,
                        composite_progress=env_info.composite_progress,
                        original_log_length=env_info.stage_log_length
                    )
                    self.env_execution_manager.add_to_executing_dict(tool_infos, env_id)
                else:
                    # MultipleToolCall
                    tool_infos = self._compute_multiple_tool(
                        actions=env_info.tool_call.to_dict(),
                        env_id= env_id,
                        obs = obs,
                        error_state = env_info.active_stage_error_state,
                        stage_id= env_info.stage_id,
                        current_node_step=env_info.tool_call.agent_step_id,
                        node_id= env_info.node_id,
                        source_node_id=env_info.tool_call.source_node_id,
                        logs= env_info.logs,
                        composite_progress=env_info.composite_progress,
                        original_log_length=env_info.stage_log_length
                    )
                    self.env_execution_manager.add_to_executing_dict(tool_infos, env_id)

                if tool_infos.is_full_error():
                    # print(f"[FunctionExecutor] No poses returned for {func_name} : {tool_execution.reason}")
                    continue

                self.trajectory_converter.transform_poses_in_actions(
                    tool_infos,
                    env_id
                )

        # print("tmp added : ", [t.node_id for t in self.tmp_empty_tool])
        # print("current executing : ", [f"{tool.node_id} to {env_id}" for env_id, tool in self.env_execution_manager.get_current_env_execution().items()])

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
        stage_success = tool_status.stage_success.name if tool_status.stage_success is not None else "NONE"
        stage_state = tool_status.stage_state.name if tool_status.stage_state is not None else "NONE"
        self.logger.info(
            (
                "Executor end origin=%s node=%d env=%s stage=%d step=%d "
                "stage_success=%s stage_state=%s reward=%s"
            ),
            origin,
            node_id,
            env_id,
            tool_status.stage_id,
            current_step,
            stage_success,
            stage_state,
            tool_status.reward,
        )

    def verif_ended_tool(self, obs : Dict) -> Dict[int,ToolStatus]:

        env_snapshot = self.env_execution_manager.get_current_env_execution()
        # Add empty tool to the return :
        out = self._check_empty_tool()
        
        env_to_remove = []
        soft_reset = [] # Soft reset allows to reset the env only after a failure of the verifier.
        no_reset_entities = []
        env_state_dict : Dict = {}

        # Grouping env per current step
        groups = defaultdict(list)
        # Checking env that are RUNNING (tool is being executed)
        for env_id, env_infos in env_snapshot.items():

            traj_to_compute = env_infos.compute_tool_results(obs)

            if traj_to_compute:
                res = self.trajectory_converter.transform_poses_in_actions(
                    env_infos,
                    env_id
                )

            if env_infos.all_finished():
                if env_infos.is_full_error(): #All tools have fail (error in processing, bad robot name, full syntax errors)
                    env_to_remove.append(env_id)
                    soft_reset.append(False)
                    results, mess, att_modif = env_infos.build_return()
                    ts = ToolStatus(
                        result=results,
                        error_flags=env_infos.get_error_flags(),
                        stage_id=env_infos.current_task_stage,
                        error_descriptions=env_infos.get_error_descriptions(),
                        mess=mess,
                        attributes_modif=att_modif,
                    )
                    if env_infos.has_terminal_tool_failure():
                        ts.stage_success = StageSuccess.FAILED
                    ts.stage_state = self.task_ref.get_stage_state(
                        env_infos.current_task_stage,
                        env_infos.current_agent_step,
                        error_state=env_infos.error_state,
                    )
                    out[env_infos.node_id] = ts
                    no_reset_entities.append([])
                    self._log_executor_end(
                        env_infos.node_id,
                        env_id,
                        env_infos.current_agent_step,
                        ts,
                        origin="full_error",
                    )
                else:
                    stage_id = env_infos.current_task_stage
                    groups[stage_id].append(env_id)
                
        if groups:
            env_state_dict = self.env.get_state_dict().copy()

        # Compute return status for finished env (no tool in execution)
        for stage_id, env_ids in groups.items():

            init_situation = None
            if not stage_id == self.task_ref.get_nb_total_stage()-1:
                init_situation = self.task_ref.get_init_situation(stage_id+1)

            #TEXT-ONLY --> CATASTROPHIC ERROR
            if self.task_ref.is_stage_text_only(stage_id):
                for env_id in env_ids:
                    env_infos : ToolInfos = env_snapshot[env_id]
                    if self.task_ref.stages[stage_id].allow_tools_before_answer:
                        results, mess, att_modif = env_infos.build_return()
                        tool_status = ToolStatus(
                            result=results,
                            error_flags=env_infos.get_error_flags(),
                            error_descriptions=env_infos.get_error_descriptions(),
                            mess=mess,
                            stage_id=stage_id,
                            stage_state=self.task_ref.get_stage_state(
                                stage_id,
                                env_infos.current_agent_step,
                                error_state=env_infos.error_state,
                            ),
                            reward=0,
                            attributes_modif=att_modif,
                        ) # A tool can fail without beeing a catastrophic failure.
                        if env_infos.has_terminal_tool_failure():
                            tool_status.stage_success = StageSuccess.FAILED
                        env_to_remove.append(env_id)
                        soft_reset.append(tool_status.all_error_flags_are(ToolErrorFlag.PLANNER_ERROR))
                        no_reset_entities.append(self._extract_no_reset_entities(env_infos))
                        out[env_infos.node_id] = tool_status
                        self._log_executor_end(
                            env_infos.node_id,
                            env_id,
                            env_infos.current_agent_step,
                            tool_status,
                            origin="text_only_tool_feedback",
                        )
                        continue

                    tool_status = ToolStatus(
                        result = [False]*len(env_infos.tool_robots),
                        error_flags=[ToolErrorFlag.NONE]*len(env_infos.tool_robots),
                        error_descriptions=[""]*len(env_infos.tool_robots),
                        mess="",
                        next_situation=init_situation,
                        stage_id=stage_id,
                        stage_state= self.task_ref.get_stage_state(
                            stage_id,
                            env_infos.current_agent_step,
                            error_state=env_infos.error_state,
                        ),
                        reward=0,
                        stage_success=StageSuccess.FAILED
                    )
                    env_to_remove.append(env_id)
                    soft_reset.append(False)
                    no_reset_entities.append([])
                    out[env_infos.node_id] = tool_status
                    self._log_executor_end(
                        env_infos.node_id,
                        env_id,
                        env_infos.current_agent_step,
                        tool_status,
                        origin="text_only_auto_fail",
                    )
                continue


            # OTHERWISE CLASSIC VERIFICATION

            # StageComposite rely on this exact order (env verif then iterate on logs in the same orders than env_ids)
            # If change -> Need update in Composite
            env_scores = self.task_ref.verif_stage_env_completion(stage_id, obs, env_ids)
            env_stage_progression = []

            for i, env_id in enumerate(env_ids):
                env_infos : ToolInfos = env_snapshot[env_id]
                results, mess, att_modif = env_infos.build_return()
                
                # compute log score and combine it with env_ended
                full_logs, stage_logs = self._get_logs(env_id)
                log_score = self.task_ref.verif_stage_log_completion(
                    stage_id,
                    full_log=full_logs,
                    stage_log=stage_logs,
                    composite_progress=env_infos.composite_progress,
                )
                stage_score = self.task_ref.combine_stage_verif_scores(stage_id, env_scores[i].item(), log_score)
  
                tool_status = ToolStatus(
                    result = results,
                    error_flags=env_infos.get_error_flags(),
                    error_descriptions=env_infos.get_error_descriptions(),
                    mess=mess,
                    next_situation=init_situation,
                    stage_id=stage_id,
                    stage_state = self.task_ref.get_stage_state(
                        stage_id,
                        env_infos.current_agent_step,
                        optional_log=full_logs,
                        error_state=env_infos.error_state,
                    ),
                    reward=stage_score,
                    attributes_modif=att_modif
                )

                if stage_score == -1:
                    tool_status.stage_success = StageSuccess.FAILED
                elif stage_score == 1:
                    tool_status.stage_success = StageSuccess.FINISH
                    if init_situation is not None: # If there is a next stage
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


                env_to_remove.append(env_id)
                soft_reset.append(tool_status.all_error_flags_are(ToolErrorFlag.PLANNER_ERROR))
                no_reset_entities.append(self._extract_no_reset_entities(env_infos))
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
                env_state_dict = self._pass_to_the_next_stage(stage_id, env_stage_progression, env_state_dict)

        # print(self.env_execution_manager.current_executing_envs)

        if env_to_remove:
            if env_state_dict == {}:
                env_state_dict = self.env.get_state_dict()
            self.env_execution_manager.tools_completed(
                env_to_remove,
                env_state_dict,
                soft_reset,
                robot_names=self.trajectory_converter.agents_name,
                no_reset_entities=no_reset_entities,
                preserve_robot_articulation=False,
            )

        return self.randomizer.traduce_end_gen(out) if self.randomized else out

    def _extract_no_reset_entities(self, env_infos: ToolInfos) -> List[str]:
        out: List[str] = []
        for context in env_infos.get_result_contexts():
            values = context.get("no_reset", context.get("no_result", []))
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, (list, tuple, set)):
                continue
            for value in values:
                if isinstance(value, str) and value not in out:
                    out.append(value)
        return out


    ################ private function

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
                        result=[True],
                        error_flags=[ToolErrorFlag.NONE],
                        error_descriptions=[""],
                        stage_id= tool_infos.current_task_stage,
                        stage_state = self.task_ref.get_stage_state(
                            tool_infos.current_task_stage,
                            tool_infos.current_agent_step,
                        )
                    )
                self._log_executor_end(
                    tool_infos.node_id,
                    None,
                    tool_infos.current_agent_step,
                    out[tool_infos.node_id],
                    origin="empty_tool_non_text_stage",
                )
                # print(f"EMPTY CALL RECEIVED {tool_infos.node_id} with {tool_infos.current_agent_step} on stage {tool_infos.current_task_stage}")
                continue
            
            # Verifying there is no action in the tool call
            tc = tool_infos.answer.get_tool_call()

            if tc is not None:
                names = tc.get_names()
                full_empty = True
                for n in names:
                    if n is not None:
                        full_empty=False
                        break
                if not full_empty:  # That's mean that an action was send to a textonly stage --> Catastrophic Errors
                    out[tool_infos.node_id] = ToolStatus(
                        result=[False]*len(names),
                        error_flags=[ToolErrorFlag.NONE]*len(names),
                        error_descriptions=[""]*len(names),
                        stage_id= tool_infos.current_task_stage,
                        stage_success = StageSuccess.FAILED
                    )
                    self._log_executor_end(
                        tool_infos.node_id,
                        None,
                        tool_infos.current_agent_step,
                        out[tool_infos.node_id],
                        origin="text_only_with_action",
                    )
                    continue

            if "{" in tool_infos.answer.say or "<" in tool_infos.answer.say:
                out[tool_infos.node_id] = ToolStatus(
                    result=[False],
                    error_flags=[ToolErrorFlag.NONE],
                    error_descriptions=[""],
                    stage_id= tool_infos.current_task_stage,
                    stage_success = StageSuccess.FAILED
                )
                self._log_executor_end(
                    tool_infos.node_id,
                    None,
                    tool_infos.current_agent_step,
                    out[tool_infos.node_id],
                    origin="bad_say_format",
                )
                continue


            # we need to ask the ollama worker for a verification
            rule = self.task_ref.get_stage_rule(tool_infos.current_task_stage)
            if not rule:
                raise RuntimeError(f"Empty rule whereas the stage is a textonly in {self.task_ref.name} for id {tool_infos.current_task_stage}")
            question = self.task_ref.get_init_situation(tool_infos.current_task_stage).instruction.get_content()
            if self.randomized:
                rule = self.randomizer.traduce_attributes_to_llm(rule)
                question = self.randomizer.traduce_attributes_to_llm(question)
            payload = JudgePayload(
                rule=rule,
                model_answer=tool_infos.answer.say,
                id=tool_infos.node_id,
                question=question,
            )
            with self.verif_lock:
                self.tool_in_verif[tool_infos.node_id] = (tool_infos, 0)
            self.worker.submit(payload, callback=self._judge_done)
            
        self.tmp_empty_tool.clear()

        # Clean tools which are verified by the worker
        with self.verif_lock:
            tmp = self.tmp_verified_tool.copy()
            self.tmp_verified_tool.clear()
        
        for node_id, ts in tmp.items():
            out[node_id] = ts

        return self.randomizer.traduce_end_gen(out) if self.randomized else out
    
    def _judge_done(self, future : Future[Tuple[int,str]]):
        node_id, str_dict = future.result()
        with self.verif_lock:
            tool_infos, nb_retry = self.tool_in_verif.pop(node_id)
        
        has_next_stage = tool_infos.current_task_stage < self.task_ref.get_nb_total_stage()-1
        init_situation = None
        if has_next_stage:
            init_situation = self.task_ref.get_init_situation(tool_infos.current_task_stage+1)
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
                    result=[True],
                    error_flags=[ToolErrorFlag.NONE],
                    error_descriptions=[""],
                    stage_id= tool_infos.current_task_stage,
                    stage_state = self.task_ref.get_stage_state(
                        tool_infos.current_task_stage,
                        tool_infos.current_agent_step,
                    ),
                    stage_success = StageSuccess.FAILED,
                    next_situation=init_situation,
                    reward=0
                )
                with self.verif_lock:
                    self.tmp_verified_tool[node_id] = ts
                    self._log_executor_end(
                        node_id,
                        None,
                        tool_infos.current_agent_step,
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
            rule = self.task_ref.get_stage_rule(tool_infos.current_task_stage)
            if not rule:
                raise RuntimeError(f"Empty rule whereas the stage is a textonly in {self.task_ref.name} for id {tool_infos.current_task_stage}")
            question = self.task_ref.get_init_situation(tool_infos.current_task_stage).instruction.get_content()
            if self.randomized:
                rule = self.randomizer.traduce_attributes_to_llm(rule)
                question = self.randomizer.traduce_attributes_to_llm(question)
            payload = JudgePayload(
                rule=rule,
                model_answer=tool_infos.answer.say,
                id=tool_infos.node_id,
                question=question,
            )
            with self.verif_lock:
                self.tool_in_verif[tool_infos.node_id] = (tool_infos, nb_retry+1)
            self.worker.submit(payload, callback=self._judge_done)
            return

        verdict = judge_result.verdict
        ts = ToolStatus(
            result=[True],
            error_flags=[ToolErrorFlag.NONE],
            error_descriptions=[""],
            stage_id= tool_infos.current_task_stage,
            stage_state = self.task_ref.get_stage_state(
                tool_infos.current_task_stage,
                tool_infos.current_agent_step,
            ),
            # A text-only judgement is terminal for the current answer:
            # either the reply satisfies the rule, or the stage failed.
            # Because we enter here only if there is no action that follow
            stage_success = StageSuccess.FINISH if verdict else StageSuccess.FAILED,
            next_situation=init_situation,
            reward=1 if verdict else 0
        )
        if verdict and has_next_stage:
            info_dict = self.env_execution_manager.get_saved_node_dict(node_id)
            batched_env_state = add_batch_dim(info_dict['env_state'])
            new_env_state = self._pass_to_the_next_stage(tool_infos.current_task_stage, env_ids=[0], env_state=batched_env_state)
            self.env_execution_manager.overridde_saved_infos(node_id, new_env_state, new_stage_id=tool_infos.current_task_stage+1,new_logs=None)
        
        with self.verif_lock:
            self.tmp_verified_tool[node_id] = ts
        log_judge_verdict(self.logger, node_id, tool_infos, judge_result)
        self._log_executor_end(
            node_id,
            None,
            tool_infos.current_agent_step,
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


    def _update_waiting_list(self, tools_call : Dict[int,CommanderAnswer]) -> List[EnvCreationInfos]:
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
        # print([k['id'] for k in self.tool_waiting_list])

        cpt = 0
        for waiting_env in self.tool_waiting_list:
            if self.env_execution_manager.is_full():
                break
            env_infos = self.env_execution_manager.get_new_env(waiting_env.tool_call, waiting_env.id)
            if not env_infos:
                raise ValueError("env_infos is empty")
            
            env_infos.tool_call = waiting_env.tool_call
            env_infos.node_id = waiting_env.id

            out.append(env_infos)
            cpt+=1

        self.tool_waiting_list = self.tool_waiting_list[cpt:]

        # print("Giving priority to first elements")
        # print(out)
        # print(self.tool_waiting_list)

        for node_id, answer in tools_call.items():
            tool_call = answer.get_tool_call()
            if not tool_call:
                raise RuntimeError("A Bad Tool call reached the Executor!")
            func_names = tool_call.get_names()
            good = False
            for name in func_names:
                if name is not None:
                    good = True
                    break
            
            stage_id = self.env_execution_manager.get_saved_node_dict(tool_call.source_node_id)['stage_id']

            if not good: 
                self.env_execution_manager.add_ref_between_nodes_id(source_id=tool_call.source_node_id, node_id=node_id)
                tool_infos = EmptyToolCall(
                    node_id=node_id,
                    answer=answer,
                    current_agent_step=tool_call.agent_step_id,
                    current_task_stage=stage_id
                )
                self.tmp_empty_tool.append(tool_infos)
                continue

            if self.env_execution_manager.is_full():
                self.tool_waiting_list.append(WaitingTool(id=node_id,tool_call=tool_call))
                continue

            env_infos = self.env_execution_manager.get_new_env(tool_call, node_id)
            if env_infos is None:
                raise ValueError("env_infos is empty")
            
            env_infos.tool_call = tool_call
            env_infos.node_id = node_id

            out.append(env_infos)

        return out
    
    
