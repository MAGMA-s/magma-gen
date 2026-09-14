# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Any, List, Dict, Optional, Union
import threading
import copy

from magma_core.simulation.data_structures import (
    ActiveStageErrorState,
    EnvToolContext,
    EnvCreationInfos,
    SavedEnvData,
)
from magma_core.domain import ValidExecutionReq
from magma_core.utils.global_utils import extract_env_state_val

class EnvExecutionManager:
    """
    This class manages the windows of envs. It handles dynamic attribution of envs to EnvToolContext elements.
    Allowing to initiate envs from specific past states.
    """

    max_nb_env : int
    free_indices : List[bool]

    executing_envs: Dict[int, EnvToolContext]
    threading_lock = threading.Lock()
    saved_env_data : Dict[int, SavedEnvData]

    def __init__(self, max_nb_env : int = 256) -> None:
        self.max_nb_env = max_nb_env

        self.free_indices = [True] * max_nb_env
        self.executing_envs = {}
        self.saved_env_data = {}

    def _copy_composite_progress(self, composite_progress : Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return copy.deepcopy({} if composite_progress is None else composite_progress)

    def _copy_active_stage_error_state(
            self,
            active_stage_error_state: Optional[ActiveStageErrorState],
        ) -> ActiveStageErrorState:
        return copy.deepcopy({} if active_stage_error_state is None else active_stage_error_state)

    def _copy_saved_env_data(self, node_id : int) -> SavedEnvData:
        saved_data = self.saved_env_data[node_id]
        return SavedEnvData(
            env_state=saved_data.env_state.copy(),
            logs=saved_data.logs.copy(),
            stage_id=saved_data.stage_id,
            stage_log_length=saved_data.stage_log_length,
            attributes=copy.deepcopy(saved_data.attributes),
            tool_calls=saved_data.tool_calls,
            forgiven_tool_calls=saved_data.forgiven_tool_calls,
            composite_progress=self._copy_composite_progress(saved_data.composite_progress),
            active_stage_error_state=self._copy_active_stage_error_state(saved_data.active_stage_error_state),
        )

    def _get_free_id(self):
        try:
            idx = self.free_indices.index(True)
        except ValueError:
            return None  # No free index
        self.free_indices[idx] = False
        return idx
    
    def is_full(self):
        return not any(self.free_indices)

    def get_new_env(
            self,
            req : ValidExecutionReq,
            node_id : int,
        ) -> Optional[EnvCreationInfos]:
        """
        Get the env_state information corresponding to the source_node_id + found a available env id
        """
        env_id = self._get_free_id()
        if env_id == None:
            return None
        return EnvCreationInfos(
            node_id=node_id,
            env_id=env_id,
            saved_data=self._copy_saved_env_data(req.source_node_id),
            request=req
        )
    
    def get_saved_node_dict(self, node_id : int) -> SavedEnvData:
        """
        Return the saved node information for the requested node.
        
        :param node_id: The id of the node to retrieve information from
        :type node_id: int
        """
        if not node_id in self.saved_env_data:
            raise RuntimeError(f"Try to access saved information for a non-saved node {node_id}")
        return self._copy_saved_env_data(node_id)
    
    def overridde_saved_infos(
            self,
            node_id : int,
            new_env_state : Optional[Dict],
            new_stage_id : Optional[int],
            new_logs : Optional[List],
            new_attributes : Optional[Dict[str, Any]] = None,
            new_composite_progress : Optional[Dict[str, Any]] = None,
            new_active_stage_error_state: Optional[ActiveStageErrorState] = None,
        ):
        """
        Override saved dict infos for a specific node_id. You can set to None, fields you do not want to override.
        """
        if not node_id in self.saved_env_data:
            raise RuntimeError(f"Try to access saved information for a non-saved node {node_id}")
        
        self.saved_env_data[node_id] = self._copy_saved_env_data(node_id)
        if new_env_state is not None:
            self.saved_env_data[node_id].env_state = new_env_state
        if new_stage_id is not None:
            if new_stage_id != self.saved_env_data[node_id].stage_id:
                self.saved_env_data[node_id].tool_calls = 0
                self.saved_env_data[node_id].forgiven_tool_calls = 0
                self.saved_env_data[node_id].stage_log_length = len(
                    self.saved_env_data[node_id].logs
                )
                self.saved_env_data[node_id].composite_progress = {}
                self.saved_env_data[node_id].active_stage_error_state = {}
            self.saved_env_data[node_id].stage_id = new_stage_id
        if new_logs is not None:
            self.saved_env_data[node_id].logs = new_logs
        if new_attributes is not None:
            self.saved_env_data[node_id].attributes = copy.deepcopy(new_attributes)
        if new_composite_progress is not None:
            self.saved_env_data[node_id].composite_progress = self._copy_composite_progress(new_composite_progress)
        if new_active_stage_error_state is not None:
            self.saved_env_data[node_id].active_stage_error_state = self._copy_active_stage_error_state(new_active_stage_error_state)

    
    def pass_to_next_stage(self, env_id : int):
        """
        Update the saved toolInfos to pass to the next stage.
        """
        self.executing_envs[env_id].current_task_stage+=1
        self.executing_envs[env_id].stage_log_start_idx=len(self.executing_envs[env_id].logs)
        self.executing_envs[env_id].error_state = {}
        self.executing_envs[env_id].tool_calls = 0
        self.executing_envs[env_id].forgiven_tool_calls = 0
        self.executing_envs[env_id].source_forgiven_tool_calls = 0
    
    def tools_completed(
            self,
            env_ids : List[int],
            env_state : Dict,
        ):
        """
        Save the final state of completed environments and release their slots.

        Planner-error retries are handled before stage verification by
        ToolsGenExecutor. Consequently, every environment reaching this method
        has completed normally and its provided state is the state to persist.
        """
        for env_id in env_ids:
            
            tool_infos = self.executing_envs.pop(env_id, None)
            if tool_infos is None:
                continue  # Skip if env_id wasn't active

            cleaned_env_state = extract_env_state_val(env_state, env_id)
            self.saved_env_data[tool_infos.node_id] = SavedEnvData(
                env_state=cleaned_env_state,
                logs=tool_infos.logs,
                stage_id=tool_infos.current_task_stage,
                stage_log_length=tool_infos.stage_log_start_idx,
                attributes=copy.deepcopy(tool_infos.attributes),
                tool_calls=tool_infos.tool_calls,
                forgiven_tool_calls=tool_infos.forgiven_tool_calls,
                composite_progress=self._copy_composite_progress(tool_infos.composite_progress),
                active_stage_error_state=self._copy_active_stage_error_state(tool_infos.error_state),
            )

            self.free_indices[env_id] = True

    def forget_saved_infos(self, ids : List[int]):
        for id in ids:
            del self.saved_env_data[id]

    def init_state_dict(self, state_dict : Dict, attributes: Dict[str, Any]):
        st = extract_env_state_val(state_dict,0)
        self.saved_env_data[0] = SavedEnvData(
            env_state=st,
            logs=[],
            stage_id=0,
            stage_log_length=0,
            attributes=copy.deepcopy(attributes),
            tool_calls=0,
            forgiven_tool_calls=0,
            composite_progress={},
            active_stage_error_state={},
        )

    def add_ref_between_nodes_id(self, source_id : int, node_id : int):
        """allows to save the state dict reference of the source_id into the node_id"""
        self.saved_env_data[node_id] = self._copy_saved_env_data(source_id)


    def add_to_executing_dict(self, tool_infos : EnvToolContext, reserved_id : int):
        with self.threading_lock:
            if self.executing_envs.get(reserved_id, None) != None:
                raise ValueError("Try to allocate an env to an id already used")
            self.executing_envs[reserved_id] = tool_infos

    def get_current_env_execution(self)-> Dict[int, EnvToolContext]:
        with self.threading_lock:
            out = self.executing_envs.copy()
        return out
