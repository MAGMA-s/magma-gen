# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Any, List, Dict, Optional, Union
import threading
import copy

from magma_core.base.data_structures import (
    ActiveStageErrorState,
    ToolInfos,
    EnvCreationInfos,
    ToolCall,
    MultipleToolCall,
    SavedEnvData,
)
from magma_core.utils.global_utils import extract_env_state_val, merge_robot_articulations

class EnvExecutionManager:
    """
    This class manages the windows of envs. It handles dynamic attribution of envs to ToolInfos elements.
    Allowing to initiate envs from specific past states.
    """

    max_nb_env : int
    free_indices : List[bool]

    executing_envs: Dict[int, ToolInfos]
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

    def get_new_env(self, tc : Union[ToolCall, MultipleToolCall], current_node_id : int) -> EnvCreationInfos:
        """Get the env_state information corresponding to the source_node_id + found a available env id"""
        env_id = self._get_free_id()
        if env_id == None:
            return None
        source_data = self._copy_saved_env_data(tc.source_node_id)
        return EnvCreationInfos(
            env_id=env_id,
            env_state = source_data.env_state,
            logs = source_data.logs,
            composite_progress = source_data.composite_progress,
            active_stage_error_state=source_data.active_stage_error_state,
            stage_id = source_data.stage_id,
            stage_log_length=source_data.stage_log_length,
            tool_call=tc,
            node_id=current_node_id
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
            self.saved_env_data[node_id].stage_id = new_stage_id
        if new_logs is not None:
            self.saved_env_data[node_id].logs = new_logs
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
    
    def tools_completed(
            self,
            env_ids : List[int],
            env_state : Dict,
            must_be_soft_reset : List[bool],
            robot_names: Optional[List[str]] = None,
            no_reset_entities: Optional[List[List[str]]] = None,
            preserve_robot_articulation: bool = True,
        ):
        """
        Allow to delete from current env the env at given id and to save their env_state.
        You can precise if you want to temporarly reset the env to the previous state it was before the tool execution (just randomizing robot pos)
        by setting must_be_soft_reset True at the same idx than the env_id.
        """
        if len(env_ids) != len(must_be_soft_reset):
            raise RuntimeError("env_ids and must_be_soft_reset has not same length")
        if no_reset_entities is not None and len(env_ids) != len(no_reset_entities):
            raise RuntimeError("env_ids and no_reset_entities has not same length")
        
        for i in range(len(env_ids)):
            env_id = env_ids[i]
            
            tool_infos = self.executing_envs.pop(env_id, None)
            if tool_infos is None:
                continue  # Skip if env_id wasn't active

            cleaned_env_state = extract_env_state_val(env_state, env_id)
            if must_be_soft_reset[i]: #Resetting the env to the state before tools execution, but keeping the articulation as it is.
                post_failure_state = cleaned_env_state
                articulation = cleaned_env_state.get('articulations', None)
                cleaned_env_state = self.saved_env_data[tool_infos.source_id].env_state.copy()
                if preserve_robot_articulation and articulation is not None:
                    cleaned_env_state['articulations'], _ = merge_robot_articulations(
                        cleaned_env_state.get('articulations', {}),
                        articulation,
                        [] if robot_names is None else robot_names,
                    )
                preserved_entities = [] if no_reset_entities is None else no_reset_entities[i]
                self._preserve_entities_after_soft_reset(
                    cleaned_env_state,
                    post_failure_state,
                    preserved_entities,
                )
                
            self.saved_env_data[tool_infos.node_id] = SavedEnvData(
                env_state=cleaned_env_state,
                logs=tool_infos.logs,
                stage_id=tool_infos.current_task_stage,
                stage_log_length=tool_infos.stage_log_start_idx,
                composite_progress=self._copy_composite_progress(tool_infos.composite_progress),
                active_stage_error_state=self._copy_active_stage_error_state(tool_infos.error_state),
            )

            self.free_indices[env_id] = True

    def _preserve_entities_after_soft_reset(
            self,
            base_state: Dict,
            source_state: Dict,
            entity_names: List[str],
        ) -> None:
        if not entity_names:
            return

        for section_name in ("actors", "articulations"):
            base_section = base_state.get(section_name, None)
            source_section = source_state.get(section_name, None)
            if not isinstance(base_section, dict) or not isinstance(source_section, dict):
                continue
            base_section = base_section.copy()
            base_state[section_name] = base_section

            for entity_name in entity_names:
                if entity_name in base_section and entity_name in source_section:
                    base_section[entity_name] = source_section[entity_name]

    def forget_saved_infos(self, ids : List[int]):
        for id in ids:
            del self.saved_env_data[id]

    def init_state_dict(self, state_dict : Dict):
        st = extract_env_state_val(state_dict,0)
        self.saved_env_data[0] = SavedEnvData(
            env_state=st,
            logs=[],
            stage_id=0,
            stage_log_length=0,
            composite_progress={},
            active_stage_error_state={},
        )

    def add_ref_between_nodes_id(self, source_id : int, node_id : int):
        """allows to save the state dict reference of the source_id into the node_id"""
        self.saved_env_data[node_id] = self._copy_saved_env_data(source_id)


    def add_to_executing_dict(self, tool_infos : ToolInfos, reserved_id : int):
        with self.threading_lock:
            if self.executing_envs.get(reserved_id, None) != None:
                raise ValueError("Try to allocate an env to an id already used")
            self.executing_envs[reserved_id] = tool_infos

    def get_current_env_execution(self)-> Dict[int, ToolInfos]:
        with self.threading_lock:
            out = self.executing_envs.copy()
        return out
