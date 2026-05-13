# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from typing import Dict, List, Optional, Union, TypeVar, Generic, Protocol
from queue import Queue
import threading, time, json, logging
from abc import ABC, abstractmethod
from concurrent.futures import Future

from ..data_graph import NodeResult
from .counter import BaseCounterManager, RootTrajectory, StageRetryTrajectory, FinishedTrajectory

from magma_core.base.data_structures import (
    ToolStatus, Situation, Instruction, TemplateInstruction, UserInstruction
)
from magma_core.utils.text_utils import (
    build_model_return_from_executor,
    format_history_message,
    format_model_history_message,
)
from magma_core.protocol.payload.user_sim_payload import ParaphrasingPayload, GenInstructionPayload
from magma_core.workers import LMWorker, LMWorkerPool

class RunningNodeProtocol(Protocol):
    def get_id(self) -> int:
        ...
    def get_stage_id(self) -> int:
        ...
    def get_data(self) -> Dict:
        ...

CompleteSituationNodeType = TypeVar("CompleteSituationNodeType")
SituationNodeType = TypeVar("SituationNodeType")
RunningNodeType = TypeVar("RunningNodeType", bound=RunningNodeProtocol)

class BaseGraphManager(ABC, Generic[CompleteSituationNodeType, SituationNodeType, RunningNodeType]):

    root_nodes : List[CompleteSituationNodeType] = []
    retry_stage_nodes : Dict[int, List[SituationNodeType]]

    pending : Queue[SituationNodeType] = Queue() # Stock situation computed from model generation

    pending_for_paraphrasing : Dict
    paraphrasing_lock = threading.Lock()
    
    running : Dict[int, RunningNodeType] = {}
    running_lock = threading.Lock()

    update : bool = False
    update_lock = threading.Lock()

    NODE_ID = 1

    counter_manager : BaseCounterManager
    worker : Union[LMWorker, LMWorkerPool]
    no_more_node_availaible : int # Stock if the last periodic get from counter was empty
    logger : logging.Logger

    def __init__(self, counter_manager : BaseCounterManager, ollama_worker : Union[LMWorker, LMWorkerPool], max_history_length : int) -> None:
        self.counter_manager = counter_manager
        self.worker = ollama_worker
        self.logger = logging.getLogger("GRAPH")
        self.thread = threading.Thread(target=self._periodic_success_get, args=(10,), daemon=True)
        self.thread_running = True
        self.thread.start()

        self.thread_exception = None
        self.exception_lock = threading.Lock()
        self.pending_for_paraphrasing = {}
        self.retry_stage_nodes = {}

        self.max_history_length = max_history_length

    ### Thread

    def _periodic_success_get(self, period : float):
        try:
            self.no_more_node_availaible = 0
            while self.thread_running:
                start_time = time.time()
                # print("===== START SUCCESS EXTRACTION =====")
                new_trajs = self.counter_manager.extract_news_success_trajectory()
                
                if not new_trajs:
                    self.no_more_node_availaible+=1
                    # print("[GRAPH] Found no waiting success traj")
                else:
                    self.no_more_node_availaible = 0
                    self.logger.info("Received %d released success trajectories from the counter", len(new_trajs))

                for traj in new_trajs:
                    self._handle_released_trajectory(traj)

                elapsed = time.time() - start_time
                sleep_time = max(0, period - elapsed)
                time.sleep(sleep_time)
        except Exception as e:
            with self.exception_lock:
                self.thread_exception = e
        
        self.thread_running = False

    def _handle_released_trajectory(self, traj: FinishedTrajectory) -> None:
        if isinstance(traj, StageRetryTrajectory):
            self._requeue_initial_stage_nodes(traj.stage_id)
            return

        if isinstance(traj, RootTrajectory) or (
            traj.next_situation is None and getattr(traj, "terminal_node", None) is None
        ):
            for root_node in self.root_nodes:
                self.counter_manager.count_pending_per_stage(0)
                self.pending.put(root_node)  # type: ignore[arg-type]
            self.logger.info(
                "Re-queued %d root situation(s) after a root trajectory retry",
                len(self.root_nodes),
            )
            return

        if traj.next_situation is None:
            raise RuntimeError("A Success traj from the last stage have reached the creation of a new stage")
        self.logger.info(
            "Re-injecting success trajectory node=%d stage=%d towards next situation type=%s",
            traj.terminal_node.id,
            traj.terminal_node.stage_id,
            traj.next_situation.instruction.__class__.__name__,
        )

        if isinstance(traj.next_situation.instruction, TemplateInstruction):
            payload = self._build_gen_payload(traj)
            self.worker.submit(payload, callback=self._on_gen_done)

        elif isinstance(traj.next_situation.instruction, UserInstruction):
            ins = traj.next_situation.instruction.get_content()
            if not ins in self.pending_for_paraphrasing:
                i = len(self.pending_for_paraphrasing)
                self.pending_for_paraphrasing[ins] = {
                    "id" : i, #id to found it within the callback
                    "previous" : [], #storing previous generation (windows to 5-length)
                    "waiting" : [] #waiting traj for this instruction
                }
            with self.paraphrasing_lock:
                payload = self._build_paraphrasing_payload(traj)
                self.worker.submit(payload, callback=self._on_paraphrasing_done)
                self.pending_for_paraphrasing[ins]["waiting"].append(traj)

        else: # If its an empty instruction, we just pass the original status return
            self.create_situation_node(
                traj.next_situation,
                reset_step=True,
                parent_node=traj.terminal_node, #type: ignore
                override_instruction=traj.override_instruction
            )

    def register_initial_stage_node(self, node: SituationNodeType) -> None:
        stage_id = node.get_stage_id()  # type: ignore[attr-defined]
        nodes = self.retry_stage_nodes.setdefault(stage_id, [])
        if node not in nodes:
            nodes.append(node)

    def _requeue_initial_stage_nodes(self, stage_id: int) -> None:
        nodes = self.retry_stage_nodes.get(stage_id, [])
        if len(nodes) == 0:
            self.logger.warning(
                "Cannot retry stage %d because no initial stage node is registered",
                stage_id,
            )
            return

        for node in nodes:
            self.counter_manager.count_pending_per_stage(stage_id)
            self.pending.put(node)
        self.logger.info(
            "Re-queued %d initial situation node(s) for stage %d retry",
            len(nodes),
            stage_id,
        )

    def _build_paraphrasing_payload(self, traj : FinishedTrajectory) -> ParaphrasingPayload:
        queries = []
        conversation = []
        node = traj.terminal_node
        template_answer = traj.next_situation.instruction.get_content() #type: ignore (we already raise before if next_situation is none)
        
        while node is not None:
            conversation.append({"author":"MODEL", "content":node.get_data()['say']})
            ins = node.get_situation().instruction
            if isinstance(ins, UserInstruction):
                queries.append(ins.get_content())
                author = "USER"
            else:
                author = "SYSTEM"
            conversation.append({"author":author, "content":ins.get_content()})
            node = node.get_last_commander_parent()

        queries.append(template_answer)
        return ParaphrasingPayload(
            queries=queries,
            real_conversation=conversation[-4:],
            previous_variant=self.pending_for_paraphrasing[template_answer]["previous"].copy(),
            id=self.pending_for_paraphrasing[template_answer]["id"],
        )
    
    def _build_gen_payload(self, traj : FinishedTrajectory) -> GenInstructionPayload:
        if not traj.next_situation or not isinstance(traj.next_situation.instruction, TemplateInstruction):
            raise RuntimeError()
        key = f"{traj.terminal_node.get_stage_id()}-{traj.next_situation.instruction.template}"
        with self.paraphrasing_lock:
            if not key in self.pending_for_paraphrasing:
                id = len(self.pending_for_paraphrasing)
                variants = []
                self.pending_for_paraphrasing[key]={"trajs":[traj], "id":id, "variants":variants}
            else:
                self.pending_for_paraphrasing[key]["trajs"].append(traj)
                id = self.pending_for_paraphrasing[key]["id"]
                variants = self.pending_for_paraphrasing[key]["variants"]
        
        return GenInstructionPayload(
            traj.next_situation.instruction.template,
            traj.next_situation.instruction.context,
            traj.terminal_node.get_data()['say'],
            variants,
            id
        )
    
    def _root_template(self, fut : Future):
        pass
    
    def _on_gen_done(self, fut : Future):
        i, result = fut.result()

        with self.paraphrasing_lock:
            traj = None
            k = None
            for key, dic in self.pending_for_paraphrasing.items():
                if dic['id'] == i:
                    traj = dic["trajs"].pop(0)
                    k = key
                    break
        
        if traj is None or k is None:
            raise RuntimeError("Receive a Gen Instruction but no waiting traj found")
        if traj.next_situation is None:
            raise RuntimeError("A Success traj from the last stage have reached the creation of a new stage")
        
        with self.paraphrasing_lock:
            self.pending_for_paraphrasing[k]['variants'].append(result)
            if len(self.pending_for_paraphrasing[k]['variants']) > 5:
                self.pending_for_paraphrasing[k]['variants'].pop(0)

        traj.next_situation.instruction.set_content(result)
        
        self.create_situation_node(
            traj.next_situation,
            reset_step=True,
            parent_node=traj.terminal_node, #type: ignore
            override_instruction=traj.override_instruction
        )


    def _on_paraphrasing_done(self, fut : Future):
        i, result = fut.result()
        with self.paraphrasing_lock:
            traj = None
            for dic in self.pending_for_paraphrasing.values():
                if dic['id'] == i:
                    traj = dic["waiting"].pop(0)
                    break
            
        if traj is None:
            raise RuntimeError("Receive a paraphrasing but no waiting traj found")
            
        if traj.next_situation is None:
            raise RuntimeError("A Success traj from the last stage have reached the creation of a new stage")

        original_instruction = traj.next_situation.instruction.get_content()      
        # print(f"Got {result} for {traj.terminal_node.id}. Original {original_instruction}")
        traj.next_situation.instruction = UserInstruction(result)
        with self.paraphrasing_lock:
            self.pending_for_paraphrasing[original_instruction]['previous'].append(result)
            if len(self.pending_for_paraphrasing[original_instruction]['previous']) > 5:
                self.pending_for_paraphrasing[original_instruction]['previous'].pop(0)

        self.create_situation_node(
            traj.next_situation,
            reset_step=True,
            parent_node=traj.terminal_node, #type: ignore
            override_instruction=traj.override_instruction
        )

    ### Rest of the code

    def reset(self):
        self.root_nodes = []
        self.retry_stage_nodes = {}
        with self.running_lock:
            self.running.clear()
        with self.paraphrasing_lock:
            self.pending_for_paraphrasing.clear()
        self.no_more_node_availaible = 0
        self.NODE_ID = 1
        

    def get_new_node_id(self):
        """
        Get a new node id and increment.
        """
        N = self.NODE_ID
        self.NODE_ID+=1
        return N    

    def has_pending(self) -> bool:
        return not self.pending.empty()
    
    def get_running_nodes_id(self) -> List:
        with self.running_lock:
            out = list(self.running.keys())
        return out
    
    def keep_alive(self)-> bool:
        """
        Return True if there is still some updates to compute
        """
        if not self.thread_running:
            with self.exception_lock:
                if self.thread_exception != None:
                    self.logger.error("The graph thread ended with an exception")
                    raise self.thread_exception

        if not self.pending.empty(): return True # there are nodes in pending
            
        with self.running_lock:
            out = len(self.running) != 0
        
        if out:
            return True # nodes are still running
        
        with self.update_lock:
            out = self.update #update in the dual agent

        return out
    
    def get_number_of_empty_get(self) -> int:
        """
        Return the number of consecutive try without having compute novel trajectory
        """
        return self.no_more_node_availaible
    
    def start_pending_updates(self):
        with self.update_lock:
            self.update = True
        self.no_more_node_availaible = 0
    
    @abstractmethod
    def end_pending_updates(self):
        raise NotImplementedError
    
    def extract_pending_nodes(self, max_update_size : int) -> List[SituationNodeType]:
        """
        Get some nodes to update from pending.
        
        :param max_update_size: The maximal number of nodes to extract from pending.
        :type max_update_size: int
        :return: The List of SituationNode.
        :rtype: List[SituationNode]
        """
        self.updating_env = []
        for _ in range(min(max_update_size, self.pending.qsize())):
            s_node = self.pending.get()
            self.updating_env.append(s_node) 
        return self.updating_env
    
    def add_new_running_nodes(self, running_nodes : List[RunningNodeType]):
        added = {}
        for n in running_nodes:
            added[n.get_id()] = n
            self.counter_manager.add_running_per_stage(n.get_stage_id())
        with self.running_lock:
            self.running.update(added)
        
    def get_nb_remaining(self):
        with self.running_lock:
            run_nb = len(self.running)
        return self.pending.qsize() + run_nb

    def format_debug_snapshot(self) -> str:
        with self.running_lock:
            running_ids = sorted(self.running.keys())
        with self.update_lock:
            updating = self.update
        return (
            f"graph_pending={self.pending.qsize()} "
            f"graph_running={running_ids or '-'} "
            f"graph_update={updating} "
            f"graph_empty_gets={self.no_more_node_availaible}"
        )
    
    @abstractmethod
    def start_root_nodes(self, l : List[Situation]):
        """
        Create root nodes from the list of situation you passed
        """
        raise NotImplementedError

    @abstractmethod
    def create_situation_node(
            self,
            situation : Situation,
            reset_step : bool,
            parent_node : RunningNodeType,
            override_instruction : Optional[Instruction] = None,
        ) -> bool:
        """
        Allow to create a situation node from a given situation.

        If a commanderNode is passed as parent, it will create a situation node for each child of this commander.
        If override_instruction is set, it will override the instruction from the situation.
        If reset_step is set to True (default), it will consider the Situation Node as initial (step_agent=1)
        
        :param situation: Situation to create from
        :type situation: Situation
        :param parent_node: The parent Commander node of this situation. 
        :type parent_node: CommanderNode
        :param override_instruction: The new instruction.
        :type override_instruction: Optional[Instruction]
        :param reset_step: Set to true to consider this node as initial (default)
        :return: Description
        :rtype: bool
        """
        raise NotImplementedError
    
    @abstractmethod
    def create_alt_situation_node(
            self,
            next_situation : Union[Situation, None],
            parent : RunningNodeType,
            return_status : Dict,
            attributes_modification : List
    ) -> bool:
        """
        Allows to create an alt situation node. 
        """
        raise NotImplementedError
    
    @abstractmethod
    def add_additionals_nodes(self, nodes : List):
        raise NotImplementedError

    def node_ended(self, node_id : int) -> RunningNodeType:
        with self.running_lock:
            commander_node = self.running.pop(node_id)
        self.counter_manager.del_running_per_stage(commander_node.get_stage_id())
        return commander_node
    
    # INNER FUNCTIONS

    def _build_status(self, status : ToolStatus, commander_node : RunningNodeType):
        action = commander_node.get_data()['action']
        status_dict = build_model_return_from_executor(
            action,
            status.result,
            status.mess if status.mess else '',
        )

        return status_dict


    def _build_history(
        self,
        current_time: float,
        old_query: Instruction,
        old_model_say: str,
        old_model_action,
        message_history: List[Dict],
    ):
        histo = message_history + [
            format_history_message(
                old_query.get_role(),
                old_query.get_content(),
                current_time,
            ),
            format_model_history_message(
                old_model_say,
                old_model_action,
                current_time,
            ),
        ]
        return histo[-self.max_history_length*2:]
    
    @abstractmethod
    def export(self, commander_folder_path : str, memorizer_folder_path : str) -> NodeResult:
        """
        Launch the export process 
        """
        raise NotImplementedError
