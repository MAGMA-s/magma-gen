# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from collections import defaultdict
from typing import Dict, List, Optional, Union
import threading
import random
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from magma_core.base.data_structures import Situation, Instruction
from magma_gen.data_generator.data_graph.dual_agent_node import CommanderNode, MemorizerNode
from magma_gen.data_generator.data_graph.single_agent_node import AgentNode

logger = logging.getLogger("COUNTER")

def longest_common_prefix(a : List[int], b : List[int]):
    """
    Return the index+1 of the latest common node between two trajectory
    """
    l = 0
    for x, y in zip(a, b):
        if x == y:
            l += 1
        else:
            break
    return l

class FinishedTrajectory():

    next_situation : Optional[Situation]
    override_instruction : Optional[Instruction]
    terminal_node : Union[CommanderNode, AgentNode]
    optimal : bool

    traj_id : Optional[List[int]]
    coaching_attempt_ids : Optional[set[int]]

    def __init__(
            self,
            next_situation : Optional[Situation],
            override_instruction : Optional[Instruction],
            terminal_node : Union[CommanderNode, AgentNode],
            optimal : bool
    ) -> None:
        self.next_situation = next_situation
        self.override_instruction = override_instruction
        self.terminal_node = terminal_node
        self.optimal = optimal
        self.traj_id = None
        self.coaching_attempt_ids = None

    def get_traj_id(self) -> List[int]:
        if self.traj_id is None:
            self.traj_id = self._compute_traj_id()
        return self.traj_id

    def get_coaching_attempt_ids(self) -> set[int]:
        if self.coaching_attempt_ids is None:
            self.coaching_attempt_ids = self._compute_coaching_attempt_ids()
        return self.coaching_attempt_ids

    def _compute_traj_id(self) -> List[int]:
        if self.terminal_node.stage_end == 3: #Is additional, we skip the last node_id (because it's a dupplicate from the precedent steps)
            commander_parent = self.terminal_node.get_last_commander_parent()

            if commander_parent is None:
                raise RuntimeError(f"Additional node detected without parent {self.terminal_node.get_id()} : IMPOSSIBLE")
        else:
            commander_parent = self.terminal_node

        traj = [commander_parent.get_id()]
        commander_parent = commander_parent.get_last_commander_parent()
        while not commander_parent is None:
        
            if commander_parent.stage_end != 0:
                break 

            traj.insert(0,commander_parent.get_id())
            commander_parent = commander_parent.get_last_commander_parent()

        if len(traj) == 0:
            raise RuntimeError(f"Impossible to obtain precedent parent for node {self.terminal_node.get_id()}")

        return traj

    def _compute_coaching_attempt_ids(self) -> set[int]:
        attempts = set()

        if isinstance(self.terminal_node, AgentNode):
            commander_parent = self.terminal_node
            while commander_parent is not None:
                attempts.update(commander_parent.get_coaching_attempt_ids())
                commander_parent = commander_parent.get_last_commander_parent()
            return attempts

        commander_parent = self.terminal_node
        while commander_parent is not None:
            attempts.update(commander_parent.get_coaching_attempt_ids())

            situation_parent = commander_parent.get_parent()
            memorizer_parent = situation_parent.get_parent()
            if isinstance(memorizer_parent, MemorizerNode):
                attempts.update(memorizer_parent.get_coaching_attempt_ids())
                commander_parent = memorizer_parent.get_parent()
            else:
                commander_parent = None

        return attempts

class RootTrajectory(FinishedTrajectory):

    def __init__(self) -> None:
        super().__init__(None, None, None, None)


class StageRetryTrajectory(FinishedTrajectory):

    stage_id: int

    def __init__(self, stage_id: int) -> None:
        super().__init__(None, None, None, None)
        self.stage_id = stage_id


@dataclass(frozen=True)
class CoachingBudgetSnapshot:
    pending: int
    completed: int
    success: int
    unproven: int


@dataclass(frozen=True)
class StageProgressSnapshot:
    stage_id: int
    running: int
    pending: int
    coaching: int
    coaching_completed: int
    coaching_success: int
    coaching_unproven: int
    additionals: int
    optimal_success: int
    acceptable_success: int
    optimal_launched: int
    acceptable_launched: int
    has_completed_stage: bool
    is_finish: bool

    def buffered_success_total(self) -> int:
        return self.optimal_success + self.acceptable_success

    def launched_total(self) -> int:
        return self.optimal_launched + self.acceptable_launched

    def success_total(self) -> int:
        # A stage completion counts both the success trajectories still buffered
        # in the pool and the ones already extracted for continuation.
        return self.buffered_success_total() + self.launched_total()

    def has_started(self) -> bool:
        return (
            self.running > 0
            or self.pending > 0
            or self.coaching > 0
            or self.additionals > 0
            or self.success_total() > 0
            or self.launched_total() > 0
        )

    def is_active(self) -> bool:
        return (
            self.running > 0
            or self.pending > 0
            or self.coaching > 0
            or self.additionals > 0
            or (self.has_started() and not self.has_completed_stage)
        )

class StageCounter:

    # Counter variable
    running : int #number in running (commander)
    pending : int #number in pending (situ)
    coaching : int # number of node in coaching node
    coaching_completed : int # number of coaching attempts fully processed for this stage
    coaching_success : int # number of processed coaching attempts that later reached a stage success

    coaching_waiting_success : set[int]
    # Global coaching attempt ids that have already been integrated in the
    # graph and are still waiting to prove their usefulness with a later
    # successful trajectory.

    # Specific for Additional edge-case
    additionals : Dict[int, List[FinishedTrajectory]] 
    # A dict where key are node_id and the value is a list of additional child computed. 
    # When the list length reached nb_branch, that's means all child of the additional was computed. 

    # Optimal pool
    optimal_suc : List[FinishedTrajectory]
    optimal_done : List[List[int]] # Traj launched

    # SubOptimal pool
    acceptable_suc : List[FinishedTrajectory]
    acceptable_done : List[List[int]] # Traj launched

    def __init__(self, max_launch : int, branch : int) -> None:
        self.running = 0
        self.pending = 0
        self.coaching = 0
        self.coaching_completed = 0
        self.coaching_success = 0
        self.coaching_waiting_success = set()
        self.additionals = {}
        self.optimal_done = []
        self.optimal_suc = []
        self.acceptable_done = []
        self.acceptable_suc = []

        self.MAX_LAUNCH = max_launch
        self.BRANCH = branch
        

    def run_end(self):
        self.running-=1
        if self.running < 0:
            raise RuntimeError("Reached a negative running nb")
    
    def run_add(self):
        self.running+=1

    def pending_add(self):
        self.pending+=1

    def coaching_add(self, nb : int = 1):
        if nb < 0:
            raise RuntimeError(f"Trying to add a negative number of coaching requests: {nb}")
        self.coaching += nb

    def coaching_end(self, nb : int):
        self.coaching-=nb
        if self.coaching < 0:
            raise RuntimeError(f"Reached a negative coaching nb after removing {nb}; previous={self.coaching+nb}")

    def coaching_completed_add(self, attempt_id: Optional[int]):
        self.coaching_completed += 1
        if attempt_id is not None:
            self.coaching_waiting_success.add(attempt_id)

    def coaching_success_add(self, traj: FinishedTrajectory) -> int:
        matched_attempts = traj.get_coaching_attempt_ids().intersection(self.coaching_waiting_success)
        if len(matched_attempts) == 0:
            return 0

        self.coaching_waiting_success.difference_update(matched_attempts)
        self.coaching_success += len(matched_attempts)
        return len(matched_attempts)
        
    def additionals_end(self, node_id : int, traj : FinishedTrajectory) -> Optional[FinishedTrajectory]:
        if not node_id in self.additionals:
            raise RuntimeError(f"A novel additional node was received but the parent has already computed all branch")
        self.additionals[node_id].append(traj)
        if len(self.additionals[node_id]) < self.BRANCH:
            return None
        
        l = self.additionals.pop(node_id)
        
        for traj in l:
            if traj.terminal_node.get_data()['action'] == {}:
                return traj
            
        logger.warning(
            "Additional edge-case detected: all children of node %d led to bad answers. Pruning the trajectory.",
            node_id,
        )
        return None

    def additionals_add(self, node_id : int):
        val = self.additionals.get(node_id,None)
        if val is not None:
            raise RuntimeError("Trying to add an additionals which already exist")
        self.additionals[node_id] = []

    def pending_end(self):
        self.pending-=1
        if self.pending < 0:
            raise RuntimeError("Reached a negative pending nb")

    def is_finish(self):
        return self.running == 0 and self.pending == 0 and self.coaching == 0 and len(self.additionals) == 0

    def get_unproven_coaching(self) -> int:
        # "Unproven" is the conservative V1 budget used to stop sending more
        # nodes to coaching until previous attempts have shown value.
        return self.coaching + self.coaching_completed - self.coaching_success

    def get_coaching_budget(self) -> CoachingBudgetSnapshot:
        return CoachingBudgetSnapshot(
            pending=self.coaching,
            completed=self.coaching_completed,
            success=self.coaching_success,
            unproven=self.get_unproven_coaching(),
        )
    
    def to_str(self):
        coaching_budget = self.get_coaching_budget()
        return (
            f"run={self.running}, pen={self.pending}, coach={self.coaching}, "
            f"coach_done={coaching_budget.completed}, coach_suc={coaching_budget.success}, "
            f"coach_unproven={coaching_budget.unproven}, addi={len(self.additionals)} - "
            f"opti={len(self.optimal_done)+len(self.optimal_suc)}, "
            f"accep={len(self.acceptable_done)+len(self.acceptable_suc)}"
        )
    
    def has_reach_max_capacity(self):
        return self.success_total() >= self.MAX_LAUNCH*3

    def has_completed_stage(self):
        return self.success_total() >= self.MAX_LAUNCH

    def success_total(self) -> int:
        return len(self.optimal_suc)+len(self.optimal_done)+len(self.acceptable_done)+len(self.acceptable_suc)

class ExtractedPool():
    """
    JUst a temporary class to avoid locking thread while extracting data
    """

    optimal_suc : List[FinishedTrajectory]
    optimal_done : List[List[int]] # Traj launched

    # SubOptimal pool
    acceptable_suc : List[FinishedTrajectory]
    acceptable_done : List[List[int]] # Traj launched

    is_finish : bool
    has_completed_stage : bool
    has_reach_max_capacity : bool

    def __init__(
        self,
        counter : StageCounter,
        has_completed_stage: Optional[bool] = None,
        has_reach_max_capacity: Optional[bool] = None,
    ) -> None:
        self.optimal_suc = counter.optimal_suc.copy()
        self.acceptable_suc = counter.acceptable_suc.copy()
        self.optimal_done = counter.optimal_done.copy()
        self.acceptable_done = counter.acceptable_done.copy()

        self.is_finish = counter.is_finish()
        self.has_reach_max_capacity = (
            counter.has_reach_max_capacity()
            if has_reach_max_capacity is None
            else has_reach_max_capacity
        )
        self.has_completed_stage = (
            counter.has_completed_stage()
            if has_completed_stage is None
            else has_completed_stage
        )

    def success_total(self) -> int:
        return (
            len(self.optimal_suc)
            + len(self.acceptable_suc)
            + len(self.optimal_done)
            + len(self.acceptable_done)
        )

class BaseCounterManager(ABC):
    RETRY_LOG_REMINDER_INTERVAL_S = 60.0

    per_stage_nb : Dict[int, StageCounter]
    counter_lock : threading.Lock

    last_stage_id : Optional[int] = None

    max_launch : int
    nb_branch : int
    child_counter : Dict[int,int]
    FORCED_ROOT_LAUNCH : int
    next_coaching_attempt_id : int
    logger : logging.Logger
    progress_logger : logging.Logger
    last_retry_signature : Optional[tuple[tuple[tuple[int, int], ...], str]]
    last_retry_log_at : float

    @classmethod
    def create(cls, nb_branch : int, max_launch : int, dual_mode : bool) -> "BaseCounterManager":
        if nb_branch == 1:
            from .counter_single import SingleBranchCounterManager
            return SingleBranchCounterManager(nb_branch, max_launch, dual_mode)
        from .counter_branching import BranchingCounterManager
        return BranchingCounterManager(nb_branch, max_launch, dual_mode)

    def __init__(self, nb_branch : int, max_launch : int, dual_mode : bool) -> None:
        self.nb_branch = nb_branch
        self.max_launch = max_launch
        self.DUAL_MODE = dual_mode
        self.logger = logging.getLogger("COUNTER")
        self.progress_logger = logging.getLogger("PROGRESS")
        self.counter_lock = threading.Lock()

        self.per_stage_nb = defaultdict(lambda: StageCounter(max_launch, nb_branch))
        self.child_counter = defaultdict(int)
        self.FORCED_ROOT_LAUNCH = 0
        self.next_coaching_attempt_id = 0
        self.last_retry_signature = None
        self.last_retry_log_at = 0.0

    ### FUNCTIONS TO ADD / REMOVE NODES FROM COUNTERS

    def empty_all_coaching(self):
        with self.counter_lock:
            for stage_id in self.per_stage_nb.keys():
                self.per_stage_nb[stage_id].coaching = 0

    def count_coaching_per_stage(self, stage_id : int, nb : int = 1):
        with self.counter_lock:
            # s = "== ADD =="
            # for i, stag in self.per_stage_nb.items():
            #     if i == stage_id:
            #         supp = "+1"
            #     else:
            #         supp = ""
            #     s+=f"\nStage {i} : {stag.coaching} {supp}"
            # print(s)
            self.per_stage_nb[stage_id].coaching_add(nb)
            

    def del_coaching_per_stage(self, stage_id : int, nb : int):
        with self.counter_lock:
            # s = "== REMOVE =="
            # for i, stag in self.per_stage_nb.items():
            #     if i == stage_id:
            #         supp = f"-{nb}"
            #     else:
            #         supp = ""
            #     s+=f"\nStage {i} : {stag.coaching} {supp}"
            # print(s)
            self.per_stage_nb[stage_id].coaching_end(nb)

    def get_coaching_budget(self, stage_id: int) -> CoachingBudgetSnapshot:
        with self.counter_lock:
            return self.per_stage_nb[stage_id].get_coaching_budget()

    def _stage_has_completed(self, counter: StageCounter) -> bool:
        return counter.has_completed_stage()

    def _stage_has_reach_max_capacity(self, counter: StageCounter) -> bool:
        return counter.has_reach_max_capacity()

    def _build_extracted_snapshot(self) -> List[ExtractedPool]:
        return [
            ExtractedPool(
                counter,
                has_completed_stage=self._stage_has_completed(counter),
                has_reach_max_capacity=self._stage_has_reach_max_capacity(counter),
            )
            for counter in self.per_stage_nb.values()
        ]

    def _build_stage_progress_snapshot(
        self,
        stage_id: int,
        counter: Optional[StageCounter],
    ) -> StageProgressSnapshot:
        if counter is None:
            return StageProgressSnapshot(
                stage_id=stage_id,
                running=0,
                pending=0,
                coaching=0,
                coaching_completed=0,
                coaching_success=0,
                coaching_unproven=0,
                additionals=0,
                optimal_success=0,
                acceptable_success=0,
                optimal_launched=0,
                acceptable_launched=0,
                has_completed_stage=False,
                is_finish=False,
            )

        return StageProgressSnapshot(
            stage_id=stage_id,
            running=counter.running,
            pending=counter.pending,
            coaching=counter.coaching,
            coaching_completed=counter.coaching_completed,
            coaching_success=counter.coaching_success,
            coaching_unproven=counter.get_unproven_coaching(),
            additionals=len(counter.additionals),
            optimal_success=len(counter.optimal_suc),
            acceptable_success=len(counter.acceptable_suc),
            optimal_launched=len(counter.optimal_done),
            acceptable_launched=len(counter.acceptable_done),
            has_completed_stage=self._stage_has_completed(counter),
            is_finish=counter.is_finish(),
        )

    def get_stage_progress(self, stage_id: int) -> StageProgressSnapshot:
        with self.counter_lock:
            return self._build_stage_progress_snapshot(
                stage_id,
                self.per_stage_nb.get(stage_id),
            )

    def get_all_stage_progress(self, total_nb_of_stage: Optional[int] = None) -> List[StageProgressSnapshot]:
        with self.counter_lock:
            if total_nb_of_stage is not None:
                stage_ids = list(range(total_nb_of_stage))
            else:
                stage_ids = sorted(self.per_stage_nb.keys())
            return [
                self._build_stage_progress_snapshot(stage_id, self.per_stage_nb.get(stage_id))
                for stage_id in stage_ids
            ]

    def format_stage_progress(self, stage_id: int) -> str:
        snapshot = self.get_stage_progress(stage_id)
        return (
            f"s{stage_id} success={snapshot.success_total()}/{self.max_launch} "
            f"pool={snapshot.buffered_success_total()} "
            f"launched={snapshot.launched_total()} "
            f"run={snapshot.running} pen={snapshot.pending} "
            f"coach={snapshot.coaching} coach_done={snapshot.coaching_completed} "
            f"coach_suc={snapshot.coaching_success}"
        )

    def format_all_stage_progress(
        self,
        total_nb_of_stage: Optional[int] = None,
        active_only: bool = False,
    ) -> str:
        snapshots = self.get_all_stage_progress(total_nb_of_stage)
        if active_only:
            snapshots = [snapshot for snapshot in snapshots if snapshot.is_active()]
        if len(snapshots) == 0:
            return "no-active-stage" if active_only else "no-stage"
        return " | ".join(
            (
                f"s{s.stage_id} {s.success_total()}/{self.max_launch} "
                f"(pool={s.buffered_success_total()}, launched={s.launched_total()}, "
                f"run={s.running}, pen={s.pending}, coach={s.coaching})"
            )
            for s in snapshots
        )

    def register_completed_coaching(self, stage_id: int, track_future_success: bool) -> Optional[int]:
        with self.counter_lock:
            attempt_id = None
            if track_future_success:
                attempt_id = self.next_coaching_attempt_id
                self.next_coaching_attempt_id += 1
            self.per_stage_nb[stage_id].coaching_completed_add(attempt_id)
            self.logger.info(
                "Registered completed coaching on stage %d track_future_success=%s attempt_id=%s",
                stage_id,
                track_future_success,
                attempt_id,
            )
            return attempt_id

    def count_pending_per_stage(self, stage_id : int):
        with self.counter_lock:
            self.per_stage_nb[stage_id].pending_add()

    def del_pending_per_stage(self, stage_id : int):
        with self.counter_lock:
            self.per_stage_nb[stage_id].pending_end()

    def del_running_per_stage(self, stage_id : int, nb : int = 1):
        with self.counter_lock:
            self.per_stage_nb[stage_id].run_end()

    def add_running_per_stage(self, stage_id : int):
        with self.counter_lock:
            self.per_stage_nb[stage_id].run_add()

    ##### FUNCTION TO CHECK IF ALL STAGES ARE DONE

    def all_stage_done(self, total_nb_of_stage : int):
        """
        Return True if all stage are done
        """
        out = True
        with self.counter_lock:
            # print("Check all done : " + str([f"stage {k} : {v.to_str()}" for k,v in self.per_stage_nb.items()]))
            stages = self.per_stage_nb.values()
            if not len(stages) == total_nb_of_stage:
                out = False
            else:
                for v in stages:
                    if not v.is_finish() or not self._stage_has_completed(v):
                        out = False
                        break
        
        return out
    
    ##### GENERAL FUNCTION

    def reset(self):
        with self.counter_lock:
            self.per_stage_nb.clear()
            self.last_stage_id = None
            self.child_counter.clear()
            self.FORCED_ROOT_LAUNCH = 0
            self.next_coaching_attempt_id = 0
            self.last_retry_signature = None
            self.last_retry_log_at = 0.0

    def _log_retry_progress(
        self,
        retry_requests: List[tuple[int, int]],
        total_nb_of_stage: int,
        quantity_label: str = "missing",
    ) -> None:
        if len(retry_requests) == 0:
            self.last_retry_signature = None
            self.last_retry_log_at = 0.0
            return

        retry_summary = ", ".join(
            f"s{stage_id} {quantity_label}={quantity}"
            for stage_id, quantity in retry_requests
        )
        active_summary = self.format_all_stage_progress(total_nb_of_stage, active_only=True)
        signature = (tuple(retry_requests), active_summary)
        now = time.time()

        if signature != self.last_retry_signature:
            self.logger.info(
                "Retry requested for stages: %s. Current progress: %s",
                retry_summary,
                active_summary,
            )
            self.progress_logger.info("RETRY | %s | %s", retry_summary, active_summary)
            self.last_retry_signature = signature
            self.last_retry_log_at = now
            return

        if now - self.last_retry_log_at >= self.RETRY_LOG_REMINDER_INTERVAL_S:
            self.progress_logger.info(
                "RETRY | unchanged | %s | %s",
                retry_summary,
                active_summary,
            )
            self.last_retry_log_at = now

    def mark_an_additional_node(self, stage_id : int, node_id : int):
        """
        Allows to indicates to the stage counter that some additionals nodes are being computed.
        """
        with self.counter_lock:
            self.per_stage_nb[stage_id].additionals_add(node_id)

    def add_finished_node(self, traj : FinishedTrajectory, add):
        """
        Add the trajectory to the pool of its corresponding stage. Will be get by the graph manager in a separate thread.
        This system allows to limit the exponentially growth of the tree in case of too easy stages.

        If add is specified, we consider the last node of this trajectory as an additional. 
        Meaning that we will ensure that we are not adding too much additional trajectory from the same node.
        """
        if traj.next_situation is None:
            self.last_stage_id = traj.terminal_node.stage_id
        with self.counter_lock:
            if add:
                selected_traj = self.per_stage_nb[traj.terminal_node.stage_id].additionals_end(traj.terminal_node.id, traj)
                if selected_traj is None:
                    return
            else:
                selected_traj = traj

            # The stage success is attributed after the trajectory is accepted
            # into the success pool, so pruned additional branches do not count.
            matched_coaching = self.per_stage_nb[selected_traj.terminal_node.stage_id].coaching_success_add(selected_traj)

            if selected_traj.optimal:
                self.per_stage_nb[selected_traj.terminal_node.stage_id].optimal_suc.append(selected_traj)
            else:
                self.per_stage_nb[selected_traj.terminal_node.stage_id].acceptable_suc.append(selected_traj)

        self.logger.info(
            "Accepted success trajectory node=%d stage=%d optimal=%s coaching_success_delta=%d",
            selected_traj.terminal_node.get_id(),
            selected_traj.terminal_node.stage_id,
            selected_traj.optimal,
            matched_coaching,
        )

    @abstractmethod
    def extract_news_success_trajectory(self) -> List[FinishedTrajectory]:
        raise NotImplementedError()

    def _wrap_extract(self, counter : ExtractedPool, forced : int) -> list[FinishedTrajectory]:
        if counter.has_reach_max_capacity:
            return []
        out = self._extract_generic(
            counter.optimal_suc,
            counter.optimal_done,
            len(counter.acceptable_done),
            forced
        )
        out.extend(self._extract_generic(
            counter.acceptable_suc,
            counter.acceptable_done,
            len(counter.optimal_done),
            forced-len(out)
        ))
        return out

    def _wrap_fullfil(self, counter : ExtractedPool, desired_number : int) -> list[FinishedTrajectory]:
        if counter.has_reach_max_capacity:
            return []
        out = self._fullfil(
            counter.optimal_suc,
            counter.optimal_done,
            desired_number = desired_number
        )
        rest = desired_number - len(out)
        if rest > 0:
            out.extend(self._fullfil(
                counter.acceptable_suc,
                counter.acceptable_done,
                desired_number = rest,
            ))

        return out

    def _fullfil(
        self,
        suc_list: list[FinishedTrajectory],
        done_list: list[list[int]],
        desired_number : int
    ) -> list[FinishedTrajectory]:

        out = []
        n_to_extract = min(desired_number, len(suc_list))
        for _ in range(n_to_extract):
            idx = random.randrange(len(suc_list))
            traj = suc_list.pop(idx)
            out.append(traj)
            done_list.append(traj.get_traj_id())
        return out

    def _extract_generic(
        self,
        suc_list: list[FinishedTrajectory],
        done_list: list[list[int]],
        other_done_len : int,
        force : int = 0 #If force !=0 it will force the MAX_LAUNCH threhshold for the amount of force.
    ) -> list[FinishedTrajectory]:

        out = []

        for finished_traj in suc_list:
            if len(done_list)+other_done_len >= self.max_launch and force <=0: #To take in account the lengh of both done
                break

            traj_id = finished_traj.get_traj_id()

            # Special cases
            if self.DUAL_MODE:
                if len(traj_id) == 1:
                    out.append(finished_traj)
                    done_list.append(finished_traj.get_traj_id())
                    force -= 1
                    continue
                max_depth = len(traj_id) - 2
            else:
                if len(traj_id) <= 2:
                    out.append(finished_traj)
                    done_list.append(finished_traj.get_traj_id())
                    force -= 1
                    continue

                max_depth = len(traj_id) - 1

            ok = True
            for launched in done_list:
                if longest_common_prefix(traj_id, launched) > max_depth:
                    ok = False
                    break

            if ok:
                out.append(finished_traj)
                done_list.append(finished_traj.get_traj_id())
                force -= 1

        # Remove selected trajectories from the original list
        for r in out:
            suc_list.remove(r)

        return out
