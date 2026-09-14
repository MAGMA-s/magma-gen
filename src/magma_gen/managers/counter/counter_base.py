# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from collections import defaultdict
from typing import Callable, Dict, List, Optional
import threading
import random
import logging
import time
from abc import ABC, abstractmethod

from .trajectories import FinishedTrajectory
from .snapshot import (
    CoachingBudgetSnapshot,
    ExtractedPool,
    StageCounter,
    StageProgressSnapshot,
)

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
    def create(cls, nb_branch : int, max_launch : int) -> "BaseCounterManager":
        if nb_branch == 1:
            from .counter_single import SingleBranchCounterManager
            return SingleBranchCounterManager(nb_branch, max_launch)
        from .counter_branching import BranchingCounterManager
        return BranchingCounterManager(nb_branch, max_launch)

    def __init__(self, nb_branch : int, max_launch : int) -> None:
        self.nb_branch = nb_branch
        self.max_launch = max_launch
        self.logger = logging.getLogger("COUNTER")
        self.progress_logger = logging.getLogger("PROGRESS")
        self.counter_lock = threading.Lock()
        self.trajectory_available = threading.Event()

        self.per_stage_nb = defaultdict(lambda: StageCounter(max_launch, nb_branch))
        self.child_counter = defaultdict(int)
        self.FORCED_ROOT_LAUNCH = 0
        self.next_coaching_attempt_id = 0
        self.last_retry_signature = None
        self.last_retry_log_at = 0.0
        self.coaching_success_callback: Optional[Callable[[set[int]], None]] = None

    def set_coaching_success_callback(
        self,
        callback: Callable[[set[int]], None],
    ) -> None:
        self.coaching_success_callback = callback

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
            stage_counter = self.per_stage_nb[stage_id]
            stage_counter.coaching_end(nb)
            stage_finished = stage_counter.is_finish()
        if stage_finished:
            self.trajectory_available.set()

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
        self.trajectory_available.clear()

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

    def add_finished_node(self, traj : FinishedTrajectory):
        """
        Add the trajectory to the pool of its corresponding stage. Will be get by the graph manager in a separate thread.
        This system allows to limit the exponentially growth of the tree in case of too easy stages.

        """
        if traj.continuation is None or traj.continuation.situation is None:
            self.last_stage_id = traj.terminal_node.get_stage_id()
        matched_attempts: set[int] = set()
        with self.counter_lock:
            matched_attempts = self.per_stage_nb[
                traj.terminal_node.get_stage_id()
            ].coaching_success_add(traj)

            if traj.optimal:
                self.per_stage_nb[
                    traj.terminal_node.get_stage_id()
                ].optimal_suc.append(traj)
            else:
                self.per_stage_nb[
                    traj.terminal_node.get_stage_id()
                ].acceptable_suc.append(traj)

        self.logger.info(
            "Accepted success trajectory node=%d stage=%d optimal=%s coaching_success_delta=%d",
            traj.terminal_node.get_id(),
            traj.terminal_node.get_stage_id(),
            traj.optimal,
            len(matched_attempts),
        )
        if matched_attempts and self.coaching_success_callback is not None:
            self.coaching_success_callback(matched_attempts)
        self.trajectory_available.set()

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
