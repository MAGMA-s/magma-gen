from typing import List, Optional
from dataclasses import dataclass

from .trajectories import FinishedTrajectory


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
            or self.success_total() > 0
            or self.launched_total() > 0
        )

    def is_active(self) -> bool:
        return (
            self.running > 0
            or self.pending > 0
            or self.coaching > 0
            or (self.has_started() and not self.has_completed_stage)
        )

class StageCounter:

    # Counter variable
    running : int #number in running (agent)
    pending : int #number in pending (situ)
    coaching : int # number of node in coaching node
    coaching_completed : int # number of coaching attempts fully processed for this stage
    coaching_success : int # number of processed coaching attempts that later reached a stage success

    coaching_waiting_success : set[int]
    # Global coaching attempt ids that have already been integrated in the
    # graph and are still waiting to prove their usefulness with a later
    # successful trajectory.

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

    def coaching_success_add(self, traj: FinishedTrajectory) -> set[int]:
        matched_attempts = traj.get_coaching_attempt_ids().intersection(self.coaching_waiting_success)
        if len(matched_attempts) == 0:
            return set()

        self.coaching_waiting_success.difference_update(matched_attempts)
        self.coaching_success += len(matched_attempts)
        return matched_attempts
        
    def pending_end(self):
        self.pending-=1
        if self.pending < 0:
            raise RuntimeError("Reached a negative pending nb")

    def is_finish(self):
        return self.running == 0 and self.pending == 0 and self.coaching == 0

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
            f"coach_unproven={coaching_budget.unproven} - "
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
