# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from .counter_base import (
    BaseCounterManager,
    CoachingBudgetSnapshot,
    ExtractedPool,
    FinishedTrajectory,
    RootTrajectory,
    StageRetryTrajectory,
    StageCounter,
    StageProgressSnapshot,
    longest_common_prefix,
)
from .counter_branching import BranchingCounterManager
from .counter_single import SingleBranchCounterManager


def CounterManager(nb_branch : int, max_launch : int, dual_mode : bool) -> BaseCounterManager:
    return BaseCounterManager.create(nb_branch, max_launch, dual_mode)
