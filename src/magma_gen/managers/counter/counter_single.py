# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from collections import defaultdict
from typing import List

from .counter_base import BaseCounterManager
from .snapshot import StageCounter
from .trajectories import FinishedTrajectory, RootTrajectory, StageRetryTrajectory


class SingleBranchCounterManager(BaseCounterManager):

    def __init__(self, nb_branch : int, max_launch : int) -> None:
        super().__init__(nb_branch, max_launch)
        self.retry_count_per_stage = defaultdict(int)

    def reset(self):
        super().reset()
        self.retry_count_per_stage.clear()

    def _stage_has_completed(self, counter: StageCounter) -> bool:
        return counter.success_total() > 0

    def _stage_has_reach_max_capacity(self, counter: StageCounter) -> bool:
        return len(counter.optimal_done) + len(counter.acceptable_done) >= self.max_launch

    def extract_news_success_trajectory(self) -> List[FinishedTrajectory]:
        """
        Single-branch generation treats max_launch as a ceiling. It forwards
        successful trajectories while the next stage can still accept more
        attempts, and only retries an idle stage that has produced no success.
        """
        with self.counter_lock:
            snapshot = self._build_extracted_snapshot()

        if len(snapshot) == 0:
            return []

        out: List[FinishedTrajectory] = []
        released_to_stage: set[int] = set()
        retry_requests: List[tuple[int, int]] = []

        if self.last_stage_id is None:
            for idx, stage in enumerate(snapshot):
                next_stage = snapshot[idx + 1] if idx + 1 < len(snapshot) else None
                if next_stage is not None and next_stage.success_total() >= self.max_launch:
                    continue

                released = self._wrap_extract(stage, forced=0)
                if released:
                    out.extend(released)
                    released_to_stage.add(idx + 1)

        for idx, stage in enumerate(snapshot):
            if stage.success_total() > 0:
                continue
            if idx in released_to_stage:
                continue
            if not stage.is_finish:
                continue
            if not all(previous.is_finish for previous in snapshot[:idx + 1]):
                continue

            if self.retry_count_per_stage[idx] >= self.max_launch:
                retry_requests.append((idx, 0))
                break

            retry_nodes: List[FinishedTrajectory]
            if idx == 0:
                retry_nodes = [RootTrajectory()]
                self.FORCED_ROOT_LAUNCH += 1
            else:
                retry_nodes = [StageRetryTrajectory(idx)]

            out.extend(retry_nodes)
            released_to_stage.add(idx)
            self.retry_count_per_stage[idx] += 1
            retry_requests.append((idx, self.max_launch - self.retry_count_per_stage[idx]))
            break

        with self.counter_lock:
            for i, stage in enumerate(snapshot):
                self.per_stage_nb[i].optimal_suc = stage.optimal_suc
                self.per_stage_nb[i].acceptable_suc = stage.acceptable_suc
                self.per_stage_nb[i].optimal_done = stage.optimal_done
                self.per_stage_nb[i].acceptable_done = stage.acceptable_done

        self._log_retry_progress(
            retry_requests,
            len(snapshot),
            quantity_label="remaining_retries",
        )

        for traj in out:
            if isinstance(traj, StageRetryTrajectory):
                continue
            if not isinstance(traj, RootTrajectory):
                self.child_counter[traj.terminal_node.get_stage_id()]+=1

        if len(out) > 0:
            released = [
                f"root"
                if isinstance(traj, RootTrajectory)
                else f"stage_retry=s{traj.stage_id}"
                if isinstance(traj, StageRetryTrajectory)
                else f"node={traj.terminal_node.get_id()}@s{traj.terminal_node.get_stage_id()}"
                for traj in out
            ]
            self.logger.info("Released %d trajectories for continuation: %s", len(out), released)

        return out
