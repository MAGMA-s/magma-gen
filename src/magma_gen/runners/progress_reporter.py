# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from collections import defaultdict
from typing import Dict, Optional, TYPE_CHECKING
import logging
import os

if TYPE_CHECKING:
    from magma_core.simulation.tasks import BaseTask
    from magma_gen.managers import BaseCounterManager, GraphManager, NodeEndManager
    from magma_gen.managers.coaching import CoachingManager


class GenerationProgressReporter:
    """
    Centralizes progress and debug logging for a generation run.

    The runner owns execution decisions; this class owns log formatting and
    liveness snapshots so the execution loop stays readable.
    """

    def __init__(
        self,
        data_manager: "GraphManager",
        node_end_manager: "NodeEndManager",
        counter_manager: "BaseCounterManager",
        coaching_manager: Optional["CoachingManager"],
    ) -> None:
        self.data_manager = data_manager
        self.node_end_manager = node_end_manager
        self.counter_manager = counter_manager
        self.coaching_manager = coaching_manager

        self.logger = logging.getLogger("RUNNER")
        self.progress_logger = logging.getLogger("PROGRESS")

        self.stall_timeout_s = self._read_float_env(
            "MAGMA_GEN_STALL_TIMEOUT_SECONDS",
            600.0,
        )
        self.stall_warning_interval_s = self._read_float_env(
            "MAGMA_GEN_STALL_WARNING_INTERVAL_SECONDS",
            120.0,
        )

    @staticmethod
    def _read_float_env(name: str, default: float) -> float:
        raw_value = os.environ.get(name)
        if raw_value is None:
            return default
        try:
            return float(raw_value)
        except ValueError:
            logging.getLogger("RUNNER").warning(
                "Ignoring invalid %s=%r; using %.1f",
                name,
                raw_value,
                default,
            )
            return default

    def log_task_overview(
        self,
        task_ref: "BaseTask",
        task_description: Dict,
    ) -> None:
        total_stages = len(task_ref.stages)

        self.progress_logger.info(
            "RUN | task=%s | env=%s | total_stages=%d",
            task_ref.name,
            task_ref.maniskill_env_id,
            total_stages,
        )

        self.logger.info(
            "Task overview name=%s class=%s env=%s total_stages=%d",
            task_ref.name,
            task_ref.__class__.__name__,
            task_ref.maniskill_env_id,
            total_stages,
        )
        self.logger.info(
            "Task description: %s",
            task_description.get("task_description", ""),
        )

        for stage_id, stage in enumerate(task_ref.stages):
            stage_description = task_description["stages_description"][stage_id]
            instruction = stage_description.get("instruction", "")
            if len(instruction) > 180:
                instruction = instruction[:177] + "..."

            composite_children = []
            if hasattr(stage, "stages"):
                composite_children = [
                    child.stage.__class__.__name__
                    if hasattr(child, "stage")
                    else child.__class__.__name__
                    for child in getattr(stage, "stages")
                ]

            self.logger.info(
                (
                    "Stage overview id=%d class=%s instruction_class=%s empty_instruction=%s "
                    "text_only=%s composite=%s target_tool_calls=%s max_tool_calls=%s "
                    "goal=%s instruction=%s composite_children=%s"
                ),
                stage_id,
                stage.__class__.__name__,
                stage.get_stage_input().instruction.__class__.__name__,
                stage_description.get("empty_instruction"),
                stage_description.get("text_only"),
                len(stage_description.get("composite", [])) > 0,
                stage.get_target_tool_calls(),
                stage.get_max_tool_calls(),
                stage_description.get("goal_description", ""),
                instruction,
                composite_children,
            )

    def log_grouped_completion_events(self) -> None:
        completion_events = self.node_end_manager.pop_completion_events()
        if len(completion_events) == 0:
            return

        grouped_events: Dict[tuple[int, str], list[int]] = defaultdict(list)
        for event in completion_events:
            grouped_events[(event.stage_id, event.route)].append(event.node_id)

        for (stage_id, route), node_ids in sorted(grouped_events.items()):
            self.progress_logger.info(
                "DONE | stage=%d | route=%s | nodes=%s",
                stage_id,
                route,
                node_ids,
            )

    def log_status(self, task_description: Dict) -> None:
        self.progress_logger.info(
            "STATUS | %s",
            self.counter_manager.format_all_stage_progress(
                len(task_description["stages_description"]),
                active_only=True,
            ),
        )

    def log_stall_watchdog_enabled(self) -> None:
        if self.stall_timeout_s <= 0:
            return

        self.progress_logger.info(
            "RUN | stall_watchdog=enabled | timeout_seconds=%.1f | warning_interval_seconds=%.1f",
            self.stall_timeout_s,
            self.stall_warning_interval_s,
        )

    def check_stall_watchdog(
        self,
        *,
        now: float,
        last_progress_at: float,
        last_progress_reason: str,
        last_watchdog_log_at: float,
        task_description: Dict,
    ) -> tuple[bool, float]:
        if self.stall_timeout_s <= 0:
            return False, last_watchdog_log_at

        idle_seconds = now - last_progress_at
        if idle_seconds >= self.stall_timeout_s:
            self.progress_logger.warning(
                "EXIT | reason=stalled_no_progress | idle_seconds=%.1f | last_progress=%s | %s",
                idle_seconds,
                last_progress_reason,
                self._build_liveness_snapshot(task_description),
            )
            return True, now

        if (
            self.stall_warning_interval_s > 0
            and idle_seconds >= self.stall_warning_interval_s
            and now - last_watchdog_log_at >= self.stall_warning_interval_s
        ):
            self.progress_logger.warning(
                "WATCHDOG | no_progress | idle_seconds=%.1f | last_progress=%s | %s",
                idle_seconds,
                last_progress_reason,
                self._build_liveness_snapshot(task_description),
            )
            return False, now

        return False, last_watchdog_log_at

    def _build_liveness_snapshot(self, task_description: Dict) -> str:
        graph_snapshot = self.data_manager.format_debug_snapshot()
        end_snapshot = self.node_end_manager.format_debug_snapshot()
        if self.coaching_manager is None:
            coaching_snapshot = "coaching=disabled"
        else:
            coaching_snapshot = self.coaching_manager.format_debug_snapshot()
        counter_snapshot = self.counter_manager.format_all_stage_progress(
            len(task_description["stages_description"]),
            active_only=True,
        )
        return (
            f"{graph_snapshot} | {coaching_snapshot} | {end_snapshot} | "
            f"counter={counter_snapshot}"
        )
