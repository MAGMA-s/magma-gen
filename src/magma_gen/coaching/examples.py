# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, Iterable, Optional
from uuid import uuid4

from magma_core.configs import CoachingExamplesConfig
from magma_core.protocol.payload import BasePayload

from .coach_structure import (
    CoachingRequest,
    CoachingTerminalEvent,
    RepairFocus,
)


SCHEMA_VERSION = 6
OPTIMAL_SCHEMA_VERSION = 1
MAX_CASES_PER_BUCKET = 5


@dataclass(frozen=True)
class CoachingExampleKey:
    agent_type: str
    scenario_id: str
    request_type: str
    stage_name: str
    terminal_event: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "agent_type": self.agent_type,
            "scenario_id": self.scenario_id,
            "request_type": self.request_type,
            "stage_name": self.stage_name,
            "terminal_event": self.terminal_event,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CoachingExampleKey":
        required = {
            "agent_type",
            "scenario_id",
            "request_type",
            "stage_name",
            "terminal_event",
        }
        if set(data) != required or not all(
            isinstance(data[name], str) and data[name].strip()
            for name in required
        ):
            raise ValueError("Invalid coaching example key")
        return cls(**data)


@dataclass(frozen=True)
class OptimalTrajectoryKey:
    agent_type: str
    scenario_id: str
    request_type: str
    stage_name: str


@dataclass
class CoachingExampleCase:
    stage_goal: str
    trajectory: list[Dict[str, Any]]
    diagnosis: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "stage_goal": self.stage_goal,
            "trajectory": self.trajectory,
            "diagnosis": self.diagnosis,
        }
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CoachingExampleCase":
        if not isinstance(data, dict):
            raise ValueError("A coaching case must be an object")
        allowed = {
            "stage_goal",
            "trajectory",
            "diagnosis",
        }
        if not set(data).issubset(allowed):
            raise ValueError("A coaching case contains unsupported fields")
        stage_goal = data.get("stage_goal")
        trajectory = data.get("trajectory")
        diagnosis = data.get("diagnosis")
        if not isinstance(stage_goal, str) or not stage_goal.strip():
            raise ValueError("A coaching case requires a stage goal")
        if (
            not isinstance(trajectory, list)
            or not trajectory
            or any(not isinstance(step, dict) for step in trajectory)
        ):
            raise ValueError("A coaching case requires trajectory steps")
        if not isinstance(diagnosis, dict):
            raise ValueError("A coaching case requires a diagnosis")
        if (
            set(diagnosis) != {
                "decision_index",
                "reason",
                "expected_decision",
            }
            or not isinstance(diagnosis["decision_index"], int)
            or isinstance(diagnosis["decision_index"], bool)
            or diagnosis["decision_index"] <= 0
            or not isinstance(diagnosis["reason"], str)
            or not diagnosis["reason"].strip()
            or not isinstance(diagnosis["expected_decision"], str)
            or not diagnosis["expected_decision"].strip()
        ):
            raise ValueError("A coaching case diagnosis is invalid")
        return cls(
            stage_goal=stage_goal,
            trajectory=deepcopy(trajectory),
            diagnosis=deepcopy(diagnosis),
        )


@dataclass
class CoachingExampleBucket:
    key: CoachingExampleKey
    cases: list[CoachingExampleCase] = field(default_factory=list)


@dataclass
class CoachingExampleRequestState:
    key: CoachingExampleKey
    candidate: Optional[CoachingExampleCase]
    selected_cases: list[CoachingExampleCase] = field(default_factory=list)
    force_save_offered: bool = False
    force_save_requested: bool = False


class CoachingExampleRegistry:
    def __init__(
        self,
        config: CoachingExamplesConfig,
        *,
        provider: str,
        agent_type: str,
    ) -> None:
        self.config = config
        self.provider = provider
        self.agent_type = agent_type
        self.cache_root = Path(config.cache_dir)
        self.cache_dir = self.cache_root / "coaching_examples"
        self.optimal_cache_dir = self.cache_root / "suboptimal_examples"
        self.logger = logging.getLogger("COACHING.EXAMPLES")
        self._lock = threading.Lock()
        self._scenario_id: Optional[str] = None
        self._stage_names: list[str] = []
        self._buckets: dict[CoachingExampleKey, CoachingExampleBucket] = {}
        self._request_states: dict[int, CoachingExampleRequestState] = {}
        self._attempt_requests: dict[int, int] = {}
        self._optimal_examples: dict[OptimalTrajectoryKey, list[Dict[str, Any]]] = {}
        self._occupied_optimal_paths: set[Path] = set()

    @property
    def enabled(self) -> bool:
        return self.config.register_successful or self.config.use_for_automatic

    @staticmethod
    def _filesystem_name(value: str) -> str:
        normalized = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
        return normalized.strip("._-") or "unknown"

    def configure_scenario(
        self,
        scenario_id: str,
        stage_names: list[str],
    ) -> None:
        if not scenario_id.strip():
            raise ValueError("A scenario id is required for coaching examples")
        if not stage_names or any(not name.strip() for name in stage_names):
            raise ValueError("Every stage requires a name for coaching examples")

        with self._lock:
            self._scenario_id = scenario_id
            self._stage_names = list(stage_names)
            self._buckets.clear()
            self._request_states.clear()
            self._attempt_requests.clear()
            self._optimal_examples.clear()
            self._occupied_optimal_paths.clear()
            if not self.enabled:
                return
            self._load_scenario_locked(scenario_id)
            self._load_optimal_scenario_locked(scenario_id)

    def _load_scenario_locked(self, scenario_id: str) -> None:
        scenario_dir = self.cache_dir / self._filesystem_name(scenario_id)
        if not scenario_dir.is_dir():
            return

        for path in sorted(scenario_dir.rglob("*.json")):
            try:
                with path.open(encoding="utf-8") as file:
                    raw_example = json.load(file)
                if not isinstance(raw_example, dict):
                    raise ValueError("A coaching example must be an object")
                if raw_example.get("schema_version") != SCHEMA_VERSION:
                    self.logger.info(
                        "Ignoring outdated coaching example path=%s schema_version=%s",
                        path,
                        raw_example.get("schema_version"),
                    )
                    continue
                if set(raw_example) != {"schema_version", "key", "case"}:
                    raise ValueError("A coaching example file has invalid fields")
                raw_key = raw_example["key"]
                if not isinstance(raw_key, dict):
                    raise ValueError("A coaching example file requires a key")
                key = CoachingExampleKey.from_dict(raw_key)
                if key.scenario_id != scenario_id:
                    raise ValueError(
                        f"Expected scenario {scenario_id!r}, got {key.scenario_id!r}"
                    )
                case = CoachingExampleCase.from_dict(raw_example["case"])
                bucket = self._buckets.setdefault(
                    key,
                    CoachingExampleBucket(key=key),
                )
                bucket.cases.append(case)
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
                self.logger.warning(
                    "Ignoring invalid coaching example path=%s error=%s",
                    path,
                    error,
                )

        self.logger.info(
            "Loaded %d coaching bucket(s) for scenario=%s",
            len(self._buckets),
            scenario_id,
        )

    def _load_optimal_scenario_locked(self, scenario_id: str) -> None:
        scenario_dir = (
            self.optimal_cache_dir / self._filesystem_name(scenario_id)
        )
        if not scenario_dir.is_dir():
            return

        for path in sorted(scenario_dir.rglob("*.json")):
            try:
                with path.open(encoding="utf-8") as file:
                    data = json.load(file)
                if not isinstance(data, dict):
                    raise ValueError("An optimal trajectory example must be an object")
                if data.get("schema_version") != OPTIMAL_SCHEMA_VERSION:
                    raise ValueError("Unsupported optimal trajectory schema_version")
                trajectory = data.get("trajectory")
                if (
                    not isinstance(trajectory, list)
                    or len(trajectory) == 0
                    or any(not isinstance(step, dict) for step in trajectory)
                ):
                    raise ValueError("An optimal trajectory example requires trajectory steps")

                relative = path.relative_to(scenario_dir)
                if len(relative.parts) != 3:
                    raise ValueError("Invalid optimal trajectory cache path")
                request_type, stage_name, filename = relative.parts
                agent_type = Path(filename).stem
                key = OptimalTrajectoryKey(
                    agent_type=agent_type,
                    scenario_id=scenario_id,
                    request_type=request_type,
                    stage_name=stage_name,
                )
                self._optimal_examples.setdefault(key, trajectory)
                self._occupied_optimal_paths.add(path)
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
                self.logger.warning(
                    "Ignoring invalid optimal trajectory path=%s error=%s",
                    path,
                    error,
                )

    def _key_for_request(
        self,
        request: CoachingRequest,
    ) -> Optional[CoachingExampleKey]:
        if self._scenario_id is None:
            return None
        if request.stage_id < 0 or request.stage_id >= len(self._stage_names):
            self.logger.warning(
                "Cannot resolve coaching example stage request_id=%d stage=%d",
                request.request_id,
                request.stage_id,
            )
            return None
        return CoachingExampleKey(
            agent_type=self.agent_type,
            scenario_id=self._scenario_id,
            request_type=request.request_type.strip() or "unknown",
            stage_name=self._stage_names[request.stage_id],
            terminal_event=request.terminal_event.value,
        )

    def prepare_request(
        self,
        request: CoachingRequest,
        stage_goal: str,
    ) -> list[Dict[str, Any]]:
        with self._lock:
            key = self._key_for_request(request)
            if (
                key is None
                or request.focus != RepairFocus.DIAGNOSIS
                or request.terminal_event not in {
                    CoachingTerminalEvent.FAILURE,
                    CoachingTerminalEvent.NO_ACTION,
                    CoachingTerminalEvent.EXCEEDED,
                }
            ):
                return []

            bucket = self._buckets.get(key)
            stored_cases = [] if bucket is None else bucket.cases
            candidate = None
            if (
                self.config.register_successful
                and (
                    len(stored_cases) < MAX_CASES_PER_BUCKET
                    or self.provider == "human"
                )
            ):
                trajectory = [
                    step.to_diagnose_format()
                    for step in request.steps
                    if step.in_current_stage
                ]
                if trajectory:
                    candidate = CoachingExampleCase(
                        stage_goal=stage_goal,
                        trajectory=trajectory,
                    )

            selectable_cases = (
                deepcopy(stored_cases[-MAX_CASES_PER_BUCKET:])
                if self.config.use_for_automatic and self.provider == "llm"
                else []
            )
            if candidate is not None or selectable_cases:
                self._request_states[request.request_id] = CoachingExampleRequestState(
                    key=key,
                    candidate=candidate,
                )
            return [case.to_dict() for case in selectable_cases]

    def select_cases(
        self,
        request_id: int,
        indices: list[int],
    ) -> None:
        with self._lock:
            state = self._request_states.get(request_id)
            if state is None:
                return
            bucket = self._buckets.get(state.key)
            available = (
                []
                if bucket is None
                else bucket.cases[-MAX_CASES_PER_BUCKET:]
            )
            if (
                any(
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or index < 1
                    or index > len(available)
                    for index in indices
                )
                or len(set(indices)) != len(indices)
            ):
                raise ValueError("Selected coaching case indices are invalid")
            state.selected_cases = [
                deepcopy(available[index - 1])
                for index in indices
            ]

    def prepare_payload(
        self,
        request: CoachingRequest,
        payload: BasePayload,
    ) -> None:
        with self._lock:
            state = self._request_states.get(request.request_id)
            selected_cases = (
                []
                if state is None
                else [case.to_dict() for case in state.selected_cases]
            )
            payload.allow_force_save_example = bool(
                self.provider == "human"
                and self.config.register_successful
                and state is not None
                and state.candidate is not None
                and not state.force_save_offered
            )
            if payload.allow_force_save_example and state is not None:
                state.force_save_offered = True

        payload.set_coaching_examples(selected_cases)
        if selected_cases:
            self.logger.info(
                "Attached %d selected coaching case(s) request_id=%d payload=%s",
                len(selected_cases),
                request.request_id,
                payload.__class__.__name__,
            )

    def _optimal_key_for_request(
        self,
        request: CoachingRequest,
    ) -> Optional[OptimalTrajectoryKey]:
        if self._scenario_id is None:
            return None
        if request.stage_id < 0 or request.stage_id >= len(self._stage_names):
            return None
        return OptimalTrajectoryKey(
            agent_type=self._filesystem_name(self.agent_type),
            scenario_id=self._scenario_id,
            request_type=self._filesystem_name(request.request_type),
            stage_name=self._filesystem_name(self._stage_names[request.stage_id]),
        )

    def get_optimal_trajectory(
        self,
        request: CoachingRequest,
    ) -> Optional[list[Dict[str, Any]]]:
        if not self.config.use_for_automatic:
            return None
        with self._lock:
            key = self._optimal_key_for_request(request)
            if key is None:
                return None
            trajectory = self._optimal_examples.get(key)
            return None if trajectory is None else deepcopy(trajectory)

    def register_optimal_trajectory(
        self,
        stage_id: int,
        request_type: str,
        trajectory: list[Dict[str, Any]],
    ) -> None:
        if not self.config.register_successful or len(trajectory) == 0:
            return
        with self._lock:
            if self._scenario_id is None:
                return
            if stage_id < 0 or stage_id >= len(self._stage_names):
                return
            key = OptimalTrajectoryKey(
                agent_type=self._filesystem_name(self.agent_type),
                scenario_id=self._scenario_id,
                request_type=self._filesystem_name(request_type),
                stage_name=self._filesystem_name(self._stage_names[stage_id]),
            )
            if key in self._optimal_examples:
                return

            target_path = (
                self.optimal_cache_dir
                / self._filesystem_name(key.scenario_id)
                / self._filesystem_name(key.request_type)
                / self._filesystem_name(key.stage_name)
                / f"{self._filesystem_name(key.agent_type)}.json"
            )
            if target_path in self._occupied_optimal_paths or target_path.exists():
                return

            target_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = target_path.with_name(
                f".{target_path.name}.{uuid4().hex}.tmp"
            )
            try:
                with temporary_path.open("x", encoding="utf-8") as file:
                    json.dump(
                        {
                            "schema_version": OPTIMAL_SCHEMA_VERSION,
                            "trajectory": trajectory,
                        },
                        file,
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    )
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(temporary_path, target_path)
            except OSError as error:
                self.logger.warning(
                    "Cannot persist optimal trajectory path=%s error=%s",
                    target_path,
                    error,
                )
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return

            self._occupied_optimal_paths.add(target_path)
            self._optimal_examples[key] = deepcopy(trajectory)

    def record_turn(
        self,
        request_id: int,
        payload: BasePayload,
        output: Any,
    ) -> None:
        if not isinstance(output, str) or not output.strip():
            return
        phase = payload.extract_coaching_example_phase(output)
        if phase is None:
            return
        phase_name, phase_data = phase
        with self._lock:
            state = self._request_states.get(request_id)
            if state is None or state.candidate is None:
                return
            if phase_name == "diagnosis":
                state.candidate.diagnosis = deepcopy(phase_data)

    def request_force_save(self, request_id: int) -> None:
        if self.provider != "human":
            return
        with self._lock:
            state = self._request_states.get(request_id)
            if state is not None and state.candidate is not None:
                state.force_save_requested = True

    def record_diagnosis(
        self,
        request_id: int,
        diagnosis: Dict[str, Any],
    ) -> None:
        with self._lock:
            state = self._request_states.get(request_id)
            if state is not None and state.candidate is not None:
                state.candidate.diagnosis = deepcopy(diagnosis)

    def bind_attempt(self, attempt_id: int, request_id: int) -> None:
        with self._lock:
            state = self._request_states.get(request_id)
            if state is not None:
                self._attempt_requests[attempt_id] = request_id

    def discard_request(self, request_id: int) -> None:
        with self._lock:
            self._request_states.pop(request_id, None)
            self._attempt_requests = {
                attempt_id: candidate_request_id
                for attempt_id, candidate_request_id in self._attempt_requests.items()
                if candidate_request_id != request_id
            }

    def register_successful_attempts(self, attempt_ids: Iterable[int]) -> None:
        with self._lock:
            successful_requests = {
                self._attempt_requests.pop(attempt_id)
                for attempt_id in attempt_ids
                if attempt_id in self._attempt_requests
            }
            for request_id in successful_requests:
                state = self._request_states.pop(request_id, None)
                self._attempt_requests = {
                    attempt_id: candidate_request_id
                    for attempt_id, candidate_request_id in self._attempt_requests.items()
                    if candidate_request_id != request_id
                }
                if (
                    state is None
                    or state.candidate is None
                    or state.candidate.diagnosis is None
                ):
                    continue
                self._append_case_locked(state.key, state.candidate)

    def register_forced_request(self, request_id: int) -> bool:
        if self.provider != "human":
            return False
        with self._lock:
            state = self._request_states.get(request_id)
            if (
                state is None
                or state.candidate is None
                or state.candidate.diagnosis is None
                or not state.force_save_requested
            ):
                return False
            if not self._append_case_locked(
                state.key,
                state.candidate,
                force=True,
            ):
                return False
            self._request_states.pop(request_id, None)
            self._attempt_requests = {
                attempt_id: candidate_request_id
                for attempt_id, candidate_request_id in self._attempt_requests.items()
                if candidate_request_id != request_id
            }
            return True

    def _directory_for_key(self, key: CoachingExampleKey) -> Path:
        bucket_name = "__".join(
            (
                self._filesystem_name(key.agent_type),
                self._filesystem_name(key.terminal_event),
            )
        )
        return (
            self.cache_dir
            / self._filesystem_name(key.scenario_id)
            / self._filesystem_name(key.request_type)
            / self._filesystem_name(key.stage_name)
            / bucket_name
        )

    def _append_case_locked(
        self,
        key: CoachingExampleKey,
        candidate: CoachingExampleCase,
        *,
        force: bool = False,
    ) -> bool:
        try:
            validated_candidate = CoachingExampleCase.from_dict(
                candidate.to_dict()
            )
        except ValueError as error:
            self.logger.warning(
                "Cannot persist invalid coaching case key=%s error=%s",
                key,
                error,
            )
            return False
        bucket = self._buckets.get(key)
        existing_cases = [] if bucket is None else bucket.cases
        if len(existing_cases) >= MAX_CASES_PER_BUCKET and not force:
            self.logger.info("Coaching example bucket is full key=%s", key)
            return False
        target_directory = self._directory_for_key(key)
        target_directory.mkdir(parents=True, exist_ok=True)
        existing_indices = [
            int(path.stem)
            for path in target_directory.glob("*.json")
            if path.stem.isdigit()
        ]
        case_index = max(existing_indices, default=0) + 1
        target_path = target_directory / f"{case_index:06d}.json"
        while target_path.exists():
            case_index += 1
            target_path = target_directory / f"{case_index:06d}.json"
        temporary_path = target_path.with_name(
            f".{target_path.name}.{uuid4().hex}.tmp"
        )
        try:
            with temporary_path.open("x", encoding="utf-8") as file:
                json.dump(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "key": key.to_dict(),
                        "case": validated_candidate.to_dict(),
                    },
                    file,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, target_path)
        except OSError as error:
            self.logger.warning(
                "Cannot persist coaching example path=%s error=%s",
                target_path,
                error,
            )
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False

        updated_bucket = CoachingExampleBucket(
            key=key,
            cases=deepcopy(existing_cases) + [validated_candidate],
        )
        self._buckets[key] = updated_bucket
        self.logger.info(
            "Registered coaching case key=%s size=%d forced=%s path=%s",
            key,
            len(updated_bucket.cases),
            force,
            target_path,
        )
        return True

    def clear_pending(self) -> None:
        with self._lock:
            self._request_states.clear()
            self._attempt_requests.clear()
