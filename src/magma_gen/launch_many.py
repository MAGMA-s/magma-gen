# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

"""Sequential launcher for multiple MAGMA-GEN runs.

This module intentionally drives ``magma_gen.launch`` through subprocesses so a
crash in one generation does not poison the Python state of the following runs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Iterable, List, Mapping, Optional, Sequence



@dataclass
class GenerationResult:
    index: int
    folder_name: str
    target: str
    target_type: str
    command: List[str]
    return_code: Optional[int]
    started_at: datetime
    ended_at: datetime
    log_path: Path
    error: Optional[str] = None
    error_statistics: Optional[Mapping[str, Any]] = None

    @property
    def succeeded(self) -> bool:
        return self.return_code == 0 and self.error is None

    @property
    def duration_seconds(self) -> float:
        return (self.ended_at - self.started_at).total_seconds()


@dataclass
class GenerationPlan:
    index: int
    folder_name: str
    target: str
    target_type: str
    extra_args: List[str]


@dataclass
class BatchBlock:
    name: str
    target: str
    target_type: str
    count: int
    args: List[str]
    seed: int
    start_index: int = 1
    width: int = 0
    separator: str = "-"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be greater than or equal to 0")
    return parsed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser_argv, explicit_launch_args = _split_explicit_launch_args(argv)
    parser = argparse.ArgumentParser(
        description="Launch several MAGMA-GEN generations sequentially.",
        epilog=(
            "Examples:\n"
            "  python3 -m magma_gen.launch_many run -d scenario.task -x 5\n"
            "  python3 -m magma_gen.launch_many run -p scenario.preset -x 5\n"
            "  python3 -m magma_gen.launch_many run -d scenario.task -x 5 -- -bi local\n"
            "  python3 -m magma_gen.launch_many run -d scenario.task -x 5 -- --max_total_target_tool_calls 12\n"
            "  python3 -m magma_gen.launch_many --config batch_plan.json -- -c config.yaml"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "folder_prefix",
        nargs="?",
        type=str,
        help="Output folder prefix in single-batch mode. Runs are named '<prefix>_001', '<prefix>_002', ...",
    )
    parser.add_argument(
        "--config",
        "--batch-config",
        type=Path,
        default=None,
        help="JSON batch plan containing blocks with name, count, and either definition or preset.",
    )
    parser.add_argument(
        "--count",
        "-x",
        type=_positive_int,
        default=None,
        help="Number of generations to launch.",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--definition",
        "-d",
        type=str,
        default=None,
        help="Task definition passed to magma_gen.launch.",
    )
    target_group.add_argument(
        "--preset",
        "-p",
        type=str,
        default=None,
        help="Task preset passed to magma_gen.launch.",
    )
    parser.add_argument(
        "--start-index",
        type=_non_negative_int,
        default=1,
        help="First numeric suffix to use for generated folder names. Defaults to 1.",
    )
    parser.add_argument(
        "--width",
        type=_positive_int,
        default=3,
        help="Zero-padding width for the generated folder suffix. Defaults to 3.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for per-run logs. Defaults to output/batch_logs/<timestamp>.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop launching new generations after the first failure.",
    )
    parser.add_argument(
        "--skills",
        nargs="+",
        default=None,
        help="Scenario skills forwarded to every magma_gen.launch run.",
    )
    args, launch_args = parser.parse_known_args(parser_argv)
    args.launch_args = [*launch_args, *explicit_launch_args]
    _validate_args(parser, args)
    return args


def _split_explicit_launch_args(argv: Sequence[str]) -> tuple[List[str], List[str]]:
    if "--" not in argv:
        return list(argv), []
    separator_index = argv.index("--")
    return list(argv[:separator_index]), list(argv[separator_index + 1 :])


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.config is not None:
        if (
            args.folder_prefix is not None
            or args.count is not None
            or args.definition is not None
            or args.preset is not None
        ):
            parser.error("--config cannot be combined with folder_prefix, --count, --definition or --preset")
        return

    missing = []
    if args.folder_prefix is None:
        missing.append("folder_prefix")
    if args.count is None:
        missing.append("--count/-x")
    if args.definition is None and args.preset is None:
        missing.append("--definition/-d or --preset/-p")
    if missing:
        parser.error("missing required argument(s): " + ", ".join(missing))


def build_folder_name(prefix: str, index: int, width: int, separator: str = "_") -> str:
    suffix = str(index) if width <= 0 else f"{index:0{width}d}"
    return f"{prefix}{separator}{suffix}"


def build_launch_command(
    folder_name: str,
    target: str,
    extra_args: Iterable[str],
    target_type: str = "definition",
) -> List[str]:
    if target_type == "definition":
        target_flag = "-d"
    elif target_type == "preset":
        target_flag = "-p"
    else:
        raise ValueError(f"Unsupported launch target type: {target_type}")

    extra_args = list(extra_args)
    return [
        sys.executable,
        "-m",
        "magma_gen.launch",
        folder_name,
        target_flag,
        target,
        *extra_args,
    ]


def _default_log_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("output") / "batch_logs" / stamp


def _format_command(command: Sequence[str]) -> str:
    return shlex.join(command)


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return

    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _load_json_config(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


def _load_yaml_config(path: Path) -> Any:
    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "YAML config requires PyYAML. Use a .json config to avoid adding dependencies."
        ) from exc

    with path.open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def load_config(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Batch config not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return _load_json_config(path)
    if suffix in {".yaml", ".yml"}:
        return _load_yaml_config(path)

    raise ValueError(f"Unsupported batch config extension: {path.suffix}")


def _ensure_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be an object")
    return value


def _ensure_list(value: Any, context: str) -> List[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list")
    return value


def _string_list(value: Any, context: str) -> List[str]:
    values = _ensure_list(value, context)
    if not all(isinstance(item, str) for item in values):
        raise ValueError(f"{context} must contain only strings")
    return list(values)


def _get_positive_int(data: Mapping[str, Any], key: str, context: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context}.{key} must be an integer greater than 0")
    return value


def _get_optional_positive_int(data: Mapping[str, Any], key: str, context: str) -> Optional[int]:
    if key not in data:
        return None
    value = data.get(key)
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context}.{key} must be an integer greater than 0")
    return value


def _get_non_negative_int(data: Mapping[str, Any], key: str, default: int, context: str) -> int:
    value = data.get(key, default)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{context}.{key} must be an integer greater than or equal to 0")
    return value


def _get_required_non_negative_int(data: Mapping[str, Any], key: str, context: str) -> int:
    if key not in data:
        raise ValueError(f"{context}.{key} must be defined for deterministic launch_many batches")
    value = data.get(key)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{context}.{key} must be an integer greater than or equal to 0")
    return value


def _get_optional_non_negative_int(data: Mapping[str, Any], key: str, context: str) -> Optional[int]:
    if key not in data:
        return None
    value = data.get(key)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{context}.{key} must be an integer greater than or equal to 0")
    return value


def _get_string(data: Mapping[str, Any], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}.{key} must be a non-empty string")
    return value


def _get_launch_target(data: Mapping[str, Any], context: str) -> tuple[str, str]:
    has_definition = "definition" in data
    has_preset = "preset" in data
    if has_definition == has_preset:
        raise ValueError(f"{context} must define exactly one of definition or preset")

    if has_definition:
        return _get_string(data, "definition", context), "definition"
    return _get_string(data, "preset", context), "preset"


def parse_config_blocks(config_data: Any) -> List[BatchBlock]:
    config = _ensure_mapping(config_data, "config")
    defaults = _ensure_mapping(config.get("defaults", {}), "defaults")
    raw_blocks = config.get("blocks", config.get("batches"))
    blocks = _ensure_list(raw_blocks, "blocks")
    if not blocks:
        raise ValueError("blocks must contain at least one block")

    default_args = _string_list(defaults.get("args", []), "defaults.args")
    default_skills = _string_list(defaults.get("skills", []), "defaults.skills")
    default_max_total_target_tool_calls = _get_optional_positive_int(
        defaults,
        "max_total_target_tool_calls",
        "defaults",
    )
    default_start_index = _get_non_negative_int(defaults, "start_index", 1, "defaults")
    default_width = _get_non_negative_int(defaults, "width", 0, "defaults")
    default_seed = _get_required_non_negative_int(defaults, "seed", "defaults")
    default_separator = defaults.get("separator", "-")
    if not isinstance(default_separator, str):
        raise ValueError("defaults.separator must be a string")

    parsed_blocks = []
    for index, raw_block in enumerate(blocks, start=1):
        context = f"blocks[{index}]"
        block = _ensure_mapping(raw_block, context)
        block_args = _string_list(block.get("args", []), f"{context}.args")
        block_skills = _string_list(block.get("skills", default_skills), f"{context}.skills")
        separator = block.get("separator", default_separator)
        if not isinstance(separator, str):
            raise ValueError(f"{context}.separator must be a string")
        max_total_target_tool_calls = _get_optional_positive_int(
            block,
            "max_total_target_tool_calls",
            context,
        )
        if max_total_target_tool_calls is None:
            max_total_target_tool_calls = default_max_total_target_tool_calls
        seed = _get_optional_non_negative_int(block, "seed", context)
        if seed is None:
            seed = default_seed
        target, target_type = _get_launch_target(block, context)

        args = [*default_args, *block_args]
        if max_total_target_tool_calls is not None:
            args.extend([
                "--max_total_target_tool_calls",
                str(max_total_target_tool_calls),
            ])
        if block_skills:
            args.extend(["--skills", *block_skills])

        parsed_blocks.append(
            BatchBlock(
                name=_get_string(block, "name", context),
                target=target,
                target_type=target_type,
                count=_get_positive_int(block, "count", context),
                args=args,
                seed=seed,
                start_index=_get_non_negative_int(block, "start_index", default_start_index, context),
                width=_get_non_negative_int(block, "width", default_width, context),
                separator=separator,
            )
        )
    return parsed_blocks


def build_plans_from_blocks(blocks: Sequence[BatchBlock], global_args: Sequence[str]) -> List[GenerationPlan]:
    plans = []
    for block in blocks:
        for offset in range(block.count):
            run_index = len(plans) + 1
            folder_index = block.start_index + offset
            run_seed = block.seed + offset
            plans.append(
                GenerationPlan(
                    index=run_index,
                    folder_name=build_folder_name(
                        block.name,
                        folder_index,
                        block.width,
                        separator=block.separator,
                    ),
                    target=block.target,
                    target_type=block.target_type,
                    extra_args=[*block.args, *global_args, "--seed", str(run_seed)],
                )
            )
    return plans


def build_single_batch_plans(args: argparse.Namespace) -> List[GenerationPlan]:
    skill_args = [] if not args.skills else ["--skills", *args.skills]
    return [
        GenerationPlan(
            index=offset + 1,
            folder_name=build_folder_name(
                args.folder_prefix,
                args.start_index + offset,
                args.width,
            ),
            target=args.definition if args.definition is not None else args.preset,
            target_type="definition" if args.definition is not None else "preset",
            extra_args=[*skill_args, *args.launch_args],
        )
        for offset in range(args.count)
    ]


def build_generation_plans(args: argparse.Namespace) -> List[GenerationPlan]:
    if args.config is None:
        return build_single_batch_plans(args)

    config_data = load_config(args.config)
    blocks = parse_config_blocks(config_data)
    skill_args = [] if not args.skills else ["--skills", *args.skills]
    return build_plans_from_blocks(
        blocks,
        [*skill_args, *args.launch_args],
    )


def run_generation(
    index: int,
    folder_name: str,
    target: str,
    target_type: str,
    extra_args: Sequence[str],
    log_dir: Path,
) -> GenerationResult:
    command = build_launch_command(folder_name, target, extra_args, target_type=target_type)
    started_at = datetime.now()
    log_path = log_dir / f"{folder_name}.log"
    log_dir.mkdir(parents=True, exist_ok=True)
    process: Optional[subprocess.Popen[str]] = None

    print(f"\n[BATCH] Run {index}: launching {folder_name}")
    print(f"[BATCH] Command: {_format_command(command)}")
    print(f"[BATCH] Log: {log_path}")

    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write(f"Started at: {started_at.isoformat(timespec='seconds')}\n")
            log_file.write(f"Command: {_format_command(command)}\n\n")
            log_file.flush()

            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=os.environ.copy(),
            )

            if process.stdout is not None:
                for line in process.stdout:
                    print(line, end="")
                    log_file.write(line)

            return_code = process.wait()
            ended_at = datetime.now()
            log_file.write(f"\nEnded at: {ended_at.isoformat(timespec='seconds')}\n")
            log_file.write(f"Return code: {return_code}\n")
    except KeyboardInterrupt:
        if process is not None:
            _terminate_process(process)
        ended_at = datetime.now()
        try:
            with log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(f"\nInterrupted at: {ended_at.isoformat(timespec='seconds')}\n")
        except OSError:
            pass
        raise
    except Exception as exc:  # noqa: BLE001 - batch launcher must report all run-level failures.
        ended_at = datetime.now()
        error = f"{exc.__class__.__name__}: {exc}"
        print(f"[BATCH] Run {index} failed before completion: {error}")
        return GenerationResult(
            index=index,
            folder_name=folder_name,
            target=target,
            target_type=target_type,
            command=command,
            return_code=None,
            started_at=started_at,
            ended_at=ended_at,
            log_path=log_path,
            error=error,
        )

    error_statistics = None
    generation_config_path = Path("output") / folder_name / "config.json"
    if generation_config_path.exists():
        try:
            generation_config = _load_json_config(generation_config_path)
            if isinstance(generation_config, Mapping):
                raw_statistics = generation_config.get("error_statistics")
                if isinstance(raw_statistics, Mapping):
                    error_statistics = raw_statistics
        except (OSError, json.JSONDecodeError) as exc:
            print(
                f"[BATCH] Could not read error statistics for {folder_name}: {exc}"
            )

    return GenerationResult(
        index=index,
        folder_name=folder_name,
        target=target,
        target_type=target_type,
        command=command,
        return_code=return_code,
        started_at=started_at,
        ended_at=ended_at,
        log_path=log_path,
        error_statistics=error_statistics,
    )


def print_summary(results: Sequence[GenerationResult]) -> None:
    print("\n[BATCH] Summary")
    print("[BATCH] -------")
    for result in results:
        status = "OK" if result.succeeded else "FAILED"
        detail = f"return_code={result.return_code}"
        if result.error is not None:
            detail = result.error
        if result.error_statistics is not None:
            sampled = result.error_statistics.get("sampled_error_count", 0)
            applied = result.error_statistics.get("applied_injection_count", 0)
            encountered = result.error_statistics.get(
                "encountered_injection_error_count",
                0,
            )
            detail += (
                f", errors(sampled={sampled}, applied={applied}, "
                f"encountered={encountered})"
            )
        print(
            "[BATCH] "
            f"{result.index:>3} | {status:<6} | {result.folder_name} | "
            f"{result.duration_seconds:.1f}s | {detail} | log={result.log_path}"
        )

    success_count = sum(1 for result in results if result.succeeded)
    print(f"[BATCH] {success_count}/{len(results)} generation(s) succeeded.")

    statistics_by_target: Dict[str, List[Mapping[str, Any]]] = {}
    for result in results:
        if result.error_statistics is None:
            continue
        statistics_by_target.setdefault(result.target, []).append(
            result.error_statistics
        )

    if statistics_by_target:
        print("\n[BATCH] Error statistics by task")
        print("[BATCH] ------------------------")
        for target, statistics in statistics_by_target.items():
            run_count = len(statistics)
            sampled_total = sum(
                int(item.get("sampled_error_count", 0)) for item in statistics
            )
            applied_total = sum(
                int(item.get("applied_injection_count", 0)) for item in statistics
            )
            encountered_total = sum(
                int(item.get("encountered_injection_error_count", 0))
                for item in statistics
            )
            print(
                f"[BATCH] {target} | runs={run_count} | "
                f"sampled_avg={sampled_total / run_count:.2f} | "
                f"applied_avg={applied_total / run_count:.2f} | "
                f"encountered_avg={encountered_total / run_count:.2f} | "
                f"encountered_total={encountered_total}"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    log_dir = args.log_dir or _default_log_dir()
    plans = build_generation_plans(args)
    results: List[GenerationResult] = []

    print(f"[BATCH] Starting {len(plans)} generation(s)")
    if args.config is None:
        target_type = "definition" if args.definition is not None else "preset"
        target = args.definition if args.definition is not None else args.preset
        print(f"[BATCH] {target_type.capitalize()}: {target}")
    else:
        print(f"[BATCH] Config: {args.config}")
    print(f"[BATCH] Logs directory: {log_dir}")

    try:
        for plan in plans:
            result = run_generation(
                plan.index,
                plan.folder_name,
                plan.target,
                plan.target_type,
                plan.extra_args,
                log_dir,
            )
            results.append(result)
            if args.stop_on_error and not result.succeeded:
                print("[BATCH] Stopping after first failure because --stop-on-error was provided.")
                break
    except KeyboardInterrupt:
        print("\n[BATCH] Interrupted by user. Completed runs are summarized below.")
        if results:
            print_summary(results)
        return 130

    print_summary(results)
    return 0 if all(result.succeeded for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
