# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from magma_core.configs import MAGMAConfig
from magma_gen.data_generator.coaching.debug import CoachingDebugRunner, TracingLMWorker

from coaching_cases import build_case, list_case_names

def resolve_config_path(path: Optional[str]) -> Optional[Path]:
    if path:
        cli_path = Path(path)
        if cli_path.exists():
            return cli_path
        raise TypeError(f"Impossible to find the config at path: {path}")

    cwd_config = Path.cwd() / "config.yaml"
    if cwd_config.exists():
        return cwd_config

    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug a single coaching request")
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="The name of the debug case to execute.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional MAGMA config path. Defaults to ./config.yaml if present.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Backend name to use for coaching. Defaults to the first configured backend.",
    )
    parser.add_argument(
        "--request-index",
        type=int,
        default=None,
        help="Select one request when the case produces multiple coaching requests.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Maximum time in seconds to wait for the coaching to finish.",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="List available debug cases and exit.",
    )
    return parser.parse_args()


def _format_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return _format_json(value)


def _print_available_cases() -> None:
    print("Available coaching debug cases:")
    for case_name in list_case_names():
        print(f"- {case_name}")


def _print_requests(case_name: str, requests) -> None:
    print(f"Case '{case_name}' produced {len(requests)} coaching request(s):")
    for idx, request in enumerate(requests):
        print(
            f"[{idx}] event={request.terminal_event.value} "
            f"focus={request.focus.value} "
            f"target_node={request.target_node.get_id()} "
            f"traj={request.traj_id}"
        )


def _print_result(result) -> None:
    print()
    print(
        f"Executed request [{result.selected_request_index}] "
        f"{result.selected_request.terminal_event.value}:{result.selected_request.focus.value}"
    )
    print(f"Elapsed: {result.elapsed_s:.2f}s")

    for idx, trace in enumerate(result.traces, start=1):
        print()
        print(f"=== Worker Trace {idx}/{len(result.traces)} ===")
        print(f"Payload class: {trace.payload_class}")
        print(f"Augment type: {trace.augment_type}")
        print(f"Payload id: {trace.payload_id}")
        print("Payload:")
        print(_format_json(trace.payload_dict or {}))
        print("Prompt:")
        print(_format_value(trace.prompt))
        print("Raw response:")
        print(_format_value(trace.raw_response))
        if trace.error is not None:
            print("Error:")
            print(trace.error)
            if trace.error_traceback is not None:
                print(trace.error_traceback)

    print()
    print(f"Fixed answers: {len(result.fixed_answers)}")
    for idx, answer in enumerate(result.fixed_answers, start=1):
        print(
            f"[{idx}] target_node={answer.fixed_node.get_id()} "
            f"traj_solved={answer.traj_solved}"
        )
        print(_format_json(answer.proposed_answer))


def main() -> int:
    args = parse_args()

    if args.list_cases:
        _print_available_cases()
        return 0

    if args.case is None:
        raise SystemExit("--case is required unless --list-cases is used")

    config_path = resolve_config_path(args.config)
    magma_config = MAGMAConfig.load(config_path)

    if args.backend is None:
        backend_name = next(iter(magma_config.backends.keys()))
    else:
        if args.backend not in magma_config.backends:
            known = ", ".join(magma_config.backends.keys())
            raise ValueError(f"Unknown backend '{args.backend}'. Available backends: {known}")
        backend_name = args.backend

    case = build_case(args.case)
    worker = TracingLMWorker(backend_config=magma_config.backends[backend_name])
    runner = CoachingDebugRunner(worker)

    requests = runner.build_requests(case)
    if len(requests) == 0:
        _print_requests(args.case, requests)
        raise RuntimeError(f"Debug case '{args.case}' did not produce any coaching request")

    _print_requests(args.case, requests)

    if len(requests) > 1 and args.request_index is None:
        print()
        print("Multiple requests were produced. Re-run with --request-index to select one.")
        return 2

    result = runner.run_case(
        args.case,
        case,
        request_index=args.request_index,
        timeout_s=args.timeout,
    )
    _print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
