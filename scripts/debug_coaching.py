# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from magma_core.configs import MAGMAConfig
from magma_gen.data_generator.coaching.debug import CoachingDebugRunner, TracingLMWorker
from magma_gen.data_generator.data_graph import ReinjectionAnchor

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
    parser.add_argument(
        "--show-routing-logs",
        action="store_true",
        help="Print captured routing logs even when requests were produced.",
    )
    parser.add_argument(
        "--routing-log-file",
        type=str,
        default=None,
        help="Optional file path where captured routing logs are written.",
    )
    return parser.parse_args()


def _format_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _format_json_inline(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ": "))


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return _format_json(value)


def _truncate(value: str, max_len: int = 96) -> str:
    if len(value) <= max_len:
        return value
    return value[: max_len - 3] + "..."


def _format_action_inline(action: Any) -> str:
    if isinstance(action, dict):
        name = action.get("name")
        arguments = action.get("arguments", {})
        if isinstance(name, str):
            if arguments in ({}, None):
                return name
            return f"{name}({_format_json_inline(arguments)})"
    return _format_json_inline(action)


def _summarize_answer(answer: Any) -> str:
    if not isinstance(answer, dict):
        return _truncate(_format_value(answer))

    parts = []
    if "action" in answer:
        parts.append(f"action={_format_action_inline(answer['action'])}")
    say = answer.get("say")
    if isinstance(say, str) and say != "":
        parts.append(f"say={_truncate(say)!r}")
    think = answer.get("think")
    if isinstance(think, str) and think != "":
        parts.append(f"think={_truncate(think, 72)!r}")
    if len(parts) == 0:
        return _truncate(_format_json_inline(answer))
    return " | ".join(parts)


def _normalize_coaching_flags(flags: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type_coaching": flags.get("type_coaching"),
        "coaching_role": flags.get("coaching_role"),
        "diagnosed_as_faulty": bool(flags.get("diagnosed_as_faulty", False)),
        "diagnostic_types": list(flags.get("diagnostic_types", [])),
        "trajectory_diagnostic_applied": bool(flags.get("trajectory_diagnostic_applied", False)),
        "coaching_attempt_ids": list(flags.get("coaching_attempt_ids", [])),
    }


def _get_node_coaching_flags(node) -> Dict[str, Any]:
    coaching_info = node.get_coaching_info()
    return _normalize_coaching_flags(
        {
            **node.get_coaching_dict(),
            "coaching_role": coaching_info.coaching_role,
            "coaching_attempt_ids": sorted(node.get_coaching_attempt_ids()),
        }
    )


def _has_visible_coaching_flags(flags: Dict[str, Any]) -> bool:
    return (
        flags["type_coaching"] is not None
        or flags["coaching_role"] is not None
        or flags["diagnosed_as_faulty"]
        or len(flags["diagnostic_types"]) > 0
        or flags["trajectory_diagnostic_applied"]
        or len(flags["coaching_attempt_ids"]) > 0
    )


def _format_coaching_flags(flags: Dict[str, Any]) -> str:
    parts = []
    if flags["type_coaching"] is not None:
        parts.append(f"created={flags['type_coaching']}")
    if flags["coaching_role"] is not None:
        parts.append(f"role={flags['coaching_role']}")
    if flags["diagnosed_as_faulty"]:
        parts.append("faulty=yes")
    if len(flags["diagnostic_types"]) > 0:
        parts.append(f"diag_types={_format_json_inline(flags['diagnostic_types'])}")
    if flags["trajectory_diagnostic_applied"]:
        parts.append("traj_diag=yes")
    if len(flags["coaching_attempt_ids"]) > 0:
        parts.append(f"attempt_ids={_format_json_inline(flags['coaching_attempt_ids'])}")
    if len(parts) == 0:
        return "none"
    return " | ".join(parts)


def _project_fixed_node_flags(answer) -> Dict[str, Any]:
    projected = _get_node_coaching_flags(answer.fixed_node)
    if answer.coaching_type is None:
        return projected

    projected["diagnosed_as_faulty"] = True
    if answer.coaching_type not in projected["diagnostic_types"]:
        projected["diagnostic_types"].append(answer.coaching_type)
    if answer.applies_trajectory_diagnostic:
        projected["trajectory_diagnostic_applied"] = True
    return projected


def _project_created_node_flags(answer, injection) -> Dict[str, Any]:
    projected_fixed = _project_fixed_node_flags(answer)
    return {
        "type_coaching": answer.coaching_type or "legacy:reinjected",
        "coaching_role": injection.anchor.value,
        "diagnosed_as_faulty": False,
        "diagnostic_types": [],
        "trajectory_diagnostic_applied": (
            injection.anchor == ReinjectionAnchor.FIXED_NODE
            and projected_fixed["trajectory_diagnostic_applied"]
        ),
        "coaching_attempt_ids": [],
    }


def _find_step_index(request, node_id: int) -> Optional[int]:
    for idx, step in enumerate(request.steps):
        if step.node.get_id() == node_id:
            return idx
    return None


def _describe_fixed_node_position(result, answer) -> str:
    fixed_idx = _find_step_index(result.selected_request, answer.fixed_node.get_id())
    terminal_idx = _find_step_index(result.selected_request, result.selected_request.terminal_node.get_id())
    if fixed_idx is None:
        return "fixed node is not present in the selected request trajectory"
    if terminal_idx is None:
        return f"fixed node is at step[{fixed_idx}]"
    if fixed_idx == terminal_idx:
        return f"fixed node is the terminal step: step[{fixed_idx}]"
    if fixed_idx < terminal_idx:
        return (
            f"fixed node is at step[{fixed_idx}], "
            f"{terminal_idx - fixed_idx} step(s) before the terminal step"
        )
    return (
        f"fixed node is at step[{fixed_idx}], "
        f"{fixed_idx - terminal_idx} step(s) after the terminal step"
    )


def _format_trajectory_step(
    step_idx: int,
    step,
    *,
    request_target_id: int,
    terminal_node_id: int,
    fixed_node_id: int,
) -> str:
    node_id = step.node.get_id()
    markers = []
    if node_id == request_target_id:
        markers.append("request_target")
    if node_id == terminal_node_id:
        markers.append("terminal")
    if node_id == fixed_node_id:
        markers.append("fixed_answer_node")
    marker_text = f" [{' | '.join(markers)}]" if len(markers) > 0 else ""
    state_parts = []
    if not step.diagnosable:
        state_parts.append("diagnosable=no")
    if not step.in_current_stage:
        state_parts.append("current_stage=no")
    node_flags = _get_node_coaching_flags(step.node)
    if _has_visible_coaching_flags(node_flags):
        state_parts.append(f"flags={_format_coaching_flags(node_flags)}")
    state_text = f" | {' | '.join(state_parts)}" if len(state_parts) > 0 else ""
    prefix = ">>" if node_id == fixed_node_id else "  "
    return (
        f"{prefix} step[{step_idx}] "
        f"node={node_id} stage={step.node.get_stage_id()} "
        f"{_summarize_answer(step.answer)}{marker_text}{state_text}"
    )


def _describe_injection_effect(injection, fixed_node_id: int) -> str:
    if injection.anchor == ReinjectionAnchor.FIXED_NODE:
        return f"replace node #{fixed_node_id} at the same level (same parent situation)"
    if injection.anchor == ReinjectionAnchor.RECOVERY_NODE:
        return f"add a recovery child under the original node #{fixed_node_id}"
    if injection.anchor == ReinjectionAnchor.RECOVERY_FIXED_NODE:
        return "add a recovery child under the corrected main node"
    return f"unknown anchor {injection.anchor}"


def _print_fixed_answer_debug(result, answer) -> None:
    selected_request = result.selected_request
    request_target_id = selected_request.target_node.get_id()
    terminal_node_id = selected_request.terminal_node.get_id()
    fixed_node_id = answer.fixed_node.get_id()

    print(
        "  Alignment: "
        f"request_target={request_target_id} "
        f"fixed_answer_node={fixed_node_id} "
        f"match={'yes' if request_target_id == fixed_node_id else 'no'}"
    )
    print(f"  Position: {_describe_fixed_node_position(result, answer)}")
    print("  Selected trajectory:")
    for step_idx, step in enumerate(selected_request.steps):
        print(
            "    "
            + _format_trajectory_step(
                step_idx,
                step,
                request_target_id=request_target_id,
                terminal_node_id=terminal_node_id,
                fixed_node_id=fixed_node_id,
            )
        )

    print("  Planned reinjection:")
    injections = []
    if answer.main is not None:
        injections.append(("main", answer.main))
    for idx, injection in enumerate(answer.extras, start=1):
        injections.append((f"extra[{idx}]", injection))

    if len(injections) == 0:
        print("    - no reinjected node was produced")
    else:
        for label, injection in injections:
            print(
                f"    - {label}: anchor={injection.anchor.value} "
                f"send_to_execution={'yes' if injection.send_to_execution else 'no'}"
            )
            print(f"      effect: {_describe_injection_effect(injection, fixed_node_id)}")
            print(f"      answer: {_summarize_answer(injection.answer)}")
            if injection.status_dict is not None:
                print("      status_dict:")
                for line in _format_json(injection.status_dict).splitlines():
                    print(f"        {line}")

    print("  Flag preview after add_coaching_nodes:")
    print(
        "    - "
        f"fixed_node current: {_format_coaching_flags(_get_node_coaching_flags(answer.fixed_node))}"
    )
    print(
        "    - "
        f"fixed_node after reinjection: {_format_coaching_flags(_project_fixed_node_flags(answer))}"
    )
    for label, injection in injections:
        print(
            "    - "
            f"{label} created node: {_format_coaching_flags(_project_created_node_flags(answer, injection))}"
        )


def _print_multiline_block(label: str, value: Optional[str], *, empty_label: str) -> None:
    print(label)
    if value is None or value == "":
        print(f"  {empty_label}")
        return
    for line in str(value).splitlines() or [""]:
        print(f"  {line}")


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


def _format_log_entry(entry) -> str:
    return f"[{entry.level_name}] {entry.logger_name}: {entry.message}"


def _print_routing_logs(logs) -> None:
    print()
    print("Routing logs:")
    if len(logs) == 0:
        print("  <no routing log captured>")
        return
    for entry in logs:
        print(f"  {_format_log_entry(entry)}")


def _write_routing_logs(logs, path: Path) -> None:
    lines = [_format_log_entry(entry) for entry in logs]
    content = "\n".join(lines)
    if content != "":
        content += "\n"
    path.write_text(content, encoding="utf-8")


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
        _print_multiline_block("Prompt:", trace.prompt, empty_label="<prompt unavailable>")
        _print_multiline_block(
            "Assistant content:",
            trace.assistant_content,
            empty_label="<content unavailable>",
        )
        _print_multiline_block(
            "Assistant reasoning:",
            trace.assistant_reasoning,
            empty_label="<reasoning unavailable>",
        )
        if trace.error is not None:
            print("Error:")
            print(trace.error)
            if trace.error_traceback is not None:
                print(trace.error_traceback)

    print()
    print(f"Fixed answers: {len(result.fixed_answers)}")
    for idx, answer in enumerate(result.fixed_answers, start=1):
        print(
            f"[{idx}] fixed_node={answer.fixed_node.get_id()} "
            f"traj_solved={answer.traj_solved}"
        )
        _print_fixed_answer_debug(result, answer)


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
    routing_logs = runner.get_last_build_logs()
    if args.routing_log_file is not None:
        routing_log_path = Path(args.routing_log_file)
        _write_routing_logs(routing_logs, routing_log_path)
        print(f"Routing logs written to: {routing_log_path}")
    if len(requests) == 0:
        _print_requests(args.case, requests)
        _print_routing_logs(routing_logs)
        raise RuntimeError(f"Debug case '{args.case}' did not produce any coaching request")

    _print_requests(args.case, requests)
    if args.show_routing_logs:
        _print_routing_logs(routing_logs)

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
