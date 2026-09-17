# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

# Author : Loan BERNAT
# BSD-2-Clause

import argparse
import os
import logging
import sys
from uuid import uuid4
from pathlib import Path
import shutil
from typing import List, Optional

from magma_core.utils.text_utils import auto_cast
from magma_core.configs import MAGMAConfig


def _normalize_backend_instances(raw_backends: Optional[List[str]]) -> List[str]:
    if raw_backends is None:
        return []

    out = []
    for backend in raw_backends:
        out.extend(
            name.strip()
            for name in backend.split(",")
            if name.strip()
        )
    return out

def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed

def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed

def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be greater than or equal to 0")
    return parsed

def parse_args():
    parser = argparse.ArgumentParser(description="Launch Magma Training Dual Training")
    parser.add_argument(
        "folder_name",
        type=str,
        help="Custom output folder name"
    )
    parser.add_argument(
        '--config-path', '--config_path', "-c",
        type=str,
        default=None,
        help="Custom config to pass to MAGMA-GEN."
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--preset", "-p",
        type=str,
        default=None,
        help="The name of the specific Task Preset class : 'scenario_name.task_class_name'. It won't use the curriculum building."
    )
    group.add_argument(
        "--definition", "-d",
        type=str,
        default=None,
        help="The name of the specific Task Definition class : 'scenario_name.task_class_name'. It won't use the curriculum building but the task is build dynamically."
    )
    group.add_argument(
        "--scenarios", "-s",
        type=str,
        nargs="+",
        default=['all'],
        help="The names of scenarios to load tasks from. You can specify 'all' to do on all possible tasks. It will use the curriculum system"
    )

    parser.add_argument(
        '--nb-branch', '--nb_branch', '-n',
        type=int,
        help="The number of branch for the generation."
    )
    parser.add_argument(
        '--nb-env', '--nb_env', '-nb',
        type=int,
        help="The number of maximum parrallel env to use to execute tools."
    )
    parser.add_argument(
        '--no-coaching', '--no_coaching', '-nc',
        action="store_true",
        help="If specified it deactivates the coaching system."
    )
    parser.add_argument(
        "--coaching-provider",
        choices=["llm", "human"],
        default=None,
        help="Select whether coaching requests are handled by an LLM or MAGMA Coaching GUI.",
    )
    parser.add_argument(
        "--coaching-endpoint",
        default=None,
        help="Base URL of MAGMA Coaching GUI when --coaching-provider=human.",
    )
    parser.add_argument(
        "--register-successful-coaching",
        action="store_true",
        help="Persist up to five successful coaching cases per cache bucket.",
    )
    parser.add_argument(
        "--use-coaching-examples",
        action="store_true",
        help="Select relevant validated cases for automatic diagnosis prompts.",
    )
    parser.add_argument(
        "--coaching-examples-dir",
        default=None,
        help=(
            "Root directory containing coaching_examples and "
            "suboptimal_examples caches."
        ),
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Disable answer verification and allow running without an active backend."
    )
    parser.add_argument(
        '--nb-max-update', '--nb_max_update', "-nmu",
        type=int,
        help="The number of node that the manager will update simultaneously."
    )
    parser.add_argument(
        '--max-launch-per-stage', '--max_launch_per_stage', "-ns",
        type=int,
        help="The maximal number of trajectory per stage to launch."
    )
    parser.add_argument(
        '--max-total-target-tool-calls', '--max_total_target_tool_calls',
        "--max-total-target-tool-calls",
        "-t",
        type=_positive_int,
        default=None,
        help="The target tool-call budget used when building dynamic task definitions.",
    )
    parser.add_argument(
        "--seed",
        type=_non_negative_int,
        default=None,
        help="Seed used to make task creation and runtime randomization reproducible.",
    )
    parser.add_argument(
        '--no-randomized', '--no_randomized', '-nr',
        action="store_true",
        help="If specified it won't randomize the task."
    )
    parser.add_argument(
        "--skills",
        nargs="+",
        default=[],
        help="Optional scenario skills to activate. Use 'all' to activate the complete scenario catalog.",
    )
    parser.add_argument(
        '--backends-instance', '--backends_instance', '-bi',
        type=str,
        nargs="+",
        help="Which backend instances are set to active"
    )
    parser.add_argument(
        '--magma-agent-address', '--magma_agent_address', '-mas',
        type=str,
        help="The address of the magma_agent server to use for this generation."
    )
    parser.add_argument(
        '--agent-timeout',
        type=_positive_float,
        help="Maximum time in seconds to wait for magma_agent HTTP responses.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="If specified it opens a gui."
    )
    if any(arg.split("=", 1)[0] in {"--viewer", "--viewer-port"} for arg in sys.argv[1:]):
        parser.error("--viewer/--viewer-port were removed. Start magma-gen viewer separately.")
    args, unknown = parser.parse_known_args()

    # Parse extra --key value pairs
    extra_args = {}
    i = 0
    while i < len(unknown):
        if unknown[i].startswith("--"):
            key = unknown[i][2:]
            if i + 1 < len(unknown):
                value = auto_cast(unknown[i + 1])
            else:
                value = True
            extra_args[key] = value
            i += 2
        else:
            raise ValueError(f"Unexpected argument format: {unknown[i]}")

    args.extra = extra_args
    return args

def build_generate_override_from_cli(args) -> dict:
    """
    Convert argparse Namespace into a properly namespaced
    config override dictionary for the generation pipeline.
    Only includes explicitly provided arguments.
    """

    generate_override = {}

    # Simple value overrides (only if not None)
    if args.nb_branch is not None:
        generate_override["nb_branch"] = args.nb_branch



    if args.nb_env is not None:
        generate_override["nb_env"] = args.nb_env

    if args.nb_max_update is not None:
        generate_override["nb_max_update"] = args.nb_max_update

    if args.max_launch_per_stage is not None:
        generate_override["max_start_per_stage"] = args.max_launch_per_stage

    if args.seed is not None:
        generate_override["seed"] = args.seed

    # Boolean flags (store_true)
    # They default to False if not passed.
    # We only override if explicitly activated.

    if args.no_randomized:
        generate_override["randomized"] = False

    # Build final override structure
    override_dict = {}

    if generate_override:
        override_dict["generate"] = generate_override

    coaching_override = {}
    if args.no_coaching or args.no_judge:
        coaching_override["enabled"] = False
    if getattr(args, "coaching_provider", None) is not None:
        coaching_override["provider"] = args.coaching_provider
    if getattr(args, "coaching_endpoint", None) is not None:
        coaching_override["endpoint"] = args.coaching_endpoint
    examples_override = {}
    if getattr(args, "register_successful_coaching", False):
        examples_override["register_successful"] = True
    if getattr(args, "use_coaching_examples", False):
        examples_override["use_for_automatic"] = True
    if getattr(args, "coaching_examples_dir", None) is not None:
        examples_override["cache_dir"] = args.coaching_examples_dir
    if examples_override:
        coaching_override["examples"] = examples_override
    if coaching_override:
        override_dict["coaching"] = coaching_override

    # Backend selection
    active_backends = _normalize_backend_instances(args.backends_instance)
    if active_backends:
        override_dict["active_backends"] = active_backends

    # Server override
    if args.magma_agent_address is not None:
        override_dict["magma_agent_address"] = args.magma_agent_address
    if args.agent_timeout is not None:
        override_dict["magma_agent_timeout"] = args.agent_timeout

    return override_dict

def resolve_config_path(path: Optional[str]) -> Optional[Path]:
    """
    Resolve config file with precedence:
    1. CLI path
    2. ./config.yaml
    3. package default
    """

    if path:
        cli_path = Path(path)
        if cli_path.exists():
            return cli_path
        raise TypeError(f"Impossible to find the config at path: {path}")

    cwd_config = Path.cwd() / "config.yaml"
    if cwd_config.exists():
        return cwd_config

    return None


def main(args):
    from .runners import GenerationTaskRunner, GenerationScenarioRunner

    print(f"[MAGMA-GEN] Loading...")

    config_dict = build_generate_override_from_cli(args)
    default_path = resolve_config_path(args.config_path)
    magma_config = MAGMAConfig.load(default_path, accept_no_backend=args.no_judge)
    magma_config.override_with_dict(config_dict)

    from magma_gen.observation.client import ViewerClient
    from magma_gen.observation import GraphObserver
    f_path = os.path.join("output", args.folder_name)
    target = args.preset or args.definition or ", ".join(args.scenarios)
    metadata = {
        "run_id": str(uuid4()), "path": str(Path(f_path).resolve()),
        "scenario": target.split(".", 1)[0] if args.preset or args.definition else target,
        "target": target,
        "target_kind": "preset" if args.preset else "definition" if args.definition else "scenario",
        "schema_version": "2.0",
    }
    client = ViewerClient.connect(metadata)
    observer = GraphObserver(client.apply) if client else None
    completed = False
    runner = None
    try:
        if os.path.exists(f_path):
            for item in os.listdir(f_path):
                item_path = os.path.join(f_path, item)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                else:
                    os.remove(item_path)
        else:
            os.makedirs(f_path, exist_ok=True)

        if args.preset is not None:
            runner = GenerationTaskRunner(
                task_preset=args.preset,
                task_arguments=args.extra,
                skill_names=args.skills,
                max_total_target_tool_calls=args.max_total_target_tool_calls,
                config=magma_config,
                open_gui=args.gui,
                observer=observer,
                run_metadata={key: value for key, value in metadata.items() if key != "path"},
                output_folder=f_path,
                judge=not args.no_judge,
            )
        elif args.definition is not None:
            runner = GenerationTaskRunner(
                task_definition=args.definition,
                task_arguments=args.extra,
                skill_names=args.skills,
                max_total_target_tool_calls=args.max_total_target_tool_calls,
                config=magma_config,
                open_gui=args.gui,
                observer=observer,
                run_metadata={key: value for key, value in metadata.items() if key != "path"},
                output_folder=f_path,
                judge=not args.no_judge,
            )
        elif len(args.scenarios) > 0:
            if args.skills:
                raise ValueError("--skills is only supported with --preset or --definition")
            if args.extra != {}:
                print(f"[RUNNER] You use the --scenario and specified some extra args : {args.extra.keys()}. They will be ignored.")
            runner = GenerationScenarioRunner(
                args.scenarios,
                magma_config=magma_config,
                open_gui=args.gui,
                observer=observer,
                run_metadata={key: value for key, value in metadata.items() if key != "path"},
                output_folder=f_path,
                judge=not args.no_judge,
            )
        else:
            raise RuntimeError("Please specify either task or scenarios.")

        runner.run()
        completed = True
    finally:
        failing = sys.exc_info()[0] is not None
        try:
            if runner is not None:
                try:
                    runner.end_process()
                except Exception:
                    if not failing:
                        raise
                    logging.getLogger("VIEWER").exception("Cleanup failed after generation error")
        finally:
            if observer is not None:
                observer.finish()
            if client is not None:
                client.close(completed)

    return 0


if __name__ == "__main__":
    args = parse_args()
    main(args)
