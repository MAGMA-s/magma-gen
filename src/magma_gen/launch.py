# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

# Author : Loan BERNAT
# BSD-2-Clause

from .runners import GenerationTaskRunner, GenerationScenarioRunner

import argparse
import os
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
        "--config_path", "-c",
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
        "--nb_branch", '-n',
        type=int,
        help="The number of branch for the generation."
    )
    parser.add_argument(
        "--history_length", '-hl',
        type=int,
        help="The maximal number of history message for the commander. Works only in DUAL mode."
    )
    parser.add_argument(
        "--mode", '-m',
        choices=["dual","single"],
        help="Select the mode between : dual and single."
    )
    parser.add_argument(
        "--nb_env", '-nb',
        type=int,
        help="The number of maximum parrallel env to use to execute tools."
    )
    parser.add_argument(
        "--no_coaching", '-nc',
        action="store_true",
        help="If specified it deactivates the coaching system."
    )
    parser.add_argument(
        "--nb_max_update", "-nmu",
        type=int,
        help="The number of node that the manager will update simultaneously."
    )
    parser.add_argument(
        "--max_launch_per_stage", "-ns",
        type=int,
        help="The maximal number of trajectory per stage to launch."
    )
    parser.add_argument(
        "--max_total_target_steps",
        "--max-total-target-steps",
        type=_positive_int,
        default=None,
        help="The target-step budget used by TaskGenerator when building dynamic task definitions.",
    )
    parser.add_argument(
        "--seed",
        type=_non_negative_int,
        default=None,
        help="Seed used to make task creation and runtime randomization reproducible.",
    )
    parser.add_argument(
        "--no_randomized", '-nr',
        action="store_true",
        help="If specified it won't randomize the task."
    )
    parser.add_argument(
        "--backends_instance", '-bi',
        type=str,
        nargs="+",
        help="Which backend instances are set to active"
    )
    parser.add_argument(
        "--magma_agent_address", '-mas',
        type=str,
        help="The address of the magma_agent server to use for this generation."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="If specified it opens a gui."
    )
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

    if args.history_length is not None:
        generate_override["history_length"] = args.history_length

    if args.mode is not None:
        generate_override["mode"] = args.mode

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

    if args.no_coaching:
        generate_override["coaching"] = False

    if args.no_randomized:
        generate_override["randomized"] = False

    # Build final override structure
    override_dict = {}

    if generate_override:
        override_dict["generate"] = generate_override

    # Backend selection
    active_backends = _normalize_backend_instances(args.backends_instance)
    if active_backends:
        override_dict["active_backends"] = active_backends

    # Server override
    if args.magma_agent_address is not None:
        override_dict["magma_agent_address"] = args.magma_agent_address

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
    print(f"[MAGMA-GEN] Loading...")

    f_path = os.path.join("output",args.folder_name)
    if os.path.exists(f_path):
        for item in os.listdir(f_path):
            item_path = os.path.join(f_path, item)
            if os.path.isdir(item_path):
                shutil.rmtree(item_path)
            else:
                os.remove(item_path)
    else:
        os.makedirs(f_path, exist_ok=True)

    config_dict = build_generate_override_from_cli(args)
    default_path = resolve_config_path(args.config_path)
    magma_config = MAGMAConfig.load(default_path)
    magma_config.override_with_dict(config_dict)

    if magma_config.generate["mode"] == "dual":
        raise NotImplementedError("This mode is not supported anymore for CORL version")

    if args.preset is not None:
        runner = GenerationTaskRunner(
            task_preset=args.preset,
            task_arguments=args.extra,
            max_total_target_steps=args.max_total_target_steps,
            config=magma_config,
            open_gui=args.gui,
            output_folder=f_path,
        )
    elif args.definition is not None:
        runner = GenerationTaskRunner(
            task_definition=args.definition,
            task_arguments=args.extra,
            max_total_target_steps=args.max_total_target_steps,
            config=magma_config,
            open_gui=args.gui,
            output_folder=f_path,
        )
    elif len(args.scenarios) > 0:
        if args.extra != {}:
            print(f"[RUNNER] You use the --scenario and specified some extra args : {args.extra.keys()}. They will be ignored.")
        runner = GenerationScenarioRunner(
            args.scenarios,
            magma_config=magma_config,
            open_gui=args.gui,
            output_folder=f_path,
        )
    else:
        raise RuntimeError("Please specify either task or scenarios.")

    runner.run()

    return 0


if __name__ == "__main__":
    args = parse_args()
    main(args)
