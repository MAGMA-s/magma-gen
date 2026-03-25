# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

from magma_core.configs import MAGMAConfig

from .builders import SFT_DUAL_Builder, SFT_SA_Builder, DPO_SA_Builder


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build dataset according to your settings for the given output folder (possibly nested)"
    )
    parser.add_argument(
        "folder_name",
        type=str,
        help="The folder from where find commander and memorizer data"
    )
    parser.add_argument(
        "export_type",
        type=str,
        choices=["DPO", "SFT"],
        help="The type of dataset to build. Either DPO or SFT"
    )
    parser.add_argument(
        "--config_path", "-c",
        type=str,
        default=None,
        help="Custom config to pass to MAGMA-GEN export."
    )
    parser.add_argument(
        "--backends_instance", "-bi",
        type=str,
        nargs="+",
        help="Which backend instances are set to active"
    )
    parser.add_argument(
        "--nb_of_augment",
        "-n",
        type=int,
        default=2,
        help="The number of augment to do per data saved. For each data extracted, build a randomized data (shuffle tools and attributes, change robot name). Recommended between 1 and 5. Default to 2"
    )
    parser.add_argument(
        "--commander_mode",
        "-cm",
        type=str,
        default="lazy",
        help="Allows to change the score compute mode for the commander. Default to lazy"
    )
    parser.add_argument(
        "--memorizer_mode",
        "-mm",
        type=str,
        default="none",
        help="Allows to change the score compute mode for the memorizer. Default to none"
    )
    return parser.parse_args()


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


def build_export_override_from_cli(args) -> dict:
    override_dict = {}
    active_backends = _normalize_backend_instances(args.backends_instance)
    if active_backends:
        override_dict["active_backends"] = active_backends
    return override_dict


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


def find_config_folders(root: str) -> List[str]:
    results = []

    try:
        entries = os.listdir(root)
    except (FileNotFoundError, PermissionError):
        print(f"[BUILDER] Impossible to access {root}")
        return results

    if "config.json" in entries:
        return [root]

    for name in entries:
        if name in {"commander_datas", "memorizer_datas"}:
            continue

        path = os.path.join(root, name)
        if os.path.isdir(path):
            results.extend(find_config_folders(path))

    return results


def main(args):
    config_dict = build_export_override_from_cli(args)
    default_path = resolve_config_path(args.config_path)
    magma_config = MAGMAConfig.load(default_path)
    magma_config.override_with_dict(config_dict)

    if len(magma_config.backends) == 0:
        raise ValueError("There is no active backend specified for dataset export.")

    if args.export_type == "SFT":
        if args.memorizer_mode == "none":
            builder = SFT_SA_Builder(
                args.commander_mode,
                args.nb_of_augment,
                magma_config.backends,
            )
        else:
            builder = SFT_DUAL_Builder(
                args.commander_mode,
                args.memorizer_mode,
                args.nb_of_augment,
                magma_config.backends,
            )
    else:
        if args.memorizer_mode == "none":
            builder = DPO_SA_Builder(
                args.commander_mode,
                args.nb_of_augment,
                magma_config.backends,
            )
        else:
            raise NotImplementedError("To do")

    if not os.path.exists(args.folder_name):
        raise FileNotFoundError(f"Folder '{args.folder_name}' does not exist.")

    valid_folders = find_config_folders(args.folder_name)
    if not valid_folders:
        print(f"No folders with the required files found in '{args.folder_name}'.")
        return

    print(f"[BUILDER] Found {len(valid_folders)} folders to process.")
    for folder in valid_folders:
        with open(os.path.join(folder, "config.json"), "r") as f:
            config = json.load(f)

        builder.read(config)
        builder.export(folder)


if __name__ == "__main__":
    args = parse_args()
    main(args)
