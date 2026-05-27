# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type

from magma_core.configs import MAGMAConfig

from .builders import SFT_DUAL_Builder, SFT_SA_Builder, DPO_SA_Builder
from .builders.base_builder import DatasetBuilder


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
    parser.add_argument(
        "--skip_pre_made",
        "--skip-pre-made",
        action="store_true",
        help="Skip folders that already contain a dataset export."
    )
    parser.add_argument(
        "--force_export_coached_answers",
        "--force-export-coached-answers",
        action="store_true",
        help="For single-agent SFT export, force valid coached answers into the export instead of ranking them only by score."
    )
    parser.add_argument(
        "--skip_coached_answers",
        "--skip-coached-answers",
        "--no_coached_answers",
        "--no-coached-answers",
        action="store_true",
        help="For single-agent SFT export, exclude coached answers from the export even when they are valid and well scored."
    )
    parser.add_argument(
        "--only_first_child",
        "--only-first-child",
        action="store_true",
        help=(
            "For single-agent SFT baseline export, follow only the first answer of each step "
            "and stop the trajectory when that first-child path fails."
        )
    )
    args = parser.parse_args()
    if args.force_export_coached_answers and args.skip_coached_answers:
        parser.error("--skip_coached_answers cannot be combined with --force_export_coached_answers")
    return args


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


def split_pre_made_folders(
    folders: List[str],
    builder_cls: Type[DatasetBuilder]
) -> Tuple[List[str], List[str]]:
    to_process = []
    skipped = []

    for folder in folders:
        if builder_cls.has_pre_made_export(folder):
            skipped.append(folder)
        else:
            to_process.append(folder)

    return to_process, skipped


def resolve_data_folder(config_folder: str, configured_path: str) -> str:
    path = Path(configured_path)
    if path.is_absolute():
        candidates = [path]
    else:
        base_folder = Path(config_folder).resolve()
        candidates = [
            base_folder / path,
            base_folder / path.name,
            Path.cwd() / path,
        ]

    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate)

    return configured_path


def normalize_config_data_folders(config: Dict, folder: str) -> Dict:
    normalized_config = dict(config)
    for key in ("commander_folder", "memorizer_folder"):
        if key in normalized_config:
            normalized_config[key] = resolve_data_folder(folder, normalized_config[key])
    return normalized_config


def find_missing_export_sources(config: Dict) -> List[str]:
    missing = []
    mode = config.get("mode")
    commander_folder = config.get("commander_folder")

    if commander_folder is None:
        missing.append("commander_folder")
    else:
        commander_root = "c0.json" if mode == "dual" else "0.json"
        commander_root_path = Path(commander_folder) / commander_root
        if not commander_root_path.is_file():
            missing.append(str(commander_root_path))

    if mode == "dual":
        memorizer_folder = config.get("memorizer_folder")
        if memorizer_folder is None:
            missing.append("memorizer_folder")
        elif not Path(memorizer_folder).is_dir():
            missing.append(str(Path(memorizer_folder)))

    return missing


def load_processable_configs(folders: List[str]) -> List[Tuple[str, Dict]]:
    processable_configs = []

    for folder in folders:
        config_path = os.path.join(folder, "config.json")
        with open(config_path, "r") as f:
            config = json.load(f)

        config = normalize_config_data_folders(config, folder)
        missing_sources = find_missing_export_sources(config)
        if missing_sources:
            print(
                f"[BUILDER] Skipping incomplete folder {folder}. "
                f"Missing source(s): {', '.join(missing_sources)}"
            )
            continue

        processable_configs.append((folder, config))

    return processable_configs


def resolve_builder_class(args) -> Type[DatasetBuilder]:
    if args.export_type == "SFT":
        if args.memorizer_mode == "none":
            return SFT_SA_Builder
        return SFT_DUAL_Builder

    if args.export_type == "DPO":
        if args.memorizer_mode == "none":
            return DPO_SA_Builder
        raise NotImplementedError("To do")

    raise ValueError(f"Unknown export type: {args.export_type}")


def build_builder(args, backends) -> DatasetBuilder:
    builder_cls = resolve_builder_class(args)
    if getattr(args, "only_first_child", False) and builder_cls is not SFT_SA_Builder:
        raise NotImplementedError("--only-first-child is only supported for single-agent SFT export.")

    if builder_cls is SFT_DUAL_Builder:
        return builder_cls(
            args.commander_mode,
            args.memorizer_mode,
            args.nb_of_augment,
            backends,
        )

    if builder_cls is SFT_SA_Builder:
        return builder_cls(
            args.commander_mode,
            args.nb_of_augment,
            backends,
            force_export_coached_answers=getattr(args, "force_export_coached_answers", False),
            skip_coached_answers=getattr(args, "skip_coached_answers", False),
            only_first_child=getattr(args, "only_first_child", False),
        )

    return builder_cls(
        args.commander_mode,
        args.nb_of_augment,
        backends,
    )


def main(args):
    if not os.path.exists(args.folder_name):
        raise FileNotFoundError(f"Folder '{args.folder_name}' does not exist.")

    valid_folders = find_config_folders(args.folder_name)
    if not valid_folders:
        print(f"No folders with the required files found in '{args.folder_name}'.")
        return

    builder_cls = resolve_builder_class(args)

    if getattr(args, "skip_pre_made", False):
        valid_folders, skipped_folders = split_pre_made_folders(valid_folders, builder_cls)
        for folder in skipped_folders:
            print(f"[BUILDER] Skipping pre-made folder: {folder}")
        if skipped_folders:
            print(f"[BUILDER] Skipped {len(skipped_folders)} pre-made folders.")

    if not valid_folders:
        print(f"[BUILDER] No folders left to process in '{args.folder_name}'.")
        return

    processable_configs = load_processable_configs(valid_folders)
    if not processable_configs:
        print(f"[BUILDER] No processable folders left in '{args.folder_name}'.")
        return

    config_dict = build_export_override_from_cli(args)
    default_path = resolve_config_path(args.config_path)
    magma_config = MAGMAConfig.load(default_path)
    magma_config.override_with_dict(config_dict)

    if len(magma_config.backends) == 0:
        raise ValueError("There is no active backend specified for dataset export.")

    builder = build_builder(args, magma_config.backends)

    print(f"[BUILDER] Found {len(processable_configs)} folders to process.")
    for folder, config in processable_configs:
        print("========")
        print(folder)
        builder.read(config)
        builder.export(folder)


if __name__ == "__main__":
    args = parse_args()
    main(args)
