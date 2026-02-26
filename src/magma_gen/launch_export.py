# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import argparse, json, time
import os
from typing import List

from .builders import SFT_DUAL_Builder, SFT_SA_Builder, DPO_SA_Builder


def parse_args():
    parser = argparse.ArgumentParser(description="Build dataset according to your settings for the given output folder (possibly nested)")
    parser.add_argument(
        "folder_name",
        type=str,
        help="The folder from where find commander and memorizer data"
    )
    parser.add_argument(
        "export_type",
        type=str,
        choices=["DPO","SFT"],
        help="The type of dataset to build. Either DPO or SFT"
    )
    parser.add_argument(
        "--ollama_instances",
        "-oi",
        type=int,
        nargs='+',
        default=0,
        help="The instance to use for ollama. Could be a int if you want to use the same for both or a list of int if you want to parrallelize"
    )
    parser.add_argument(
        "--nb_of_augment",
        "-n",
        type=int,
        default=2,
        help="The number of augment to do per data saved. For each data extracted, build a randomized data (shuffle tools and attributes, change robot name). " \
        "Recommended between 1 and 5. Default to 2"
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
        "--no_log",
        action="store_true",
        help="If specified, will not print anything to console"
    )
    return parser.parse_args()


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
    if isinstance(args.ollama_instances, int):
        args.ollama_instances = [args.ollama_instances]

    if args.export_type == "SFT":
        if args.memorizer_mode == "none":
            builder = SFT_SA_Builder(args.commander_mode, args.nb_of_augment ,args.ollama_instances)
        else:
            builder = SFT_DUAL_Builder(args.commander_mode, args.memorizer_mode, args.nb_of_augment ,args.ollama_instances)
    else:
        if args.memorizer_mode == "none":
            builder = DPO_SA_Builder(args.commander_mode, args.nb_of_augment ,args.ollama_instances)
        else:
            raise NotImplementedError("To do") 

    if not os.path.exists(args.folder_name):
        raise FileNotFoundError(f"Folder '{args.folder_name}' does not exist.")

    # Find all valid folders
    valid_folders = find_config_folders(args.folder_name)
    if not valid_folders:
        print(f"No folders with the required files found in '{args.folder_name}'.")
        return

    print(f"🔍 Found {len(valid_folders)} folders to process.")
    for folder in valid_folders:
        with open(os.path.join(folder, "config.json"),"r") as f:
            config = json.load(f)
        
        builder.read(config)
        builder.export(folder)

if __name__ == "__main__":
    args = parse_args()
    main(args)

