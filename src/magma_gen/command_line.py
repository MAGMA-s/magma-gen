"""Public command-line entry point; implementations load only after dispatch."""

import argparse
from importlib import import_module
from importlib.metadata import version
import sys


COMMANDS: dict[str, tuple[str, str, str]] = {
    "viewer": ("magma_gen_gui.server", "main", "Browse live and exported generations"),
    "run": (
        "magma_gen.launch", "args", "Generate simulation data",
    ),
    "batch": (
        "magma_gen.launch_many", "main", "Run a batch of generations",
    ),
    "export": (
        "magma_gen.launch_export", "args", "Export generated data",
    ),
}


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="magma-gen",
        description="Available commands:\n" + "\n".join(
            f"  {name:16} {details[2]}" for name, details in COMMANDS.items()
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"magma-gen {version('magma_gen')}")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments for the selected command")
    if not arguments:
        parser.print_help()
        return 0
    options = parser.parse_args(arguments)
    module_name, mode, _ = COMMANDS[options.command]
    previous_argv = sys.argv
    try:
        sys.argv = [f"{parser.prog} {options.command}", *options.arguments]
        try:
            module = import_module(module_name)
        except ImportError as error:
            if options.command == "viewer":
                raise RuntimeError('Install viewer dependencies: pip install "magma_gen[gui]"') from error
            raise
        if mode == "args":
            result = module.main(module.parse_args())
        else:
            result = module.main()
        return 0 if result is None else result
    finally:
        sys.argv = previous_argv
