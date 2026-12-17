"""The STUDY-006 command line: the stages that produce runs (``study6``) and, once written, those that freeze, run the
held-out comparison and read its records."""

from __future__ import annotations

import argparse
import sys

from . import crowding_reference, study6, study6_analysis, study6_run
from .study import write_json

WORKED_EXAMPLE_PATH = study6.STUDY_DIR / "worked_example.json"


def command_worked_example(args: argparse.Namespace) -> int:
    write_json(WORKED_EXAMPLE_PATH, crowding_reference.worked_examples())
    print(f"worked examples of decision 0010's bound -> {WORKED_EXAMPLE_PATH}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_study6", description=study6.__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    study6.register(commands)
    study6_run.register(commands)
    study6_analysis.register(commands)
    commands.add_parser("worked-example", help="decision 0010's bound on explicit schedules, by enumeration"
                        ).set_defaults(run=command_worked_example)
    args = parser.parse_args(argv)
    if args.command == "heldout" and args.allow_uncommitted:
        parser.error("formal runs require a committed freeze")
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
