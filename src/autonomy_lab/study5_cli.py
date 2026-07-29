"""The STUDY-005 command line: the stages that produce runs (``study5``, ``study5_run``) and those that only read their
records (``study5_analysis``)."""

from __future__ import annotations

import argparse
import sys

from . import study5, study5_analysis, study5_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_study5", description=study5.__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    study5.register(commands)
    study5_run.register(commands)
    study5_analysis.register(commands)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
