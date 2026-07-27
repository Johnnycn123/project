"""The STUDY-004 command line: the stages that produce runs (``study4``, ``study4_family``) and those that only read
their records (``study4_analysis``)."""

from __future__ import annotations

import argparse
import sys

from . import study4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_study4", description=study4.__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    study4.register(commands)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
