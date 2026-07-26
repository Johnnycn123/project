"""The STUDY-003 command line: the stages that produce runs (``study3``) and those that only read their records
(``study3_analysis``)."""

from __future__ import annotations

import argparse
import sys

from . import study3, study3_analysis, study3_revision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_study3", description=study3.__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    study3.register(commands)
    study3_revision.register(commands)
    study3_analysis.register(commands)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
