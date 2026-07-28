"""The STUDY-004 command line: the stages that produce runs (``study4``, ``study4_family``) and those that only read
their records (``study4_analysis``)."""

from __future__ import annotations

import argparse
import sys

from . import study4, study4_analysis, study4_family


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_study4", description=study4.__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    study4.register(commands)
    study4_family.register(commands)
    study4_analysis.register(commands)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, EOFError, ValueError, KeyError) as error:
        if args.run.__module__ != study4_analysis.__name__:
            raise
        print(f"{args.command} stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
