"""Command-line entry point for the analytic reference experiment."""

import argparse
import json
from pathlib import Path

from .experiment import reference_record, save_record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="versioned two-tick input JSON")
    parser.add_argument("--output", type=Path, help="publish an immutable JSON record at this path")
    args = parser.parse_args(argv)
    try:
        record = reference_record(args.case.read_bytes())
        rendered = json.dumps(record, sort_keys=True, indent=2) + "\n"
        if args.output is None:
            print(rendered, end="")
        else:
            save_record(args.output, rendered.encode("utf-8"))
            print(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0
