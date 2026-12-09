"""STUDY-003 command line: how same-frame refinement changes the net value of paid queue feedback.

Stages, in order, and where their evidence goes (``studies/study_003``):

* ``sensing-measure`` times the ladder candidates, STUDY-001's legacy chain and the direct precise path on
  STUDY-001's frames under the committed plan ``sensing/plan.json`` (``sensing/measurement.json.gz``).
* ``sensing-select`` summarises the measurement and applies the plan's selection rule (``sensing/summary.json``,
  ``sensing/selection.json``) and writes the working point's replay profile (``sensing/profile.json``).

Wall-clock measurements are local software evidence; closed-loop results are virtual time. Every random stream
is derived from its namespace path with SHA-256, as in STUDY-001 and STUDY-002.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from . import ladder_profile as lp
from .study import read_json, sha256_file, write_json

STUDY_DIR = Path("studies") / "study_003"
SENSING_DIR = STUDY_DIR / "sensing"
PLAN_PATH = SENSING_DIR / "plan.json"
MEASUREMENT_PATH = SENSING_DIR / "measurement.json.gz"
SUMMARY_PATH = SENSING_DIR / "summary.json"
SELECTION_PATH = SENSING_DIR / "selection.json"
PROFILE_PATH = SENSING_DIR / "profile.json"


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout.strip()


def committed(*paths: Path) -> bool:
    """Whether every path is tracked and unchanged in the working tree."""
    names = [str(p) for p in paths]
    tracked = git("ls-files", "--", *names).splitlines()
    return len(tracked) == len(names) and not git("status", "--porcelain", "--", *names)


# --- sensing ---------------------------------------------------------------------------------------------


def command_sensing_measure(args: argparse.Namespace) -> int:
    plan = lp.check_plan(read_json(PLAN_PATH))
    if not args.allow_uncommitted and not committed(PLAN_PATH):
        raise SystemExit("commit the sensing plan before measuring: the selection rule must precede the data")
    anchor_path = Path(plan["anchor_profile"])
    if sha256_file(anchor_path) != plan["anchor_profile_sha256"]:
        raise SystemExit("the anchor profile differs from the one the plan names")
    anchor = read_json(anchor_path)
    started = time.perf_counter()
    document = lp.measure(plan, anchor, progress=lambda line: print(line, flush=True))
    document["plan_sha256"] = sha256_file(PLAN_PATH)
    document["plan_commit"] = None if args.allow_uncommitted else git("log", "-n", "1", "--format=%H", "--", str(PLAN_PATH))
    document["wall_s"] = time.perf_counter() - started
    out = Path(args.out)
    digest = lp.write_gz(out, document)
    checks = document["checks"]
    print(f"measured {len(document['records'])} frames x {plan['rounds']} rounds in {document['wall_s']:.0f} s; "
          f"anchor errors reproduced: {checks['anchor_errors_reproduced']}, errors repeat every round: "
          f"{checks['errors_repeat_every_round']} -> {out} (content sha256 {digest[:16]})")
    return 0 if checks["anchor_errors_reproduced"] and checks["errors_repeat_every_round"] else 1


def command_sensing_select(args: argparse.Namespace) -> int:
    measurement_path = Path(args.measurement)
    measurement = lp.read_gz(measurement_path)
    if measurement.get("kind") != lp.MEASUREMENT_KIND:
        raise SystemExit("expected a STUDY-003 sensing measurement")
    plan = read_json(PLAN_PATH)
    if measurement["plan"] != plan:
        raise SystemExit("the measurement ran another plan")
    if not (measurement["checks"]["anchor_errors_reproduced"] and measurement["checks"]["errors_repeat_every_round"]):
        raise SystemExit("the measurement failed its checks; it cannot select a working point")
    content = hashlib.sha256(lp.canonical(measurement)).hexdigest()
    summary = lp.summarize(measurement)
    summary.update(measurement_sha256=content, environment=measurement["environment"])
    selection = lp.select(summary, plan)
    selection.update(measurement_sha256=content, plan_sha256=sha256_file(PLAN_PATH))
    profile = lp.profile_document(measurement, content, selection["working_point"])
    write_json(Path(args.summary), summary)
    write_json(Path(args.selection), selection)
    write_json(Path(args.profile), profile, records_key="records")
    print(f"{selection['status']}: working point {selection['working_point']} of {len(selection['front'])} front, "
          f"{len(selection['feasible'])} feasible; profile {profile['version']} -> {args.profile}")
    return 0


# --- entry -------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_study3", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("sensing-measure", help="time the ladder candidates on STUDY-001's frames")
    p.add_argument("--out", default=str(MEASUREMENT_PATH))
    p.add_argument("--allow-uncommitted", action="store_true", help="for tests only: skip the commit check")
    p.set_defaults(run=command_sensing_measure)
    p = commands.add_parser("sensing-select", help="apply the plan's selection rule and write the profile")
    p.add_argument("--measurement", default=str(MEASUREMENT_PATH))
    p.add_argument("--summary", default=str(SUMMARY_PATH))
    p.add_argument("--selection", default=str(SELECTION_PATH))
    p.add_argument("--profile", default=str(PROFILE_PATH))
    p.set_defaults(run=command_sensing_select)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
