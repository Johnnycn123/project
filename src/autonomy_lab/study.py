"""STUDY-001 command line: calibration, closed-loop experiments, statistics and report artefacts."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import calibration

STUDY_DIR = Path("studies") / "study_001"


def write_json(path: Path, document: object, *, records_key: str | None = None) -> None:
    """Write JSON with sorted keys; a long record list goes one record per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if records_key is None:
        text = json.dumps(document, sort_keys=True, indent=1) + "\n"
    else:
        head = {key: value for key, value in document.items() if key != records_key}
        rows = ",\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in document[records_key])
        text = json.dumps(head, sort_keys=True, indent=1)[:-2] + f',\n "{records_key}": [\n{rows}\n ]\n}}\n'
    path.write_text(text, encoding="utf-8", newline="\n")


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def command_calibrate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    started = time.perf_counter()
    profile = calibration.campaign(args.frames_per_bin)
    measured = time.perf_counter() - started
    remeasured = calibration.campaign(args.frames_per_bin)
    buffer = calibration.send_buffer_trials(args.send_buffer_trials)
    write_json(out / "profile.json", profile, records_key="records")
    summary = {
        "profile_version": profile["version"],
        "frames_per_bin": args.frames_per_bin,
        "measurement_wall_s": round(measured, 1),
        "environment": profile["environment"],
        "bins": calibration.summarise(profile),
        "remeasurement": calibration.compare(profile, remeasured),
        "remeasured_version": remeasured["version"],
        "send_buffer": buffer,
    }
    write_json(out / "summary.json", summary)
    print(f"profile {profile['version']} with {len(profile['records'])} frames in {measured:.1f} s -> {out}")
    return 0


def command_remeasure(args: argparse.Namespace) -> int:
    profile = read_json(Path(args.profile))
    per_bin = len(profile["records"]) // len(profile["bins"])
    again = calibration.campaign(per_bin, profile["namespace"])
    print(json.dumps(calibration.compare(profile, again), sort_keys=True, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate = commands.add_parser("calibrate", help="measure the sensing paths and write the service profile")
    calibrate.add_argument("--frames-per-bin", type=int, default=40)
    calibrate.add_argument("--send-buffer-trials", type=int, default=200)
    calibrate.add_argument("--out", default=str(STUDY_DIR / "calibration"))
    calibrate.set_defaults(run=command_calibrate)
    remeasure = commands.add_parser("remeasure", help="measure the profile's frames again and compare")
    remeasure.add_argument("--profile", default=str(STUDY_DIR / "calibration" / "profile.json"))
    remeasure.set_defaults(run=command_remeasure)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
