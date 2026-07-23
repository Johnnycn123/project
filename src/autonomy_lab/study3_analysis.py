"""STUDY-003 rehearsal, analysis, tables, figures and replays. Nothing here can change a run: the run digest
leaves this module out."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import ladder_profile as lp
from . import study3 as s3
from .study import sha256_file, write_json


def analyze(protocol: dict, protocol_sha256: str, directory) -> dict:
    raise NotImplementedError("the STUDY-003 analysis is not written yet")


def command_dry_run(args: argparse.Namespace) -> int:
    """The held-out stage and its analysis on spare episodes of another namespace, before freezing."""
    tuning, pilot = lp.read_gz(s3.TUNING_PATH), lp.read_gz(s3.PILOT_PATH)
    protocol = s3.build_protocol(tuning, pilot, s3.main_condition(), workers=args.workers, memory_limit_mb=0,
                                 namespace=s3.NAMESPACES["dry_run"], episodes=s3.BUDGET["dry_run_episodes"])
    out = Path(args.out)
    write_json(out / "protocol.json", protocol)
    protocol_sha = sha256_file(out / "protocol.json")
    manifest = s3.run_heldout(protocol, protocol_sha, {"freeze_commit": None, "head_commit": None}, args.workers, out,
                              run_id="dry-run")
    results = analyze(protocol, protocol_sha, out)
    write_json(out / "results.json", results)
    print(f"dry run: {manifest['runs']} runs in {manifest['wall_s']:.0f} s; analysis of "
          f"{results['episodes']['complete']} complete episodes -> {out}")
    return 0


def register(commands) -> None:
    """Add this module's subcommands to the STUDY-003 command line."""
    p = commands.add_parser("dry-run", help="rehearse the held-out stage and its analysis on spare episodes")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(s3.RUNS_DIR / "dryrun"))
    p.set_defaults(run=command_dry_run)
