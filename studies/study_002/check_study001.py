"""Rerun STUDY-001's frozen held-out plan with this code and compare the outcomes digest with the one its
corrected recheck recorded (studies/study_001/corrected/heldout_comparison.json).

STUDY-002 extends the fleet model (a stratum-table policy, the light level and group in the local view, the
registration time of a leader's request in decision records, recording hooks), and its revision adds the
routing view's history fields, a history-table policy, the corrected background redraw and float sums that do
not depend on the Python version. None of it may change a run of STUDY-001's arms; equal digests show that
every cost, metric, count and resource ledger is unchanged.

Run from the repository root:  python -B studies/study_002/check_study001.py --workers 8
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autonomy_lab.study import (PROFILE_PATH, config_from, outcomes_digest, planned_episodes, read_json, run_tasks,  # noqa: E402
                                source_digest, task, write_json)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=str(ROOT / "runs" / "study_002" / "study001_check.json"))
    args = parser.parse_args()
    protocol = read_json(ROOT / "studies" / "study_001" / "protocol.json")
    expected = read_json(ROOT / "studies" / "study_001" / "corrected" / "heldout_comparison.json")
    held = protocol["heldout"]
    tasks = [task(config_from(protocol, condition), condition, held["namespace"], episode, method, held["fidelity"],
                  {"run_id": "study002-check"})
             for condition in protocol["conditions"] for method in protocol["arms"][condition].values()
             for episode in planned_episodes(protocol, condition)]
    started = time.perf_counter()
    records = run_tasks(tasks, args.workers, PROFILE_PATH)
    digest = outcomes_digest(records)
    summary = {"source_sha256": source_digest(), "runs": len(records),
               "failed_runs": sum(r["status"] != "ok" for r in records), "wall_s": time.perf_counter() - started,
               "workers": args.workers, "outcomes_sha256": digest,
               "recorded_rerun_outcomes_sha256": expected["rerun_outcomes_sha256"],
               "same": digest == expected["rerun_outcomes_sha256"]}
    write_json(Path(args.out), summary)
    print(summary)
    return 0 if summary["same"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
