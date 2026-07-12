"""How far a rerun in another environment moves STUDY-002's recorded floats, and whether it moves anything else.

For the first design-A episodes of each condition this reruns the recorded baseline and every branch with the
package of the current directory and compares them with the committed records: the decision table digest,
the airtime ledger and event counts, and the forced fast path from the same history exactly; the baseline J
and each branch's D as floats, D against the window costs it is the difference of. Run it from the root of a
checkout, with the interpreter under test:

    python -B <this repository>/studies/study_002/revision/reproduction.py --heldout <records> --out <file>

The revision's evidence runs it on the freeze commit and on the revision's code, each under Python 3.10 (the
records' environment) and Python 3.12 (whose builtin float sum is compensated).
"""

import argparse
import json
import multiprocessing
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from autonomy_lab import conditional as c  # noqa: E402  (the package under test)
from autonomy_lab import study2  # noqa: E402
from autonomy_lab.study import PROFILE_PATH, digest, read_json, source_digest, write_json  # noqa: E402


def episode(task: dict) -> dict:
    protocol, condition, record = task["protocol"], task["condition"], task["record"]
    design = protocol["design"]
    common = {"config": protocol["configs"][condition], "namespace": protocol["heldout"]["namespace"],
              "condition": condition, "episode": record["episode"], "method": protocol["baseline"]}
    base = c._run(dict(common, key="baseline"))
    warmup = protocol["configs"][condition]["warmup_ticks"]
    out = {"episode": record["episode"],
           "table": study2.table_digest(base["decisions"]) == record["decisions_sha256"],
           "ledger_counts": (base["ledger"], base["counts"]) == (record["ledger"], record["run_counts"]),
           "J": base["cost"], "J_record": record["cost"], "branches": []}
    decisions = {(d["group"], d["tick"]): d for d in base["decisions"]}
    for branch in record["branches"]:
        g, t = branch["group"], branch["tick"]
        fork = c._run(dict(common, key="fast", forced=[(g, t, "fast")], stop_tick=t + design["window"] + 1,
                           pick=[g, t]))
        precise = c.window_cost(base["stage_costs"], warmup, t, design["window"])
        fast = c.window_cost(fork["stage_costs"], warmup, t, design["window"])
        seen = fork["decisions"][0]
        out["branches"].append({"group": g, "tick": t, "D": fast - precise, "D_record": branch["D"],
                                "scale": fast + precise,
                                "forced": seen["action"] == "fast" and digest(study2.identity(seen))
                                == digest(study2.identity(decisions[(g, t)]))})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--protocol", default=None, help="the frozen protocol (default: the checkout's)")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    protocol = read_json(Path(args.protocol) if args.protocol else ROOT / "studies" / "study_002" / "protocol.json")
    started = time.perf_counter()
    tasks = []
    for condition in protocol["conditions"]:
        records = read_json(Path(args.heldout) / f"{condition}_design_a.json")["records"]
        tasks += [{"protocol": protocol, "condition": condition, "record": r} for r in records[:args.episodes]]
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, initializer=c._init, initargs=(str(ROOT / PROFILE_PATH),)) as pool:
        episodes = pool.map(episode, tasks, chunksize=1)
    branches = [b for e in episodes for b in e["branches"]]
    j_dev = [abs(e["J"] - e["J_record"]) / max(1.0, abs(e["J_record"])) for e in episodes]
    d_dev = [abs(b["D"] - b["D_record"]) / max(1.0, b["scale"]) for b in branches]
    summary = {"episodes": len(episodes), "branches": len(branches),
               "discrete_mismatches": {"decision_table": sum(not e["table"] for e in episodes),
                                       "ledger_and_counts": sum(not e["ledger_counts"] for e in episodes),
                                       "forced_fast_path": sum(not b["forced"] for b in branches)},
               "J_exact": sum(e["J"] == e["J_record"] for e in episodes),
               "D_exact": sum(b["D"] == b["D_record"] for b in branches),
               "max_relative_J_deviation": max(j_dev), "max_relative_D_deviation": max(d_dev),
               "max_absolute_D_deviation": max(abs(b["D"] - b["D_record"]) for b in branches)}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    write_json(Path(args.out), {"python": platform.python_version(), "compiler": platform.python_compiler(),
                                "platform": platform.platform(), "code_commit": commit,
                                "source_sha256": source_digest(), "wall_s": time.perf_counter() - started,
                                "summary": summary, "episodes": episodes})
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
