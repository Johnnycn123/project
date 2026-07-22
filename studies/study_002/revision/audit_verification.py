"""Rerun, with the frozen code, the verification episodes of the policy rules STUDY-002 reused.

The frozen policy stage checked each reused rule against its source on the first verification episodes but
kept only whether every episode matched. The review asks the analysis to compare the outcomes themselves.
This script reruns those episodes with each reused rule's frozen method, exactly as the stage did (same
configuration, namespace, condition and episodes, records off), and writes their outcomes for the analysis
entry, which compares them with the source rule's committed records. The source's records are not rerun.

Run it from the root of a checkout of the freeze commit, whose package it imports, with Python 3.10 as the
stage used:

    git worktree add --detach ../project-study-002-frozen ffcde623e49915e9e79c2db6a693acd4c8a9c474
    cd ../project-study-002-frozen
    python -B <this repository>/studies/study_002/revision/audit_verification.py \
        --heldout <this repository>/studies/study_002/heldout --out <this repository>/studies/study_002/revision/audit
"""

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path

FROZEN = Path.cwd()
sys.path.insert(0, str(FROZEN / "src"))

from autonomy_lab import conditional as c  # noqa: E402  (the frozen package)
from autonomy_lab.study import PROFILE_PATH, read_json, sha256_file, source_digest, write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heldout", required=True, help="the committed held-out records of STUDY-002")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    protocol_path = FROZEN / "studies" / "study_002" / "protocol.json"
    protocol = read_json(protocol_path)
    source = source_digest()
    if source != protocol["inputs"]["source_sha256"]:
        raise SystemExit("run this from a checkout of the freeze commit: its package is not the frozen code")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    first, _ = protocol["heldout"]["policies"]["episodes"]
    episodes = list(range(first, first + protocol["heldout"]["policies"]["verify_episodes"]))
    for condition in protocol["conditions"]:
        started = time.perf_counter()
        document = read_json(Path(args.heldout) / f"{condition}_policies.json")
        common = {"config": protocol["configs"][condition], "namespace": protocol["heldout"]["namespace"],
                  "condition": condition, "record": False}
        rules = {}
        for rule, check in sorted(document["verification"].items()):
            method = protocol["policies"][condition][rule]["method"]
            tasks = [dict(common, key=e, episode=e, method=method) for e in episodes]
            runs = c.run_pool(tasks, args.workers, FROZEN / PROFILE_PATH, allow_failures=True)
            rules[rule] = {"equivalent_to": check["equivalent_to"], "recorded_passed": check["passed"],
                           "episodes": [{"episode": r["key"], "status": r["status"], "cost": r.get("cost"),
                                         "ledger": r.get("ledger"), "counts": r.get("counts"),
                                         "error": r.get("error")} for r in runs]}
            print(f"{condition} {rule}: {len(runs)} verification episodes rerun", flush=True)
        write_json(Path(args.out) / f"{condition}_policy_verification.json", {
            "purpose": "frozen-code reruns of the policy verification episodes, whose outcomes the policy stage "
                       "did not keep; the analysis compares them with the source rules' records",
            "condition": condition, "protocol_sha256": sha256_file(protocol_path), "source_sha256": source,
            "code_commit": commit, "python": platform.python_version(), "platform": platform.platform(),
            "episodes": episodes, "wall_s": time.perf_counter() - started, "rules": rules})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
