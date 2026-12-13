"""Check that the frozen constant-message rules were also viable under paid feedback."""
import copy
import gzip
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from autonomy_lab import study3 as s3

ROOT = Path("studies/study_003")


def read(path):
    data = (ROOT / path).read_bytes()
    return json.loads(gzip.decompress(data) if path.endswith(".gz") else data)


def main():
    protocol = read("protocol.json")
    tune = read("calibration/tuning.json.gz")["cells"]
    tasks = []
    stored = {}
    main_condition = protocol["main_condition"]
    for action in ("exclusive", "progressive"):
        null, paid = action + "-null", action + "-quantized"
        method = copy.deepcopy(protocol["arms"][paid]["method"])
        method["policy"] = protocol["arms"][null]["method"]["policy"]
        assert method["policy"]["split"] == ""
        assert all(candidate["method"]["policy"] != method["policy"] for candidate in tune[paid]["candidates"])
        for stage, episodes in (("tune", range(60)), ("heldout", range(200))):
            for episode in episodes:
                tasks.append(s3._task((action, stage, episode), main_condition["config"],
                                      protocol["namespaces"][stage], main_condition["name"], episode,
                                      method, diagnose=True, keep=list(s3.RESULT_FIELDS)))
        stored[action] = read("heldout/" + null + ".json.gz")["records"]
    runs = s3.run_pool(tasks, 6, s3.PROFILES)
    for action in ("exclusive", "progressive"):
        null, paid = action + "-null", action + "-quantized"
        scores = [r["cost"] for r in runs if r["key"][:2] == (action, "tune")]
        winner = tune[null]["candidates"][tune[null]["selected"]]
        assert scores == winner["costs"]
        gain = statistics.mean(tune[paid]["candidates"][tune[paid]["selected"]]["costs"]) - statistics.mean(scores)
        print(action, "tuning costs match", len(scores), "improvement vs paid winner", gain)
        heldout = [r for r in runs if r["key"][:2] == (action, "heldout")]
        for r in heldout:
            row = stored[action][r["key"][2]]
            assert all(row[k] == r[k] for k in ("cost", "group_costs", "metrics", "counts", "ledger"))
            assert all(row["diagnostics"][k] == r["diagnostics"][k] for k in row["diagnostics"] if k != "by_symbol")
        print(action, "paid with null rule reproduces", len(heldout), "held-out null outcomes")
    print("Total runs:", len(runs))


if __name__ == "__main__":
    main()
