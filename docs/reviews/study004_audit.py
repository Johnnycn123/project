"""Independent numerical checks and post-hoc sensitivity for STUDY-004. Run from the repository root."""

import argparse
import gzip
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, "src")
from autonomy_lab import antecedent, study4, study4_family
from autonomy_lab.stats import t_quantile

ROOT = Path("studies/study_004")
OUTCOMES = ("episode", "status", "cost", "group_costs", "counts", "ledger", "metrics")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def close(x, y):
    assert abs(x - y) < 1e-11, (x, y)


def sensitivity(files):
    """Remove every episode with an index used in the smoke run, including training rows."""
    plan = read(files["antecedent_plan"])
    published = read(files["antecedent"])
    assert published["plan_sha256"] == sha(files["antecedent_plan"].read_bytes())
    for key in ("probes", "predict"):
        assert published[key + "_sha256"] == sha((ROOT / "antecedent" / (key + ".json.gz")).read_bytes())
    probes = read(ROOT / "antecedent/probes.json.gz")["conditions"]
    predict = read(ROOT / "antecedent/predict.json.gz")["conditions"]
    rule = plan["predictability"]
    for role, records in probes.items():
        assert set(map(int, records)) == set(range(400))
        unseen = [v for e, v in records.items() if int(e) >= 6]
        assert all(v["crowding"]["charged"] > 0 and v["crowding"]["crowded"] == 0 for v in unseen)
        # If 0 <= X <= 1, E[X] <= Pr(X > 0). Bonferroni over the two conditions.
        upper = 1 - (0.05 / len(probes)) ** (1 / len(unseen))
        assert upper < plan["crowding"]["margin"]
        waits = [w for v in unseen for w in v["waits_us"]]
        ratio = st.median_high(waits) / published["conditions"][role]["ratio"]["denominator_us"]
        splits = [[r for r in predict[role][part] if r["episode"] >= 6] for part in ("train", "test")]
        assert all({r["episode"] for r in rows} == set(range(6, 100)) for rows in splits)
        gain = antecedent.predictability(*splits, rule["penalty"], rule["margin"], rule["level"],
                                         rule["min_class"], rule["min_episodes"])["contrasts"]["message"]
        print(role, "unseen ratio, crowding upper, message mean/low/high", ratio, upper,
              *(gain[k] for k in ("mean", "low", "high")))


def records(protocol, label, role):
    directory = ROOT / "heldout"
    manifest = read(directory / f"{label}-manifest.json")
    entry = manifest["files"][role]
    path = directory / f"{label}-{role}.json.gz"
    assert sha(path.read_bytes()) == entry["file_sha256"]
    assert sha(gzip.decompress(path.read_bytes())) == entry["content_sha256"]
    doc = read(path)
    assert doc["role"] == role and manifest["episodes"] == [0, 200]
    ticks = 440 if label == "horizon" else None
    for obj in (manifest, doc):
        assert obj["protocol_sha256"] == sha((ROOT / "protocol.json").read_bytes())
        assert obj["run_sha256"] == protocol["inputs"]["run_sha256"]
        assert obj["label"] == label and obj["ticks"] == ticks and obj["namespace"] == "study004-heldout"
    arms = protocol["arms"]
    expected = {a for a, spec in arms.items() if spec["role"] == role}
    if ticks:
        expected &= {g[k] for g in protocol["families"].values() for k in ("a0", "b0", "M", "N")}
    assert expected == set(doc["arms"])
    for arm, runs in doc["arms"].items():
        assert digest([{k: r.get(k) for k in OUTCOMES} for r in runs]) == entry["outcomes_sha256"][arm]
        assert [r["episode"] for r in runs] == list(range(200))
        method = digest(arms[arm]["method"])
        for r in runs:
            assert r["status"] == "ok" and r["method_sha256"] == method
            m = r["metrics"]
            close(r["cost"], st.mean(r["group_costs"]))
            close(r["cost"], (m["rms_position_mm"] / 10) ** 2 + (m["rms_speed_mm_s"] / 20) ** 2
                  + (m["rms_control_mm_s2"] / 500) ** 2)
            assert sum(r["ledger"][k] for k in ("request", "grant", "data", "ack", "feedback", "idle")) == (
                (ticks or 400) - 50) * 10000
    return {a: [r["cost"] for r in rs] for a, rs in doc["arms"].items()}


def interval(values, critical):
    half = critical * st.stdev(values) / math.sqrt(len(values))
    return st.mean(values) - half, st.mean(values) + half


def replay_extreme(protocol, role, g, episode, workers):
    """Rerun the fixed silent choice and every paid competitor on this one episode."""
    names = [g["a0"], *g["B"]]
    tasks = study4_family.run_tasks({a: protocol["arms"][a] for a in names}, protocol["conditions"],
                                    protocol["heldout"]["namespace"], [episode])
    runs = study4.run_pool(tasks, workers, {"ladder": str(study4.PROFILE_PATH)})
    assert sorted(r["key"] for r in runs) == sorted([name, episode] for name in names)
    saved = read(ROOT / "heldout" / f"heldout-{role}.json.gz")["arms"]
    for run in json.loads(json.dumps(runs)):
        name, index = run["key"]
        for field in (*OUTCOMES[1:], "diagnostics"):
            assert run.get(field) == saved[name][index].get(field), (name, index, field)
    print(f"Replayed {len(runs)} runs of episode {episode}")


def contrasts(protocol, results, role, workers):
    costs = records(protocol, "heldout", role)
    extended = records(protocol, "horizon", role)
    deployed = {}
    for action in ("exclusive", "progressive"):
        key = f"{role}/{action}"
        g, r = protocol["families"][key], results["families"][key]
        s, q, n, m = (costs[g[k]] for k in ("a0", "b0", "N", "M"))
        if action == "exclusive":
            fixed = costs[g["A"][0]]
            for arm in (g["A"][0], g["b0"]):
                rule = protocol["arms"][arm]["method"]["policy"]
                assert rule["kind"] == "fixed" and rule["low"] == rule["high"] == "precise"
            assert q == n == m
            print(key, "S differs from fixed, S-fixed, fixed-Q", sum(x != y for x, y in zip(s, fixed)),
                  st.mean(s) - st.mean(fixed), st.mean(fixed) - st.mean(q))
        lower = [min(costs[a][i] for a in g["A"]) - q[i] for i in range(200)]
        upper = [s[i] - min(costs[b][i] for b in g["B"]) for i in range(200)]
        v = deployed[action] = [x - y for x, y in zip(s, q)]
        assert all(lo <= x <= hi for lo, x, hi in zip(lower, v, upper))
        for name, x, y in (("S - N", s, n), ("N - M", n, m), ("M - Q", m, q)):
            close(st.mean(x) - st.mean(y), r["decomposition"][name]["mean"])
        close(st.mean(extended[g["a0"]]) - st.mean(extended[g["b0"]]), results["horizon"][key]["V"]["mean"])
        lo, hi = interval(lower, 1.97195654425)[0], interval(upper, 1.97195654425)[1]
        close(lo, r["bounds"]["joint"]["E_L"]["lower_t"])
        close(hi, r["bounds"]["joint"]["E_U"]["upper_t"])
        c = t_quantile(1 - 0.05 / 8, 199)
        e = upper.index(max(upper))
        print(key, "bounds, four-family sensitivity, strongest episode/U/V", lo, hi,
              interval(lower, c)[0], interval(upper, c)[1], e, upper[e], v[e])
        if workers:
            replay_extreme(protocol, role, g, e, workers)
    deployed["I"] = [x - y for x, y in zip(deployed["exclusive"], deployed["progressive"])]
    for action, values in deployed.items():
        target = results["conditions"][role] if action == "I" else results["families"][f"{role}/{action}"]
        adj = target["I" if action == "I" else "V"]["adjusted"]
        close(st.mean(values), adj["mean"])
        low, high = interval(values, t_quantile(1 - 0.05 / 6, 199))
        close(low, adj["low"])
        close(high, adj["high"])


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the audit assertions are enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-workers", type=int, default=0, help="also replay the largest U in each family")
    args = parser.parse_args()
    protocol = read(ROOT / "protocol.json")
    assert study4.run_digest() == protocol["inputs"]["run_sha256"]
    files = {}
    for name, entry in protocol["inputs"]["files"].items():
        files[name] = Path(entry["path"])
        assert sha(files[name].read_bytes()) == entry["sha256"]
    selection = read(files["select"])
    assert study4_family.arm_plan(selection) == protocol["arms"]
    for role, condition in selection["conditions"].items():
        for cell in condition["cells"].values():
            candidates = cell["candidates"]
            assert len(candidates) == 20
            for x in candidates:
                assert len(x["costs"]) == 60
                close(st.mean(x["costs"]), x["mean_J"])
            close(candidates[cell["selected"]]["mean_J"], min(x["mean_J"] for x in candidates))
        contrasts(protocol, read(ROOT / "results.json"), role, args.replay_workers)
    sensitivity(files)


if __name__ == "__main__":
    main()
