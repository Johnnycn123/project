"""STUDY-005 pre-holdout checks and balanced supplemental comparisons. See the supplement."""
import argparse
from collections import Counter
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autonomy_lab import ladder_profile as lp
from autonomy_lab import study3 as s3
from autonomy_lab import study5 as s5
from autonomy_lab import study5_run as run
from autonomy_lab.study import digest, read_json, sha256_file, write_json

BALANCE = s5.CALIBRATION_DIR / "balanced.json"
SUPPLEMENT = Path("docs/protocols/STUDY-005-supplement.md")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def best(candidates):
    return min(candidates, key=lambda c: (c["mean_J"], c["index"]))["index"]


def matched(candidates):
    shared = [x for x in candidates if x["kind"] == "anchor" or x["kind"].startswith("shared")]
    pools = {k: [x for x in candidates if x["kind"].startswith("own_") and x["method_name"] == k]
             for k in ("new", "old")}
    k = min(map(len, pools.values()))
    require(k > 0 and len(shared) == 7, "missing ablation controls")
    sets = {name: shared + rows[:k] for name, rows in pools.items()}
    return {"per_side": k, "indices": {name: [x["index"] for x in rows] for name, rows in sets.items()},
            "winners": {name: best(rows) for name, rows in sets.items()}}


def check(selects, frequency, pilot):
    require(set(selects) == {"x4", "x8"}, "incomplete conditions")
    source = s5.run_digest()
    for role, selection in selects.items():
        path = s5.train_path(role)
        train = lp.read_gz(path)
        require(selection["train_sha256"] == sha256_file(path), "training digest")
        expected = list(s5.BUDGETS) if role == "x4" else ["0", frequency["p_dagger"], "1"]
        cond = s5.condition(role)
        for data in (train, selection):
            require(data["condition"] == cond["name"] and data["thresholds_us"] == cond["thresholds_us"]
                    and data["budgets"] == expected and set(data["cells"]) == set(s5.cells(expected)), "condition")
        require(train["budget"] == s5.BUDGET and train["runs"] == 4000 * len(train["cells"]), "training budget")
        for cell, g in train["cells"].items():
            ids = [(d["episode"], d["group"], d["tick"]) for d in g["decisions"]]
            require(Counter(i[0] for i in ids) == {e: 48 for e in range(40)}
                    and len(set(ids)) == len(ids), "training decisions")
            branches = {(*i, a) for i in ids for a in s5.ACTIONS if a != g["base"]}
            require(len(g["rows"]) == len(branches) and all(finite(r["D"]) for r in g["rows"])
                    and {(r["episode"], r["group"], r["tick"], r["alternative"]) for r in g["rows"]} == branches,
                    "training branches")
        for stage, data, n in (("train", train, 40), ("select", selection, 60)):
            require(data["role"] == role and data["run_sha256"] == source and
                    data["namespace"] == s5.NAMESPACES[stage] and data["episodes"] == list(range(n)), stage)
        require(selection["runs"] == 60 * sum(g["distinct"] for g in selection["cells"].values()), "scores")
        for cell, group in selection["cells"].items():
            rows = group["candidates"]
            count = {"x4": 41, "x8": 45}[role] if cell == "S" else s5.quota(cell)
            require(len(rows) == count and group["quota"] == s5.quota(cell), "quota")
            require(len(rows) == group["distinct"] and group["selected"] == best(rows), cell)
            for i, c in enumerate(rows):
                require(i == c["index"] and len(c["costs"]) == 60 and all(map(finite, c["costs"]))
                        and abs(statistics.mean(c["costs"]) - c["mean_J"]) < 1e-12, "selection score")
    for stage, data, n in (("frequency", frequency, 100), ("pilot", pilot, 40)):
        require(data["run_sha256"] == source and data["namespace"] == s5.NAMESPACES[stage]
                and data["episodes"] == list(range(n)), stage)
    require(frequency["select_sha256"] == sha256_file(s5.select_path("x4")), "frequency input")
    means = frequency["means"]
    require(set(means) == {"S", "Q1", *("Q" + b for b in s5.INTERMEDIATE)}
            and frequency["runs"] == 600 and all(map(finite, means.values())), "frequency runs")
    scores = {b: min(means["S"], means["Q1"]) - means["Q" + b] for b in s5.INTERMEDIATE}
    require(all(abs(x - frequency["scores"][b]["smaller"]) < 1e-12 for b, x in scores.items()), "scores")
    pd = max(scores, key=lambda b: (scores[b], -s5.p_value(b)))
    require(pd == frequency["p_dagger"] == pilot["p_dagger"], "frequency selection")
    costs = pilot["costs"]
    arms = run.arm_plan(selects, frequency)
    worlds = {"world/" + w for w in ("on", "off", "constant", "mask")}
    require(set(costs) == set(arms) | worlds and pilot["arms"] == len(arms)
            and pilot["runs"] == 40 * len(arms) + 960, "pilot arms")
    for arm, values in costs.items():
        episodes = range(10000, 10240) if arm in worlds else range(40)
        require(set(values) == set(map(str, episodes)) and all(map(finite, values.values())), "pilot costs")
    sd = [statistics.stdev([costs["x4/" + a][str(i)] - costs["x4/Q" + pd][str(i)] for i in range(40)])
          for a in ("S", "Q1")]
    require(all(math.isclose(pilot["sd"][key], v, rel_tol=1e-10)
                for key, v in zip(("S - Qdagger", "Q1 - Qdagger"), sd)), "pilot deviations")
    require(max(200, *(run.needed(v, 2) for v in sd)) == pilot["episodes_needed"], "pilot size")
    require(pilot["mechanism"]["samples_chosen"] == min(4000, max(1000, int(
        pilot["throughput_runs_per_s"] * 3600 / 4))), "mechanism size")
    return run.input_files(sorted(selects))


def additions(role, selection):
    train = lp.read_gz(s5.train_path(role))
    views = s5.views_of(train)
    original = selection["cells"]["S"]["candidates"]
    seen = {s5.signature(c["method"], views) for c in original}
    require(len(seen) == len(original), "silent duplicates")
    group = train["cells"]["S"]
    ranking = group["ranking"]
    added = []
    for start in range(1, len(ranking)):
        for length in range(1, len(ranking) - start + 1):
            if len(seen) >= 48:
                break
            actions = s5.nested(ranking[start:], length)
            policy = s3.table_policy("silent", group["base"], actions)
            method = s5.cell_method("S", policy, train["thresholds_us"])
            sig = s5.signature(method, views)
            if sig not in seen:
                added.append(dict(index=len(seen), method=method, start=start, length=length))
                seen.add(sig)
    require(len(seen) == 48, "insufficient silent candidates")
    return added


def summarize(selection, added):
    original = selection["cells"]["S"]["candidates"]
    for x in added:
        require(len(x["costs"]) == 60 and all(map(finite, x["costs"])), "silent costs")
        x["mean_J"] = s3._mean(x["costs"])
    return {"added": added, "silent48": best(original + added),
            "paired": {cell: matched(group["candidates"]) for cell, group in selection["cells"].items() if cell != "S"}}


def extend(role, selection, workers):
    added = additions(role, selection)
    cond = run.conditions_of({role: selection})[role]
    tasks = [s5.task(["S", x["index"], e], cond["config"], selection["namespace"], cond["name"], e, x["method"],
                     keep=["cost", "ledger", "counts", "diagnostics", "feedback_log"], diagnose=True, feedback_log=True)
             for x in added for e in selection["episodes"]]
    print(role, "additional silent selections", len(tasks), flush=True)
    results = s5.cached_pool(s5.RUNS_DIR / f"balance-{role}.json.gz", tasks, workers, s5.run_digest(),
                             extra=sha256_file(s5.PROFILE_PATH))
    require([x["key"] for x in results] == [x["key"] for x in tasks], "silent score keys")
    for x in added:
        x["costs"] = [r["cost"] for r in results if r["key"][1] == x["index"]]
    return summarize(selection, added)


def validate_balance(inputs, selects, balance):
    require(inputs == balance["inputs"] and set(balance["roles"]) == set(selects), "changed inputs")
    for role, selection in selects.items():
        info = balance["roles"][role]
        added = additions(role, selection)
        for x, saved in zip(added, info["added"], strict=True):
            x["costs"] = saved["costs"]
        require(digest(summarize(selection, added)) == digest(info), "invalid silent extension or ablation")


def augment(protocol, selects, balance):
    arms = protocol["arms"]
    for role, info in balance["roles"].items():
        def add(cell, index):
            for name, spec in arms.items():
                if spec["role"] == role and spec["cell"] == cell and spec["candidate"] == index:
                    return name
            rows = selects[role]["cells"][cell]["candidates"] + (info["added"] if cell == "S" else [])
            name = f"{role}/{cell}/matched-{index}"
            method = {**rows[index]["method"], "name": name}
            arms[name] = run._arm(role, "matched", s5.cell_parts(cell)[1], method, cell=cell, candidate=index)
            return name
        info["reference"] = add("S", info["silent48"])
        for cell, group in info["paired"].items():
            group["arms"] = {k: add(cell, i) for k, i in group["winners"].items()}
    protocol["inference"]["supplement"] = "S48 sensitivity with the same G procedure; matched ablations by cell"
    protocol["mechanism"]["comparison"] = ("Same episode indices overlap. Include paired covariance in integral "
                                            "minus direct SE. Five equal p bins are descriptive.")
    protocol["balance"] = balance["roles"]
    protocol["arm_order"] = sorted(arms)
    for name, path in (("balanced", BALANCE), ("supplement", SUPPLEMENT), ("design", Path(protocol["design"])),
                       ("balance_code", Path("tools/study5_budget.py"))):
        protocol["inputs"]["files"][name] = {"path": path.as_posix(), "sha256": sha256_file(path)}
    return protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "score", "freeze"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    selects = run.load_selects()
    frequency, pilot = read_json(s5.FREQUENCY_PATH), lp.read_gz(run.PILOT_PATH)
    inputs = check(selects, frequency, pilot)
    print("verified", len(inputs), "inputs", s5.run_digest(), flush=True)
    if args.action == "score":
        roles = {role: extend(role, selection, args.workers) for role, selection in selects.items()}
        write_json(BALANCE, {"inputs": inputs, "roles": roles})
    elif args.action == "freeze":
        require(not run.PROTOCOL_PATH.exists(), "refusing to replace a freeze")
        require(s3.committed(BALANCE, SUPPLEMENT, Path("tools/study5_budget.py"),
                             *(Path(x["path"]) for x in inputs.values())), "uncommitted inputs")
        balance = read_json(BALANCE)
        validate_balance(inputs, selects, balance)
        require(s3.committed(Path("docs/protocols/STUDY-005-design.md"))
                and not s3.git("status", "--porcelain", "--", "src/autonomy_lab"), "uncommitted code or design")
        protocol = augment(run.build_protocol(selects, frequency, pilot, commit=s3.git("rev-parse", "HEAD")),
                           selects, balance)
        write_json(run.PROTOCOL_PATH, protocol)
        print("frozen", len(protocol["arms"]), "arms", sha256_file(run.PROTOCOL_PATH))


if __name__ == "__main__":
    main()
