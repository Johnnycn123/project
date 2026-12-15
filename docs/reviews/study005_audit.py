"""Independent numerical checks for STUDY-005. Run from the repository root: python -B docs/reviews/study005_audit.py

Reads the committed records directly and recomputes, with the standard library only and without importing the
package: the frozen-input and record hashes, record completeness, method digests against the protocol, the primary
G with its t and episode-bootstrap bounds, the Bonferroni secondary bounds, the R = IQ = IN identities, the balanced
ablation indices, winners and held-out differences, the mechanism endpoint difference, integral and the overlap
covariance, and the commit-id map of the history rewrite. The Student t quantile is its own implementation.
"""

import gzip
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path

ROOT = Path("studies/study_005")
N_EPISODES = 283


# --- Student t from the regularized incomplete beta function --------------------------------------------------------


def _betacf(a, b, x):
    tiny, c, d = 1e-300, 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        for aa in (m * (b - m) * x / ((a - 1.0 + 2 * m) * (a + 2 * m)),
                   -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 1.0 + 2 * m))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 3e-16:
            break
    return h


def _betai(a, b, x):
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b


def t_ppf(q, df):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - 0.5 * _betai(df / 2, 0.5, df / (df + mid * mid)) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mean(xs):
    return math.fsum(xs) / len(xs)


def sd(xs):
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def interval(xs, alpha):
    m, h = mean(xs), t_ppf(1 - alpha / 2, len(xs) - 1) * sd(xs) / math.sqrt(len(xs))
    return m, m - h, m + h


def fmt(triple):
    return "{:+.5f} [{:+.5f}, {:+.5f}]".format(*triple)


# --- reading ---------------------------------------------------------------------------------------------------------


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def heldout_costs(protocol):
    manifest = read(ROOT / "heldout/heldout-manifest.json")
    protocol_sha = sha_file(ROOT / "protocol.json")
    assert manifest["protocol_sha256"] == protocol_sha and manifest["failed_runs"] == 0
    costs = {}
    for role, entry in manifest["files"].items():
        path = ROOT / "heldout" / entry["path"]
        assert sha_file(path) == entry["file_sha256"], path
        document = read(path)
        assert document["protocol_sha256"] == protocol_sha and document["role"] == role
        for arm, runs in document["arms"].items():
            spec = protocol["arms"][arm]
            assert spec["role"] == role
            assert [r["episode"] for r in runs] == list(range(N_EPISODES)), arm
            for r in runs:
                assert r["status"] == "ok" and math.isfinite(r["cost"]), (arm, r["episode"])
                assert abs(mean(r["group_costs"]) - r["cost"]) < 1e-12, (arm, r["episode"])
                assert r["method_sha256"] == digest(spec["method"]), (arm, r["episode"])
            costs[arm] = [r["cost"] for r in runs]
    assert set(costs) == set(protocol["arms"]), "every frozen arm and nothing else"
    print(f"held-out: {len(costs)} arms x {N_EPISODES} episodes, methods match the protocol, all finite")
    return costs


# --- checks ----------------------------------------------------------------------------------------------------------


def frozen_inputs(protocol):
    for name, entry in protocol["inputs"]["files"].items():
        assert sha_file(entry["path"]) == entry["sha256"], name
    print(f"frozen inputs: {len(protocol['inputs']['files'])} files match protocol.json")


def history_map(protocol):
    rewrite = read(ROOT / "history_rewrite.json")
    for c in rewrite["commits"]:
        tree = subprocess.run(["git", "rev-parse", c["new"] + "^{tree}"], capture_output=True, text=True).stdout.strip()
        assert tree == c["tree"], c["new"]
    olds = {c["old"] for c in rewrite["commits"]}
    heads = [protocol["inputs"]["source_commit"], read(ROOT / "heldout/heldout-manifest.json")["head_commit"]]
    heads += [read(ROOT / f"mechanism/{k}-manifest.json")["head_commit"]
              for k in ("curve-x4", "curve-x8", "worlds-x4", "worlds-x8")]
    assert all(h in olds for h in heads)
    print(f"history map: {len(rewrite['commits'])} new commits have the listed trees; every frozen old id is mapped")


def primary(costs):
    S, Q1 = costs["x4/S"], costs["x4/Q1"]
    print("primary, x4 (positive favours Q_p):")
    for p in ("1/8", "1/4", "1/2", "3/4"):
        Qp = costs[f"x4/Q{p}"]
        dS = [a - b for a, b in zip(S, Qp)]
        dQ = [a - b for a, b in zip(Q1, Qp)]
        for alpha, label in ((0.05 / 2, "joint 95% over 2"), (0.05 / 8, "Bonferroni over 8")):
            a, b = interval(dS, alpha), interval(dQ, alpha)
            print(f"  p={p:<3} {label:<17}: S-Q {fmt(a)}  Q1-Q {fmt(b)}  "
                  f"G {min(a[0], b[0]):+.5f} [{min(a[1], b[1]):+.5f}, {min(a[2], b[2]):+.5f}]")
    Qd = costs["x4/Q1/8"]
    dS = [a - b for a, b in zip(S, Qd)]
    dQ = [a - b for a, b in zip(Q1, Qd)]
    rng, B, n = random.Random("study005-review"), 10_000, N_EPISODES
    boot = ([], [])
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        boot[0].append(math.fsum(dS[i] for i in idx) / n)
        boot[1].append(math.fsum(dQ[i] for i in idx) / n)
    lo, hi = int(0.0125 * B), int(math.ceil(0.9875 * B)) - 1
    bS, bQ = sorted(boot[0]), sorted(boot[1])
    print(f"  bootstrap (own seed): S-Q [{bS[lo]:+.5f}, {bS[hi]:+.5f}]  Q1-Q [{bQ[lo]:+.5f}, {bQ[hi]:+.5f}]")
    wins = sum(1 for a, b in zip(dS, dQ) if a > 0 and b > 0)
    worst = sorted(dS)
    print(f"  per-episode min then mean (the wrong order): {mean([min(a, b) for a, b in zip(dS, dQ)]):+.6f}; "
          f"1/8 beats both in {wins} episodes; S-Q > 0 in {sum(x > 0 for x in dS)}/{n}")
    print(f"  S-Q without the 20 episodes least favourable to 1/8: {fmt(interval(worst[20:], 0.05 / 2))}")
    for p in ("1/8", "1/4", "1/2", "3/4", "1"):
        assert costs[f"x4/R{p}"] == costs[f"x4/IQ{p}"] == costs[f"x4/IN{p}"], p
    print("  identities R_p = IQ_p = IN_p hold for every positive budget")


def ablation(protocol, costs):
    print("balanced ablation (indices and winners recomputed from the selection records):")
    for role in ("x4", "x8"):
        select = read(ROOT / f"calibration/select-{role}.json.gz")
        for cell, entry in protocol["balance"][role]["paired"].items():
            candidates = select["cells"][cell]["candidates"]
            k = entry["per_side"]
            own = {"new": [i for i, c in enumerate(candidates) if c["kind"] == "own_new"][:k],
                   "old": [i for i, c in enumerate(candidates) if c["kind"] in ("own_regression", "own_table")][:k]}
            for side in ("new", "old"):
                indices = list(range(7)) + own[side]
                assert indices == entry["indices"][side], (role, cell, side)
                means = [(mean(candidates[i]["costs"]), i) for i in indices]
                assert min(means)[1] == entry["winners"][side], (role, cell, side)
    rows = [(r, cell, e["arms"]["new"], e["arms"]["old"]) for r in ("x4", "x8")
            for cell, e in protocol["balance"][r]["paired"].items() if e["arms"]["new"] != e["arms"]["old"]]
    for role, cell, new, old in rows:
        d = [a - b for a, b in zip(costs[new], costs[old])]
        print(f"  {role} {cell:<4} J(new) - J(old) = {fmt(interval(d, 0.05))} nominal 95%; "
              f"Bonferroni over {len(rows)}: {fmt(interval(d, 0.05 / len(rows)))[9:]}")


def mechanism():
    print("mechanism (fixed x4 Q1 winner):")
    for role, m in (("x4", 200), ("x8", 100)):
        curve = read(ROOT / f"mechanism/curve-{role}-{role}.json.gz")["arms"]
        worlds = read(ROOT / f"mechanism/worlds-{role}-{role}.json.gz")["arms"]
        plan = read(ROOT / f"mechanism/plan-{role}.json")["samples"]
        J = {a: [r["cost"] for r in runs] for a, runs in curve.items()}
        assert J["curve/normal/0"] == J["curve/mask/0"] == J["curve/constant/0"]
        end = [a - b for a, b in zip(J["curve/normal/0"], J["curve/normal/1"])]
        W = {}
        for arm, runs in worlds.items():
            assert [r["episode"] for r in runs] == [s["episode"] for s in plan]
            assert all((r["opportunity"]["group"], r["opportunity"]["tick"]) == (s["group"], s["tick"])
                       for r, s in zip(runs, plan))
            W[arm.split("/")[1]] = [r["cost"] for r in runs]
        n = plan[0]["n"]
        total = [n * (a - b) for a, b in zip(W["off"], W["on"])]
        terms = [[n * (a - b) for a, b in zip(W[x], W[y])] for x, y in (("off", "mask"), ("mask", "constant"),
                                                                        ("constant", "on"))]
        overlap = [total[i] for i, s in enumerate(plan) if s["episode"] < m]
        me, mo = mean(end), mean(overlap)
        cov = math.fsum((a - mo) * (b - me) for a, b in zip(overlap, end)) / (m - 1)
        se = math.sqrt(sd(total) ** 2 / len(total) + sd(end) ** 2 / m - 2 * cov / len(total))
        diff = mean(total) - me
        print(f"  {role}: F(0)-F(1) {fmt(interval(end, 0.05))}; integral {fmt(interval(total, 0.05))} over "
              f"{len(total)} samples; terms " + " ".join(f"{mean(t):+.5f}" for t in terms) +
              f"; integral - endpoint {diff:+.5f}, SE with overlap {se:.5f}, z {diff / se:+.2f}")


def main():
    protocol = read(ROOT / "protocol.json")
    frozen_inputs(protocol)
    history_map(protocol)
    costs = heldout_costs(protocol)
    primary(costs)
    ablation(protocol, costs)
    mechanism()


if __name__ == "__main__":
    main()
