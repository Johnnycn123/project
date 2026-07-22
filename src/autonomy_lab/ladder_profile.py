"""STUDY-003 sensing: the ladder candidates measured on STUDY-001's frames, the working point chosen by a rule
fixed before the measurement, and the profile the closed loop replays.

The measurement re-renders the 640 frames of STUDY-001's service profile from their stored positions,
conditions and seeds; the legacy paths must reproduce the stored errors exactly, which proves the images are
the same batch. On every frame it times, with ``time.perf_counter_ns`` and the message serialisation included:

* each ladder candidate's coarse stage and then its refinement, back to back as a node would run them;
* STUDY-001's legacy fast path and its refinement, the anchor;
* the direct precise path.

Frames go in batches that hold the same number of frames of every condition bin. A batch is rendered once
and timed in several rounds; each round shuffles the order of the frames and, per frame, the order of the
jobs, with seeds derived from the plan's namespace, so drift in the machine's state spreads over every
candidate. Errors are deterministic and are checked to repeat in every round. Every timing is kept, tails
included; nothing is trimmed.

Wall-clock times are local software evidence. The closed loop charges a job the virtual service time of one
recorded (frame, round) and the errors of that same frame, so a frame's errors and its times stay paired.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from . import ladder as lad
from . import vision
from .calibration import Service, derive_seed, environment, ks_statistic
from .numeric import ordered_sum

PLAN_KIND = "study003_sensing_plan"
MEASUREMENT_KIND = "study003_sensing_measurement"
PROFILE_KIND = "ladder_profile"
SCHEMA = 1
REASONS = ("", "contrast", "edges", "no coarse result")
STAGES = ("coarse", "refine")


def read_json(path: Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_gz(path: Path) -> object:
    return json.loads(gzip.decompress(Path(path).read_bytes()).decode("utf-8"))


def canonical(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_gz(path: Path, document: object) -> str:
    """Write canonical JSON compressed; return the SHA-256 of the uncompressed text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(document)
    path.write_bytes(gzip.compress(data, mtime=0))
    return hashlib.sha256(data).hexdigest()


# --- the plan ----------------------------------------------------------------------------------------------


def check_plan(plan: dict) -> dict:
    if plan.get("kind") != PLAN_KIND or plan.get("schema_version") != SCHEMA:
        raise ValueError("expected a STUDY-003 sensing plan")
    grid = plan["grid"]
    for name in ("coarse_rows", "coarse_stride", "refine_row_stride", "refine_half_window"):
        values = grid[name]
        if not values or values != sorted(set(values)):
            raise ValueError(f"grid {name} must be increasing and distinct")
    if plan["rounds"] < 2 or plan["batch_per_bin"] < 1:
        raise ValueError("at least two rounds and one frame of every bin per batch")
    if abs(ordered_sum(plan["weights"].values())) <= 0 or min(plan["weights"].values()) < 0:
        raise ValueError("selection weights must be nonnegative with a positive sum")
    return plan


def candidates(plan: dict) -> list[lad.Ladder]:
    """Every grid point, in the plan's order: coarse rows, coarse stride, refine row stride, half window."""
    grid = plan["grid"]
    return [lad.Ladder(*values) for values in itertools.product(
        grid["coarse_rows"], grid["coarse_stride"], grid["refine_row_stride"], grid["refine_half_window"])]


# --- measurement -------------------------------------------------------------------------------------------


def measurement_frames(anchor: dict) -> list[dict]:
    """STUDY-001's frames: bin, conditions, position, prior and seed, with the stored legacy results."""
    conditions = {b["name"]: vision.Conditions(b["gain"], b["contrast"], b["blur_px"], b["noise"])
                  for b in anchor["bins"]}
    return [{"frame": r["frame"], "bin": r["bin"], "conditions": conditions[r["bin"]], "position_mm": r["position_mm"],
             "prior_mm": r["prior_mm"], "seed": r["seed"],
             "stored": {path: r[path]["error_mm"] if r[path]["ok"] else None for path in vision.PATHS}}
            for r in anchor["records"]]


def batches(frames: list[dict], bin_order: list[str], per_bin: int) -> list[list[dict]]:
    """Batches holding ``per_bin`` frames of every bin, in recording order within a bin."""
    by_bin = {name: [f for f in frames if f["bin"] == name] for name in bin_order}
    sizes = {len(v) for v in by_bin.values()}
    if len(sizes) != 1 or next(iter(sizes)) % per_bin:
        raise ValueError("every bin needs the same number of frames, a multiple of the batch share")
    count = next(iter(sizes)) // per_bin
    return [[f for name in bin_order for f in by_bin[name][b * per_bin:(b + 1) * per_bin]] for b in range(count)]


def _stage(estimate: vision.Estimate, codec, path: str, truth_mm: float) -> list:
    """A stage's deterministic result: ok, edges, reason, algorithm error and the error after transmission."""
    if not estimate.ok:
        return [0, estimate.edges, REASONS.index(estimate.reason), None, None]
    return [1, estimate.edges, 0, estimate.position_mm - truth_mm, lad.transmitted_error(codec, path, estimate, truth_mm)]


def power_status() -> dict:
    """Whether the machine runs on mains power, where the platform reports it."""
    if os.name != "nt":
        return {"ac_line": None}
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                        ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        status = Status()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return {"ac_line": None}
        return {"ac_line": {0: "offline", 1: "online"}.get(status.ACLineStatus & 0xFF, "unknown"),
                "battery_percent": status.BatteryLifePercent & 0xFF}
    except Exception:  # noqa: BLE001 - informative only
        return {"ac_line": None}


def measure(plan: dict, anchor: dict, progress=None) -> dict:
    """Run the plan's measurement on the anchor profile's frames and return the measurement document."""
    check_plan(plan)
    ladders = candidates(plan)
    uniform, legacy = lad.UniformCodec(), lad.LegacyCodec()
    frames = measurement_frames(anchor)
    bin_order = [b["name"] for b in anchor["bins"]]
    rounds, namespace = plan["rounds"], plan["namespace"]
    jobs = ["precise", "legacy"] + [l.name for l in ladders]
    by_name = {l.name: l for l in ladders}
    records = {f["frame"]: {"frame": f["frame"], "bin": f["bin"], "seed": f["seed"], "position_mm": f["position_mm"],
                            "prior_mm": f["prior_mm"], "results": None,
                            "ns": {job: [None] * rounds for job in jobs}} for f in frames}
    log, mismatches = [], []
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    origin = time.perf_counter_ns()
    clock = time.perf_counter_ns
    for b, batch in enumerate(batches(frames, bin_order, plan["batch_per_bin"])):
        rendered = {f["frame"]: vision.render(f["position_mm"], f["conditions"], f["seed"]) for f in batch}
        for r in range(rounds):
            order = list(batch)
            random.Random(derive_seed(namespace, "frames", b, r)).shuffle(order)
            round_start = clock()
            for f in order:
                image, prior, truth = rendered[f["frame"]], f["prior_mm"], f["position_mm"]
                sequence = list(jobs)
                random.Random(derive_seed(namespace, "jobs", b, r, f["frame"])).shuffle(sequence)
                results, timing = {}, records[f["frame"]]["ns"]
                for job in sequence:
                    if job == "precise":
                        t0 = clock()
                        estimate = vision.precise(image, prior)
                        if estimate.ok:
                            uniform.encode("precise", f["frame"], 0, estimate)
                        t1 = clock()
                        timing[job][r] = t1 - t0
                        results[job] = {"uniform": _stage(estimate, uniform, "precise", truth),
                                        "legacy": _stage(estimate, legacy, "precise", truth)}
                    elif job == "legacy":
                        t0 = clock()
                        first, shared = vision.fast(image, prior)
                        if first.ok:
                            legacy.encode("fast", f["frame"], 0, first)
                        t1 = clock()
                        refined = vision.refine(image, shared, prior)
                        if refined.ok:
                            legacy.encode("refine", f["frame"], 0, refined)
                        t2 = clock()
                        timing[job][r] = [t1 - t0, t2 - t1]
                        results[job] = {"coarse": _stage(first, legacy, "fast", truth),
                                        "coarse_uniform": _stage(first, uniform, "fast", truth),
                                        "refine": _stage(refined, legacy, "refine", truth)}
                    else:
                        spec = by_name[job]
                        t0 = clock()
                        first, shared = lad.coarse(image, spec, prior)
                        if first.ok:
                            uniform.encode("fast", f["frame"], 0, first)
                        t1 = clock()
                        refined = lad.refine(image, shared, spec, prior)
                        if refined.ok:
                            uniform.encode("refine", f["frame"], 0, refined)
                        t2 = clock()
                        timing[job][r] = [t1 - t0, t2 - t1]
                        results[job] = {"coarse": _stage(first, uniform, "fast", truth),
                                        "refine": _stage(refined, uniform, "refine", truth)}
                record = records[f["frame"]]
                if record["results"] is None:
                    record["results"] = results
                elif record["results"] != results:
                    mismatches.append([f["frame"], r])
            log.append({"batch": b, "round": r, "frames": len(order),
                        "start_s": (round_start - origin) / 1e9, "wall_s": (clock() - round_start) / 1e9})
        if progress:
            progress(f"batch {b + 1}: {len(batch)} frames x {rounds} rounds")
    anchor_check = []
    for f in frames:
        results = records[f["frame"]]["results"]
        measured = {"fast": results["legacy"]["coarse"][3], "refine": results["legacy"]["refine"][3],
                    "precise": results["precise"]["uniform"][3]}
        if measured != f["stored"]:
            anchor_check.append(f["frame"])
    env = environment()
    env.update(power_status(), gc_enabled=gc.isenabled(), started_utc=started_utc,
               finished_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return {"kind": MEASUREMENT_KIND, "schema_version": SCHEMA, "plan": plan, "environment": env,
            "anchor_profile_version": anchor["version"], "bins": anchor["bins"],
            "codecs": {"uniform": uniform.describe(), "legacy": legacy.describe()},
            "candidates": [l.describe() for l in ladders], "jobs": jobs, "stage_fields": ["ok", "edges", "reason",
                                                                                      "error_mm", "sent_error_mm"],
            "reasons": list(REASONS), "rounds_log": log,
            "checks": {"anchor_errors_reproduced": not anchor_check, "anchor_mismatches": anchor_check,
                       "errors_repeat_every_round": not mismatches, "round_mismatches": mismatches},
            "records": [records[f["frame"]] for f in frames]}


# --- summaries and the selection rule -------------------------------------------------------------------------


def _weighted_quantile(pairs: list[tuple[float, float]], q: float) -> float:
    """The smallest value whose cumulative weight reaches ``q`` of the total."""
    pairs = sorted(pairs)
    total = ordered_sum(w for _, w in pairs)
    running = 0.0
    for value, weight in pairs:
        running += weight
        if running >= q * total - 1e-12 * total:
            return value
    return pairs[-1][0]


def stage_rows(measurement: dict, job: str, stage: str) -> dict:
    """bin -> list of (stage result, [ns per round]) for one job's stage: a ladder's coarse or refine, the
    legacy chain's, or the direct precise path (stage 'uniform' or 'legacy' codec)."""
    out: dict = {}
    for record in measurement["records"]:
        result = record["results"][job][stage]
        times = record["ns"][job]
        if job != "precise":
            times = [t[STAGES.index(stage) if stage in STAGES else 0] for t in times]
        out.setdefault(record["bin"], []).append((result, times))
    return out


def stage_summary(rows: dict, weights: dict, gross_mm: float) -> dict:
    """Per bin and weighted over ``weights``: failures (declared or gross), RMS and mean of the non-gross
    errors after transmission and of the algorithm, and time quantiles over every (frame, round)."""
    per_bin, total_weight = {}, ordered_sum(weights.values())
    for name, items in rows.items():
        sent = [r[4] for r, _ in items if r[0] and abs(r[4]) <= gross_mm]
        algorithm = [r[3] for r, _ in items if r[0] and abs(r[4]) <= gross_mm]
        times = sorted(t / 1000 for _, ts in items for t in ts)
        q = lambda p: times[min(int(p * len(times)), len(times) - 1)]
        per_bin[name] = {
            "frames": len(items), "failures": len(items) - len(sent), "failure_share": (len(items) - len(sent)) / len(items),
            "sent_rms_mm": math.sqrt(ordered_sum(e * e for e in sent) / len(sent)) if sent else None,
            "algorithm_rms_mm": math.sqrt(ordered_sum(e * e for e in algorithm) / len(algorithm)) if algorithm else None,
            "sent_mean_mm": ordered_sum(sent) / len(sent) if sent else None,
            "time_us": {"p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": times[-1], "min": times[0]},
        }
    weighted = {"failure_share": None, "sent_rms_mm": None, "algorithm_rms_mm": None, "sent_mean_mm": None,
                "time_us": None}
    if weights:
        share = lambda key: ordered_sum(weights[n] * per_bin[n][key] for n in weights) / total_weight
        weighted["failure_share"] = share("failure_share")
        if all(per_bin[n]["sent_rms_mm"] is not None for n in weights):
            weighted["sent_rms_mm"] = math.sqrt(ordered_sum(weights[n] * per_bin[n]["sent_rms_mm"] ** 2 for n in weights)
                                                / total_weight)
            weighted["algorithm_rms_mm"] = math.sqrt(ordered_sum(weights[n] * per_bin[n]["algorithm_rms_mm"] ** 2
                                                                 for n in weights) / total_weight)
            weighted["sent_mean_mm"] = share("sent_mean_mm")
        pairs = [(t / 1000, weights[n] / (len(rows[n]) * len(rows[n][0][1]))) for n in weights for _, ts in rows[n]
                 for t in ts]
        weighted["time_us"] = {f"p{int(p * 100)}": _weighted_quantile(pairs, p) for p in (0.5, 0.9, 0.99)}
    return {"weighted": weighted, "bins": per_bin}


def chain_times(measurement: dict, job: str, weights: dict) -> dict:
    """Weighted quantiles of the end-to-end refined time: coarse plus refinement in the same (frame, round)."""
    pairs, counts = [], {}
    for record in measurement["records"]:
        if record["bin"] in weights:
            counts[record["bin"]] = counts.get(record["bin"], 0) + len(record["ns"][job])
    for record in measurement["records"]:
        if record["bin"] in weights:
            for first, second in record["ns"][job]:
                pairs.append(((first + second) / 1000, weights[record["bin"]] / counts[record["bin"]]))
    return {f"p{int(p * 100)}": _weighted_quantile(pairs, p) for p in (0.5, 0.9, 0.99)}


def summarize(measurement: dict) -> dict:
    plan = measurement["plan"]
    weights, gross = plan["weights"], vision.GROSS_ERROR_MM
    out = {"precise": stage_summary(stage_rows(measurement, "precise", "uniform"), weights, gross),
           "precise_legacy_codec": stage_summary(stage_rows(measurement, "precise", "legacy"), weights, gross),
           "legacy": {"coarse": stage_summary(stage_rows(measurement, "legacy", "coarse"), weights, gross),
                      "coarse_uniform_codec": stage_summary(stage_rows(measurement, "legacy", "coarse_uniform"),
                                                            weights, gross),
                      "refine": stage_summary(stage_rows(measurement, "legacy", "refine"), weights, gross),
                      "chain_us": chain_times(measurement, "legacy", weights)},
           "candidates": {}}
    for spec in measurement["candidates"]:
        name = spec["name"]
        out["candidates"][name] = {
            "coarse": stage_summary(stage_rows(measurement, name, "coarse"), weights, gross),
            "refine": stage_summary(stage_rows(measurement, name, "refine"), weights, gross),
            "chain_us": chain_times(measurement, name, weights)}
    out["repeatability"] = repeatability(measurement)
    return out


def repeatability(measurement: dict) -> dict:
    """Per job and stage, the largest two-sample KS distance between the time distributions of two rounds."""
    rounds = measurement["plan"]["rounds"]
    out = {}
    for job in measurement["jobs"]:
        stages = [None] if job == "precise" else [0, 1]
        for stage in stages:
            series = [[(record["ns"][job][r] if stage is None else record["ns"][job][r][stage])
                       for record in measurement["records"]] for r in range(rounds)]
            worst = max(ks_statistic(series[a], series[b]) for a in range(rounds) for b in range(a + 1, rounds))
            out[f"{job}/{'precise' if stage is None else STAGES[stage]}"] = worst
    return out


def _dominates(a: dict, b: dict, keys: list[str]) -> bool:
    return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)


def select(summary: dict, plan: dict) -> dict:
    """The plan's selection rule applied to a measurement summary.

    Feasibility, the non-dominated set and the working point follow ``plan['selection']`` exactly; every
    candidate's metrics and the reason it was or was not chosen are returned for the record.
    """
    rule = plan["selection"]
    precise = summary["precise"]["weighted"]
    legacy_coarse_p50 = summary["legacy"]["coarse"]["weighted"]["time_us"]["p50"]
    table = {}
    for name, entry in summary["candidates"].items():
        c, r = entry["coarse"]["weighted"], entry["refine"]["weighted"]
        metrics = {"coarse_failure": c["failure_share"], "coarse_rms_mm": c["sent_rms_mm"],
                   "coarse_p50_us": c["time_us"]["p50"], "refine_failure": r["failure_share"],
                   "refine_rms_mm": r["sent_rms_mm"], "refine_increment_p50_us": r["time_us"]["p50"],
                   "chain_p50_us": entry["chain_us"]["p50"]}
        missing = any(v is None for v in metrics.values())
        checks = {} if missing else {
            "coarse_failure": metrics["coarse_failure"] <= rule["max_coarse_failure"],
            "refine_failure": metrics["refine_failure"] <= precise["failure_share"] + rule["max_refine_failure_excess"],
            "refine_rms": metrics["refine_rms_mm"] <= max(rule["refine_rms_ratio"] * precise["sent_rms_mm"],
                                                          precise["sent_rms_mm"] + rule["refine_rms_slack_mm"]),
            "low_increment": metrics["refine_increment_p50_us"] <= precise["time_us"]["p50"]
            * rule["low_increment_fraction"],
            "coarse_first": metrics["coarse_p50_us"] <= precise["time_us"]["p50"] * rule["coarse_time_fraction"],
        }
        table[name] = {"metrics": metrics, "checks": checks, "feasible": not missing and all(checks.values())}
    keys = rule["pareto_keys"]
    feasible = [n for n, e in table.items() if e["feasible"]]
    front = [n for n in feasible if not any(_dominates(table[m]["metrics"], table[n]["metrics"], keys)
                                            for m in feasible if m != n)]
    cap = rule["coarse_time_cap_vs_legacy"] * legacy_coarse_p50
    eligible = [n for n in front if table[n]["metrics"]["coarse_p50_us"] <= cap]
    outcome = {"feasible": feasible, "front": sorted(front), "coarse_time_cap_us": cap, "eligible": sorted(eligible),
               "precise": {"failure_share": precise["failure_share"], "sent_rms_mm": precise["sent_rms_mm"],
                           "p50_us": precise["time_us"]["p50"]},
               "legacy_coarse_p50_us": legacy_coarse_p50, "candidates": table}
    if eligible:
        best = min(table[n]["metrics"]["coarse_rms_mm"] for n in eligible)
        tied = [n for n in eligible if table[n]["metrics"]["coarse_rms_mm"] <= best * (1 + rule["tie_fraction"])]
        order = lambda n: (table[n]["metrics"]["chain_p50_us"], table[n]["metrics"]["refine_rms_mm"], n)
        outcome.update(status="selected", tied=sorted(tied, key=order), working_point=min(tied, key=order))
    elif front:
        fallback = min(front, key=lambda n: (table[n]["metrics"]["coarse_p50_us"], n))
        outcome.update(status="no candidate within the coarse time cap", tied=[], working_point=fallback)
    else:
        def violation(name):
            m = table[name]["metrics"]
            if any(v is None for v in m.values()):
                return (math.inf, name)
            parts = [max(0.0, m["coarse_failure"] - rule["max_coarse_failure"]),
                     max(0.0, m["refine_increment_p50_us"] / (precise["time_us"]["p50"] * rule["low_increment_fraction"]) - 1),
                     max(0.0, m["coarse_p50_us"] / (precise["time_us"]["p50"] * rule["coarse_time_fraction"]) - 1)]
            return (ordered_sum(parts), name)
        outcome.update(status="not covered", tied=[], working_point=min(table, key=violation))
    return outcome


# --- the replayed profile -----------------------------------------------------------------------------------


def profile_document(measurement: dict, measurement_sha256: str, name: str) -> dict:
    """The closed-loop profile of one ladder: per (frame, round) its coarse, refinement and direct precise
    results and times, the frame's errors shared by all its rounds."""
    if name not in measurement["jobs"] or name in ("precise", "legacy"):
        raise ValueError(f"{name!r} is not a measured ladder")
    rows = []
    for record in measurement["records"]:
        results = record["results"]
        stages = {"fast": results[name]["coarse"], "refine": results[name]["refine"],
                  "precise": results["precise"]["uniform"]}
        for r in range(measurement["plan"]["rounds"]):
            times = {"fast": record["ns"][name][r][0], "refine": record["ns"][name][r][1],
                     "precise": record["ns"]["precise"][r]}
            row = {"frame": record["frame"], "round": r, "bin": record["bin"]}
            for path, stage in stages.items():
                ok, _, _, error, sent = stage
                row[path] = {"ok": bool(ok), "gross": not ok or abs(sent) > vision.GROSS_ERROR_MM,
                             "error_mm": error, "ns": times[path]}
            rows.append(row)
    body = {"kind": PROFILE_KIND, "schema_version": SCHEMA, "ladder": lad.Ladder.from_name(name).describe(),
            "codec": lad.UniformCodec().describe(), "bins": measurement["bins"],
            "measurement_sha256": measurement_sha256, "environment": measurement["environment"], "records": rows}
    body["version"] = hashlib.sha256(canonical(rows)).hexdigest()[:16]
    return body


class LadderProfile:
    """Replays the (frame, round) records of one ladder, as ``calibration.ServiceProfile`` replays STUDY-001's.

    Paths keep the fleet's names: ``fast`` is the ladder's coarse stage, ``refine`` its increment after the
    coarse stage and ``precise`` the direct path. Messages use the uniform codec; the follower's variance for a
    path is its algorithm's mean squared non-gross error plus the codec's rounding variance.
    """

    def __init__(self, document: dict) -> None:
        if document.get("kind") != PROFILE_KIND or document.get("schema_version") != SCHEMA:
            raise ValueError("expected a ladder profile document")
        self.version = document["version"]
        self.ladder = lad.Ladder.from_name(document["ladder"]["name"])
        if document["codec"] != lad.UniformCodec().describe():
            raise ValueError("the profile names another codec")
        self.codec = lad.UniformCodec()
        self.bins = {b["name"]: vision.Conditions(b["gain"], b["contrast"], b["blur_px"], b["noise"])
                     for b in document["bins"]}
        self._records: dict[str, list[dict]] = {name: [] for name in self.bins}
        for record in document["records"]:
            self._records[record["bin"]].append(record)
        if not all(self._records.values()):
            raise ValueError("every bin needs at least one record")
        self._variances: dict = {}

    def bin_for(self, conditions: vision.Conditions) -> str:
        """The bin nearest in log gain, blur and noise, by STUDY-001's rule."""
        def distance(item):
            other = item[1]
            return ((math.log(conditions.gain / other.gain)) ** 2 + ((conditions.blur_px - other.blur_px) / 4) ** 2
                    + ((conditions.noise - other.noise) / 6) ** 2)
        return min(self.bins.items(), key=distance)[0]

    def draw(self, bin_name: str, u: float) -> Service:
        records = self._records[bin_name]
        index = min(int(u * len(records)), len(records) - 1)
        record = records[index]
        paths = vision.PATHS
        return Service(index, bin_name, {p: max(1, math.ceil(record[p]["ns"] / 1000)) for p in paths},
                       {p: record[p]["ok"] for p in paths}, {p: record[p]["error_mm"] for p in paths},
                       {p: self.codec.message_bytes(p) for p in paths})

    def error_variance(self, path: str, bin_name: str | None = None, floor_mm: float = 0.01) -> float:
        key = (path, bin_name, floor_mm)
        if key not in self._variances:
            groups = [self._records[bin_name]] if bin_name is not None else list(self._records.values())
            # Errors repeat over a frame's rounds; count each frame once.
            errors = {(r["frame"]): r[path]["error_mm"] for records in groups for r in records
                      if r[path]["ok"] and not r[path]["gross"]}
            if errors:
                mse = ordered_sum(e * e for e in errors.values()) / len(errors)
                self._variances[key] = max(mse + self.codec.quantization_variance(path), floor_mm * floor_mm)
            else:
                self._variances[key] = self.error_variance(path, None, floor_mm)
        return self._variances[key]

    def bin_index(self, bin_name: str) -> int:
        return list(self.bins).index(bin_name)

    def bin_name(self, index: int) -> str:
        return list(self.bins)[index]

    def median_service_us(self, path: str) -> int:
        times = sorted(max(1, math.ceil(r[path]["ns"] / 1000)) for records in self._records.values() for r in records)
        return times[len(times) // 2]

    def estimate_frame(self, image: vision.Frame, prior_mm: float) -> dict:
        """Image fidelity: the ladder's coarse and refined results and the direct precise one on a rendered frame."""
        return lad.estimate_all(image, self.ladder, prior_mm)
