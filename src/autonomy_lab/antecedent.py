"""STUDY-004's executable test of H2's antecedent, three parts read on fixed-action probes.

* **Time ratio** (STUDY-003's definition): the median wait from a progressive frame's first result to the start of
  its data frame, over the direct precise path's median service minus the coarse stage's, both at the
  condition's processor scale. The denominator is a fixed property of the profile; the median's 95% interval is
  a percentile bootstrap over whole episodes.
* **Queue predictability**: whether a frame decided now reaches the follower by the next control tick, predicted
  from the leader's legal history alone (H), with the arrival time of the latest broadcast (H+T), and with its
  symbol too (H+T+S). Each predictor is a ridge-penalised logistic regression on indicator tokens, fitted on
  training episodes and scored by the Brier score on separate test episodes; differences are paired by test
  episode.
* **Processor crowding**: the same frames, sample instants and drawn service times replayed through the
  leader's non-preemptive FIFO processor with and without the refinement jobs. The replay with refinement must
  reproduce the run's own schedule; the comparison counts frames whose first job starts later, that are skipped,
  or whose first result misses the next control tick only because refinements were queued.

Each part is covered, not covered or of insufficient precision by a rule fixed before the probes run; the
antecedent holds only when all three are covered.
"""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Sequence

from .numeric import ordered_sum
from .stats import paired

# --- the original time ratio --------------------------------------------------------------------------------


def upper_median(values: Sequence[float]):
    """STUDY-003's median: the element at index ``int(n / 2)`` of the sorted values."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    return ordered[min(int(0.5 * len(ordered)), len(ordered) - 1)]


def bootstrap_median(by_episode: Sequence[Sequence[float]], seed: int, resamples: int,
                     level: float = 0.95) -> dict:
    """The pooled median and a percentile interval from resampling whole episodes with replacement."""
    episodes = [list(values) for values in by_episode]
    if not episodes or not any(episodes):
        raise ValueError("no values")
    draw = random.Random(seed)
    medians = []
    for _ in range(resamples):
        pooled = []
        for _ in range(len(episodes)):
            pooled.extend(episodes[draw.randrange(len(episodes))])
        medians.append(upper_median(pooled) if pooled else math.nan)
    medians.sort()
    tail = (1 - level) / 2
    low = medians[min(int(tail * resamples), resamples - 1)]
    high = medians[min(int((1 - tail) * resamples), resamples - 1)]
    return {"median": upper_median([v for values in episodes for v in values]), "low": low, "high": high,
            "level": level, "resamples": resamples, "episodes": len(episodes),
            "values": sum(len(values) for values in episodes)}


def band_verdict(low: float, high: float, band: tuple[float, float]) -> str:
    """Covered when the interval lies inside the band, not covered when it lies outside, otherwise imprecise."""
    if band[0] <= low and high <= band[1]:
        return "covered"
    if high < band[0] or low > band[1]:
        return "not covered"
    return "insufficient precision"


def threshold_verdict(low: float, high: float, margin: float) -> str:
    """Covered when the interval lies above ``margin``, not covered when below it, otherwise imprecise."""
    if low > margin:
        return "covered"
    if high < margin:
        return "not covered"
    return "insufficient precision"


# --- queue predictability -----------------------------------------------------------------------------------

H_FEATURES = ("smoothed_delay_us", "last_delay_us", "cpu_backlog_us", "since_grant_us", "since_ack_us")
H_FLAGS = ("outstanding", "data_started", "held")
MODELS = {"H": ("history",), "H+T": ("history", "timing"), "H+T+S": ("history", "timing", "symbol")}


def quartile_cuts(values: Sequence[float]) -> list[float]:
    """Cut points at the training quartiles (STUDY-003's quantile rule), without repeats; missing values are
    not cut and take the top class."""
    present = sorted(v for v in values if v is not None)
    if not present:
        return []
    cuts = []
    for p in (0.25, 0.5, 0.75):
        cut = float(present[min(int(p * len(present)), len(present) - 1)])
        if cut not in cuts and cut > present[0]:
            cuts.append(cut)
    return cuts


def feature_class(value, cuts) -> int:
    return sum((value if value is not None else math.inf) >= cut for cut in cuts)


def learn_cuts(rows: Sequence[dict]) -> dict:
    names = H_FEATURES + ("feedback_age_us",)
    return {name: quartile_cuts([row[name] for row in rows]) for name in names}


def tokens(row: dict, cuts: dict, model: str) -> tuple[str, ...]:
    """The indicator tokens a predictor reads from one decision's legal record."""
    parts = MODELS[model]
    out = [f"g{row['group']}"]
    out += [f"{name}:{feature_class(row[name], cuts[name])}" for name in H_FEATURES]
    out += [f"{name}:{int(bool(row[name]))}" for name in H_FLAGS]
    age = f"age:{feature_class(row['feedback_age_us'], cuts['feedback_age_us'])}"
    if "timing" in parts:
        out.append(age)
    if "symbol" in parts:
        symbol = f"symbol:{'none' if row['symbol'] is None else row['symbol']}"
        out += [symbol, f"{symbol}&g{row['group']}", f"{symbol}&{age}"]
    return tuple(out)


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(vector)
    a = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-300:
            raise ArithmeticError("singular system")
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, n):
            factor = a[r][col] / a[col][col]
            if factor:
                row, top = a[r], a[col]
                for c in range(col, n + 1):
                    row[c] -= factor * top[c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (a[r][n] - sum(a[r][c] * x[c] for c in range(r + 1, n))) / a[r][r]
    return x


def _sigmoid(eta: float) -> float:
    if eta >= 0:
        return 1 / (1 + math.exp(-eta))
    z = math.exp(eta)
    return z / (1 + z)


def fit_logistic(samples: Sequence[tuple[tuple[str, ...], int]], penalty: float, *, tolerance: float = 1e-10,
                 iterations: int = 100) -> dict:
    """Ridge-penalised logistic regression on indicator tokens by Newton's method: an unpenalised intercept and
    one weight per token seen in training, all weights penalised by ``penalty`` times their square over two.
    Identical token sets are grouped, in sorted order, so the fit does not depend on the sample order."""
    grouped: dict = {}
    for keys, y in samples:
        n, s = grouped.get(keys, (0, 0))
        grouped[keys] = (n + 1, s + int(y))
    vocabulary = sorted({t for keys in grouped for t in keys})
    index = {t: i + 1 for i, t in enumerate(vocabulary)}
    rows = [([0] + sorted(index[t] for t in keys), n, s) for keys, (n, s) in sorted(grouped.items())]
    size = len(vocabulary) + 1
    beta = [0.0] * size
    for step in range(iterations):
        gradient = [0.0] * size
        hessian = [[0.0] * size for _ in range(size)]
        for columns, n, s in rows:
            p = _sigmoid(sum(beta[c] for c in columns))
            residual, weight = s - n * p, n * p * (1 - p)
            for c in columns:
                gradient[c] += residual
                row = hessian[c]
                for d in columns:
                    row[d] += weight
        for c in range(1, size):
            gradient[c] -= penalty * beta[c]
            hessian[c][c] += penalty
        hessian[0][0] += 1e-12
        delta = _solve(hessian, gradient)
        beta = [b + d for b, d in zip(beta, delta)]
        if max(abs(d) for d in delta) < tolerance:
            break
    else:
        raise ArithmeticError("the logistic fit did not converge")
    return {"intercept": beta[0], "weights": {t: beta[index[t]] for t in vocabulary}, "penalty": penalty,
            "iterations": step + 1, "samples": sum(n for _, n, _ in rows), "patterns": len(rows)}


def predict(fit: dict, keys: Sequence[str]) -> float:
    weights = fit["weights"]
    return _sigmoid(fit["intercept"] + sum(weights.get(t, 0.0) for t in keys))


def reliability(pairs: Sequence[tuple[float, int]], bins: int = 10) -> list[dict]:
    """Mean forecast and observed frequency in equal-width forecast bins."""
    table = [[0, 0.0, 0] for _ in range(bins)]
    for p, y in pairs:
        cell = table[min(int(p * bins), bins - 1)]
        cell[0] += 1
        cell[1] += p
        cell[2] += y
    return [{"bin": [i / bins, (i + 1) / bins], "n": n, "forecast": f / n if n else None,
             "observed": o / n if n else None} for i, (n, f, o) in enumerate(table)]


def predictability(train: Sequence[dict], test: Sequence[dict], penalty: float, margin: float, level: float,
                   min_class: int, min_episodes: int) -> dict:
    """Fit the three predictors on ``train`` and compare their Brier scores on ``test`` by episode."""
    cuts = learn_cuts(train)
    fits = {m: fit_logistic([(tokens(r, cuts, m), r["y"]) for r in train], penalty) for m in MODELS}
    by_episode: dict = {}
    pairs = {m: [] for m in MODELS}
    for row in test:
        y = row["y"]
        scores = by_episode.setdefault(row["episode"], {m: [] for m in MODELS} | {"y": []})
        scores["y"].append(y)
        for m in MODELS:
            p = predict(fits[m], tokens(row, cuts, m))
            scores[m].append((p - y) ** 2)
            pairs[m].append((p, y))
    episodes = sorted(by_episode)
    brier = {m: [ordered_sum(by_episode[e][m]) / len(by_episode[e][m]) for e in episodes] for m in MODELS}
    differences = {"message": ("H", "H+T+S"), "timing": ("H", "H+T"), "symbol": ("H+T", "H+T+S")}
    contrasts = {}
    for name, (worse, better) in differences.items():
        interval = paired(brier[worse], brier[better], level)
        contrasts[name] = {"minus": [worse, better], "mean": interval.mean, "low": interval.low,
                           "high": interval.high, "sd": interval.sd, "n": interval.n, "level": level}
    positives = sum(r["y"] for r in test)
    both = sum(0 < sum(by_episode[e]["y"]) < len(by_episode[e]["y"]) for e in episodes)
    support = {"test_decisions": len(test), "positive": positives, "negative": len(test) - positives,
               "episodes": len(episodes), "episodes_with_both": both, "min_class": min_class,
               "min_episodes": min_episodes,
               "met": min(positives, len(test) - positives) >= min_class and both >= min_episodes}
    message = contrasts["message"]
    verdict = (threshold_verdict(message["low"], message["high"], margin) if support["met"]
               else "insufficient precision")
    pooled = {m: ordered_sum((p - y) ** 2 for p, y in pairs[m]) / len(pairs[m]) for m in MODELS}
    base_rate = positives / len(test)
    return {"cuts": cuts, "fits": fits, "brier_pooled": pooled,
            "brier_climatology": base_rate * (1 - base_rate), "base_rate": base_rate,
            "brier_by_episode": {m: brier[m] for m in MODELS}, "episodes": episodes, "contrasts": contrasts,
            "calibration": {m: {"mean_forecast": ordered_sum(p for p, _ in pairs[m]) / len(pairs[m]),
                                "observed": base_rate, "reliability": reliability(pairs[m])} for m in MODELS},
            "support": support, "margin": margin, "verdict": verdict}


# --- processor crowding ---------------------------------------------------------------------------------------


def shadow_schedule(frames: Sequence[dict], period_us: int, refine: bool) -> list[dict]:
    """One leader's frames replayed through its FIFO processor under always progressive.

    ``frames`` are the logged decisions of one leader in sampling order. A frame is skipped when the work queued at
    its decision is at least one period; otherwise it submits the precise job (dark) or the coarse job, and the
    refinement, unless ``refine`` is off or the coarse stage fails, when the coarse job completes. At one instant a
    refinement is submitted before a decision (completion and publication precede decisions). Returns per frame
    the skip, the first job's start and end and the refinement's start and end."""
    out = [{"tick": f["tick"], "sample_us": f["sample_us"], "skipped": False, "first_start_us": None,
            "first_end_us": None, "refine_start_us": None, "refine_end_us": None} for f in frames]
    end_of_queue = 0
    events: list = [(f["sample_us"], 1, i, i) for i, f in enumerate(frames)]
    heapq.heapify(events)
    sequence = len(frames)
    while events:
        at, phase, _, i = heapq.heappop(events)
        frame, row = frames[i], out[i]
        if phase == 0:
            start = max(at, end_of_queue)
            end_of_queue = start + frame["service_us"]["refine"]
            row["refine_start_us"], row["refine_end_us"] = start, end_of_queue
            continue
        if max(0, end_of_queue - at) >= period_us:
            row["skipped"] = True
            continue
        duration = frame["service_us"]["precise" if frame["dark"] else "fast"]
        start = max(at, end_of_queue)
        end_of_queue = start + duration
        row["first_start_us"], row["first_end_us"] = start, end_of_queue
        if refine and not frame["dark"] and not frame["coarse_fails"]:
            heapq.heappush(events, (end_of_queue, 0, sequence, i))
            sequence += 1
    return out


def check_shadow(frames: Sequence[dict], shadow: Sequence[dict]) -> None:
    """The replay with refinement must reproduce the logged schedule exactly."""
    for frame, row in zip(frames, shadow):
        jobs = frame["jobs"]
        logged_skip = frame["action"] is None
        if logged_skip != row["skipped"]:
            raise AssertionError(f"tick {frame['tick']}: skip {logged_skip} logged, {row['skipped']} replayed")
        if logged_skip:
            continue
        if jobs[0]["start_us"] != row["first_start_us"]:
            raise AssertionError(f"tick {frame['tick']}: first job at {jobs[0]['start_us']}, replayed "
                                 f"{row['first_start_us']}")
        refine = [job for job in jobs if job["kind"] == "refine"]
        if (refine[0]["start_us"] if refine else None) != row["refine_start_us"]:
            raise AssertionError(f"tick {frame['tick']}: refinement start differs")


def crowding(frames: Sequence[dict], period_us: int, warmup_ticks: int) -> dict:
    """Counts over one leader's charged frames, actual (with refinement) and against the shadow without it."""
    actual = shadow_schedule(frames, period_us, True)
    check_shadow(frames, actual)
    without = shadow_schedule(frames, period_us, False)
    counts = {"charged": 0, "delayed": 0, "skipped_only_with": 0, "missed_only_with": 0, "crowded": 0,
              "delay_sum_us": 0, "waited": 0, "skipped": 0, "missed": 0, "skipped_without": 0,
              "missed_without": 0}
    for frame, a, b in zip(frames, actual, without):
        if frame["tick"] < warmup_ticks:
            continue
        counts["charged"] += 1
        control = (frame["tick"] + 1) * period_us
        missed_a = a["skipped"] or a["first_end_us"] > control
        missed_b = b["skipped"] or b["first_end_us"] > control
        counts["skipped"] += a["skipped"]
        counts["skipped_without"] += b["skipped"]
        counts["missed"] += missed_a
        counts["missed_without"] += missed_b
        if not a["skipped"]:
            counts["waited"] += a["first_start_us"] > frame["sample_us"]
        delayed = not a["skipped"] and not b["skipped"] and a["first_start_us"] > b["first_start_us"]
        skipped_only = a["skipped"] and not b["skipped"]
        counts["delayed"] += delayed
        counts["skipped_only_with"] += skipped_only
        counts["missed_only_with"] += missed_a and not missed_b
        counts["crowded"] += delayed or skipped_only
        if delayed:
            counts["delay_sum_us"] += a["first_start_us"] - b["first_start_us"]
    return counts


def combine(parts: dict) -> str:
    """H2's antecedent: covered only when every part is; not covered when any part is not."""
    verdicts = list(parts.values())
    if all(v == "covered" for v in verdicts):
        return "covered"
    if any(v == "not covered" for v in verdicts):
        return "not covered"
    return "insufficient precision"
