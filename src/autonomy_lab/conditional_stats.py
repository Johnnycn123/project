"""Statistics of conditional action ranking (STUDY-002): pure functions over paired records.

Units and estimands
-------------------
The statistical unit is the episode, an independent exogenous scenario. Inside an episode, every eligible
decision opportunity falls in one cell (s, q): s is a stratum computed from the leader's legal history and
q a class of the true backlog at the decision, recorded for evaluation only. For each episode e and cell c
the design branches one opportunity drawn uniformly from the episode's N[e][c] opportunities in c, giving one
paired difference D[e][c] = J(fast) - J(precise) over the cost window.

* The natural mass of a cell, P(c) = E[N_c] / E[N], counts every eligible opportunity of the baseline runs.
* The conditional mean of a cell, mu(c) = E[sum of D over c's opportunities] / E[N_c], is estimated by the
  ratio sum_e N[e][c] D[e][c] / sum_e N[e][c]; drawing one opportunity uniformly per episode makes
  N[e][c] D[e][c] an unbiased estimate of the episode's sum over the cell.
* Intervals linearise the ratio over episodes and use Student t with one less degree of freedom than the
  episodes that reach the cell. Several opportunities of one episode never count as independent units.

Verdicts
--------
A cell needs at least ``min_units`` episodes. Its interval at the family level, Bonferroni-adjusted across
all cells judged together, says precise better (low > tau), fast better (high < -tau), practically zero
(inside (-tau, tau)), or undetermined. A stratum's ranking is confirmed to reverse only when one class is
precise better and the other fast better: both signs need data. It is excluded when the two classes cannot
show opposite rankings (same supported sign, or either practically zero), and possible otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .numeric import ordered_sum
from .stats import t_quantile

PRECISE_BETTER, FAST_BETTER, ZERO, UNDETERMINED, EMPTY = (
    "precise better", "fast better", "practically zero", "undetermined", "too few units")
CONFIRMED, POSSIBLE, EXCLUDED = "confirmed", "possible", "excluded"


class IntegrityError(ValueError):
    """Paired records do not form the planned design; no estimate is published from them."""


@dataclass(frozen=True)
class Ratio:
    """A ratio sum(y) / sum(w) over independent units, with its linearised standard error."""

    units: int          # units with positive weight
    estimate: float | None
    se: float | None

    def interval(self, level: float) -> tuple[float, float] | None:
        if self.estimate is None or self.se is None or self.units < 2:
            return None
        half = t_quantile(0.5 + level / 2, self.units - 1) * self.se
        return self.estimate - half, self.estimate + half


def ratio(pairs: Sequence[tuple[float, float]]) -> Ratio:
    """``pairs`` holds (w, y) for every unit of the sample, zero weights included."""
    total_w = ordered_sum(w for w, _ in pairs)
    reached = sum(1 for w, _ in pairs if w > 0)
    if total_w <= 0:
        return Ratio(reached, None, None)
    estimate = ordered_sum(y for _, y in pairs) / total_w
    n = len(pairs)
    if n < 2:
        return Ratio(reached, estimate, None)
    residual = ordered_sum((y - estimate * w) ** 2 for w, y in pairs)
    return Ratio(reached, estimate, math.sqrt(n / (n - 1) * residual) / total_w)


def support(units: int, min_units: int) -> str:
    """How many episodes reach a cell: none (a true empty cell), fewer than the frozen minimum, or enough."""
    return "empty" if units == 0 else ("low" if units < min_units else "ok")


def verdict(estimate: Ratio, tau: float, level: float, min_units: int) -> str:
    if estimate.units < min_units or estimate.interval(level) is None:
        return EMPTY
    low, high = estimate.interval(level)
    if low > tau:
        return PRECISE_BETTER
    if high < -tau:
        return FAST_BETTER
    if -tau < low and high < tau:
        return ZERO
    return UNDETERMINED


def pair_status(first: str, second: str) -> str:
    """Whether the two backlog classes of one history stratum show opposite expected rankings."""
    if {first, second} == {PRECISE_BETTER, FAST_BETTER}:
        return CONFIRMED
    if ZERO in (first, second) or (first == second and first in (PRECISE_BETTER, FAST_BETTER)):
        return EXCLUDED
    if {first, second} <= {PRECISE_BETTER, FAST_BETTER, ZERO}:
        return EXCLUDED
    return POSSIBLE


# --- the stratified design -------------------------------------------------------------------------


def check_pairs(plan: Iterable[tuple], branches: Mapping[tuple, float]) -> None:
    """Every planned branch must have exactly its paired difference; a missing or extra row is an error, so
    a lost pair can never shrink a cell unnoticed."""
    plan = list(plan)
    if len(set(plan)) != len(plan):
        raise IntegrityError("the plan repeats a branch")
    missing, extra = sorted(set(plan) - set(branches), key=str), sorted(set(branches) - set(plan), key=str)
    if missing or extra:
        raise IntegrityError(f"{len(missing)} planned branches are missing (first {missing[:3]}) and {len(extra)} "
                             f"are not planned (first {extra[:3]})")
    bad = [key for key in plan if not isinstance(branches[key], (int, float)) or not math.isfinite(branches[key])]
    if bad:
        raise IntegrityError(f"{len(bad)} branches have no finite paired difference, first {bad[:3]}")


def stratified(counts: Mapping[int, Mapping[tuple, int]], differences: Mapping[tuple, float],
               strata: Sequence[object], classes: Sequence[object], *, tau: float, alpha: float,
               min_units: int) -> dict:
    """Cell means, verdicts and masses from one design.

    ``counts[e][(s, q)]`` is the number of eligible opportunities of episode e in cell (s, q), every episode
    of the sample listed even with no counts. ``differences[(e, s, q)]`` is the paired difference of the one
    branched opportunity of that episode and cell. Each planned branch, one per non-empty (e, s, q), must be
    present exactly once.
    """
    episodes = sorted(counts)
    plan = [(e, s, q) for e in episodes for (s, q), n in counts[e].items() if n > 0]
    check_pairs(plan, differences)
    sums = {e: {cell: n * differences[(e, *cell)] for cell, n in counts[e].items() if n > 0} for e in episodes}
    return dict(stratified_sums(counts, sums, strata, classes, tau=tau, alpha=alpha, min_units=min_units),
                branches=len(plan))


def merge_cells(counts: Mapping[int, Mapping[tuple, int]], sums: Mapping[int, Mapping[tuple, float]],
                coarse) -> tuple[dict, dict]:
    """Counts and estimated sums of coarser cells: ``coarse`` maps a cell to the cell that contains it.

    An episode's estimated sum over a coarse cell is the sum of its finer cells' estimates, each unbiased for
    its own sum, so the merged ratio still estimates the coarse cell's mean with the episode as the unit."""
    merged_counts, merged_sums = {}, {}
    for e in counts:
        merged_counts[e], merged_sums[e] = {}, {}
        for cell, n in counts[e].items():
            if n <= 0:
                continue
            target = coarse(cell)
            merged_counts[e][target] = merged_counts[e].get(target, 0) + n
            merged_sums[e][target] = merged_sums[e].get(target, 0.0) + sums[e][cell]
    return merged_counts, merged_sums


def stratified_sums(counts: Mapping[int, Mapping[tuple, int]], sums: Mapping[int, Mapping[tuple, float]],
                    strata: Sequence[object], classes: Sequence[object], *, tau: float, alpha: float,
                    min_units: int) -> dict:
    """Cell means, verdicts and masses from each episode's opportunity counts and estimated sums of D.

    ``sums[e][(s, q)]`` estimates the sum of D over episode e's opportunities in cell (s, q); every non-empty
    cell of an episode needs one. A cell no episode reaches reads ``too few units`` with no mean and its
    support says ``empty``; one reached by fewer than ``min_units`` episodes keeps its mean and reads ``low``.
    Every estimate states its denominators: the episodes of the sample, the episodes that reach the cell, and
    the opportunities counted.
    """
    episodes = sorted(counts)
    missing = [(e, cell) for e in episodes for cell, n in counts[e].items()
               if n > 0 and not (isinstance(sums[e].get(cell), (int, float)) and math.isfinite(sums[e][cell]))]
    if missing:
        raise IntegrityError(f"{len(missing)} non-empty cells have no finite estimated sum, first {missing[:3]}")
    cells = [(s, q) for s in strata for q in classes]
    unknown = sorted({cell for e in episodes for cell, n in counts[e].items() if n > 0} - set(cells), key=str)
    if unknown:
        raise IntegrityError(f"opportunities fall in cells outside the design, first {unknown[:3]}")
    level = 1 - alpha / len(cells)
    totals = [sum(counts[e].values()) for e in episodes]
    result_cells, result_strata = {}, {}
    for s, q in cells:
        weights = [counts[e].get((s, q), 0) for e in episodes]
        estimate = ratio([(w, sums[e][(s, q)] if w else 0.0) for e, w in zip(episodes, weights)])
        mass = ratio([(n, w) for n, w in zip(totals, weights)])
        interval = estimate.interval(level)
        result_cells[(s, q)] = {"units": estimate.units, "opportunities": sum(weights),
                                "support": support(estimate.units, min_units), "mean": estimate.estimate,
                                "se": estimate.se, "low": None if interval is None else interval[0],
                                "high": None if interval is None else interval[1],
                                "verdict": verdict(estimate, tau, level, min_units),
                                "mass": mass.estimate, "mass_se": mass.se}
    for s in strata:
        first, second = (result_cells[(s, q)] for q in classes[:2])
        in_stratum = [sum(counts[e].get((s, q), 0) for q in classes) for e in episodes]
        mass = ratio([(n, w) for n, w in zip(totals, in_stratum)])
        # The pooled mean weighs each class by its natural mass; a class without opportunities adds nothing.
        present = [(result_cells[(s, q)]["mass"], result_cells[(s, q)]["mean"]) for q in classes
                   if result_cells[(s, q)]["units"] > 0 and result_cells[(s, q)]["mass"]]
        weight = ordered_sum(w for w, _ in present)
        pooled = ordered_sum(w * m for w, m in present) / weight if present and weight > 0 else None
        result_strata[s] = {"status": pair_status(first["verdict"], second["verdict"]), "mass": mass.estimate,
                            "mass_se": mass.se, "opportunities": sum(in_stratum),
                            "class_share": {q: (result_cells[(s, q)]["mass"] or 0.0) / mass.estimate
                                            if mass.estimate else None for q in classes},
                            "pooled_mean": pooled}
    summary = {status: ordered_sum(v["mass"] or 0.0 for v in result_strata.values() if v["status"] == status)
               for status in (CONFIRMED, POSSIBLE, EXCLUDED)}

    def mass_of(statuses) -> Ratio:
        members = [s for s, v in result_strata.items() if v["status"] in statuses]
        return ratio([(n, sum(counts[e].get((s, q), 0) for s in members for q in classes))
                      for e, n in zip(episodes, totals)])

    def interval95(estimate: Ratio):
        if estimate.estimate is not None and estimate.se == 0:
            return estimate.estimate, estimate.estimate
        return estimate.interval(0.95)

    # Sampling uncertainty of each status's natural mass over episodes, the statuses taken as judged.
    mass_interval = {status: interval95(mass_of({status})) for status in (CONFIRMED, POSSIBLE, EXCLUDED)}
    reachable = interval95(mass_of({CONFIRMED, POSSIBLE}))
    identifiable = (None if mass_interval[CONFIRMED] is None or reachable is None
                    else (max(0.0, mass_interval[CONFIRMED][0]), min(1.0, reachable[1])))
    # The mass whose best action is the reverse of its stratum's blind choice, in confirmed strata only.
    reversal = 0.0
    for s, entry in result_strata.items():
        if entry["status"] == CONFIRMED and entry["pooled_mean"] is not None:
            blind = PRECISE_BETTER if entry["pooled_mean"] > 0 else FAST_BETTER
            reversal += ordered_sum(result_cells[(s, q)]["mass"] or 0.0 for q in classes
                                    if result_cells[(s, q)]["verdict"] not in (blind,))
    supports = [cell["support"] for cell in result_cells.values()]
    return {"level": level, "tau": tau, "episodes": len(episodes), "opportunities": sum(totals),
            "cells": result_cells, "strata": result_strata, "mass": summary, "mass_interval": mass_interval,
            "identifiable_range": identifiable, "reversal_mass": reversal,
            "support_counts": {k: supports.count(k) for k in ("ok", "low", "empty")}}


# --- identical full histories ----------------------------------------------------------------------


def identical_history(records: Sequence[Mapping]) -> None:
    """All redraws of one decision must show the leader the same complete history: same view, same digest of
    its observation log. Anything else would compare decisions that a policy could tell apart."""
    def key(record):
        # Stored records may carry the digest of the view and history instead of the fields themselves.
        return record["identity"] if "identity" in record else (record["view"], record["history"])

    first = records[0]
    for record in records[1:]:
        if key(record) != key(first):
            raise IntegrityError(f"decision {record['decision']}: redraw {record['draw']} shows the leader another "
                                 f"history, so it is not a draw under the same full history")


def _cell(values: Sequence[float], tau: float, level: float, min_draws: int) -> dict:
    estimate = ratio([(1.0, v) for v in values]) if values else Ratio(0, None, None)
    interval = estimate.interval(level)
    return {"draws": len(values), "mean": estimate.estimate, "se": estimate.se,
            "low": None if interval is None else interval[0], "high": None if interval is None else interval[1],
            "verdict": verdict(estimate, tau, level, min_draws)}


def full_history(decisions: Mapping[object, Sequence[Mapping]], classes: Sequence[object], classify, *,
                 tau: float, alpha: float, min_draws: int) -> dict:
    """Per decision, the conditional means of D in each backlog class over redraws of the unseen world that
    keep the leader's whole history, Bonferroni across every decision and class judged together; and the
    decision's overall mean, Bonferroni across decisions.

    ``decisions[d]`` lists redraw records with ``view``, ``history``, ``backlog_us`` and ``D``. Each decision
    is one natural opportunity, so shares over decisions estimate shares of opportunities, with exact
    binomial intervals.
    """
    level = 1 - alpha / (len(classes) * max(1, len(decisions)))
    overall_level = 1 - alpha / max(1, len(decisions))
    rows = {}
    for d, records in decisions.items():
        if records:
            identical_history(records)
        # A record may belong to the fixed-size sample that estimates the class shares and the overall mean,
        # to the per-class quota sample that estimates the class means, or to both; unflagged records to both.
        shared = [r for r in records if r.get("in_share_sample", True)]
        cells = {}
        for q in classes:
            values = [r["D"] for r in records if r.get("in_class_sample", True) and classify(r["backlog_us"]) == q]
            share = sum(classify(r["backlog_us"]) == q for r in shared) / len(shared) if shared else None
            cells[q] = dict(_cell(values, tau, level, min_draws), share=share)
        overall = _cell([r["D"] for r in shared], tau, overall_level, min_draws)
        first, second = (cells[q] for q in classes[:2])
        contrast = None
        if first["draws"] >= 2 and second["draws"] >= 2:
            contrast = second["mean"] - first["mean"]
        # Evidence of opposite expected signs in the two classes, in standard errors: the larger, the more
        # likely this history is one whose ranking the hidden queue overturns.
        evidence = None
        if first["se"] and second["se"]:
            z1, z2 = first["mean"] / first["se"], second["mean"] / second["se"]
            evidence = max(min(z1, -z2), min(-z1, z2))
        rows[d] = {"draws": len(records), "share_draws": len(shared), "cells": cells, "overall": overall,
                   "status": pair_status(*(cells[q]["verdict"] for q in classes[:2])),
                   "contrast": contrast, "opposite_evidence": evidence,
                   "negative_single_draws": sum(r["D"] < 0 for r in records)}
    total = len(rows)
    counts = {status: sum(r["status"] == status for r in rows.values()) for status in (CONFIRMED, POSSIBLE, EXCLUDED)}
    verdicts = (PRECISE_BETTER, FAST_BETTER, ZERO, UNDETERMINED, EMPTY)
    overall_counts = {v: sum(r["overall"]["verdict"] == v for r in rows.values()) for v in verdicts}
    contrasts = [r["contrast"] for r in rows.values() if r["contrast"] is not None]
    pooled = ratio([(1.0, x) for x in contrasts]) if contrasts else Ratio(0, None, None)
    ranked = sorted((d for d, r in rows.items() if r["opposite_evidence"] is not None),
                    key=lambda d: -rows[d]["opposite_evidence"])
    return {"level": level, "overall_level": overall_level, "decisions": total, "counts": counts,
            "share": {k: (v / total if total else None) for k, v in counts.items()},
            "share_interval": {k: clopper_pearson(v, total) for k, v in counts.items()},
            "overall_counts": overall_counts,
            "overall_share_interval": {k: clopper_pearson(v, total) for k, v in overall_counts.items()},
            "contrast": {"decisions": len(contrasts), "mean": pooled.estimate, "se": pooled.se,
                         "interval": pooled.interval(0.95)},
            "most_likely_overturn": ranked[0] if ranked else None, "rows": rows}


def clopper_pearson(successes: int, trials: int, level: float = 0.95) -> tuple[float, float] | None:
    """Exact binomial interval by bisection on the regularised incomplete beta function."""
    from .stats import regularized_beta

    if trials == 0:
        return None
    alpha = 1 - level

    def solve(target, a, b):
        low, high = 0.0, 1.0
        for _ in range(100):
            middle = (low + high) / 2
            if regularized_beta(a, b, middle) < target:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    lower = 0.0 if successes == 0 else solve(alpha / 2, successes, trials - successes + 1)
    upper = 1.0 if successes == trials else solve(1 - alpha / 2, successes + 1, trials - successes)
    return lower, upper


# --- a hand-computable two-state benchmark -----------------------------------------------------------


@dataclass(frozen=True)
class TwoState:
    """The research plan's two-tick case: in state E a fast result makes the first tick and a precise one
    only the second; in state B both make only the second. Losses are exact fractions of the plan's units.

    D_E = (w1 + w2) Pf - (w1 P + w2 Ps) and D_B = w2 (Pf - Ps) are fast minus precise in each state; given a
    history with p = Pr(E | h), the expected difference is p D_E + (1 - p) D_B.
    """

    prior: object
    fast: object
    precise: object
    first: object = 1
    second: object = 1

    def difference(self, state: str):
        if state == "E":
            return (self.first + self.second) * self.fast - (self.first * self.prior + self.second * self.precise)
        return self.second * (self.fast - self.precise)

    def expected(self, early_probability):
        return early_probability * self.difference("E") + (1 - early_probability) * self.difference("B")

    def threshold(self):
        """The p at which the expected ranking turns, or None when both states rank alike."""
        d_e, d_b = self.difference("E"), self.difference("B")
        return None if (d_e >= 0) == (d_b >= 0) else d_b / (d_b - d_e)


def two_state_sample(case: TwoState, early: Mapping[object, float], episodes: int, per_episode: int, noise: float,
                     seed: int) -> tuple[dict, dict]:
    """Synthetic episodes for the design: each opportunity falls in a stratum (equal shares), its state is E
    with the stratum's probability, and one branch per non-empty cell sees D of its state plus noise."""
    import random

    draw = random.Random(seed)
    strata = sorted(early, key=str)
    counts, differences = {}, {}
    for e in range(episodes):
        cells = {}
        for _ in range(per_episode):
            s = strata[draw.randrange(len(strata))]
            q = "E" if draw.random() < early[s] else "B"
            cells[(s, q)] = cells.get((s, q), 0) + 1
        counts[e] = cells
        for (s, q) in cells:
            differences[(e, s, q)] = float(case.difference(q)) + draw.gauss(0.0, noise)
    return counts, differences
