"""STUDY-004's candidate generation: a shrunk regression of forced-branch window-cost contrasts.

**Target.** A cell's deployable rule maps the leader's legal view to an action. Starting from the cell's best fixed
anchor pi0 (the base action), the forced-branch records give, at a uniformly drawn eligible decision with legal
record x, the change D in all groups' costs over the next ``WINDOW`` control ticks when the leader takes the
alternative a instead, everything else, the other leaders included, following pi0 from the same prefix and the same
exogenous streams. Write delta_a(x) = E[D | x, a]. If the decisions' effects added up, the rule
pi(x) = argmin over {base} and the alternatives of delta_a(x) (with delta_base = 0) would be one policy-improvement
step from pi0 under a truncated horizon.

**Estimate.** delta_a is modelled as mu_a + sum of the weights of the indicator tokens of x (fleet's
``linear_tokens``: the group, the quartile class of each legal history feature, the age class of the latest
broadcast where one is sent, and the delivered symbol with its products where one is delivered). Ridge regression
with an unpenalised mu_a is the posterior mean under independent normal priors N(0, sigma^2 / penalty) on the token
weights: a token seen n times gets about n / (n + penalty) of its least-squares effect, so a rarely seen history is
pulled towards the common baseline mu_a, the alternative's average contrast over all training decisions.

**Rules.** For a margin m >= 0 the rule takes the alternative of lowest estimate when that estimate is below -m and
the base action otherwise (a ``linear`` fleet policy). Larger penalties and margins give more conservative rules.

**Assumptions** that the whole-episode selection then tests: effects of switched decisions add without interaction
(``additivity_counterexample`` shows how congestion breaks this); ``WINDOW`` ticks hold most of a switch's effect;
training and deployment see the same distribution of views; other leaders respond as under pi0.

**Cost.** Fitting is O(n k^2 + p^3) per alternative for n records with k tokens each and p distinct tokens; a decision
costs O(k) per alternative.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .enumeration import Action
from .fleet import Policy, linear_tokens
from .numeric import ordered_sum, solve

HISTORY = ("smoothed_delay_us", "last_delay_us", "cpu_backlog_us", "since_grant_us", "since_ack_us")
FLAGS = ("outstanding", "data_started", "held")
INTERACTIONS = ("group", "feedback_age_us", "smoothed_delay_us", "cpu_backlog_us")


def quartile_cuts(values: Sequence) -> tuple[float, ...]:
    """Cut points at the quartiles of the present values, without repeats or a cut at the minimum."""
    present = sorted(float(v) for v in values if v is not None)
    if not present:
        return ()
    cuts: list[float] = []
    for p in (0.25, 0.5, 0.75):
        cut = present[min(int(p * len(present)), len(present) - 1)]
        if cut > present[0] and cut not in cuts:
            cuts.append(cut)
    return tuple(cuts)


def feature_spec(values_by_feature: dict, *, timing: bool, symbol: bool) -> dict:
    """The tokens a rule reads: quartile classes of the history features and, with ``timing``, of the broadcast's
    age; the flags; with ``symbol``, the delivered symbol and its products with ``INTERACTIONS``."""
    names = HISTORY + (("feedback_age_us",) if timing else ())
    cuts = tuple((name, quartile_cuts(values_by_feature[name])) for name in names)
    cuts += tuple((flag, (1.0,)) for flag in FLAGS)
    interactions = tuple(n for n in INTERACTIONS if n == "group" or n in names) if symbol else ()
    return {"history_cuts": cuts, "split": "symbol" if symbol else "", "interactions": interactions}


def row_tokens(view, spec: dict) -> tuple[str, ...]:
    return tuple(linear_tokens(view, spec["history_cuts"], spec["split"], spec["interactions"]))


def ridge(samples: Sequence[tuple[tuple[str, ...], float]], penalty: float) -> dict:
    """Least squares with an unpenalised intercept and a ridge penalty on every token weight. Identical token sets
    are pooled, their values summed in sorted order and the pools taken in sorted order, so the fit does not depend
    on the order of the records."""
    if not samples:
        raise ValueError("no training records")
    values: dict = {}
    for keys, value in samples:
        values.setdefault(keys, []).append(value)
    pooled = {keys: (len(v), ordered_sum(sorted(v)), ordered_sum(sorted(x * x for x in v)))
              for keys, v in values.items()}
    vocabulary = sorted({t for keys in pooled for t in keys})
    index = {t: i + 1 for i, t in enumerate(vocabulary)}
    size = len(vocabulary) + 1
    gram = [[0.0] * size for _ in range(size)]
    moment = [0.0] * size
    for keys, (n, total, _) in sorted(pooled.items()):
        columns = [0] + sorted(index[t] for t in keys)
        for c in columns:
            moment[c] += total
            row = gram[c]
            for d in columns:
                row[d] += n
    for c in range(1, size):
        gram[c][c] += penalty
    beta = solve(gram, moment)
    n_all = sum(n for n, _, _ in pooled.values())
    residual = ordered_sum(squares - 2 * pred * total + n * pred * pred
                           for keys, (n, total, squares) in sorted(pooled.items())
                           for pred in [beta[0] + ordered_sum(beta[index[t]] for t in keys)])
    return {"intercept": beta[0], "weights": {t: beta[index[t]] for t in vocabulary}, "penalty": penalty,
            "records": n_all, "tokens": len(vocabulary),
            "support": {t: sum(n for keys, (n, _, _) in pooled.items() if t in keys) for t in vocabulary},
            "residual_sd": math.sqrt(max(residual, 0.0) / max(n_all - 1, 1))}


def predict(fit: dict, keys: Sequence[str]) -> float:
    weights = fit["weights"]
    return fit["intercept"] + ordered_sum(weights.get(t, 0.0) for t in keys)


def fit_contrasts(rows: Sequence[dict], spec: dict, alternatives: Sequence[str], penalty: float) -> dict:
    """One ridge fit per alternative over the records ``rows`` (each with ``view``, ``alternative`` and ``D``)."""
    fits = {}
    for alternative in alternatives:
        samples = [(row_tokens(r["view"], spec), r["D"]) for r in rows if r["alternative"] == alternative]
        fits[alternative] = ridge(samples, penalty)
    return fits


def rule(base: str, fits: dict, spec: dict, margin: float) -> Policy:
    """The deployable rule: the alternative of lowest estimate when it is below -margin, else the base action."""
    weights = tuple((alternative, fit["intercept"], tuple(sorted(fit["weights"].items())))
                    for alternative, fit in fits.items())
    return Policy("linear", threshold=margin, high=Action(base), split=spec["split"],
                  history_cuts=spec["history_cuts"], interactions=spec["interactions"], weights=weights)


def additivity_counterexample() -> dict:
    """Two leaders on one channel. Each switch to the fast path alone lowers the joint window cost by one unit; both
    switches together congest the channel and raise it by one. The additive estimate predicts -2 for the joint
    switch; the truth is +1. Local improvements therefore need whole-episode validation."""
    cost = {("precise", "precise"): 10, ("fast", "precise"): 9, ("precise", "fast"): 9, ("fast", "fast"): 11}
    base = cost[("precise", "precise")]
    local = {"leader 0": cost[("fast", "precise")] - base, "leader 1": cost[("precise", "fast")] - base}
    return {"costs": {"|".join(k): v for k, v in cost.items()}, "local_contrasts": local,
            "additive_prediction": sum(local.values()), "joint_change": cost[("fast", "fast")] - base}
