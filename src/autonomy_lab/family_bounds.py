"""Bounds on the best expected net value of two frozen finite families (STUDY-004).

Let A be the frozen silent family and B the frozen paid family of one condition and action set, with calibrated
winners a0 in A and b0 in B, all fixed by the calibration before the held-out episodes are drawn. For an independent
held-out episode w with costs J_r(w),

    V* = min_a E J_a - min_b E J_b
    L(w) = min_a J_a(w) - J_b0(w)
    U(w) = J_a0(w) - min_b J_b(w)

and E L <= V* <= E U. Proof: E[min_a J_a] <= min_a E J_a because min_a J_a(w) <= J_a(w) for every a and w; and
min_b E J_b <= E J_b0 because b0 is in B. Subtracting gives E L <= V*. Symmetrically min_a E J_a <= E J_a0 and
E[min_b J_b] <= min_b E J_b give V* <= E U. Expectations are over held-out episodes conditionally on the frozen
calibration (the families and the winners), which is why they must not depend on the held-out episodes.

The identities L = V0 - R_A and U = V0 + R_B, with V0 = J_a0 - J_b0 (the calibrated pair's net value) and the
per-episode regrets R_A = J_a0 - min_a J_a >= 0 and R_B = J_b0 - min_b J_b >= 0, locate the width: E(U - L) =
E R_A + E R_B. Each regret is a selection error r = E J_0 - min E J >= 0 plus a ranking-noise gap
g = min E J - E min J >= 0. The per-episode minimum is an evaluator's device: choosing a rule after seeing an
episode's outcome is not a fixed policy, and E[min_a J_a] - E[min_b J_b] is not V* (``fallacy`` shows it either
way).

A secondary, simultaneous bound uses V* = V0 - r_A + r_B with r_A = max_a E(J_a0 - J_a) >= 0 and r_B likewise:
one-sided bounds for E V0 and for every E(J_a0 - J_a) and E(J_b0 - J_b), Bonferroni over all of them, give
V0_low - max(0, max_a high_a) <= V* <= V0_high + max(0, max_b high_b).
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from fractions import Fraction

from .numeric import ordered_sum
from .stats import t_quantile


class IncompleteFamily(ValueError):
    """A rule of a family lacks a finite cost on a planned episode: the minimum over the family is undefined."""


def episode_bounds(costs: Mapping[str, Mapping], silent: Sequence[str], paid: Sequence[str], a0: str, b0: str,
                   episodes: Sequence) -> dict:
    """Per-episode L, U, the calibrated pair's V0 and the two regrets, refusing an incomplete family."""
    if a0 not in silent or b0 not in paid:
        raise ValueError("each winner must belong to its family")
    if len(set(silent)) != len(silent) or len(set(paid)) != len(paid):
        raise ValueError("a family lists each rule once")
    for rule in list(silent) + list(paid):
        series = costs.get(rule)
        if series is None:
            raise IncompleteFamily(f"rule {rule} has no costs")
        for e in episodes:
            value = series.get(e)
            if value is None or not math.isfinite(value):
                raise IncompleteFamily(f"rule {rule} lacks a finite cost on episode {e}")
    out = {"L": [], "U": [], "V0": [], "R_A": [], "R_B": [], "argmin_A": [], "argmin_B": []}
    for e in episodes:
        best_a = min(silent, key=lambda r: (costs[r][e], silent.index(r)))
        best_b = min(paid, key=lambda r: (costs[r][e], paid.index(r)))
        ja0, jb0 = costs[a0][e], costs[b0][e]
        out["L"].append(costs[best_a][e] - jb0)
        out["U"].append(ja0 - costs[best_b][e])
        out["V0"].append(ja0 - jb0)
        out["R_A"].append(ja0 - costs[best_a][e])
        out["R_B"].append(jb0 - costs[best_b][e])
        out["argmin_A"].append(best_a)
        out["argmin_B"].append(best_b)
    return out


# --- exact values on a finite outcome space ------------------------------------------------------------------------


def exact(probabilities: Sequence, silent: Mapping[str, Sequence], paid: Mapping[str, Sequence], a0: str,
          b0: str) -> dict:
    """V*, E L, E U and their parts by enumeration over a finite set of equally indexed outcomes, in exact
    arithmetic when the inputs are fractions."""
    p = [Fraction(x) for x in probabilities]
    if sum(p) != 1 or any(x < 0 for x in p):
        raise ValueError("outcome probabilities must be non-negative and sum to one")
    expect = lambda values: sum(pi * Fraction(v) for pi, v in zip(p, values))
    mean_a = {r: expect(v) for r, v in silent.items()}
    mean_b = {r: expect(v) for r, v in paid.items()}
    min_a = [min(Fraction(v[w]) for v in silent.values()) for w in range(len(p))]
    min_b = [min(Fraction(v[w]) for v in paid.values()) for w in range(len(p))]
    v_star = min(mean_a.values()) - min(mean_b.values())
    e_l = expect(min_a) - mean_b[b0]
    e_u = mean_a[a0] - expect(min_b)
    return {"V*": v_star, "E L": e_l, "E U": e_u, "V0": mean_a[a0] - mean_b[b0],
            "selection_A": mean_a[a0] - min(mean_a.values()), "selection_B": mean_b[b0] - min(mean_b.values()),
            "gap_A": min(mean_a.values()) - expect(min_a), "gap_B": min(mean_b.values()) - expect(min_b),
            "per_episode_minimum": expect(min_a) - expect(min_b), "means_A": mean_a, "means_B": mean_b}


def worked_examples() -> dict:
    """Hand-checkable cases on two equally likely episodes (costs per episode in brackets)."""
    half = [Fraction(1, 2)] * 2
    return {
        "tight": {"note": "a1 is best in every episode and B has one rule: E L = V* = E U",
                  "A": {"a1": [1, 1], "a2": [2, 3]}, "B": {"b1": [2, 2]}, "a0": "a1", "b0": "b1",
                  "values": exact(half, {"a1": [1, 1], "a2": [2, 3]}, {"b1": [2, 2]}, "a1", "b1")},
        "ranking_noise": {"note": "a1 and a2 trade places by episode: E min_a J_a = 1 < min_a E J_a = 2, so E L "
                                  "lies one unit below V* = 0 although a0 is optimal",
                          "A": {"a1": [1, 3], "a2": [3, 1]}, "B": {"b1": [2, 2]}, "a0": "a1", "b0": "b1",
                          "values": exact(half, {"a1": [1, 3], "a2": [3, 1]}, {"b1": [2, 2]}, "a1", "b1")},
        "selection_error": {"note": "a0 = a2 is not the best silent rule: E U exceeds V* by the selection error 1",
                            "A": {"a1": [1, 1], "a2": [2, 2]}, "B": {"b1": [2, 2]}, "a0": "a2", "b0": "b1",
                            "values": exact(half, {"a1": [1, 1], "a2": [2, 2]}, {"b1": [2, 2]}, "a2", "b1")},
        "fallacy": {"note": "the paid rules trade places by episode: E min_a J_a - E min_b J_b = +1, an apparent "
                            "paid advantage of 20 delta_J, while V* = 0; no fixed paid rule does better than 2",
                    "A": {"a1": [2, 2]}, "B": {"b1": [1, 3], "b2": [3, 1]}, "a0": "a1", "b0": "b1",
                    "values": exact(half, {"a1": [2, 2]}, {"b1": [1, 3], "b2": [3, 1]}, "a1", "b1")},
    }


def random_instance(seed: int, outcomes: int = 3, rules: int = 3) -> dict:
    """A random finite instance with rational costs and probabilities, for the independent enumeration."""
    draw = random.Random(seed)
    weights = [draw.randint(1, 5) for _ in range(outcomes)]
    p = [Fraction(w, sum(weights)) for w in weights]
    table = lambda prefix: {f"{prefix}{i}": [Fraction(draw.randint(0, 20), 4) for _ in range(outcomes)]
                            for i in range(draw.randint(1, rules))}
    silent, paid = table("a"), table("b")
    return {"p": p, "A": silent, "B": paid, "a0": draw.choice(sorted(silent)), "b0": draw.choice(sorted(paid))}


# --- inference from independent episodes -------------------------------------------------------------------------


def _mean_sd(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean = ordered_sum(values) / n
    return mean, math.sqrt(ordered_sum((v - mean) ** 2 for v in values) / (n - 1))


def one_sided(values: Sequence[float], alpha: float, side: str) -> float:
    """A one-sided t confidence bound for the mean at level 1 - alpha."""
    if len(values) < 2:
        raise ValueError("a bound needs at least two episodes")
    mean, sd = _mean_sd(values)
    margin = t_quantile(1 - alpha, len(values) - 1) * sd / math.sqrt(len(values))
    return mean - margin if side == "lower" else mean + margin


def bootstrap_one_sided(values: Sequence[float], alpha: float, side: str, seed: int, resamples: int) -> float:
    """A percentile bootstrap bound for the mean, resampling whole episodes."""
    draw = random.Random(seed)
    n = len(values)
    means = sorted(ordered_sum(values[draw.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    index = int(alpha * resamples) if side == "lower" else int((1 - alpha) * resamples)
    return means[min(max(index, 0), resamples - 1)]


def joint_bounds(bounds: dict, alpha: float, delta: float, *, seed: int, resamples: int) -> dict:
    """The primary reading: a lower bound for E L and an upper bound for E U, each one-sided at alpha/2 so that both
    hold together with probability at least 1 - alpha. A t bound and an episode bootstrap bound must agree on the
    reading; otherwise it is undecided because of the tails."""
    half = alpha / 2
    lower_t, upper_t = one_sided(bounds["L"], half, "lower"), one_sided(bounds["U"], half, "upper")
    lower_b = bootstrap_one_sided(bounds["L"], half, "lower", seed, resamples)
    upper_b = bootstrap_one_sided(bounds["U"], half, "upper", seed + 1, resamples)

    def reading(lower: float, upper: float) -> str:
        if lower > delta:
            return "supported"
        if upper < delta:
            return "excluded"
        return "undecided"

    t_reading, b_reading = reading(lower_t, upper_t), reading(lower_b, upper_b)
    mean_l, sd_l = _mean_sd(bounds["L"])
    mean_u, sd_u = _mean_sd(bounds["U"])
    return {"alpha": alpha, "delta": delta, "n": len(bounds["L"]),
            "E_L": {"mean": mean_l, "sd": sd_l, "lower_t": lower_t, "lower_bootstrap": lower_b},
            "E_U": {"mean": mean_u, "sd": sd_u, "upper_t": upper_t, "upper_bootstrap": upper_b},
            "reading_t": t_reading, "reading_bootstrap": b_reading,
            "reading": t_reading if t_reading == b_reading else "undecided (tails)"}


def width_sources(costs: Mapping[str, Mapping], family: Sequence[str], winner: str, episodes: Sequence) -> dict:
    """E R = r + g for one family: the plug-in selection error max_r mean(J_winner - J_r) >= 0 and the remainder,
    the ranking-noise gap between the best mean and the mean per-episode minimum."""
    regrets = [costs[winner][e] - min(costs[r][e] for r in family) for e in episodes]
    gains = {r: ordered_sum(costs[winner][e] - costs[r][e] for e in episodes) / len(episodes) for r in family}
    selection = max(0.0, max(gains.values()))
    mean_regret = ordered_sum(regrets) / len(regrets)
    best = max(gains, key=lambda r: (gains[r], -list(family).index(r)))
    return {"mean_regret": mean_regret, "selection": selection, "ranking_noise": mean_regret - selection,
            "best_mean_rule": best, "gains": gains}


def simultaneous(costs: Mapping[str, Mapping], silent: Sequence[str], paid: Sequence[str], a0: str, b0: str,
                 episodes: Sequence, alpha: float) -> dict:
    """The secondary bound from paired differences, Bonferroni over every one-sided statement it uses."""
    statements = 2 + (len(silent) - 1) + (len(paid) - 1)
    level = alpha / statements
    v0 = [costs[a0][e] - costs[b0][e] for e in episodes]
    high_a = max([0.0] + [one_sided([costs[a0][e] - costs[r][e] for e in episodes], level, "upper")
                          for r in silent if r != a0])
    high_b = max([0.0] + [one_sided([costs[b0][e] - costs[r][e] for e in episodes], level, "upper")
                          for r in paid if r != b0])
    lower = one_sided(v0, level, "lower") - high_a
    upper = one_sided(v0, level, "upper") + high_b
    return {"alpha": alpha, "statements": statements, "lower": lower, "upper": upper,
            "selection_A_upper": high_a, "selection_B_upper": high_b}
