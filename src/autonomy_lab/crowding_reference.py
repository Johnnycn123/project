"""Decision 0010's two-tick bound with processor crowding, checked by exhaustive enumeration in exact arithmetic.

Two queue states: E (the early grant, probability ``p``) lets the coarse result catch the first control tick; B (the late
grant) lets only the second. Three actions on one frame: fast, precise, and progressive (the coarse result first, the
refinement queued after it). Decision 0002's delivery losses hold: progressive delivers like fast in E and like precise in
B. Processor crowding comes from an explicit schedule: the frame occupies the processor according to its action; a
second frame sampled at ``next_sample`` submits a fast job of length ``next_job``; if that job ends after
``next_deadline`` the second frame pays ``late_loss``. The refinement's length takes each listed value with equal
probability. A non-cancellable refinement runs to its end; a cancellable one stops when its frame goes on the air (the
early grant in E; in B the refined result is ready before the late grant, so nothing is cancelled).

The enumeration scores every policy without information (one action) and with free complete queue information (one
action per state); the value of the information is the difference of the best expected losses. Nothing here reads a
simulation.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product

STATES = ("E", "B")
ACTIONS = ("fast", "precise", "progressive")


def delivery_losses(prior, fast_var, fine_var, w1, w2) -> dict:
    """Decision 0002's two-tick losses: the follower holds the prior until a result arrives."""
    return {("E", "fast"): (w1 + w2) * fast_var, ("E", "precise"): w1 * prior + w2 * fine_var,
            ("E", "progressive"): (w1 + w2) * fast_var,
            ("B", "fast"): w1 * prior + w2 * fast_var, ("B", "precise"): w1 * prior + w2 * fine_var,
            ("B", "progressive"): w1 * prior + w2 * fine_var}


def occupancy_end(action: str, state: str, refine, schedule: dict, cancellable: bool):
    """When the frame's own work leaves the processor."""
    coarse = schedule["coarse"]
    if action == "fast":
        return coarse
    if action == "precise":
        return schedule["precise"]
    end = coarse + refine
    if cancellable and state == "E":
        grant = schedule["early_grant"]
        if not coarse <= grant:
            raise ValueError("in E the coarse result must be ready by the early grant")
        end = min(end, grant)
    return end


def crowding_losses(schedule: dict, cancellable: bool) -> dict:
    """The second frame's expected loss for each state and action, over the equally likely refinement lengths."""
    out = {}
    refines = schedule["refine"]
    for state, action in product(STATES, ACTIONS):
        total = Fraction(0)
        for refine in refines:
            start = max(schedule["next_sample"], occupancy_end(action, state, refine, schedule, cancellable))
            total += schedule["late_loss"] if start + schedule["next_job"] > schedule["next_deadline"] else 0
        out[(state, action)] = total / len(refines)
    return out


def enumerate_value(losses: dict, p) -> dict:
    """Best expected loss without and with free complete queue information, by listing every policy."""
    weights = {"E": p, "B": 1 - p}
    blind = {a: sum(weights[s] * losses[(s, a)] for s in STATES) for a in ACTIONS}
    informed = {policy: sum(weights[s] * losses[(s, a)] for s, a in zip(STATES, policy))
                for policy in product(ACTIONS, repeat=len(STATES))}
    best_blind = min(blind.values())
    best_informed = min(informed.values())
    return {"blind": blind, "informed": {"/".join(k): v for k, v in informed.items()}, "best_blind": best_blind,
            "best_informed": best_informed, "value": best_blind - best_informed}


def bound(crowding: dict, p) -> Fraction:
    """Decision 0010: p K + (1 - p) max(0, C(progressive) - C(precise)) with K = C(progressive) - C(fast), for
    state-independent crowding losses."""
    c = {a: crowding[("E", a)] for a in ACTIONS}
    if any(crowding[("B", a)] != c[a] for a in ACTIONS):
        raise ValueError("the bound needs crowding losses that do not depend on the queue state")
    k = c["progressive"] - c["fast"]
    return p * k + (1 - p) * max(Fraction(0), c["progressive"] - c["precise"])


def identity(delivery: dict, k, p) -> Fraction:
    """Decision 0002's identity when only the refinement crowds: min(p d_E, (1 - p) d_B, k)."""
    d_e = delivery[("E", "precise")] - delivery[("E", "fast")]
    d_b = delivery[("B", "fast")] - delivery[("B", "precise")]
    return min(p * max(d_e, Fraction(0)), (1 - p) * d_b, k)


def example(schedule: dict, cancellable: bool, *, prior=Fraction(1), fast_var=Fraction(1, 2), fine_var=Fraction(1, 4),
            w1=Fraction(1), w2=Fraction(1), p=Fraction(1, 2)) -> dict:
    """One worked case: the losses, the enumerated value and, where they apply, the bound and the identity."""
    delivery = delivery_losses(prior, fast_var, fine_var, w1, w2)
    crowding = crowding_losses(schedule, cancellable)
    losses = {key: delivery[key] + crowding[key] for key in delivery}
    result = enumerate_value(losses, p)
    independent = all(crowding[("E", a)] == crowding[("B", a)] for a in ACTIONS)
    out = {"cancellable": cancellable, "p": p, "schedule": schedule, "delivery": delivery, "crowding": crowding,
           "losses": losses, **result, "state_independent": independent}
    if independent:
        out["bound"] = bound(crowding, p)
        only_refinement = crowding[("E", "fast")] == 0 and crowding[("E", "precise")] == 0
        if only_refinement:
            out["identity"] = identity(delivery, crowding[("E", "progressive")], p)
    else:
        k = {s: crowding[(s, "progressive")] - crowding[(s, "fast")] for s in STATES}
        out["k_by_state"] = k
        # Decision 0010's single-k identity fails with either state's k; decision 0002's identity with the two
        # state-dependent extras still holds when the single paths do not crowd.
        out["identity_with_each_state_k"] = {s: identity(delivery, k[s], p) for s in STATES}
        if all(crowding[(s, a)] == 0 for s in STATES for a in ("fast", "precise")):
            out["identity_0002"] = identity(delivery, p * k["E"] + (1 - p) * k["B"], p)
    return out


BASE_SCHEDULE = {"coarse": 1, "precise": 8, "refine": (6, 10), "early_grant": 3, "next_sample": 10, "next_job": 1,
                 "next_deadline": 11, "late_loss": Fraction(1, 10)}
CASES = {
    # Only the refinement can push the second frame past its deadline.
    "non-cancellable": (BASE_SCHEDULE, False),
    # The same refinement stopped at the early grant: in E it no longer crowds.
    "cancellable": (BASE_SCHEDULE, True),
    # A slow processor: the direct precise path crowds more than the refinement does.
    "slow precise": ({**BASE_SCHEDULE, "precise": 16}, False),
}


def _plain(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {("|".join(k) if isinstance(k, tuple) else k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def worked_examples() -> dict:
    return {"purpose": "decision 0010's bound checked by enumeration on schedules that make the crowding explicit",
            "cases": {name: _plain(example(schedule, cancellable)) for name, (schedule, cancellable) in CASES.items()}}
