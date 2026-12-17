"""The marginal value of sending one more feedback message under a fixed rule (decision 0007), exactly.

Let Z = (Z_1, ..., Z_n) be independent Bernoulli(p) switches of the sending opportunities and g(z) the expected
cost of a fixed rule given the switches, the exogenous scenario independent of Z. Then F(p) = sum_z P_p(z) g(z) is
multilinear in the switch probabilities, and differentiating term by term gives

    -F'(p) = sum_i E[ g(Z with Z_i = 0) - g(Z with Z_i = 1) ] = sum_i E[J_i^0 - J_i^1],

the other switches drawn at p. For I uniform on the n opportunities, n (J_I^0 - J_I^1) is unbiased for -F'(p); with
p drawn uniformly on (0, 1) as well, it is unbiased for the integral F(0) - F(1).

``ToyModel`` is a finite example with two opportunities that interact twice: two broadcasts congest the channel
(occupancy), and a fresh second message makes the first one's content redundant (staleness). Its worlds per
opportunity are off, on, masked (sent and charged, not delivered) and constant (delivered as 0), so the three-term
decomposition J^0 - J^1 = (J^0 - J^b) + (J^b - J^c) + (J^c - J^1) of decision 0007 can be checked opportunity by
opportunity. Everything is exact in rational arithmetic.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction

WORLDS = ("off", "on", "mask", "constant")


@dataclass(frozen=True)
class ToyModel:
    """One leader, two decision epochs, a broadcast opportunity before each.

    The hidden queue state of epoch t is E (early grant, the fast path wins) or B (late grant, the precise path wins);
    X_1 is E with probability 1/2 and X_2 = X_1 with probability ``persist``. A delivered real message carries the
    state of its epoch; a constant message reads as E. The fixed rule takes the fast path when its latest message
    says E and the precise path otherwise, also with no message. A wrong action costs ``loss_E`` (precise in E) or
    ``loss_B`` (fast in B). A sent broadcast adds ``airtime`` to its epoch's cost, and two sent broadcasts add
    ``congestion`` to the second epoch."""

    loss_E: Fraction = Fraction(1)
    loss_B: Fraction = Fraction(2)
    persist: Fraction = Fraction(3, 4)
    airtime: Fraction = Fraction(1, 5)
    congestion: Fraction = Fraction(1, 2)

    def cost(self, worlds: tuple[str, str]) -> Fraction:
        total = Fraction(0)
        for x1, x2 in itertools.product("EB", repeat=2):
            weight = Fraction(1, 2) * (self.persist if x1 == x2 else 1 - self.persist)
            latest = None
            epoch_cost = Fraction(0)
            for epoch, (world, state) in enumerate(zip(worlds, (x1, x2))):
                if world == "on":
                    latest = state
                elif world == "constant":
                    latest = "E"
                action = "fast" if latest == "E" else "precise"
                wrong = (action == "precise" and state == "E") * self.loss_E + (action == "fast" and state == "B") * self.loss_B
                sent = world != "off"
                epoch_cost += wrong + sent * self.airtime
                if epoch == 1 and sent and worlds[0] != "off":
                    epoch_cost += self.congestion
            total += weight * epoch_cost
        return total

    def g(self, switches: tuple[int, ...]) -> Fraction:
        return self.cost(tuple("on" if z else "off" for z in switches))


def probability(z: tuple[int, ...], p: Fraction) -> Fraction:
    out = Fraction(1)
    for zi in z:
        out *= p if zi else 1 - p
    return out


def expected(g, n: int, p: Fraction) -> Fraction:
    """F(p) by enumerating every switch combination."""
    return sum((probability(z, p) * g(z) for z in itertools.product((0, 1), repeat=n)), Fraction(0))


def polynomial(g, n: int) -> list[Fraction]:
    """F as a polynomial in p, coefficients from degree 0 up, by expanding p^k (1-p)^(n-k)."""
    coefficients = [Fraction(0)] * (n + 1)
    for z in itertools.product((0, 1), repeat=n):
        k = sum(z)
        # p^k (1 - p)^(n - k) = sum_j C(n-k, j) (-1)^j p^(k + j)
        for j in range(n - k + 1):
            coefficients[k + j] += g(z) * _choose(n - k, j) * (-1) ** j
    return coefficients


def _choose(n: int, k: int) -> int:
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out


def evaluate(coefficients: list[Fraction], p: Fraction) -> Fraction:
    return sum((c * p ** k for k, c in enumerate(coefficients)), Fraction(0))


def derivative(coefficients: list[Fraction]) -> list[Fraction]:
    return [k * c for k, c in enumerate(coefficients)][1:]


def integral(coefficients: list[Fraction]) -> Fraction:
    """The integral over [0, 1]."""
    return sum((c / (k + 1) for k, c in enumerate(coefficients)), Fraction(0))


def marginal_terms(model_cost, n: int, p: Fraction) -> list[dict]:
    """E[J_i^w] for each opportunity i and world w, the other switches drawn at p; and the three terms."""
    out = []
    for i in range(n):
        means = {}
        for world in WORLDS:
            total = Fraction(0)
            for z in itertools.product((0, 1), repeat=n - 1):
                worlds = tuple("on" if zi else "off" for zi in z)
                worlds = worlds[:i] + (world,) + worlds[i:]
                total += probability(z, p) * model_cost(worlds)
            means[world] = total
        out.append({"opportunity": i, "means": means, "J0 - J1": means["off"] - means["on"],
                    "occupancy": means["off"] - means["mask"], "refresh": means["mask"] - means["constant"],
                    "content": means["constant"] - means["on"]})
    return out


def unbiased_estimate(model_cost, n: int, p: Fraction) -> Fraction:
    """E over the uniform opportunity I and the other switches of n (J_I^0 - J_I^1)."""
    return sum((Fraction(n, n) * term["J0 - J1"] for term in marginal_terms(model_cost, n, p)), Fraction(0))


def local_sum_at_zero(model_cost, n: int) -> Fraction:
    """The tempting shortcut: add up each opportunity's effect when every other one is closed."""
    closed = tuple("off" for _ in range(n))
    total = Fraction(0)
    for i in range(n):
        alone = closed[:i] + ("on",) + closed[i + 1:]
        total += model_cost(closed) - model_cost(alone)
    return total


def report(model: ToyModel | None = None) -> dict:
    """Every exact quantity of the worked example, as strings of fractions."""
    model = model or ToyModel()
    n = 2
    coefficients = polynomial(model.g, n)
    grid = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    out = {"model": {k: str(v) for k, v in model.__dict__.items()},
           "F": {str(p): str(expected(model.g, n, p)) for p in grid},
           "polynomial": [str(c) for c in coefficients],
           "minus_derivative": {}, "terms": {}}
    slope = derivative(coefficients)
    for p in grid:
        terms = marginal_terms(model.cost, n, p)
        out["minus_derivative"][str(p)] = {"polynomial": str(-evaluate(slope, p)),
                                            "sum of E[J0 - J1]": str(sum((t["J0 - J1"] for t in terms), Fraction(0)))}
        out["terms"][str(p)] = [{k: str(v) for k, v in t.items() if k != "means"} for t in terms]
    out["F(0) - F(1)"] = str(expected(model.g, n, Fraction(0)) - expected(model.g, n, Fraction(1)))
    out["integral of -F'"] = str(-integral(slope))
    out["local sum at p = 0"] = str(local_sum_at_zero(model.cost, n))
    return out
