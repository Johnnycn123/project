"""Paired interval estimates from independent episodes, with the Student t distribution in pure Python."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .numeric import ordered_sum


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Lentz's evaluation of the continued fraction for the incomplete beta function."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    result = d
    for m in range(1, 400):
        m2 = 2 * m
        numerator = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + numerator * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + numerator / c
        c = c if abs(c) > tiny else tiny
        result *= d * c
        numerator = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + numerator * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + numerator / c
        c = c if abs(c) > tiny else tiny
        step = d * c
        result *= step
        if abs(step - 1) < 1e-15:
            break
    return result


def regularized_beta(a: float, b: float, x: float) -> float:
    if not 0 <= x <= 1:
        raise ValueError("x must lie in [0, 1]")
    if x in (0.0, 1.0):
        return x
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(log_front) * _beta_continued_fraction(a, b, x) / a
    return 1 - math.exp(log_front) * _beta_continued_fraction(b, a, 1 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * regularized_beta(df / 2, 0.5, df / (df + t * t))
    return 1 - tail if t >= 0 else tail


def t_quantile(p: float, df: float) -> float:
    """Inverse of the Student t distribution function, by bisection."""
    if not 0 < p < 1 or df <= 0:
        raise ValueError("need 0 < p < 1 and positive degrees of freedom")
    if p < 0.5:
        return -t_quantile(1 - p, df)
    low, high = 0.0, 1.0
    while t_cdf(high, df) < p:
        high *= 2
    for _ in range(200):
        middle = (low + high) / 2
        if t_cdf(middle, df) < p:
            low = middle
        else:
            high = middle
    return (low + high) / 2


@dataclass(frozen=True)
class Interval:
    """Mean of independent values with a two-sided t interval."""

    n: int
    mean: float
    sd: float
    low: float
    high: float
    level: float

    def as_dict(self) -> dict:
        return {"n": self.n, "mean": self.mean, "sd": self.sd, "low": self.low, "high": self.high,
                "level": self.level}


def mean_interval(values: Sequence[float], level: float = 0.95) -> Interval:
    n = len(values)
    if n < 2:
        raise ValueError("an interval needs at least two values")
    mean = ordered_sum(values) / n
    sd = math.sqrt(ordered_sum((v - mean) ** 2 for v in values) / (n - 1))
    half = t_quantile(0.5 + level / 2, n - 1) * sd / math.sqrt(n)
    return Interval(n, mean, sd, mean - half, mean + half, level)


def paired(first: Sequence[float], second: Sequence[float], level: float = 0.95) -> Interval:
    """Interval for the mean of first - second over the same episodes."""
    if len(first) != len(second):
        raise ValueError("paired values need the same episodes")
    return mean_interval([a - b for a, b in zip(first, second)], level)


def episodes_for_half_width(sd: float, half_width: float, level: float = 0.95, cap: int | None = None) -> int:
    """Smallest n whose t interval half-width for this spread is within the target."""
    if half_width <= 0:
        raise ValueError("the half-width must be positive")
    n = 2
    while t_quantile(0.5 + level / 2, n - 1) * sd / math.sqrt(n) > half_width:
        n += 1
        if cap is not None and n >= cap:
            return cap
    return n
