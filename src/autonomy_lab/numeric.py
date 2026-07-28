"""Floating-point arithmetic whose result must not depend on the Python version.

CPython 3.12 made the builtin ``sum`` of floats compensated (Neumaier summation), so one sum of the same
floats can differ in its last bits between Python 3.10 and 3.12 or later. The simulation and the STUDY-002
estimates add floats with ``ordered_sum``: left to right with one rounding per addition, which is what the
builtin did before 3.12, so the version no longer changes any sum.

The other float operations on those paths are IEEE-754 basic operations and square roots, correctly rounded
on every platform, and small integer powers, which CPython hands to the platform's ``pow``. The logarithm
times background arrivals that are truncated to integer microseconds and picks image bins; both outcomes are
discrete and recorded. Records made on Windows reproduce bit for bit under Linux, where they are checked in
continuous integration, but a platform's ``pow`` is not required to round like another's.

``reproduces`` is therefore the cross-environment criterion for a derived float (a cost, a paired
difference) whose discrete record (actions, events, identities) has already matched exactly: equal, or within
``REPRODUCTION_RTOL`` of the magnitudes it was computed from. The tolerance sits far above rounding effects:
the measured effect of Python 3.12's summation on recorded costs and paired differences, before
``ordered_sum``, is in the STUDY-002 revision's reproduction evidence. It sits far below every reported digit
and every practical threshold.
"""

from __future__ import annotations

from collections.abc import Iterable

REPRODUCTION_RTOL = 1e-9


def ordered_sum(values: Iterable, start=0):
    """Left-to-right sum, rounding after each addition, on every Python version; integers stay exact."""
    total = start
    for value in values:
        total = total + value
    return total


def reproduces(value: float, recorded: float, scale: float | None = None) -> bool:
    """Whether a derived float reproduces its recorded value: equal, or within ``REPRODUCTION_RTOL`` times
    ``scale`` (the magnitude of what it was computed from; by default the larger of the two values, at least
    one). A difference of the same costs needs the costs' magnitude, not its own."""
    if value == recorded:
        return True
    reference = max(abs(value), abs(recorded), 1.0) if scale is None else max(scale, 1.0)
    return abs(value - recorded) <= REPRODUCTION_RTOL * reference


def solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """The solution of a square linear system by Gaussian elimination with partial pivoting, every inner product
    summed left to right, so the result does not depend on the Python version."""
    n = len(vector)
    a = [list(row) + [vector[i]] for i, row in enumerate(matrix)]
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
        x[r] = (a[r][n] - ordered_sum(a[r][c] * x[c] for c in range(r + 1, n))) / a[r][r]
    return x
