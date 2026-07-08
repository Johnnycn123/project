"""Virtual ground-stripe images and the three progress estimators measured on the same frame.

The floor carries dark and light stripes of period ``PERIOD_MM``; the first half of every period is
dark. A downward camera images ``WIDTH`` by ``HEIGHT`` pixels of ``PIXEL_MM`` around the vehicle.
Each pixel integrates the reflectance over its footprint widened by the blur, so the noiseless image
is exact; noise drawn from a fixed table by ``random.random`` and 8-bit rounding follow. Only
arithmetic and the guaranteed-stable ``random.random`` are used, so an image is rebuilt bit for bit
from its position, conditions and seed on any platform and Python version.

The stripes fix progress only modulo the period; each estimator unwraps its phase around a prior
from odometry, which must lie within a quarter period of the truth.

* ``fast`` reads two rows at every fourth column, thresholds them midway between their extremes
  and places each crossing between samples, so it resolves four pixels.
* ``precise`` averages every row at full resolution, smooths, interpolates each crossing to a
  fraction of a pixel and averages the phases with one round of outlier rejection.
* ``refine`` reuses the coarse crossings and threshold of ``fast`` and interpolates each crossing
  inside a small window at full column resolution, averaging every fourth row: same-frame
  refinement at a fraction of the cost of ``precise``.

Results are serialised as the messages a node sends: a coarse estimate in two-millimetre units fits
``<IIhB`` (11 bytes), a refined or precise one in sixteenths of a millimetre ``<IIiB`` (13 bytes).
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass
from operator import itemgetter

from .numeric import ordered_sum

PERIOD_MM = 32.0
PIXEL_MM = 0.5
WIDTH = 320
HEIGHT = 240
COARSE_STRIDE = 4
COARSE_ROWS = (0, HEIGHT // 2)
REFINE_HALF_WINDOW = 4
REFINE_ROW_STRIDE = 4
# The fast path sees two raw rows and cannot tell low contrast from noise, so it gates on a wider
# margin; the precise path averages every row and gates on robust percentiles of the mean.
FAST_MIN_CONTRAST = 12.0
PRECISE_MIN_CONTRAST = 4.0
GROSS_ERROR_MM = PERIOD_MM / 4
PATHS = ("fast", "precise", "refine")
FORMATS = {"fast": "<IIhB", "precise": "<IIiB", "refine": "<IIiB"}
UNITS_PER_MM = {"fast": 0.5, "precise": 16.0, "refine": 16.0}
PATH_CODES = {"fast": 1, "precise": 2, "refine": 3}


def _noise_table(size: int = 4096) -> tuple[float, ...]:
    # Irwin-Hall sums of twelve uniforms: unit variance, built with exact arithmetic only.
    draw = random.Random(0x5EED).random
    return tuple(ordered_sum(draw() for _ in range(12)) - 6.0 for _ in range(size))


NOISE = _noise_table()


@dataclass(frozen=True)
class Conditions:
    """Lit-floor gray level, stripe contrast in (0, 1], box blur width in pixels, noise std."""

    gain: float
    contrast: float
    blur_px: float
    noise: float

    def __post_init__(self) -> None:
        if not (0 < self.gain <= 255 and 0 < self.contrast <= 1 and self.blur_px >= 0 and self.noise >= 0):
            raise ValueError("conditions need 0 < gain <= 255, 0 < contrast <= 1 and nonnegative blur and noise")


@dataclass(frozen=True)
class Frame:
    position_mm: float
    conditions: Conditions
    seed: int
    rows: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Estimate:
    """One estimator's output. ``position_mm`` is ``None`` when the path declares failure."""

    path: str
    position_mm: float | None
    edges: int
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.position_mm is not None


@dataclass(frozen=True)
class Coarse:
    """What ``fast`` leaves for ``refine``: the threshold and each crossing's sample and direction."""

    threshold: float
    crossings: tuple[tuple[int, bool], ...]


def _dark_before(u: float) -> float:
    """Length of dark floor in [0, u), extended to negative u by periodicity."""
    whole, rest = divmod(u, PERIOD_MM)
    return whole * PERIOD_MM / 2 + min(rest, PERIOD_MM / 2)


def profile(position_mm: float, conditions: Conditions) -> list[float]:
    """The noiseless gray level of each column."""
    left = position_mm - WIDTH * PIXEL_MM / 2
    widen = conditions.blur_px * PIXEL_MM / 2
    light, dark = conditions.gain, conditions.gain * (1 - conditions.contrast)
    levels = []
    for column in range(WIDTH):
        a = left + column * PIXEL_MM - widen
        b = left + (column + 1) * PIXEL_MM + widen
        levels.append(light - (light - dark) * (_dark_before(b) - _dark_before(a)) / (b - a))
    return levels


def render(position_mm: float, conditions: Conditions, seed: int) -> Frame:
    levels = profile(position_mm, conditions)
    draw, scale, table, size = random.Random(seed).random, conditions.noise, NOISE, len(NOISE)
    rows = tuple(tuple(min(255, max(0, round(level + scale * table[int(draw() * size)]))) for level in levels)
                 for _ in range(HEIGHT))
    return Frame(position_mm, conditions, seed, rows)


def _phase(column_mm: float, falling: bool) -> float:
    """Progress modulo the period implied by a crossing ``column_mm`` from the image's left edge."""
    return (WIDTH * PIXEL_MM / 2 - column_mm + (0.0 if falling else PERIOD_MM / 2)) % PERIOD_MM


def _offset(phase: float, reference: float) -> float:
    """Signed distance from ``reference`` to ``phase`` on the circle, in [-P/2, P/2)."""
    return (phase - reference + PERIOD_MM / 2) % PERIOD_MM - PERIOD_MM / 2


def _mean_phase(phases: list[float]) -> float:
    """Average of clustered phases on the circle, by offsets from a reference refined once."""
    reference = phases[0]
    for _ in range(2):
        reference = (reference + ordered_sum(_offset(p, reference) for p in phases) / len(phases)) % PERIOD_MM
    return reference


def _unwrap(phase: float, prior_mm: float) -> float:
    return prior_mm + _offset(phase, prior_mm % PERIOD_MM)


def _crossings(samples: list[float], threshold: float) -> list[tuple[int, bool]]:
    """Indices i where samples[i] and samples[i + 1] straddle the threshold, and whether it falls."""
    above = [value >= threshold for value in samples]
    return [(i, above[i]) for i in range(len(above) - 1) if above[i] != above[i + 1]]


def _interpolate(levels: list[float], i: int, threshold: float) -> float:
    """Sub-pixel column, in pixels from the left edge, where levels cross between i and i + 1."""
    a, b = levels[i], levels[i + 1]
    fraction = (a - threshold) / (a - b) if a != b else 0.5
    return i + 0.5 + min(max(fraction, 0.0), 1.0)


def fast(frame: Frame, prior_mm: float) -> tuple[Estimate, Coarse | None]:
    first, second = (frame.rows[r][::COARSE_STRIDE] for r in COARSE_ROWS)
    samples = [(a + b) / 2 for a, b in zip(first, second)]
    low, high = min(samples), max(samples)
    if high - low < FAST_MIN_CONTRAST:
        return Estimate("fast", None, 0, "contrast"), None
    threshold = (low + high) / 2
    crossings = _crossings(samples, threshold)
    if len(crossings) < 2:
        return Estimate("fast", None, len(crossings), "edges"), None
    # A crossing between samples i and i + 1 lies midway between their pixel centres.
    phases = [_phase((COARSE_STRIDE * (i + 0.5) + 0.5) * PIXEL_MM, falling) for i, falling in crossings]
    estimate = Estimate("fast", _unwrap(_mean_phase(phases), prior_mm), len(crossings))
    return estimate, Coarse(threshold, tuple(crossings))


def precise(frame: Frame, prior_mm: float) -> Estimate:
    mean = [total / HEIGHT for total in map(sum, zip(*frame.rows))]
    smooth = [mean[0]] + [(mean[c - 1] + 2 * mean[c] + mean[c + 1]) / 4 for c in range(1, WIDTH - 1)] + [mean[-1]]
    ordered = sorted(smooth)
    low, high = ordered[WIDTH // 20], ordered[-1 - WIDTH // 20]
    if high - low < PRECISE_MIN_CONTRAST:
        return Estimate("precise", None, 0, "contrast")
    threshold = (low + high) / 2
    crossings = _crossings(smooth, threshold)
    if len(crossings) < 2:
        return Estimate("precise", None, len(crossings), "edges")
    phases = [_phase(_interpolate(smooth, i, threshold) * PIXEL_MM, falling) for i, falling in crossings]
    centre = _mean_phase(phases)
    kept = [p for p in phases if abs(_offset(p, centre)) <= 2 * PIXEL_MM] or phases
    return Estimate("precise", _unwrap(_mean_phase(kept), prior_mm), len(kept))


def refine(frame: Frame, coarse: Coarse | None, prior_mm: float) -> Estimate:
    if coarse is None:
        return Estimate("refine", None, 0, "no coarse result")
    spans = [(max(COARSE_STRIDE * i - REFINE_HALF_WINDOW, 0),
              min(COARSE_STRIDE * (i + 1) + REFINE_HALF_WINDOW, WIDTH - 1)) for i, _ in coarse.crossings]
    # Average only the columns the windows need, over every fourth row, reading each row once.
    needed = sorted({column for first, last in spans for column in range(first, last + 1)})
    rows = frame.rows[::REFINE_ROW_STRIDE]
    means = dict(zip(needed, (total / len(rows) for total in map(sum, zip(*map(itemgetter(*needed), rows))))))
    phases = []
    for (i, falling), (first, last) in zip(coarse.crossings, spans):
        window = [means[column] for column in range(first, last + 1)]
        local = [item for item in _crossings(window, coarse.threshold) if item[1] == falling]
        if local:
            j, _ = min(local, key=lambda item: abs(first + item[0] - COARSE_STRIDE * i))
            phases.append(_phase((first + _interpolate(window, j, coarse.threshold)) * PIXEL_MM, falling))
    if len(phases) < 2:
        return Estimate("refine", None, len(phases), "edges")
    return Estimate("refine", _unwrap(_mean_phase(phases), prior_mm), len(phases))


def encode(path: str, frame_id: int, sample_us: int, estimate: Estimate, quality: int = 0) -> bytes:
    """The message a node sends for ``estimate``; a failed estimate has none.

    The last byte carries the path in its two low bits and a sender-side quality class, such as the
    image's condition bin, in the six high bits.
    """
    if not estimate.ok:
        raise ValueError("a failed estimate has no message")
    if type(quality) is not int or not 0 <= quality < 64:
        raise ValueError("quality is a class in [0, 64)")
    units = round(estimate.position_mm * UNITS_PER_MM[path])
    return struct.pack(FORMATS[path], frame_id, sample_us, units, PATH_CODES[path] | quality << 2)


def decode(payload: bytes) -> tuple[str, int, int, float, int]:
    """Inverse of ``encode``: path, frame id, sample time, position in millimetres and quality."""
    layout = {struct.calcsize(FORMATS["fast"]): FORMATS["fast"], struct.calcsize(FORMATS["precise"]): FORMATS["precise"]}
    if len(payload) not in layout:
        raise ValueError("unknown message length")
    frame_id, sample_us, units, code = struct.unpack(layout[len(payload)], payload)
    path = {value: name for name, value in PATH_CODES.items()}[code & 3]
    return path, frame_id, sample_us, units / UNITS_PER_MM[path], code >> 2


def message_bytes(path: str) -> int:
    return struct.calcsize(FORMATS[path])
