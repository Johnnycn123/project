"""A multi-precision progress estimator whose refinement reuses the coarse stage's intermediate (STUDY-003).

The images, cameras and the direct precise path are those of :mod:`autonomy_lab.vision`. A ``Ladder`` names
one setting of the two reusable stages:

* ``coarse`` averages ``coarse_rows`` evenly spaced rows, reads every ``coarse_stride``-th column, gates on the
  contrast of those samples, thresholds midway between their extremes and places each crossing by linear
  interpolation between the two samples that straddle it. One round of outlier rejection around the circular
  mean of the phases follows. It returns its estimate and the intermediate it leaves behind: the threshold and
  the sub-pixel position and direction of every kept crossing.
* ``refine`` cannot run without that intermediate. It reads only windows of ``2 * refine_half_window + 2``
  full-resolution columns around the coarse crossings, averages every ``refine_row_stride``-th row there,
  finds the crossing of the coarse threshold in the coarse direction nearest the coarse position and
  interpolates it. It never scans whole rows, sorts levels or searches the full width, which is the work the
  direct ``vision.precise`` path repeats from scratch.

Results travel in one message layout, ``<IIiB`` (13 bytes), whatever the stage: frame, sample time, position in
1/256 mm and a byte with the path in its two low bits and the sender's quality class in the six high bits.
Every message therefore has the length of the sensing reservation, and transmission rounds a position to the
nearest 1/256 mm (a uniform error of at most 1/512 mm). ``LegacyCodec`` keeps STUDY-001's messages: a coarse
result in two-millimetre units in 11 bytes, refined and precise ones in sixteenths of a millimetre in 13.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from operator import itemgetter

from . import vision
from .numeric import ordered_sum

COARSE_MIN_CONTRAST = vision.FAST_MIN_CONTRAST
REFINE_TOLERANCE_PX = 2
PATH_CODES = vision.PATH_CODES
CODE_PATHS = {value: name for name, value in PATH_CODES.items()}


@dataclass(frozen=True)
class Ladder:
    """One setting of the coarse stage and of the refinement that reuses it."""

    coarse_rows: int
    coarse_stride: int
    refine_row_stride: int
    refine_half_window: int

    def __post_init__(self) -> None:
        for name in ("coarse_rows", "coarse_stride", "refine_row_stride", "refine_half_window"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.coarse_rows > vision.HEIGHT or self.refine_row_stride > vision.HEIGHT:
            raise ValueError("the stages cannot read more rows than the image has")
        if vision.WIDTH // self.coarse_stride < 4:
            raise ValueError("the coarse stage needs at least four samples per row")

    @property
    def name(self) -> str:
        return (f"c{self.coarse_rows}s{self.coarse_stride}"
                f"-r{self.refine_row_stride}w{self.refine_half_window}")

    @classmethod
    def from_name(cls, name: str) -> "Ladder":
        try:
            coarse, refine = name.split("-")
            rows, stride = coarse[1:].split("s")
            row_stride, window = refine[1:].split("w")
            ladder = cls(int(rows), int(stride), int(row_stride), int(window))
        except (ValueError, IndexError) as error:
            raise ValueError(f"not a ladder name: {name!r}") from error
        if ladder.name != name:
            raise ValueError(f"not a canonical ladder name: {name!r}")
        return ladder

    def coarse_row_indices(self) -> tuple[int, ...]:
        """Rows at the centres of ``coarse_rows`` equal bands of the image."""
        k = self.coarse_rows
        return tuple((2 * j + 1) * vision.HEIGHT // (2 * k) for j in range(k))

    def describe(self) -> dict:
        return {"name": self.name, "coarse_rows": self.coarse_rows, "coarse_stride": self.coarse_stride,
                "refine_row_stride": self.refine_row_stride, "refine_half_window": self.refine_half_window}


@dataclass(frozen=True)
class Shared:
    """What the coarse stage leaves for the refinement: its threshold and its kept crossings, each as a
    sub-pixel column (pixels from the image's left edge) and whether the level falls there."""

    threshold: float
    crossings: tuple[tuple[float, bool], ...]


def _kept(phases: list[float], tolerance_mm: float) -> list[int]:
    """Indices of the phases within ``tolerance_mm`` of their circular mean; all of them if none is."""
    centre = vision._mean_phase(phases)
    near = [i for i, p in enumerate(phases) if abs(vision._offset(p, centre)) <= tolerance_mm]
    return near or list(range(len(phases)))


def coarse(frame: vision.Frame, ladder: Ladder, prior_mm: float) -> tuple[vision.Estimate, Shared | None]:
    stride = ladder.coarse_stride
    rows = [frame.rows[r][::stride] for r in ladder.coarse_row_indices()]
    k = len(rows)
    samples = list(rows[0]) if k == 1 else [total / k for total in map(sum, zip(*rows))]
    low, high = min(samples), max(samples)
    if high - low < COARSE_MIN_CONTRAST:
        return vision.Estimate("fast", None, 0, "contrast"), None
    threshold = (low + high) / 2
    found = vision._crossings(samples, threshold)
    if len(found) < 2:
        return vision.Estimate("fast", None, len(found), "edges"), None
    positions = []
    for i, falling in found:
        a, b = samples[i], samples[i + 1]
        fraction = (a - threshold) / (a - b) if a != b else 0.5
        # Sample i is pixel column stride * i, whose centre lies half a pixel to the right of its edge.
        positions.append((stride * i + 0.5 + stride * min(max(fraction, 0.0), 1.0), falling))
    phases = [vision._phase(x * vision.PIXEL_MM, falling) for x, falling in positions]
    kept = _kept(phases, max(REFINE_TOLERANCE_PX, stride) * vision.PIXEL_MM)
    if len(kept) < 2:
        return vision.Estimate("fast", None, len(kept), "edges"), None
    centre = vision._mean_phase([phases[i] for i in kept])
    estimate = vision.Estimate("fast", vision._unwrap(centre, prior_mm), len(kept))
    return estimate, Shared(threshold, tuple(positions[i] for i in kept))


def refine(frame: vision.Frame, shared: Shared | None, ladder: Ladder, prior_mm: float) -> vision.Estimate:
    if shared is None:
        return vision.Estimate("refine", None, 0, "no coarse result")
    half = ladder.refine_half_window
    spans = []
    for x, falling in shared.crossings:
        column = int(x - 0.5)
        spans.append((max(column - half, 0), min(column + half + 1, vision.WIDTH - 1), falling, x))
    # Average only the columns the windows need, over every refine_row_stride-th row, reading each row once.
    needed = sorted({column for first, last, _, _ in spans for column in range(first, last + 1)})
    rows = frame.rows[::ladder.refine_row_stride]
    pick = itemgetter(*needed) if len(needed) > 1 else (lambda row: (row[needed[0]],))
    means = dict(zip(needed, (total / len(rows) for total in map(sum, zip(*map(pick, rows))))))
    phases = []
    for first, last, falling, x in spans:
        window = [means[column] for column in range(first, last + 1)]
        local = [item for item in vision._crossings(window, shared.threshold) if item[1] == falling]
        if local:
            # A crossing between window samples j and j + 1 lies near pixel column first + j + 1.
            j, _ = min(local, key=lambda item: abs(first + item[0] + 1.0 - x))
            column = first + vision._interpolate(window, j, shared.threshold)
            phases.append(vision._phase(column * vision.PIXEL_MM, falling))
    if len(phases) < 2:
        return vision.Estimate("refine", None, len(phases), "edges")
    kept = [phases[i] for i in _kept(phases, REFINE_TOLERANCE_PX * vision.PIXEL_MM)]
    return vision.Estimate("refine", vision._unwrap(vision._mean_phase(kept), prior_mm), len(kept))


def precise(frame: vision.Frame, prior_mm: float) -> vision.Estimate:
    """The direct precise path: STUDY-001's, unchanged."""
    return vision.precise(frame, prior_mm)


def estimate_all(frame: vision.Frame, ladder: Ladder, prior_mm: float) -> dict:
    """The three results on one frame, by the fleet's path names: coarse, its refinement and direct precise."""
    first, shared = coarse(frame, ladder, prior_mm)
    return {"fast": first.position_mm, "refine": refine(frame, shared, ladder, prior_mm).position_mm,
            "precise": precise(frame, prior_mm).position_mm}


class UniformCodec:
    """One 13-byte layout for every path: position in 1/256 mm."""

    kind = "uniform"
    FORMAT = "<IIiB"
    UNITS_PER_MM = 256.0

    def encode(self, path: str, frame_id: int, sample_us: int, estimate: vision.Estimate, quality: int = 0) -> bytes:
        if not estimate.ok:
            raise ValueError("a failed estimate has no message")
        if type(quality) is not int or not 0 <= quality < 64:
            raise ValueError("quality is a class in [0, 64)")
        units = round(estimate.position_mm * self.UNITS_PER_MM)
        return struct.pack(self.FORMAT, frame_id, sample_us, units, PATH_CODES[path] | quality << 2)

    def decode(self, payload: bytes) -> tuple[str, int, int, float, int]:
        if len(payload) != struct.calcsize(self.FORMAT):
            raise ValueError("unknown message length")
        frame_id, sample_us, units, code = struct.unpack(self.FORMAT, payload)
        return CODE_PATHS[code & 3], frame_id, sample_us, units / self.UNITS_PER_MM, code >> 2

    def message_bytes(self, path: str) -> int:
        if path not in PATH_CODES:
            raise ValueError(f"unknown path {path!r}")
        return struct.calcsize(self.FORMAT)

    def quantization_variance(self, path: str) -> float:
        """Variance of rounding to the unit: a uniform error over one unit."""
        self.message_bytes(path)
        return (1 / self.UNITS_PER_MM) ** 2 / 12

    def describe(self) -> dict:
        return {"kind": self.kind, "format": self.FORMAT, "units_per_mm": self.UNITS_PER_MM,
                "bytes": {path: self.message_bytes(path) for path in vision.PATHS}}


class LegacyCodec:
    """STUDY-001's messages, exactly as ``vision`` encodes them."""

    kind = "legacy"

    def encode(self, path: str, frame_id: int, sample_us: int, estimate: vision.Estimate, quality: int = 0) -> bytes:
        return vision.encode(path, frame_id, sample_us, estimate, quality)

    def decode(self, payload: bytes) -> tuple[str, int, int, float, int]:
        return vision.decode(payload)

    def message_bytes(self, path: str) -> int:
        return vision.message_bytes(path)

    def quantization_variance(self, path: str) -> float:
        return (1 / vision.UNITS_PER_MM[path]) ** 2 / 12

    def describe(self) -> dict:
        return {"kind": self.kind, "formats": dict(vision.FORMATS), "units_per_mm": dict(vision.UNITS_PER_MM),
                "bytes": {path: self.message_bytes(path) for path in vision.PATHS}}


def transmitted_error(codec, path: str, estimate: vision.Estimate, truth_mm: float) -> float | None:
    """The error the receiver sees: the decoded position minus the truth (algorithm plus rounding)."""
    if not estimate.ok:
        return None
    return codec.decode(codec.encode(path, 0, 0, estimate))[3] - truth_mm


def mean(values) -> float:
    values = list(values)
    return ordered_sum(values) / len(values)
