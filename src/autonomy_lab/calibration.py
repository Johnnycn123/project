"""Local measurement of the three sensing paths, the service profile replayed in closed loop, and a
threaded send buffer that checks replacement against the start of transmission.

A campaign renders frames for each condition bin and runs ``fast``, ``refine`` and ``precise`` on
the same frame, timing each call with ``time.perf_counter_ns``. The execution order of the
independent precise path and the fast-then-refine pair alternates by a seeded coin, so warm caches
do not favour one path. Each paired record keeps the errors, failures, stage times and serialised
sizes; the profile adds the measuring environment and a content hash as its version.

Wall-clock times are local software evidence. In closed loop a job is charged the virtual service
time of one recorded frame, so the same record yields the same replay, and wall-clock time is never
charged twice.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import socket
import sys
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from . import vision
from .numeric import ordered_sum

PROFILE_SCHEMA = 1
DEFAULT_BINS = tuple(
    (f"{light}-{blur}-{noise}", vision.Conditions(gain, 0.6, blur_px, sigma))
    for light, gain in (("dark", 10.0), ("dim", 25.0), ("normal", 130.0), ("bright", 220.0))
    for blur, blur_px in (("sharp", 0.5), ("blurred", 4.0))
    for noise, sigma in (("clean", 2.0), ("noisy", 8.0))
)


def derive_seed(*parts: object) -> int:
    """A 64-bit seed from a namespace path; distinct paths give unrelated streams."""
    digest = hashlib.sha256("/".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def environment() -> dict:
    clock = time.get_clock_info("perf_counter")
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "perf_counter_resolution_s": clock.resolution,
    }


def _timed(call):
    start = time.perf_counter_ns()
    result = call()
    return result, time.perf_counter_ns() - start


def _path_record(estimate: vision.Estimate, elapsed_ns: int, truth_mm: float, path: str) -> dict:
    error = None if not estimate.ok else estimate.position_mm - truth_mm
    gross = error is None or abs(error) > vision.GROSS_ERROR_MM
    return {"ok": estimate.ok, "gross": gross, "error_mm": error, "ns": elapsed_ns, "edges": estimate.edges,
            "reason": estimate.reason, "bytes": vision.message_bytes(path) if estimate.ok else None}


def measure_frame(index: int, name: str, conditions: vision.Conditions, namespace: str) -> dict:
    draw = random.Random(derive_seed(namespace, "frame", index)).random
    position = 20000.0 * draw()
    prior = position + (draw() - 0.5) * vision.PERIOD_MM / 3
    seed = derive_seed(namespace, "image", index)
    frame = vision.render(position, conditions, seed)
    coarse_first = draw() < 0.5
    timings = {}

    def run_fast_and_refine():
        (estimate, coarse), timings["fast"] = _timed(lambda: vision.fast(frame, prior))
        refined, timings["refine"] = _timed(lambda: vision.refine(frame, coarse, prior))
        return estimate, refined

    if coarse_first:
        fast_estimate, refined = run_fast_and_refine()
        precise_estimate, timings["precise"] = _timed(lambda: vision.precise(frame, prior))
    else:
        precise_estimate, timings["precise"] = _timed(lambda: vision.precise(frame, prior))
        fast_estimate, refined = run_fast_and_refine()
    record = {"frame": index, "bin": name, "seed": seed, "position_mm": position, "prior_mm": prior,
              "order": "coarse-first" if coarse_first else "precise-first"}
    for path, estimate in (("fast", fast_estimate), ("precise", precise_estimate), ("refine", refined)):
        record[path] = _path_record(estimate, timings[path], position, path)
    return record


def campaign(frames_per_bin: int, namespace: str = "calibration/sensing",
             bins: Sequence[tuple[str, vision.Conditions]] = DEFAULT_BINS) -> dict:
    """Measure every bin and return a profile document with its records and environment."""
    records = []
    index = 0
    for name, conditions in bins:
        for _ in range(frames_per_bin):
            records.append(measure_frame(index, name, conditions, namespace))
            index += 1
    return profile_document(records, bins, namespace)


def profile_document(records: list[dict], bins: Iterable[tuple[str, vision.Conditions]], namespace: str) -> dict:
    content = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": PROFILE_SCHEMA,
        "kind": "sensing_profile",
        "version": hashlib.sha256(content).hexdigest()[:16],
        "namespace": namespace,
        "environment": environment(),
        "camera": {"width": vision.WIDTH, "height": vision.HEIGHT, "pixel_mm": vision.PIXEL_MM,
                   "period_mm": vision.PERIOD_MM, "coarse_stride": vision.COARSE_STRIDE,
                   "refine_row_stride": vision.REFINE_ROW_STRIDE, "gross_error_mm": vision.GROSS_ERROR_MM},
        "bins": [{"name": name, "gain": c.gain, "contrast": c.contrast, "blur_px": c.blur_px, "noise": c.noise}
                 for name, c in bins],
        "records": records,
    }


@dataclass(frozen=True)
class Service:
    """One recorded frame as replayed: per path its virtual service time, whether it declared a
    result, that result's error (possibly gross, as the node cannot tell) and its message size."""

    record: int
    bin: str
    service_us: dict
    ok: dict
    error_mm: dict
    payload_bytes: dict


class ServiceProfile:
    """Replays recorded frames. Each job draws one paired record of its condition bin."""

    def __init__(self, document: dict) -> None:
        if document.get("kind") != "sensing_profile" or document.get("schema_version") != PROFILE_SCHEMA:
            raise ValueError("expected a sensing profile document")
        self.version = document["version"]
        self.bins = {b["name"]: vision.Conditions(b["gain"], b["contrast"], b["blur_px"], b["noise"])
                     for b in document["bins"]}
        self._records: dict[str, list[dict]] = {name: [] for name in self.bins}
        self._variances: dict[tuple, float] = {}
        for record in document["records"]:
            self._records[record["bin"]].append(record)
        if not all(self._records.values()):
            raise ValueError("every bin needs at least one record")

    def bin_for(self, conditions: vision.Conditions) -> str:
        """The bin nearest in log gain, blur and noise."""
        def distance(item):
            other = item[1]
            return ((math.log(conditions.gain / other.gain)) ** 2 + ((conditions.blur_px - other.blur_px) / 4) ** 2
                    + ((conditions.noise - other.noise) / 6) ** 2)
        return min(self.bins.items(), key=distance)[0]

    def draw(self, bin_name: str, u: float) -> Service:
        """The record at quantile ``u`` in [0, 1) of the bin's recording order."""
        records = self._records[bin_name]
        record = records[min(int(u * len(records)), len(records) - 1)]
        paths = vision.PATHS
        return Service(
            record["frame"], bin_name,
            {p: max(1, math.ceil(record[p]["ns"] / 1000)) for p in paths},
            {p: record[p]["ok"] for p in paths},
            {p: record[p]["error_mm"] for p in paths},
            {p: vision.message_bytes(p) for p in paths},
        )

    def error_variance(self, path: str, bin_name: str | None = None, floor_mm: float = 0.01) -> float:
        """Mean squared error of the path's declared results that are not gross, in one bin or over all,
        at least ``floor_mm`` squared so that a few exact records do not claim certainty."""
        key = (path, bin_name, floor_mm)
        if key not in self._variances:
            groups = [self._records[bin_name]] if bin_name is not None else list(self._records.values())
            errors = [r[path]["error_mm"] for records in groups for r in records
                      if r[path]["ok"] and not r[path]["gross"]]
            self._variances[key] = (max(ordered_sum(e * e for e in errors) / len(errors), floor_mm * floor_mm) if errors
                                    else self.error_variance(path, None, floor_mm))
        return self._variances[key]

    def bin_index(self, bin_name: str) -> int:
        """The bin's position in the profile, as a sender reports it in a message's quality class."""
        return list(self.bins).index(bin_name)

    def bin_name(self, index: int) -> str:
        return list(self.bins)[index]

    def median_service_us(self, path: str) -> int:
        """Median virtual service time over all bins: the public figure an arbiter may plan with."""
        times = sorted(max(1, math.ceil(r[path]["ns"] / 1000)) for records in self._records.values() for r in records)
        return times[len(times) // 2]


def quantiles(values: Sequence[float], points: Sequence[float] = (0.1, 0.5, 0.9)) -> list[float]:
    ordered = sorted(values)
    return [ordered[min(int(q * len(ordered)), len(ordered) - 1)] for q in points]


def ks_statistic(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov distance between empirical distributions."""
    a, b = sorted(a), sorted(b)
    i = j = 0
    distance = 0.0
    while i < len(a) and j < len(b):
        value = min(a[i], b[j])
        while i < len(a) and a[i] == value:
            i += 1
        while j < len(b) and b[j] == value:
            j += 1
        distance = max(distance, abs(i / len(a) - j / len(b)))
    return distance


def summarise(document: dict) -> dict:
    """Per bin and path: median and spread of time, error spread, failure share."""
    by_bin: dict[str, list[dict]] = {}
    for record in document["records"]:
        by_bin.setdefault(record["bin"], []).append(record)
    summary = {}
    for name, records in by_bin.items():
        entry = {"frames": len(records)}
        for path in vision.PATHS:
            times = [r[path]["ns"] / 1000 for r in records]
            errors = [r[path]["error_mm"] for r in records if not r[path]["gross"]]
            mean = ordered_sum(errors) / len(errors) if errors else None
            entry[path] = {
                "time_us_p10_p50_p90": [round(t, 1) for t in quantiles(times)],
                "error_rms_mm": None if not errors else math.sqrt(ordered_sum(e * e for e in errors) / len(errors)),
                "error_mean_mm": mean,
                "failure_share": sum(r[path]["gross"] for r in records) / len(records),
            }
        summary[name] = entry
    return summary


def compare(first: dict, second: dict) -> dict:
    """Re-measurement check: same frames must give the same errors; times compare as distributions."""
    pairs = list(zip(first["records"], second["records"]))
    same_frames = len(first["records"]) == len(second["records"]) and all(
        (a["bin"], a["seed"], a["position_mm"]) == (b["bin"], b["seed"], b["position_mm"]) for a, b in pairs)
    result = {"same_frames": same_frames, "paths": {}}
    for path in vision.PATHS:
        errors_equal = same_frames and all(a[path]["error_mm"] == b[path]["error_mm"] for a, b in pairs)
        times_a = [r[path]["ns"] / 1000 for r in first["records"]]
        times_b = [r[path]["ns"] / 1000 for r in second["records"]]
        result["paths"][path] = {
            "errors_identical": errors_equal,
            "time_us_p10_p50_p90": [quantiles(times_a), quantiles(times_b)],
            "median_ratio": quantiles(times_b, (0.5,))[0] / quantiles(times_a, (0.5,))[0],
            "ks_distance": ks_statistic(times_a, times_b),
        }
    return result


class SendBuffer:
    """One transmit slot shared by a producer and a sender thread.

    The producer queues a frame's first payload and may replace it until the sender takes the slot at
    its grant. Taking fixes the payload, so a later replacement is refused and each frame is sent once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slot: tuple[int, bytes] | None = None
        self._taken: set[int] = set()

    def put(self, frame_id: int, payload: bytes) -> None:
        with self._lock:
            if self._slot is not None or frame_id in self._taken:
                raise ValueError("the slot already holds or has sent this frame")
            self._slot = (frame_id, payload)

    def replace(self, frame_id: int, payload: bytes) -> bool:
        with self._lock:
            if self._slot is None or self._slot[0] != frame_id:
                return False
            self._slot = (frame_id, payload)
            return True

    def take(self) -> tuple[int, bytes] | None:
        with self._lock:
            slot, self._slot = self._slot, None
            if slot is not None:
                self._taken.add(slot[0])
            return slot


def send_buffer_trials(trials: int, namespace: str = "calibration/send-buffer") -> dict:
    """Race a real refinement against a granted send over a socket pair, many times.

    Each trial queues a frame's coarse message, starts refining it, and grants transmission after a
    delay drawn around the refinement time. The receiver must get exactly one message per frame, the
    refined one exactly when the replacement was accepted before the take.
    """
    conditions = vision.Conditions(130.0, 0.6, 1.0, 2.0)
    receiver, sender = socket.socketpair()
    outcomes = {"replaced_before_send": 0, "kept_coarse_after_send": 0, "violations": 0}
    delays = []
    # Let the sender thread interrupt the refinement at a fine grain, so both orders occur.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(2e-5)
    try:
        for trial in range(trials):
            draw = random.Random(derive_seed(namespace, trial)).random
            position = 20000.0 * draw()
            frame = vision.render(position, conditions, derive_seed(namespace, "image", trial))
            coarse_estimate, coarse = vision.fast(frame, position)
            buffer = SendBuffer()
            buffer.put(trial, vision.encode("fast", trial, 0, coarse_estimate))
            grant_delay = 0.004 * draw()
            delays.append(grant_delay)
            sent: list[bytes] = []
            started = threading.Event()

            def transmit():
                # Spin rather than sleep: timer sleeps are far coarser than a refinement.
                started.wait()
                deadline = time.perf_counter() + grant_delay
                while time.perf_counter() < deadline:
                    pass
                slot = buffer.take()
                if slot is not None:
                    sender.sendall(len(slot[1]).to_bytes(1, "big") + slot[1])
                    sent.append(slot[1])

            thread = threading.Thread(target=transmit)
            thread.start()
            started.set()
            refined = vision.refine(frame, coarse, position)
            accepted = buffer.replace(trial, vision.encode("refine", trial, 0, refined))
            thread.join()
            size = receiver.recv(1)[0]
            payload = receiver.recv(size)
            path = vision.decode(payload)[0]
            if len(sent) != 1 or payload != sent[0] or (path == "refine") != accepted:
                outcomes["violations"] += 1
            outcomes["replaced_before_send" if accepted else "kept_coarse_after_send"] += 1
    finally:
        sys.setswitchinterval(interval)
        receiver.close()
        sender.close()
    outcomes["trials"] = trials
    outcomes["grant_delay_us_p10_p50_p90"] = [round(d * 1e6) for d in quantiles(delays)]
    return outcomes
