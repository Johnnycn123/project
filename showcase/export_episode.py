"""Export one STUDY-001 episode, both arms, as the records the 3D showcase replays.

The episode is the one STUDY-001's report traces: bursty traffic, held-out episode 0, silent against
quantized feedback. It runs with the frozen protocol, the calibrated service profile and the unchanged
package. The only addition is a record of each vehicle's kinematic segments, kept by a subclass of
``fleet.Vehicle`` that this process swaps in for the run. Before writing, the export checks that

* the logged run of each arm equals an unlogged run of it, cost and full event trace alike, and
* the window extracted from both arms equals the committed trace extract of the report, record for
  record, so the showcase replays exactly the episode the report describes.

The showcase illustrates; it is not evidence. Nothing here enters a study, a test or a run digest.

    python -B showcase/export_episode.py        # writes showcase/data/bursty-e0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autonomy_lab import calibration, fleet, study  # noqa: E402

PROTOCOL = ROOT / study.STUDY_DIR / "protocol.json"
PROFILE = ROOT / study.PROFILE_PATH
ANCHOR = ROOT / study.STUDY_DIR / "trace" / "trace.json"
ARMS = ("r0_silent", "r0_quantized")
ROLES = ("leader", "follower")
PATHS = ("fast", "precise", "refine")
# The bulk rows are arrays whose first item names the table; ``arm`` is an index into the meta record's arms.
COLUMNS = {
    "tick": ["table", "arm", "group", "tick", "t_us", "e_p", "e_v", "u", "estimate_mm", "latest_sample_us"],
    "frame": ["table", "arm", "group", "frame", "sample_us", "true_mm", "bin", "action",
              *(f"service_us_{path}" for path in PATHS), *(f"error_mm_{path}" for path in PATHS),
              "failed", "published", "delivered_us", "delivered_path"],
    "air": ["table", "arm", "id", "type", "source", "receivers", "registered_us", "start_us", "end_us",
            "delivered_us", "payload_bytes", "symbol", "path", "source_frame"],
}


def logged_run(config, scenario, method, profile):
    """Run one episode with every vehicle's segments recorded: (t_us, p_mm, v_mm_s, a_mm_s2) per change."""
    made = []

    class Logged(fleet.Vehicle):
        __slots__ = ("log",)

        def __init__(self, p, v, t_us):
            super().__init__(p, v, t_us)
            self.log = [(t_us, p, v, 0.0)]
            made.append(self)

        def set_acceleration(self, t_us, a):
            super().set_acceleration(t_us, a)
            self.log.append((self.t, self.p, self.v, self.a))

    original = fleet.Vehicle
    fleet.Vehicle = Logged
    try:
        result = fleet.run_episode(config, scenario, method, profile, trace=True)
    finally:
        fleet.Vehicle = original
    return result, [vehicle.log for vehicle in made]


def r6(value):
    return None if value is None else round(value, 6)


def comparable(document: object) -> object:
    """The value as the committed JSON files hold it: lists for tuples, string keys."""
    return json.loads(json.dumps(document))


def export(condition: str, namespace: str, episode: int) -> list[dict]:
    protocol = study.read_json(PROTOCOL)
    profile = calibration.ServiceProfile(study.read_json(PROFILE))
    config = study.config_from(protocol, condition)
    scenario = fleet.make_scenario(config, namespace, condition, episode)

    runs, paths, traces = {}, {}, {}
    for arm in ARMS:
        method = study.method_from_dict(protocol["arms"][condition][arm])
        plain = fleet.run_episode(config, scenario, method, profile, trace=True)
        result, logs = logged_run(config, scenario, method, profile)
        if plain.cost != result.cost or comparable(plain.trace) != comparable(result.trace):
            raise SystemExit(f"{arm}: recording the vehicles changed the run")
        if len(logs) != 2 * config.groups:
            raise SystemExit(f"{arm}: expected {2 * config.groups} vehicles, found {len(logs)}")
        runs[arm], paths[arm] = result, logs
        traces[arm] = {"cost": result.cost, "group_costs": list(result.group_costs), "counts": result.counts,
                       "trace": result.trace}

    extract = study.trace_window(traces, 0, config.period_us, study._tolerances(config))
    anchor = study.read_json(ANCHOR)
    if (condition, namespace, episode) == (anchor["condition"], anchor["namespace"], anchor["episode"]):
        mismatched = [key for key in extract if comparable(extract[key]) != anchor.get(key)]
        if mismatched:
            raise SystemExit(f"the run no longer reproduces the committed trace extract: {mismatched}")
        anchored = str(ANCHOR.relative_to(ROOT)).replace("\\", "/")
    else:
        anchored = None

    records: list[dict | list] = [{
        "kind": "meta", "condition": condition, "namespace": namespace, "episode": episode, "arms": list(ARMS),
        "columns": COLUMNS,
        "groups": config.groups, "period_us": config.period_us, "ticks": config.ticks,
        "warmup_ticks": config.warmup_ticks, "gap_mm": config.gap_mm, "speed_mm_s": config.speed_mm_s,
        "tolerances": study._tolerances(config), "exposure_s": config.exposure_s, "defocus_px": config.defocus_px,
        "light_gain": fleet.LIGHT_GAIN, "noise_level": fleet.NOISE_LEVEL, "contrast": fleet.CONTRAST,
        "traffic": {"kind": config.traffic.kind, "load": config.traffic.load,
                    "stations": config.traffic.stations},
        "airtime": {"rate_bits_per_us": config.rate_bits_per_us, "overhead_us": config.overhead_us,
                    "header_bytes": config.header_bytes},
        "key": {"group": extract["group"], "frame": extract["frame"], "delivery_gap_us": extract["delivery_gap_us"],
                "window_us": extract["window_us"], "order": extract["order"]},
        "anchor": anchored,
        "source_sha256": study.source_digest(ROOT / "src" / "autonomy_lab"),
        "protocol_sha256": study.sha256_file(PROTOCOL), "profile_sha256": study.sha256_file(PROFILE),
        "command": "python -B showcase/export_episode.py",
    }]
    for group, zones in enumerate(scenario.zones):
        for start, light, noise in zones:
            records.append({"kind": "zone", "group": group, "start_mm": start, "light": light, "noise": noise})

    for index_arm, arm in enumerate(ARMS):
        result = runs[arm]
        records.append({"kind": "run", "arm": arm, "cost": result.cost, "group_costs": list(result.group_costs),
                        "metrics": result.metrics, "counts": result.counts})
        for index, log in enumerate(paths[arm]):
            records.append({"kind": "path", "arm": arm, "group": index // 2, "role": ROLES[index % 2],
                            "segments": [[t, r6(p), r6(v), r6(a)] for t, p, v, a in log]})
        trace = result.trace
        for row in trace["rows"]:
            if "tick" in row:
                records.append(["tick", index_arm, row["group"], row["tick"], row["t_us"], r6(row["e_p"]),
                                r6(row["e_v"]), r6(row["u"]), r6(row["estimate_mm"]), row["latest_sample_us"]])
            else:
                service, errors, delivered = row["service_us"], row["errors_mm"], row["delivered"] or (None, None)
                records.append(["frame", index_arm, row["group"], row["frame"], row["sample_us"], r6(row["true_mm"]),
                                row["bin"], row["action"], *(service[path] for path in PATHS),
                                *(r6(errors[path]) for path in PATHS), row["failed"], row["published"], *delivered])
        for frame in trace["frames"]:
            records.append(["air", index_arm, frame["id"], frame["kind"], frame["source"], frame["receivers"],
                            frame["registered_us"], frame["start_us"], frame["end_us"], frame["delivered_us"],
                            frame["payload_bytes"], frame["wire_symbol"], frame["path"], frame["source_frame"]])
    return records


def write_records(path: Path, records: list[dict | list]) -> None:
    lines = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) for record in records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--condition", default="bursty")
    parser.add_argument("--namespace", default="heldout")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "bursty-e0.json"))
    args = parser.parse_args(argv)
    records = export(args.condition, args.namespace, args.episode)
    write_records(Path(args.out), records)
    meta = records[0]
    costs = {r["arm"]: round(r["cost"], 6) for r in records if isinstance(r, dict) and r["kind"] == "run"}
    print(f"{len(records)} records -> {args.out}; costs {costs}; anchor {meta['anchor'] or 'not applicable'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
