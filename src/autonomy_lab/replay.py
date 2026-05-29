"""Replay a versioned NET-001 input on the shared channel and publish what actually happened.

Two inputs are accepted, told apart by their ``experiment`` field:

* ``channel_trace`` replays fixed frames. Each variant submits its inserted frames, then the common
  frames, in that stable order. The record lists every frame's queueing and service interval, its
  delivery, the frames each receiver holds at the control ticks, and the busy and idle airtime of
  the observation window.
* ``paid_feedback`` runs every cell of the sensing experiment: two action sets, three broadcast
  protocols and each control calendar. Each run has an id ``<ticks>/<mode>/<protocol>/<actions>/<state>``
  that locates its send intervals, the view and legal actions at the decision, and its tick losses.

Fields named ``wire_symbol`` hold what receivers read from a protocol payload: 0 from an empty
payload, whatever constant the sender preset, while ``content`` and ``submitted_content`` keep that
preset for diagnosis. ``delivered_content`` is the application content a data frame handed its
receivers, empty for an empty payload.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path

from .channel import Constant, Frame, FrameKind, Physical, QueueBit, run_trace
from .experiment import provenance, rational, read_json, save_record
from .paid_feedback import (Broadcast, Estimation, HiddenState, Protocol, Scenario, Sensor, run_experiment)


def _fields(data: object, where: str, required: set[str], optional: frozenset[str] = frozenset()) -> dict:
    if not isinstance(data, dict) or not required <= set(data) <= required | optional:
        raise ValueError(f"{where}: expected the fields " + ", ".join(sorted(required | optional)))
    return data


def _list(data: object, where: str) -> list:
    if not isinstance(data, list):
        raise ValueError(f"{where}: expected a list")
    return data


def _names(data: object, where: str) -> tuple[str, ...]:
    if not all(isinstance(name, str) for name in _list(data, where)):
        raise ValueError(f"{where}: expected a list of names")
    return tuple(data)


def _located(where: str, build):
    """Build a model object and name the input section in any validation error."""
    try:
        return build()
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None


def _physical(data: object) -> Physical:
    fields = _fields(data, "physical", {"rate_bits_per_us", "overhead_us"})
    return _located("physical", lambda: Physical(fields["rate_bits_per_us"], fields["overhead_us"]))


def _frame(data: object, where: str) -> Frame:
    fields = _fields(data, where, {"id", "kind", "source", "receivers", "ready_us", "header_bytes",
                                   "payload_bytes"}, frozenset({"content"}))
    try:
        kind = FrameKind(fields["kind"])
    except ValueError:
        raise ValueError(f"{where}: unknown frame kind {fields['kind']!r}") from None
    content = fields.get("content")
    if kind is not FrameKind.DATA:
        if content == "queue_bit":
            content = QueueBit()
        elif type(content) is int:
            content = Constant(content)
        else:
            raise ValueError(f"{where}: protocol frames carry an integer symbol or 'queue_bit'")
    try:
        return Frame(fields["id"], kind, fields["source"], _names(fields["receivers"], f"{where}.receivers"),
                     fields["ready_us"], fields["header_bytes"], fields["payload_bytes"], content)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None


def _header(data: object, experiment: str, keys: set[str]) -> dict:
    fields = _fields(data, "input", {"schema_version", "experiment", *keys})
    if type(fields["schema_version"]) is not int or fields["schema_version"] != 1:
        raise ValueError("unsupported input schema_version (expected 1)")
    if fields["experiment"] != experiment:
        raise ValueError(f"expected the {experiment} experiment")
    return fields


def load_channel_trace(raw: bytes):
    fields = _header(read_json(raw), "channel_trace",
                     {"physical", "frames", "variants", "control_ticks_us", "observation_end_us"})
    common = tuple(_frame(frame, f"frames[{i}]") for i, frame in enumerate(_list(fields["frames"], "frames")))
    variants = []
    for i, variant in enumerate(_list(fields["variants"], "variants")):
        entry = _fields(variant, f"variants[{i}]", {"name", "insert"})
        inserted = tuple(_frame(frame, f"variants[{i}].insert[{j}]")
                         for j, frame in enumerate(_list(entry["insert"], f"variants[{i}].insert")))
        variants.append((entry["name"], inserted + common))
    names = [name for name, _ in variants]
    if not variants or not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names):
        raise ValueError("variants need distinct, nonempty names")
    ticks = _list(fields["control_ticks_us"], "control_ticks_us")
    end = fields["observation_end_us"]
    if type(end) is not int or end < 0:
        raise ValueError("observation_end_us must be a nonnegative integer")
    return _physical(fields["physical"]), tuple(variants), tuple(ticks), end


def load_paid_feedback(raw: bytes) -> Scenario:
    fields = _header(read_json(raw), "paid_feedback",
                     {"physical", "states", "broadcast", "sensor", "estimation", "calendars", "horizon_us"})
    physical = _physical(fields["physical"])
    states = []
    for i, state in enumerate(_list(fields["states"], "states")):
        where = f"states[{i}]"
        entry = _fields(state, where, {"name", "probability", "refinement_cost", "background"})
        background = tuple(_frame(frame, f"{where}.background[{j}]")
                           for j, frame in enumerate(_list(entry["background"], f"{where}.background")))
        probability = rational(entry["probability"], f"{where}.probability")
        cost = rational(entry["refinement_cost"], f"{where}.refinement_cost")
        states.append(_located(where, lambda: HiddenState(entry["name"], probability, background, cost)))
    broadcast = _fields(fields["broadcast"], "broadcast", {"id", "source", "receivers", "ready_us", "header_bytes",
                                                           "payload_bytes", "filler_symbol"})
    receivers = _names(broadcast["receivers"], "broadcast.receivers")
    broadcast = _located("broadcast", lambda: Broadcast(
        broadcast["id"], broadcast["source"], receivers, broadcast["ready_us"], broadcast["header_bytes"],
        broadcast["payload_bytes"], broadcast["filler_symbol"]))
    sensor = _fields(fields["sensor"], "sensor", {"node", "receiver", "frame_id", "header_bytes", "payload_bytes",
                                                  "decision_us", "fast_ready_us", "precise_ready_us"})
    sensor = _located("sensor", lambda: Sensor(**sensor))
    estimation = _fields(fields["estimation"], "estimation",
                         {"prior_variance", "fast_variance", "precise_variance", "tick_weights"})
    weights = tuple(rational(weight, "estimation.tick_weights")
                    for weight in _list(estimation["tick_weights"], "estimation.tick_weights"))
    variances = [rational(estimation[name], f"estimation.{name}")
                 for name in ("prior_variance", "fast_variance", "precise_variance")]
    estimation = _located("estimation", lambda: Estimation(*variances, weights))
    calendars = tuple(tuple(_list(calendar, "calendars[]")) for calendar in _list(fields["calendars"], "calendars"))
    return _located("input", lambda: Scenario(physical, tuple(states), broadcast, sensor, estimation, calendars,
                                              fields["horizon_us"]))


def _value(value: object) -> object:
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, Constant):
        return value.symbol
    if isinstance(value, QueueBit):
        return "queue_bit"
    return value


def _frame_record(record) -> dict:
    frame = record.frame
    return {
        "id": frame.frame_id, "kind": frame.kind.value, "source": frame.source, "receivers": list(frame.receivers),
        "ready_us": frame.ready_us, "header_bytes": frame.header_bytes, "payload_bytes": frame.payload_bytes,
        "submitted_content": _value(frame.content), "content": _value(record.content),
        "replacements": [[at_us, _value(content)] for at_us, content in record.replacements],
        "wire_symbol": record.wire_symbol, "delivered_content": _value(record.delivered_content),
        "registered_us": record.registered_us, "start_us": record.start_us,
        "end_us": record.end_us, "delivered_us": record.delivered_us,
    }


def _events(events) -> list[dict]:
    rendered = []
    for event in events:
        entry = {"at_us": event.at_us, "phase": event.phase.name, "event": event.event, "frame": event.frame_id}
        if event.receiver is not None:
            entry["receiver"] = event.receiver
        if event.value is not None:
            entry["value"] = _value(event.value)
        if event.wire_symbol is not None:
            entry["wire_symbol"] = event.wire_symbol
        rendered.append(entry)
    return rendered


def _ledger(ledger) -> dict:
    accounts = {"window_us": [ledger.start_us, ledger.end_us], "data": ledger.data_us,
                "feedback": ledger.feedback_us, "grant": ledger.grant_us, "ack": ledger.ack_us, "idle": ledger.idle_us}
    # Request frames came after NET-001; listing them only when present keeps its records unchanged.
    if ledger.request_us:
        accounts["request"] = ledger.request_us
    return accounts


def _view(view) -> dict:
    return {"node": view.node, "now_us": view.now_us, "receipts": [
        {"received_us": r.received_us, "kind": r.notice.kind.value, "source_us": r.notice.source_us,
         "wire_symbol": r.notice.symbol} for r in view.receipts]}


def channel_trace_record(raw: bytes) -> dict:
    physical, variants, ticks, end_us = load_channel_trace(raw)
    rendered = []
    for name, frames in variants:
        trace = run_trace(physical, frames, ticks, end_us)
        rendered.append({
            "name": name,
            "frames": [_frame_record(record) for record in trace.frames],
            "control_ticks": [{"at_us": tick.at_us, "available": {r: list(ids) for r, ids in tick.available}}
                              for tick in trace.ticks],
            "ledger": _ledger(trace.ledger),
            "events": _events(trace.events),
        })
    return {"schema_version": 1, "experiment": "channel_trace", "evidence_kind": "event_replay",
            "input": read_json(raw), "provenance": provenance(raw), "variants": rendered}


def _mode(progressive: bool) -> str:
    return "progressive" if progressive else "exclusive"


def run_id(calendar: tuple[int, ...], progressive: bool, protocol: Protocol, actions, state: str) -> str:
    ticks = "-".join(str(tick) for tick in calendar)
    return f"{ticks}/{_mode(progressive)}/{Protocol(protocol).value}/{'+'.join(a.value for a in actions)}/{state}"


def paid_feedback_record(raw: bytes) -> dict:
    scenario = load_paid_feedback(raw)
    probability = {state.name: state.probability for state in scenario.states}
    calendars, summary = [], []
    for result in run_experiment(scenario):
        cells, table = [], {}
        for cell in result.cells:
            policies = []
            for entry in cell.policies:
                runs = [{
                    "id": run_id(cell.calendar, cell.progressive, cell.protocol, entry.policy.actions, run.state),
                    "state": run.state, "probability": str(probability[run.state]),
                    "view": _view(run.view), "legal_actions": [a.value for a in run.legal_actions],
                    "action": run.action.value,
                    "frames": [_frame_record(record) for record in run.frames],
                    "ticks": [{"at_us": t.at_us, "weight": str(t.weight), "available": list(t.available),
                               "held_variance": str(t.held_variance), "loss": str(t.loss)} for t in run.ticks],
                    "refinement_cost": str(run.refinement_cost), "loss": str(run.loss),
                    "ledger": _ledger(run.ledger), "events": _events(run.events),
                } for run in entry.runs]
                policies.append({"actions": [a.value for a in entry.policy.actions],
                                 "expected_loss": str(entry.expected_loss), "runs": runs})
            optimal = [i for i, entry in enumerate(cell.policies) if entry.expected_loss == cell.optimal_loss]
            witness = cell.policies[optimal[0]]
            cells.append({
                "mode": _mode(cell.progressive), "protocol": cell.protocol.value,
                "information_sets": [{"states": list(s.states), "view": _view(s.view)} for s in cell.information_sets],
                "optimal_loss": str(cell.optimal_loss), "optimal_policies": optimal, "witness": optimal[0],
                "policies": policies,
            })
            table.setdefault(_mode(cell.progressive), {})[cell.protocol.value] = {
                "optimal_loss": str(cell.optimal_loss),
                "witness": {run.state: run.action.value for run in witness.runs},
                "optimal_policies": len(optimal), "policies": len(cell.policies),
            }
        comparisons = {}
        for progressive in (False, True):
            c = result.comparison(progressive=progressive)
            comparisons[_mode(progressive)] = {
                "broadcast_cost": str(c.broadcast_cost), "information_gain": str(c.information_gain),
                "net_gain": str(c.net_gain), "optional_feedback_loss": str(c.optional_loss),
                "optional_feedback_value": str(c.optional_value)}
        calendars.append({"calendar_us": list(result.calendar), "cells": cells})
        summary.append({"calendar_us": list(result.calendar), "cells": table, "comparison": comparisons,
                        "interaction": str(result.interaction)})
    return {"schema_version": 1, "experiment": "paid_feedback", "evidence_kind": "event_replay",
            "input": read_json(raw), "provenance": provenance(raw), "summary": summary, "calendars": calendars}


RECORDS = {"channel_trace": channel_trace_record, "paid_feedback": paid_feedback_record}


def replay_record(raw: bytes) -> dict:
    data = read_json(raw)
    kind = data.get("experiment") if isinstance(data, dict) else None
    if not isinstance(kind, str) or kind not in RECORDS:
        raise ValueError("expected an input whose experiment is " + " or ".join(sorted(RECORDS)))
    return RECORDS[kind](raw)


def _has_object(value: object) -> bool:
    if isinstance(value, dict):
        return True
    return isinstance(value, list) and any(_has_object(item) for item in value)


def dumps(value: object, level: int = 0) -> str:
    """Indent nested objects, but keep each row of scalars, such as an event or a frame, on one line."""
    if isinstance(value, dict) and any(_has_object(item) for item in value.values()):
        pad = "  " * (level + 1)
        items = [f"{pad}{json.dumps(key)}: {dumps(value[key], level + 1)}" for key in sorted(value)]
        return "{\n" + ",\n".join(items) + "\n" + "  " * level + "}"
    if isinstance(value, list) and any(_has_object(item) for item in value):
        pad = "  " * (level + 1)
        return "[\n" + ",\n".join(pad + dumps(item, level + 1) for item in value) + "\n" + "  " * level + "]"
    return json.dumps(value, sort_keys=True, separators=(", ", ": "))


def find_run(record: Mapping, identifier: str) -> dict:
    for calendar in record.get("calendars", ()):
        for cell in calendar["cells"]:
            for policy in cell["policies"]:
                for run in policy["runs"]:
                    if run["id"] == identifier:
                        return run
    raise ValueError(f"no run {identifier!r} in this record")


def summary_text(record: Mapping) -> str:
    lines = [f"{record['experiment']}  input sha256 {record['provenance']['input_sha256'][:12]}"]
    if record["experiment"] == "channel_trace":
        for variant in record["variants"]:
            ledger = variant["ledger"]
            # Request airtime is listed only when present, so traces without requests read as before.
            keys = ("data", "feedback", "grant", "ack") + (("request",) if "request" in ledger else ()) + ("idle",)
            lines.append(f"{variant['name']}: busy in [{ledger['window_us'][0]}, {ledger['window_us'][1]}) us  "
                         + "  ".join(f"{key} {ledger[key]}" for key in keys))
            for frame in variant["frames"]:
                lines.append(f"  {frame['id']:<6} {frame['kind']:<8} ready {frame['ready_us']}  "
                             f"service [{frame['start_us']}, {frame['end_us']})  delivered {frame['delivered_us']}")
            for tick in variant["control_ticks"]:
                held = "  ".join(f"{node}={'+'.join(ids) or '-'}" for node, ids in tick["available"].items())
                lines.append(f"  tick {tick['at_us']}: {held}")
        return "\n".join(lines)
    columns = ("broadcast_cost", "information_gain", "net_gain", "optional_feedback_value")
    for entry in record["summary"]:
        lines.append(f"calendar {tuple(entry['calendar_us'])} us")
        lines.append(f"  {'mode':<12}" + "".join(f"{protocol.value:>15}" for protocol in Protocol)
                     + "".join(f"{name:>25}" for name in columns))
        for mode in ("exclusive", "progressive"):
            cells = entry["cells"][mode]
            lines.append(f"  {mode:<12}" + "".join(f"{cells[p.value]['optimal_loss']:>15}" for p in Protocol)
                         + "".join(f"{entry['comparison'][mode][name]:>25}" for name in columns))
        for mode in ("exclusive", "progressive"):
            for protocol in Protocol:
                cell = entry["cells"][mode][protocol.value]
                witness = ", ".join(f"{state} {action}" for state, action in cell["witness"].items())
                lines.append(f"  witness {mode}/{protocol.value}: {witness}  "
                             f"({cell['optimal_policies']} of {cell['policies']} maps optimal)")
        lines.append(f"  interaction V_exclusive - V_progressive: {entry['interaction']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="versioned channel_trace or paid_feedback input JSON")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--output", type=Path, help="publish the complete JSON record at this path")
    choice.add_argument("--summary", action="store_true", help="print the per-cell table instead of JSON")
    choice.add_argument("--run", metavar="ID", help="print one paid_feedback run, e.g. 5-8/exclusive/silent/fast/late")
    args = parser.parse_args(argv)
    try:
        record = replay_record(args.input.read_bytes())
        if args.summary:
            print(summary_text(record))
        elif args.run is not None:
            print(dumps(find_run(record, args.run)))
        else:
            rendered = dumps(record) + "\n"
            if args.output is None:
                print(rendered, end="")
            else:
                save_record(args.output, rendered.encode("utf-8"))
                print(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0
