import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from autonomy_lab.replay import (dumps, find_run, load_channel_trace, load_paid_feedback, main, replay_record,
                                 summary_text)
from test_paid_feedback import COMPARISONS, SIX_CELLS, STANDARD


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "tools" / "run_replay.py"
TRACE = ROOT / "examples" / "channel_ab.json"
FEEDBACK = ROOT / "examples" / "paid_feedback.json"


def replay(*args, cwd):
    return subprocess.run([sys.executable, "-I", "-B", str(RUN), *map(str, args)], cwd=cwd, capture_output=True)


def call(*args):
    """Run the same entry point in process and return (exit status, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            status = main([str(arg) for arg in args])
        except SystemExit as stop:
            status = stop.code
    return status, out.getvalue(), err.getvalue()


class ReplayCommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = replay_record(TRACE.read_bytes())
        cls.feedback = replay_record(FEEDBACK.read_bytes())

    def test_one_command_repeats_both_records_from_a_clean_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            for case, record in ((TRACE, self.trace), (FEEDBACK, self.feedback)):
                first, second = (replay(case, cwd=folder) for _ in range(2))
                with self.subTest(case=case.name):
                    self.assertEqual((first.returncode, first.stderr), (0, b""))
                    self.assertEqual(first.stdout, second.stdout)
                    self.assertEqual(json.loads(first.stdout), record)
                    self.assertEqual(record["evidence_kind"], "event_replay")
                    self.assertEqual(record["provenance"]["input_sha256"],
                                     hashlib.sha256(case.read_bytes()).hexdigest())
                    self.assertEqual(record["input"], json.loads(case.read_bytes()))
            path = Path(folder) / "runs" / "paid_feedback.json"
            self.assertEqual(replay(FEEDBACK, "--output", path, cwd=folder).returncode, 0)
            self.assertEqual(json.loads(path.read_bytes()), self.feedback)
            self.assertEqual(call(FEEDBACK, "--output", path), (0, f"{path}\n", ""))

    def test_trace_record_reproduces_the_hand_checked_channel_traces(self):
        variants = {variant["name"]: variant for variant in self.trace["variants"]}
        self.assertEqual(list(variants), ["no_feedback", "feedback", "uninformative"])

        def intervals(name):
            return {f["id"]: (f["ready_us"], f["start_us"], f["end_us"], f["delivered_us"])
                    for f in variants[name]["frames"]}

        def held(name, receiver):
            return {tick["at_us"]: tick["available"][receiver] for tick in variants[name]["control_ticks"]}

        self.assertEqual(intervals("no_feedback"), {"A": (1, 1, 4, 4), "B": (2, 4, 7, 7)})
        self.assertEqual(intervals("feedback"), {"F": (0, 0, 2, 2), "A": (1, 2, 5, 5), "B": (2, 5, 8, 8)})
        self.assertEqual(intervals("uninformative"), intervals("feedback"))
        self.assertEqual((held("no_feedback", "receiver_a"), held("no_feedback", "receiver_b")),
                         ({4: ["A"], 8: ["A"]}, {4: [], 8: ["B"]}))
        self.assertEqual((held("feedback", "receiver_a"), held("feedback", "receiver_b")),
                         ({4: [], 8: ["A"]}, {4: [], 8: ["B"]}))
        ledgers = {name: variant["ledger"] for name, variant in variants.items()}
        self.assertEqual(ledgers["no_feedback"], {"window_us": [0, 8], "data": 6, "feedback": 0, "grant": 0,
                                                  "ack": 0, "idle": 2})
        self.assertEqual(ledgers["feedback"], {"window_us": [0, 8], "data": 6, "feedback": 2, "grant": 0,
                                               "ack": 0, "idle": 0})
        self.assertEqual(ledgers["uninformative"], ledgers["feedback"])
        strip = lambda name: [{k: v for k, v in e.items() if k != "value"} for e in variants[name]["events"]]
        self.assertEqual(strip("uninformative"), strip("feedback"))
        self.assertEqual([f["content"] for f in variants["feedback"]["frames"] if f["id"] == "F"], ["queue_bit"])
        self.assertEqual([f["content"] for f in variants["uninformative"]["frames"] if f["id"] == "F"], [0])

    def test_feedback_record_summarises_six_cells_per_calendar(self):
        summary = {tuple(entry["calendar_us"]): entry for entry in self.feedback["summary"]}
        self.assertEqual(list(summary), list(SIX_CELLS))
        for calendar, cells in SIX_CELLS.items():
            for (progressive, protocol), value in cells.items():
                mode = "progressive" if progressive else "exclusive"
                self.assertEqual(summary[calendar]["cells"][mode][protocol.value]["optimal_loss"], str(value))
            for progressive, values in COMPARISONS[calendar].items():
                row = summary[calendar]["comparison"]["progressive" if progressive else "exclusive"]
                self.assertEqual([row[name] for name in ("broadcast_cost", "information_gain", "net_gain",
                                                         "optional_feedback_value")], [str(v) for v in values])
        self.assertEqual(summary[5, 10]["cells"]["exclusive"]["queue_bit"]["witness"],
                         {"early": "fast", "late": "precise"})
        self.assertEqual([entry["interaction"] for entry in self.feedback["summary"]], ["0", "1/8"])

    def test_each_run_id_locates_its_send_intervals_legal_actions_and_tick_losses(self):
        for calendar in self.feedback["calendars"]:
            for cell in calendar["cells"]:
                witness = cell["policies"][cell["witness"]]
                self.assertEqual(witness["expected_loss"], cell["optimal_loss"])
                self.assertIn(cell["witness"], cell["optimal_policies"])
                for policy in cell["policies"]:
                    for run in policy["runs"]:
                        self.assertIs(find_run(self.feedback, run["id"]), run)
        run = find_run(self.feedback, "5-8/exclusive/uninformative/fast/late")
        self.assertEqual(run["legal_actions"], ["fast", "precise"])
        self.assertEqual({f["id"]: [f["start_us"], f["end_us"]] for f in run["frames"]},
                         {"fb": [0, 2], "bg": [2, 8], "obs": [8, 10]})
        self.assertEqual([(t["at_us"], t["held_variance"], t["loss"]) for t in run["ticks"]],
                         [(5, "1", "1"), (8, "1", "1")])
        self.assertEqual(run["view"]["receipts"],
                         [{"kind": "queue_feedback", "received_us": 2, "source_us": 0, "wire_symbol": 0}])
        status, shown, _ = call(FEEDBACK, "--run", run["id"])
        self.assertEqual((status, json.loads(shown)), (0, run))
        status, shown, error = call(FEEDBACK, "--run", "5-8/exclusive/silent/fast/nowhere")
        self.assertEqual((status, shown), (2, ""))
        self.assertIn("no run", error)

    def test_summary_table_reads_the_same_record(self):
        text = summary_text(self.feedback)
        self.assertIn("calendar (5, 8) us", text)
        rows = [line.split() for line in text.splitlines() if line.strip().startswith(("exclusive", "progressive"))]
        self.assertEqual(rows[0], ["exclusive", "5/4", "3/2", "3/2", "1/4", "0", "-1/4", "0"])
        self.assertEqual(rows[3], ["progressive", "9/8", "9/8", "9/8", "0", "0", "0", "0"])
        self.assertIn("tick 4: receiver_a=A  receiver_b=-", summary_text(self.trace))
        self.assertEqual(call(FEEDBACK, "--summary"), (0, text + "\n", ""))

    def test_rendering_is_valid_json_with_one_row_per_line(self):
        rendered = dumps(self.feedback)
        self.assertEqual(json.loads(rendered), self.feedback)
        self.assertIn('{"at_us": 3, "event": "register", "frame": "obs", "phase": "SAMPLE"}', rendered)


class ReviewCounterexampleTests(unittest.TestCase):
    """Inputs from the Codex delivery review of 57cdbf7, kept as regressions."""

    def test_zero_byte_broadcast_cannot_carry_the_queue_bit(self):
        document = {**json.loads(FEEDBACK.read_bytes()), "calendars": [[5, 9]]}
        (entry,) = replay_record(json.dumps(document).encode())["summary"]
        self.assertEqual([entry["cells"]["exclusive"][p]["optimal_loss"] for p in ("silent", "uninformative",
                                                                                  "queue_bit")],
                         ["5/4", "3/2", "3/2"])
        self.assertEqual(entry["comparison"]["exclusive"]["net_gain"], "-1/4")
        empty = {**document, "broadcast": {**document["broadcast"], "payload_bytes": 0}}
        with self.assertRaisesRegex(ValueError, "^broadcast: content with 2 possible symbols needs a payload byte"):
            replay_record(json.dumps(empty).encode())
        with tempfile.TemporaryDirectory() as folder:
            path, output = Path(folder) / "empty.json", Path(folder) / "record.json"
            path.write_text(json.dumps(empty), encoding="utf-8")
            status, shown, error = call(path, "--output", output)
            self.assertEqual((status, shown, output.exists()), (2, "", False))
            self.assertIn("broadcast: content with 2 possible symbols needs a payload byte; "
                          "an empty payload delivers only the symbol 0", error)

    def test_an_empty_constant_notice_stays_a_legal_trace_input(self):
        document = json.loads(TRACE.read_bytes())
        filler = {**document["variants"][2]["insert"][0], "payload_bytes": 0}
        record = replay_record(json.dumps({**document, "variants": [{"name": "empty", "insert": [filler]}]}).encode())
        (variant,) = record["variants"]
        self.assertEqual({f["id"]: (f["start_us"], f["end_us"]) for f in variant["frames"]},
                         {"F": (0, 1), "A": (1, 4), "B": (4, 7)})
        self.assertEqual(variant["ledger"]["feedback"], 1)


class SecondReviewTests(unittest.TestCase):
    """The acceptance table of the second NET-001 delivery review, ruled by decision 0004."""

    @staticmethod
    def silent_exclusive_with_notices(early, late):
        document = json.loads(FEEDBACK.read_bytes())
        document["calendars"] = [[5, 10]]
        for state, symbol in zip(document["states"], (early, late)):
            state["background"].insert(0, {"id": "notice", "kind": "ack", "source": "arbiter",
                                           "receivers": ["sensor"], "ready_us": 0, "header_bytes": 1,
                                           "payload_bytes": 0, "content": symbol})
        (calendar,) = replay_record(json.dumps(document).encode())["calendars"]
        return next(c for c in calendar["cells"] if (c["mode"], c["protocol"]) == ("exclusive", "silent"))

    def test_an_empty_ack_preset_cannot_separate_the_hidden_states(self):
        same, different = self.silent_exclusive_with_notices(7, 7), self.silent_exclusive_with_notices(7, 8)
        self.assertEqual(same["information_sets"], different["information_sets"])
        for cell in (same, different):
            self.assertEqual((len(cell["information_sets"]), cell["optimal_loss"]), (1, "5/4"))
            self.assertEqual(cell["information_sets"][0]["view"]["receipts"],
                             [{"kind": "ack", "received_us": 1, "source_us": 0, "wire_symbol": 0}])
        for state, preset in (("early", 7), ("late", 8)):
            run = next(r for r in different["policies"][0]["runs"] if r["state"] == state)
            notice = next(f for f in run["frames"] if f["id"] == "notice")
            with self.subTest(state=state):
                self.assertEqual((notice["kind"], notice["start_us"], notice["end_us"], notice["delivered_us"]),
                                 ("ack", 0, 1, 1))
                self.assertEqual((notice["content"], notice["wire_symbol"], run["ledger"]["ack"]), (preset, 0, 1))

    def test_protocol_symbols_must_fit_the_payload_in_inputs_and_records(self):
        document = json.loads(TRACE.read_bytes())

        def with_ack(payload, symbol):
            ack = {"id": "K", "kind": "ack", "source": "receiver_a", "receivers": ["node_a"], "ready_us": 0,
                   "header_bytes": 1, "payload_bytes": payload, "content": symbol}
            return json.dumps({**document, "variants": [{"name": "ack", "insert": [ack]}]}).encode()

        for payload, symbol in ((1, 255), (2, 256), (0, 256)):
            (variant,) = replay_record(with_ack(payload, symbol))["variants"]
            frame = next(f for f in variant["frames"] if f["id"] == "K")
            start = next(e for e in variant["events"] if (e["frame"], e["event"]) == ("K", "start"))
            delivered = symbol if payload else 0
            with self.subTest(payload=payload, symbol=symbol):
                self.assertEqual((frame["content"], frame["wire_symbol"], start["wire_symbol"]),
                                 (symbol, delivered, delivered))
        with self.assertRaisesRegex(ValueError, r"^variants\[0\]\.insert\[0\]: symbol 256 needs 9 bits"):
            replay_record(with_ack(1, 256))

    def test_a_sensing_result_without_payload_is_rejected_at_the_scenario_entry(self):
        document = {**json.loads(FEEDBACK.read_bytes()), "calendars": [[5, 9]]}
        (entry,) = replay_record(json.dumps(document).encode())["summary"]
        self.assertEqual(entry["comparison"]["exclusive"]["net_gain"], "-1/4")
        empty = {**document, "sensor": {**document["sensor"], "payload_bytes": 0}}
        message = "sensor: payload_bytes must be at least 1: a sensing result carries an estimate"
        with self.assertRaisesRegex(ValueError, f"^{message}$"):
            replay_record(json.dumps(empty).encode())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty_estimate.json"
            path.write_text(json.dumps(empty), encoding="utf-8")
            status, shown, error = call(path, "--summary")
            self.assertEqual((status, shown), (2, ""))
            self.assertTrue(error.rstrip().endswith(message), error)


def json_paths(value, prefix=()):
    yield prefix
    if isinstance(value, dict):
        for key, item in value.items():
            yield from json_paths(item, prefix + (key,))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from json_paths(item, prefix + (index,))


def substituted(document, path, value):
    if not path:
        return value
    clone = json.loads(json.dumps(document))
    target = clone
    for step in path[:-1]:
        target = target[step]
    target[path[-1]] = value
    return clone


class InputDiagnosticsTests(unittest.TestCase):
    UNKNOWN = "expected an input whose experiment is channel_trace or paid_feedback"

    def test_experiment_values_of_any_json_type_get_the_unknown_experiment_diagnostic(self):
        for value in ("other", [], {}, None, 1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, f"^{self.UNKNOWN}$"):
                replay_record(json.dumps({"experiment": value}).encode())
        with tempfile.TemporaryDirectory() as folder:
            for name, value in (("list", []), ("object", {})):
                path = Path(folder) / f"{name}.json"
                path.write_text(json.dumps({"experiment": value}), encoding="utf-8")
                status, shown, error = call(path)
                with self.subTest(value=value):
                    self.assertEqual((status, shown), (2, ""))
                    self.assertTrue(error.rstrip().endswith(self.UNKNOWN), error)
            result = replay(Path(folder) / "list.json", cwd=folder)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn(b"Traceback", result.stderr)

    def test_every_json_value_in_every_input_position_is_replayed_or_diagnosed(self):
        # Any decodable input either replays or raises the ValueError that the command reports with
        # exit status 2; no other exception may escape the input checks.
        substitutes = (None, True, 0, -1, 1.5, "x", "", [], {}, [[]], [{}], {"a": 1})
        outcomes = {"replayed": 0, "diagnosed": 0}
        for case in (TRACE, FEEDBACK):
            document = json.loads(case.read_bytes())
            for path in list(json_paths(document)):
                for value in substitutes:
                    raw = json.dumps(substituted(document, path, value)).encode()
                    try:
                        replay_record(raw)
                        outcomes["replayed"] += 1
                    except ValueError:
                        outcomes["diagnosed"] += 1
                    except Exception as error:
                        self.fail(f"{case.name} {list(path)} = {value!r}: {type(error).__name__}: {error}")
        self.assertGreater(outcomes["replayed"], 0)
        self.assertGreater(outcomes["diagnosed"], 1000)


class InputValidationTests(unittest.TestCase):
    def test_example_inputs_load_as_the_specified_configurations(self):
        self.assertEqual(load_paid_feedback(FEEDBACK.read_bytes()), STANDARD)
        physical, variants, ticks, end = load_channel_trace(TRACE.read_bytes())
        self.assertEqual((physical.rate_bits_per_us, physical.overhead_us, ticks, end), (8, 0, (4, 8), 8))
        self.assertEqual([[f.frame_id for f in frames] for _, frames in variants], [["A", "B"], ["F", "A", "B"],
                                                                                    ["F", "A", "B"]])

    def test_rejects_malformed_inputs_without_publishing(self):
        trace, feedback = json.loads(TRACE.read_bytes()), json.loads(FEEDBACK.read_bytes())
        frame = trace["frames"][0]
        empty_bit = {**trace, "variants": [{"name": "empty_bit", "insert": [
            {**trace["variants"][1]["insert"][0], "payload_bytes": 0}]}]}
        bad_inputs = [
            {**trace, "schema_version": 2}, {**trace, "experiment": "other"}, {**trace, "extra": 1},
            {**trace, "frames": [{**frame, "kind": "beacon"}]},
            {**trace, "frames": [{**frame, "ready_us": 1.0}]},
            {**trace, "frames": [{**frame, "receivers": "receiver_a"}]},
            {**trace, "frames": [{**frame, "kind": "grant"}]},
            {**trace, "frames": [{**frame, "kind": "grant", "content": "queue_bit"}]},
            {**trace, "variants": [trace["variants"][0], trace["variants"][0]]},
            empty_bit,
            {**trace, "control_ticks_us": [8, 4]},
            {**feedback, "states": [{**feedback["states"][0], "probability": 0.5}, feedback["states"][1]]},
            {**feedback, "states": feedback["states"][:1]},
            {**feedback, "calendars": [[5, 8, 10]]},
            {**feedback, "estimation": {**feedback["estimation"], "tick_weights": ["1", "-1"]}},
            {**feedback, "sensor": {**feedback["sensor"], "fast_ready_us": 2}},
            {**feedback, "broadcast": {**feedback["broadcast"], "filler_symbol": -1}},
            [],
        ]
        for data in bad_inputs:
            with self.subTest(data=str(data)[:80]), self.assertRaises(ValueError):
                replay_record(json.dumps(data).encode())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replay_record(FEEDBACK.read_bytes().replace(b'"horizon_us": 12', b'"horizon_us": 12, "horizon_us": 13'))
        with self.assertRaisesRegex(ValueError, r"^variants\[0\]\.insert\[0\]: content with 2 possible symbols needs a payload byte"):
            replay_record(json.dumps(empty_bit).encode())
        for end in ("8", None, [8]):
            with self.subTest(end=end), self.assertRaisesRegex(ValueError, "^observation_end_us must be"):
                replay_record(json.dumps({**trace, "observation_end_us": end}).encode())
        with self.assertRaisesRegex(ValueError, "^sensor: receiver must be a nonempty string"):
            replay_record(json.dumps({**feedback, "sensor": {**feedback["sensor"], "receiver": ["follower"]}}).encode())
        with tempfile.TemporaryDirectory() as folder:
            invalid, output = Path(folder) / "bad.json", Path(folder) / "record.json"
            invalid.write_text(json.dumps({**feedback, "horizon_us": 1}), encoding="utf-8")
            result = replay(invalid, "--output", output, cwd=folder)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())
            self.assertNotIn(b"Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
