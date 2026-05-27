import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from autonomy_lab import experiment
from autonomy_lab.experiment import load_case, save_record


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "examples" / "two_tick.json"
RUN = ROOT / "tools" / "run_reference.py"


class ExperimentTests(unittest.TestCase):
    def test_cli_repeats_from_clean_directory_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            command = [sys.executable, "-I", "-B", str(RUN), str(CASE)]
            first = subprocess.check_output(command, cwd=folder)
            second = subprocess.check_output(command, cwd=folder)
            self.assertEqual(first, second)
            record = json.loads(first)
            self.assertEqual(record["evidence_kind"], "analytic_reference")
            self.assertEqual(record["losses"]["exclusive"]["feedback_value"], "1/8")
            self.assertEqual(record["losses"]["progressive"]["feedback_value"], "0")
            self.assertEqual(record["provenance"]["input_sha256"], hashlib.sha256(CASE.read_bytes()).hexdigest())
            self.assertRegex(record["provenance"]["package_source_sha256"], r"^[a-f0-9]{64}$")
            path = Path(folder) / "runs" / "case.json"
            for _ in range(2):
                subprocess.run(command + ["--output", str(path)], check=True, capture_output=True, cwd=folder)
            self.assertEqual(json.loads(path.read_bytes()), record)

    def test_cli_fails_on_malformed_case_without_publishing(self):
        with tempfile.TemporaryDirectory() as folder:
            invalid, output = Path(folder) / "bad.json", Path(folder) / "record.json"
            invalid.write_text("{}", encoding="utf-8")
            result = subprocess.run([sys.executable, "-B", str(RUN), str(invalid), "--output", str(output)],
                                    cwd=folder, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())
            self.assertNotIn(b"Traceback", result.stderr)

    def test_concurrent_identical_publications_and_conflicting_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda _: save_record(path, b'{"a":1}'), range(8)))
            with self.assertRaisesRegex(ValueError, "different content"):
                save_record(path, b"conflicting")
            self.assertEqual(path.read_bytes(), b'{"a":1}')
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_conflicting_concurrent_writers_publish_one_complete_result(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contested.json"
            payloads = [bytes([i]) * 8192 for i in range(8)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                attempts = [pool.submit(save_record, path, data) for data in payloads]
            winners = []
            for data, attempt in zip(payloads, attempts):
                error = attempt.exception()
                if error is None:
                    winners.append(data)
                else:
                    self.assertIsInstance(error, ValueError)
            self.assertEqual(winners, [path.read_bytes()])
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_windows_sharing_denials_are_retried_and_elsewhere_fail_fast(self):
        def denied(times):
            attempts = []

            def operation():
                attempts.append(None)
                if len(attempts) <= times:
                    raise PermissionError(13, "Permission denied")
                return b"published"
            return operation, attempts

        with mock.patch.object(experiment.time, "sleep") as sleep:
            operation, attempts = denied(2)
            if os.name == "nt":
                self.assertEqual(experiment._retry_sharing(operation), b"published")
                self.assertEqual(len(attempts), 3)
                operation, attempts = denied(len(experiment._SHARING_RETRY_DELAYS) + 1)
                with self.assertRaises(PermissionError):
                    experiment._retry_sharing(operation)
                self.assertEqual(len(attempts), len(experiment._SHARING_RETRY_DELAYS) + 1)
            else:
                with self.assertRaises(PermissionError):
                    experiment._retry_sharing(operation)
                self.assertEqual((len(attempts), sleep.call_count), (1, 0))

    def test_rejects_unknown_duplicate_or_inexact_inputs(self):
        raw = CASE.read_bytes()
        doc = json.loads(raw)
        for change in ({"schema_version": True}, {"schema_version": 2}, {"extra": 0},
                       {"parameters": {}}, {"parameters": dict(doc["parameters"], early_probability=0.5)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_case(json.dumps({**doc, **change}).encode())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_case(raw.replace(b'"schema_version":', b'"schema_version": 1, "schema_version":'))
