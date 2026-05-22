"""Validate versioned inputs and publish portable evidence records."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import tempfile
import time
from dataclasses import fields
from fractions import Fraction
from pathlib import Path

from .reference import TwoTickCase, two_tick_losses


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(raw: bytes) -> object:
    """Decode a UTF-8 JSON input, rejecting duplicate keys at any depth."""
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_keys)


def rational(token: object, name: str) -> Fraction:
    """Read an exact integer or rational string such as '1/2'."""
    if not isinstance(token, str) or not re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", token):
        raise ValueError(f"{name} must be an integer or rational string such as '1/2'")
    return Fraction(token)


def load_case(raw: bytes) -> TwoTickCase:
    data = read_json(raw)
    if not isinstance(data, dict) or set(data) != {"schema_version", "parameters"}:
        raise ValueError("expected schema_version and parameters")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("unsupported input schema_version (expected 1)")
    parameters = data["parameters"]
    expected = {field.name for field in fields(TwoTickCase)}
    if not isinstance(parameters, dict) or set(parameters) != expected:
        raise ValueError("expected exactly these parameters: " + ", ".join(sorted(expected)))
    return TwoTickCase(**{name: rational(token, name) for name, token in parameters.items()})


def _source_digest() -> str:
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def provenance(raw: bytes) -> dict:
    """Identify the input bytes, the package source and the interpreter behind a record."""
    return {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "package_source_sha256": _source_digest(),
        "python": platform.python_version(),
        "operating_system": platform.system(),
    }


def reference_record(raw: bytes) -> dict:
    case = load_case(raw)
    results = {}
    for mode, progressive in (("exclusive", False), ("progressive", True)):
        losses = two_tick_losses(case, progressive=progressive)
        results[mode] = {
            "no_advance_feedback": str(losses.no_advance_feedback),
            "free_current_queue": str(losses.free_current_queue),
            "feedback_value": str(losses.feedback_value),
        }
    return {
        "schema_version": 1,
        "experiment": "two_tick",
        "evidence_kind": "analytic_reference",
        "parameters": {name: str(value) for name, value in vars(case).items()},
        "provenance": provenance(raw),
        "losses": results,
    }


# While another writer's rename or read holds the destination, Windows denies access instead of
# reporting the name as taken. The denial clears within milliseconds, so it is retried.
_SHARING_RETRY_DELAYS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def _retry_sharing(operation):
    for delay in _SHARING_RETRY_DELAYS:
        try:
            return operation()
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(delay)
    return operation()


def save_record(path: Path, payload: bytes) -> None:
    """Publish a complete file without replacing a different run under the same name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as pending:
            pending.write(payload)
        try:
            # Windows rename refuses an existing destination. POSIX rename replaces it.
            if os.name == "nt":
                _retry_sharing(lambda: os.rename(temp, path))
            else:
                os.link(temp, path)
        except FileExistsError:
            if _retry_sharing(path.read_bytes) != payload:
                raise ValueError(f"record already exists with different content: {path}") from None
    finally:
        _retry_sharing(lambda: temp.unlink(missing_ok=True))
