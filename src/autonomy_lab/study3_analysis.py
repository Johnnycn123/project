"""STUDY-003 analysis, tables, figures and replays: modules here read stored records and cannot change a run."""

from __future__ import annotations


def register(commands) -> None:
    """Add this module's subcommands to the STUDY-003 command line."""


def analyze(protocol: dict, protocol_sha256: str, directory) -> dict:
    raise NotImplementedError("the STUDY-003 analysis is not written yet")
