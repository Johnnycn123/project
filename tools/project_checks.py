"""Repository-level checks for the task registry and static package dependencies."""

from __future__ import annotations

import ast
import json
import re
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path


OPEN_STATES = {"ready", "in_progress", "in_review", "changes_requested"}
TRANSITIONS = {
    "ready": {"in_progress", "deferred"},
    "in_progress": {"in_review", "deferred"},
    "in_review": {"accepted", "changes_requested", "deferred"},
    "changes_requested": {"in_progress", "deferred"},
    "accepted": {"in_review"},
    "deferred": {"ready"},
}
PACKAGE = "autonomy_lab"
LEGACY_ACCEPTANCES = frozenset({"REF-001", "NET-001", "STUDY-001", "STUDY-002", "STUDY-003", "STUDY-004"})
# Decision 0009: either agent may develop or review; independence rests on distinct conversation contexts.
AGENTS = ("Claude", "Codex")


def context_id(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def project_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError(f"expected a repository-relative file: {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"missing file or path outside the repository: {name}")
    return path


def check_review(path: Path, task: dict) -> None:
    review = read_json(path)
    if not isinstance(review, dict) or (
        review.get("task"), review.get("reviewer"), review.get("verdict")
    ) != (task["id"], task["reviewer"], "accepted"):
        raise ValueError(f"{path.name}: acceptance must identify the task, reviewer and verdict")
    if not (task["id"] in LEGACY_ACCEPTANCES and (task["developer"], task["reviewer"]) == ("Claude", "Codex")):
        reviewer = review.get("review_context")
        if not context_id(reviewer) or reviewer in task["implementation_contexts"]:
            raise ValueError(f"{path.name}: independent review context required")
        if not isinstance(review.get("counterexample"), str) or not review["counterexample"].strip():
            raise ValueError(f"{path.name}: record an attempted counterexample and its outcome")
    revision = review.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision):
        raise ValueError(f"{path.name}: record the full reviewed revision")
    checks = review.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError(f"{path.name}: record the checks that were run")
    for check in checks:
        if not isinstance(check, dict) or not all(
            isinstance(check.get(key), str) and check[key].strip() for key in ("command", "outcome")
        ):
            raise ValueError(f"{path.name}: each check needs a command and an outcome")


def check_registry(root: Path, state: dict) -> None:
    if type(state.get("schema_version")) is not int or state["schema_version"] != 2:
        raise ValueError("unsupported task registry version")
    for key in ("research_plan", "context", "architecture"):
        project_file(root, state[key])
    decisions = state["decisions"]
    if not isinstance(decisions, list) or not decisions or len(set(decisions)) != len(decisions):
        raise ValueError("expected a nonempty list of distinct decisions")
    for decision in decisions:
        project_file(root, decision)

    seen = set()
    open_tasks = set()
    if not isinstance(state["tasks"], list):
        raise ValueError("tasks must be a list")
    for task in state["tasks"]:
        task_id = task["id"]
        if not re.fullmatch(r"[A-Z][A-Z0-9]*-[0-9]+", task_id) or task_id in seen:
            raise ValueError(f"invalid or duplicate task ID: {task_id}")
        seen.add(task_id)
        if task["spec"] != f"docs/work/{task_id}.md":
            raise ValueError(f"{task_id}: expected a matching task specification")
        project_file(root, task["spec"])
        status = task["status"]
        legacy = task_id in LEGACY_ACCEPTANCES and (task["developer"], task["reviewer"]) == ("Claude", "Codex")
        if task["developer"] not in AGENTS or task["reviewer"] not in AGENTS:
            raise ValueError(f"{task_id}: invalid project roles")
        if not legacy:
            ids = task.get("implementation_contexts")
            if (not isinstance(ids, list) or not all(map(context_id, ids)) or len(set(ids)) != len(ids)
                    or (status not in ("ready", "deferred") and not ids)):
                raise ValueError(f"{task_id}: register distinct implementation contexts")
        prior = task["prior_states"]
        if not isinstance(prior, list):
            raise ValueError(f"{task_id}: prior_states must be a list")
        history = [*prior, status]
        if history[0] != "ready" or any(
            after not in TRANSITIONS.get(before, set()) for before, after in zip(history, history[1:])
        ):
            raise ValueError(f"{task_id}: illegal task transition in {history}")
        if status in OPEN_STATES:
            open_tasks.add(task_id)
        if status == "accepted":
            if task["review_record"] != f"docs/reviews/{task_id}.json":
                raise ValueError(f"{task_id}: an accepted task requires its review record")
            check_review(project_file(root, task["review_record"]), task)
        elif task["review_record"] is not None:
            raise ValueError(f"{task_id}: acceptance evidence belongs to an accepted task")

    current = state["current_task"]
    if (open_tasks and current not in open_tasks) or (not open_tasks and current is not None):
        raise ValueError("current_task must identify an open task, or be null when none are open")


def imported_components(source: str, package_context: str, filename: str) -> set[str]:
    targets = set()
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            name = "." * node.level + (node.module or "")
            base = resolve_name(name, package_context)
            names = [f"{base}.{alias.name}" for alias in node.names] if base == PACKAGE else [base]
        else:
            continue
        for name in names:
            if name == PACKAGE:
                targets.add("__init__")
            elif name.startswith(PACKAGE + "."):
                targets.add(name.split(".")[1])
    return targets


def check_dependencies(package: Path, allowed: dict) -> None:
    paths = sorted(package.rglob("*.py"))
    components = {path.relative_to(package).with_suffix("").parts[0] for path in paths}
    if components != set(allowed):
        raise ValueError(f"component list differs from package: {sorted(components ^ set(allowed))}")
    for component, targets in allowed.items():
        if not isinstance(targets, list) or len(targets) != len(set(targets)) or not set(targets) <= components:
            raise ValueError(f"{component}: invalid dependency declaration")
    try:
        tuple(TopologicalSorter(allowed).static_order())
    except CycleError as error:
        raise ValueError(f"cyclic package dependency: {error.args[-1]}") from error
    for path in paths:
        relative = path.relative_to(package)
        component = relative.with_suffix("").parts[0]
        context = ".".join((PACKAGE, *relative.parent.parts))
        targets = imported_components(path.read_text(encoding="utf-8"), context, str(relative))
        forbidden = targets - {component} - set(allowed[component])
        if forbidden:
            raise ValueError(f"{relative}: {component} may not import {sorted(forbidden)}")
