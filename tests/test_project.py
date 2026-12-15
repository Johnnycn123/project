import copy
import json
import re
import tempfile
import unittest

from resume import handoff
from pathlib import Path
from urllib.parse import unquote, urlsplit

from project_checks import check_dependencies, check_registry, imported_components, project_file, read_json


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "project" / "state.json"


class ProjectContractTests(unittest.TestCase):
    def test_current_registry_and_package_boundaries(self):
        check_registry(ROOT, read_json(STATE))
        check_dependencies(ROOT / "src" / "autonomy_lab", read_json(ROOT / "project" / "dependencies.json"))

    def test_onboarding_documents_resolve_local_links(self):
        docs = [ROOT / name for name in ("README.md", "AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md")]
        docs.extend((ROOT / "docs").rglob("*.md"))
        for doc in docs:
            for target in re.findall(r"\[[^\]\n]+\]\(([^)\n]+)\)", doc.read_text(encoding="utf-8")):
                link = urlsplit(target.strip("<>"))
                if not link.scheme and link.path:
                    with self.subTest(doc=doc.name, href=target):
                        project_file(ROOT, str(doc.parent.relative_to(ROOT) / unquote(link.path)))

    def test_registry_rejects_orphaned_tasks_and_self_review(self):
        state = read_json(STATE)
        # Use a fixture independent of the active ticket in future checkouts.
        fixture = {
            "id": "QA-1", "spec": "docs/work/QA-1.md", "status": "ready",
            "prior_states": [], "developer": "Codex", "reviewer": "Codex", "review_record": None,
            "implementation_contexts": ["01234567-89ab-cdef-0123-456789abcdef"],
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            spec = root / fixture["spec"]
            spec.parent.mkdir(parents=True)
            spec.write_text("# Title\n## 接续\nnext step\n## History\nold", encoding="utf-8")
            state.update(research_plan=fixture["spec"], context=fixture["spec"], architecture=fixture["spec"],
                         decisions=[fixture["spec"]], tasks=[fixture], current_task="QA-1")
            check_registry(root, state)
            task = {**fixture, "status": "in_review",
                    "prior_states": ["ready", "in_progress", "in_review", "changes_requested", "in_progress"]}
            message = handoff(root, {**state, "tasks": [task]})
            self.assertIn("独立审查", message)
            self.assertIn("next step", message)
            self.assertNotIn("old", message)
            with self.assertRaisesRegex(ValueError, "illegal task transition"):
                check_registry(root, {**state, "tasks": [{**task, "prior_states": ["ready"]}]})
            for field, value in (("status", "done"), ("reviewer", "Someone"), ("developer", "Someone"),
                                 ("implementation_contexts", ["invalid"]), ("spec", "unknown.md"),
                                 ("status", "accepted"), ("review_record", "invented.json")):
                bad = copy.deepcopy(state)
                bad["tasks"][0][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    check_registry(root, bad)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                check_registry(root, {**state, "tasks": [fixture, fixture]})
            with self.assertRaisesRegex(ValueError, "current_task"):
                check_registry(root, {**state, "current_task": None})

    def test_acceptance_requires_an_identified_revision_and_check_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = {"id": "QA-1", "spec": "docs/work/QA-1.md", "status": "accepted",
                    "prior_states": ["ready", "in_progress", "in_review"],
                    "developer": "Codex", "reviewer": "Codex", "review_record": "docs/reviews/QA-1.json",
                    "implementation_contexts": ["01234567-89ab-cdef-0123-456789abcdef",
                                                "01234567-89ab-cdef-0123-456789abcdee"]}
            spec, review = root / task["spec"], root / task["review_record"]
            for path in (spec, review):
                path.parent.mkdir(parents=True)
            spec.touch()
            state = dict(schema_version=2, research_plan=task["spec"], architecture=task["spec"],
                         context=task["spec"], decisions=[task["spec"]], current_task=None, tasks=[task])
            with self.assertRaisesRegex(ValueError, "missing"):
                check_registry(root, state)
            witness = dict(task="QA-1", reviewer="Codex", verdict="accepted", revision="a" * 40,
                           review_context="abcdef12-3456-789a-bcde-f0123456789a", counterexample="rejected bad input",
                           checks=[dict(command="example verification", outcome="observed expected result")])
            review.write_text(json.dumps(witness), encoding="utf-8")
            for ids in ([], None, task["implementation_contexts"] * 2):
                with self.assertRaisesRegex(ValueError, "implementation contexts"):
                    check_registry(root, {**state, "tasks": [{**task, "implementation_contexts": ids}]})
            for change in ({"review_context": None}, {"counterexample": " "},
                           *({"review_context": uid} for uid in task["implementation_contexts"]),
                           {"revision": "abc"}, {"reviewer": "Someone"}, {"task": "QA-2"},
                           {"checks": []}, {"checks": [{"command": "verify", "outcome": " "}]}, {}):
                review.write_text(json.dumps({**witness, **change}), encoding="utf-8")
                with self.subTest(change=change):
                    if change:
                        with self.assertRaises(ValueError):
                            check_registry(root, state)
                    else:
                        check_registry(root, state)
            # Decision 0009: a Claude delivery reviewed by another Claude conversation passes only with a distinct context.
            claude = {**task, "developer": "Claude", "reviewer": "Claude"}
            claude_state = {**state, "tasks": [claude]}
            review.write_text(json.dumps({**witness, "reviewer": "Claude"}), encoding="utf-8")
            check_registry(root, claude_state)
            for change in ({"review_context": task["implementation_contexts"][0]}, {"reviewer": "Codex"},
                           {"counterexample": ""}):
                review.write_text(json.dumps({**witness, "reviewer": "Claude", **change}), encoding="utf-8")
                with self.subTest(claude=change), self.assertRaises(ValueError):
                    check_registry(root, claude_state)

    def test_rewritten_commit_references_keep_their_trees(self):
        """Decision 0009: every rewritten STUDY-005 commit keeps its tree; checked where the history is present."""
        import subprocess
        mapping = json.loads((ROOT / "studies/study_005/history_rewrite.json").read_text(encoding="utf-8"))
        self.assertTrue(mapping["commits"])
        for row in mapping["commits"]:
            present = subprocess.run(["git", "cat-file", "-e", f"{row['new']}^{{commit}}"], cwd=ROOT,
                                     capture_output=True).returncode == 0
            if not present:
                continue        # a shallow clone, as in continuous integration
            tree = subprocess.run(["git", "rev-parse", f"{row['new']}^{{tree}}"], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
            self.assertEqual(tree, row["tree"])

    def test_project_references_cannot_escape_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            outer = Path(folder)
            (outer / "elsewhere.md").touch()
            root = outer / "project"
            root.mkdir()
            with self.assertRaisesRegex(ValueError, "outside"):
                project_file(root, "../elsewhere.md")

    def test_dependency_guard_understands_relative_absolute_and_local_imports(self):
        for statement in ("from . import kernel as k", "from .kernel import Phase",
                          "import autonomy_lab.kernel as k", "from autonomy_lab import kernel",
                          "def f():\n    from autonomy_lab.kernel import Phase"):
            with self.subTest(statement=statement):
                self.assertEqual(imported_components(statement, "autonomy_lab", "test.py"), {"kernel"})
        self.assertEqual(imported_components("from .. import kernel", "autonomy_lab.policy", "sub.py"), {"kernel"})
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder)
            (package / "kernel.py").touch()
            (package / "policy.py").write_text("from . import kernel", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "may not import"):
                check_dependencies(package, {"kernel": [], "policy": []})
            with self.assertRaisesRegex(ValueError, "cyclic"):
                check_dependencies(package, {"kernel": ["policy"], "policy": ["kernel"]})
            check_dependencies(package, {"kernel": [], "policy": ["kernel"]})
