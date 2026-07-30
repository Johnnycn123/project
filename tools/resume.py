"""Print the current repository handoff without opening historical reports or running jobs."""
import subprocess
from pathlib import Path

from project_checks import check_registry, read_json


def handoff(root, state):
    check_registry(root, state)
    if state["current_task"] is None:
        return "无活动任务。按 CONTRIBUTING.md 登记下一个研究问题。"
    task = next(t for t in state["tasks"] if t["id"] == state["current_task"])
    spec = (root / task["spec"]).read_text(encoding="utf-8")
    section = spec.partition("\n## 接续\n")[2].split("\n## ", 1)[0].strip()
    role = "独立审查，所有实现上下文禁签" if task["status"] == "in_review" else "开发"
    return "\n".join([f'{task["id"]}  {task["status"]}  {role}  {task["spec"]}',
                      section or "见当前任务书。"])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(root, flush=True)
    subprocess.run(["git", "status", "--short", "--branch", "--untracked-files=normal"], cwd=root, check=True)
    subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True)
    print(handoff(root, read_json(root / "project/state.json")))
