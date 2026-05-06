"""Build offline, install into a fresh environment, and exercise the published CLI."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    case = root / "examples" / "two_tick.json"
    with tempfile.TemporaryDirectory(prefix="autonomy-wheel-") as folder:
        work = Path(folder)
        source, wheels, environment = work / "source", work / "wheels", work / "env"
        shutil.copytree(root / "src", source / "src",
                        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        for name in ("pyproject.toml", "README.md"):
            shutil.copy2(root / name, source / name)
        python = [sys.executable, "-I", "-B"]
        pip = python + ["-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir"]
        subprocess.run(pip + ["wheel", "--no-index", "--no-deps", "--no-build-isolation",
                              "--wheel-dir", wheels, source], cwd=work, check=True)
        built = list(wheels.glob("*.whl"))
        if len(built) != 1:
            raise RuntimeError(f"expected exactly one wheel; found {len(built)}")
        subprocess.run(python + ["-m", "venv", "--without-pip", environment], cwd=work, check=True)
        scripts = environment / ("Scripts" if os.name == "nt" else "bin")
        installed_python = scripts / ("python.exe" if os.name == "nt" else "python")
        subprocess.run(pip + ["--python", installed_python, "install", "--no-index", "--no-deps", built[0]],
                       cwd=work, check=True)
        entry = scripts / ("autonomy-reference.exe" if os.name == "nt" else "autonomy-reference")
        clean_env = {key: value for key, value in os.environ.items() if key.upper() != "PYTHONPATH"}
        installed = subprocess.check_output([entry, case], cwd=work, env=clean_env)
        checkout = subprocess.check_output(python + [root / "tools" / "run_reference.py", case], cwd=work)
        if json.loads(installed) != json.loads(checkout):
            raise RuntimeError("installed and source CLIs produced different reference records")
        print(f"Verified {built[0].name} and its installed CLI with Python {sys.version.split()[0]}.")


if __name__ == "__main__":
    main()
