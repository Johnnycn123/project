"""Run the same package entry point directly from an uninstalled checkout."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from autonomy_lab.cli import main

    raise SystemExit(main())
