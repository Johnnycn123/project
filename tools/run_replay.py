"""Replay a NET-001 input with the package entry point from an uninstalled checkout."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from autonomy_lab.replay import main

    raise SystemExit(main())
