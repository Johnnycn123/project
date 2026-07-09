"""Run the STUDY-002 revision commands from an uninstalled checkout."""

import sys
from pathlib import Path

# At module level, so that spawned worker processes can import the package too.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from autonomy_lab.study2_revision import main

    raise SystemExit(main())
