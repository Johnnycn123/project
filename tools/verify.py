"""Offline verification entry point shared by developers, review and CI."""

import sys
import unittest
from pathlib import Path


def main() -> int:
    if sys.version_info < (3, 10):
        print("Verification requires Python 3.10 or newer.", file=sys.stderr)
        return 2
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "tools"))
    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    if not suite.countTestCases():
        print("No tests discovered.", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())
