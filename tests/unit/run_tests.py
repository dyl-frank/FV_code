"""Run all unit tests, or just Part3/Part5, with concise failure reports.

    python tests/unit/run_tests.py
    python tests/unit/run_tests.py Part3
    python tests/unit/run_tests.py Part5
"""
import argparse
from pathlib import Path
import unittest

from unit_test_support import CompactTestRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", nargs="?", choices=("Part3", "Part5"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.discover(str(root / args.part if args.part else root))
    result = CompactTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
