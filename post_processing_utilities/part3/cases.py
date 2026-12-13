"""Saved-output definitions for tests/Part_3/TS1 only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests" / "Part_3" / "TS1"
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIG = HERE / "figures"
TAB = HERE / "tables"

# name -> (test directory, primary scalar field, axis label)
TS1 = {
    "T1": ("P3.1", "q", r"$q$"),
    "T2": ("P3.2", "q", r"$q$"),
    "T3": ("P3.3", "q", r"$q$"),
    "T4": ("P3.4", "q", r"$q$"),
    "T8": ("P3.8", "q", r"$q$"),
    "T10": ("P3.10", "eta", r"$\eta$"),
    "T14": ("P3.14", "rho", r"$\rho$"),
    "T16": ("P3.16", "rho", r"$\rho$"),
}


def selected(names):
    """Validate explicit selections; default to all TS1 cases."""
    unknown = set(names) - TS1.keys()
    if unknown:
        raise ValueError(f"Unknown TS1 cases: {', '.join(sorted(unknown))}")
    return list(dict.fromkeys(names)) if names else list(TS1)
