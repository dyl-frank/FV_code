"""Part 3 TS1 studies with the mesh levels and times used by Part 2."""
import importlib.util
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests" / "Part_3" / "TS1"
DATA = TESTS / "refinement" / "data"
FIG = TESTS / "refinement" / "figures"
TAB = TESTS / "refinement" / "tables"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))

TS1 = {
    "T1": ("P3.1", "P3.1Converg.py", [25, 50, 100, 200, 400, 800], 1.0, None, ["q"]),
    "T2": ("P3.2", "P3.2Converg.py", [100, 200, 400, 800, 1600, 3200], 2.0, None, ["q"]),
    "T3": ("P3.3", "P3.3Converg.py", [50, 100, 200, 400, 800, 1600], 1.0, None, ["q"]),
    "T4": ("P3.4", "P3.4Converg.py", [40, 80, 160, 320], 6.0 * np.sqrt(2.0), None, ["q"]),
    "T8": ("P3.8", "P3.8Converg.py", [100, 200, 400, 800, 1600, 3200], 0.4,
           lambda m: 0.4, ["q"]),
    "T10": ("P3.10", "P3.10Converg.py", [100, 200, 400, 800, 1600, 3200], 2.0,
            lambda m: 0.4 / m.MAX_SPEED, ["rho", "rho_v"]),
    "T14": ("P3.14", "P3.14Converg.py", [100, 200, 400, 800, 1600, 3200], 0.2,
            lambda m: 0.4 / m.MAX_SPEED, ["rho", "rho_v", "rho_E"]),
    "T16": ("P3.16", "P3.16Converg.py", [40, 80, 160, 320], 5.0 * np.sqrt(5.0),
            lambda m: m.DT_OVER_H, ["rho", "rho_v1", "rho_v2", "rho_E"]),
}


def ts1_module(name):
    folder, script = TS1[name][:2]
    spec = importlib.util.spec_from_file_location(f"part3_ts1_{name}", TESTS / folder / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ts1_builder(name):
    mod = ts1_module(name)
    factory = mod.build if name in ("T4", "T16") else mod.make_build(2)

    def build(n):
        stepper = factory(n)
        if stepper.riemann_solver.p != 2:
            raise ValueError(f"{name}: expected p=2")
        return stepper
    return build
