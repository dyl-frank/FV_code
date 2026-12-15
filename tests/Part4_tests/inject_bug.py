"""Demonstrate that the Part 4 tests catch plausible bugs (Section 5 testing requirement).

    python tests/Part4_tests/inject_bug.py

For each bug below: copy src/ to a temporary folder, apply the bug to the copy (src/ itself is
never modified), run test_part4.py against the copy (FV_SRC), and record which tests fail.
Then the clean source is tested again. The summary is printed and written to
inject_bug_results.txt next to this file.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TESTS = HERE / "test_part4.py"

BUGS = [
    ("inward normals: simplex normals point into the cell (sign error)",
     "mesh.py", "raw_normals = -gradients", "raw_normals = gradients"),
    ("missing 1/d! in the simplex area (triangle area = |det J| instead of |det J|/2)",
     "mesh.py", "self.cell_volumes = np.abs(jacobian_det) / factorial(dim)",
     "self.cell_volumes = np.abs(jacobian_det)"),
    ("slip wall loses the pressure on the wall (factor 1/2 on the wall pressure flux)",
     "CLAW.py", "flux[1:-1] = P * n", "flux[1:-1] = 0.5 * P * n"),
]


def run_tests(src):
    env = dict(os.environ, FV_SRC=str(src), MPLBACKEND="Agg")
    out = subprocess.run([sys.executable, str(TESTS)], env=env, capture_output=True, text=True)
    text = out.stdout + out.stderr
    failed = sorted(set(re.findall(r"^(?:FAIL|ERROR): (\w+)", text, re.M)))
    summary = re.findall(r"^(Ran \d+ tests.*|OK.*|FAILED.*)$", text, re.M)
    return failed, " / ".join(summary)


def main():
    lines = []
    for title, fname, old, new in BUGS:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            shutil.copytree(ROOT / "src", src, ignore=shutil.ignore_patterns("__pycache__"))
            text = (src / fname).read_text(encoding="utf-8")
            assert text.count(old) == 1, f"bug site not found exactly once: {old}"
            (src / fname).write_text(text.replace(old, new), encoding="utf-8")
            failed, summary = run_tests(src)
        lines += [f"BUG: {title}", f"  {fname}:  {old}  ->  {new}", f"  {summary}",
                  "  failing tests: " + (", ".join(failed) if failed else "NONE (bug not caught!)"), ""]
    failed, summary = run_tests(ROOT / "src")
    lines += ["CLEAN source (bug reverted):", f"  {summary}",
              "  failing tests: " + (", ".join(failed) if failed else "none")]
    report = "\n".join(lines)
    print(report)
    (HERE / "inject_bug_results.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
