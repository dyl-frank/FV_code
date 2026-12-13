"""Generate final P3.6 biased-mesh convergence tables from summary.csv.

    python tests/Part_5/TS4/P3.6/table_boundary_layer.py

Write global and boundary-layer tables in text, LaTeX, and CSV formats.
Observed orders use h_layer, which halves at each refinement level.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from run_boundary_layer import COARSE_CELLS, LAYER_CELLS, NU, REFINE_START, load_study

CASE_DIR = Path(__file__).resolve().parent
NORMS = ("L1", "L2", "Linf")


def generate_tables(input_dir):
    study = load_study()
    from convergence import fitted_order, format_latex, format_table, observed_order

    with (input_dir / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(LAYER_CELLS):
        raise ValueError("Expected four completed refinement levels in summary.csv")
    for level, (row, layer_cells) in enumerate(zip(rows, LAYER_CELLS), start=1):
        expected = dict(level=level, nu=NU, p=2, refine_start=REFINE_START,
                        coarse_cells=COARSE_CELLS, layer_cells=layer_cells,
                        total_cells=COARSE_CELLS + layer_cells,
                        h_layer=(1 - REFINE_START) / layer_cells,
                        T=study["CASES"][NU][1])
        if any(not np.isclose(float(row[key]), value, rtol=1e-10, atol=1e-12)
               for key, value in expected.items()):
            raise ValueError(f"Level {level}: summary does not match the biased-mesh study")
    h = np.array([float(row["h_layer"]) for row in rows])
    paths = []
    for region in ("global", "layer"):
        errors = {norm: np.array([[float(row[f"{region}_{norm}"])] for row in rows])
                  for norm in NORMS}
        if any(not np.isfinite(value).all() or (value <= 0).any() for value in errors.values()):
            raise ValueError(f"{region}: errors must be finite and positive to compute orders")
        result = dict(n=list(LAYER_CELLS), ncells=[int(row["total_cells"]) for row in rows],
                      h=h, errors=errors, var_names=["q"], T_end=float(rows[-1]["T"]),
                      expected_order=2,
                      order={norm: observed_order(value, h) for norm, value in errors.items()},
                      fit={norm: np.array([fitted_order(value[:, 0], h)])
                           for norm, value in errors.items()})
        name = f"T6_nu{NU:.0e}_biased_{region}"
        metadata = (f"nu={NU:g}, p=2; {COARSE_CELLS} fixed cells on [0, {REFINE_START:g}].\n"
                    f"n = layer cells; ncells = total cells; h = boundary-layer spacing.\n"
                    f"Errors: {region}; exact cell averages; L1/L2 normalized by region volume.\n"
                    "Order = log(error_previous/error_current) / log(h_previous/h_current).\n")
        text_table = metadata + "\n" + format_table(result, name)
        print(text_table)
        for suffix, content in (("txt", text_table),
                                ("tex", "".join(f"% {line}\n" for line in metadata.splitlines())
                                 + format_latex(result, name))):
            path = input_dir / f"{name}_convergence.{suffix}"
            path.write_text(content, encoding="utf-8")
            paths.append(path)
        path = input_dir / f"{name}_convergence.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            fields = ["level", "layer_cells", "total_cells", "h_layer"]
            fields += [key for norm in NORMS for key in (norm, f"{norm}_order")]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index, row in enumerate(rows):
                entry = {key: row[key] for key in fields[:4]}
                for norm in NORMS:
                    entry[norm] = errors[norm][index, 0]
                    entry[f"{norm}_order"] = "" if index == 0 else result["order"][norm][index - 1, 0]
                writer.writerow(entry)
        paths.append(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=CASE_DIR / "boundary_layer")
    args = parser.parse_args(argv)
    try:
        for path in generate_tables(args.input_dir):
            print(path)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
