"""Build the figures and tables of Section 5.4 (Part 4) from the stored results.

    python post_processing_utilities/part4/run.py          # TS3 runs + T4 snapshot -> ./data
    python tests/P3.*/P3.*UnstructConverg.py               # TS1 unstructured studies
    python post_processing_utilities/part4/make_report.py  # -> figures/part4, tables/part4

Output goes to the report folder: the parent of the repository if it holds main.tex (the
report checkout next to FV_code), otherwise docs/final_report. Missing results are skipped
with a message, so the script can be rerun as runs finish.
"""
import pickle
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
REPORT = ROOT.parent if (ROOT.parent / "main.tex").exists() else ROOT / "docs" / "final_report"
FIG = REPORT / "figures" / "part4"
TAB = REPORT / "tables" / "part4"
TESTS = ROOT / "tests"

TS1 = [("T1", "P3.1", "q"), ("T2", "P3.2", "q"), ("T3", "P3.3", "q"), ("T4", "P3.4", "q"),
       ("T8", "P3.8", "q"), ("T10", "P3.10", "rho"), ("T14", "P3.14", "rho"), ("T16", "P3.16", "rho")]
TITLES = {"T1": "T1 advection (smooth)", "T2": "T2 advection (discont.)", "T3": "T3 variable speed",
          "T4": "T4 2D advection", "T8": "T8 Burgers'", "T10": "T10 dam break",
          "T14": "T14 Sod", "T16": "T16 2D vortex"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7, "savefig.dpi": 200})
CELLS = dict(edgecolors="face", linewidth=0.0, rasterized=True)     # no seams between triangles


def load(name):
    path = DATA / f"{name}.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def write_table(name, text):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text(text, encoding="utf-8")
    print("wrote", TAB / name)


def tri(d):
    return Triangulation(d["node_coords"][0], d["node_coords"][1], d["cell_nodes"].T)


# ====================================================================
# TS1 on unstructured meshes
# ====================================================================
def read_table(path, variable):
    """(n, ncells, h, L1, L2, Linf) rows of one variable of a convergence.py text table."""
    if not path.exists():
        return None
    rows, active = [], False
    for line in path.read_text().splitlines():
        if line.startswith("variable "):
            active = line.split()[1] == variable
            continue
        tok = line.split()
        if active and tok and re.fullmatch(r"\d+", tok[0]) and len(tok) in (6, 9):
            v = [float(x) for x in tok]
            errs = v[3:] if len(v) == 6 else v[3::2]
            rows.append([v[0], v[1], v[2], *errs])
    return np.array(rows) if rows else None


def ts1():
    fig, axes = plt.subplots(2, 4, figsize=(11, 5))
    lines = []
    for ax, (T, folder, var) in zip(axes.ravel(), TS1):
        conv = TESTS / folder / "convergence"
        stem = "T16_first_order" if T == "T16" else f"{T}_first_order"
        cart = read_table(conv / f"{stem}_convergence.txt", var)
        uns = read_table(conv / f"{T}_unstructured_convergence.txt", var)
        ax.set_title(TITLES[T])
        for data, style, label in ((cart, "s--", "Cartesian"), (uns, "o-", "unstructured")):
            if data is not None:
                ax.loglog(data[:, 2], data[:, 3], style, ms=4, mfc="none" if style[0] == "s" else None,
                          label=label)
        if uns is None:
            ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes, ha="center")
        else:
            h = uns[:, 2]
            ax.loglog(h, uns[-1, 3] * (h / h[-1]), "k:", lw=1, label="slope 1")
        ax.set_xlabel("$h$")
        ax.grid(True, which="both", alpha=0.3)
        if ax in axes[:, 0]:
            ax.set_ylabel("$L_1$ error")
        row = [T, var]
        for data in (cart, uns):
            if data is None:
                row += ["--", "--"]
            else:
                p = np.log(data[-2, 3] / data[-1, 3]) / np.log(data[-2, 2] / data[-1, 2])
                fit = np.polyfit(np.log(data[:, 2]), np.log(data[:, 3]), 1)[0]
                row += [f"{p:.2f}", f"{fit:.2f}"]
        row.insert(2, "--" if uns is None else f"{int(uns[-1, 1])}")
        lines.append(row)
    axes[0, 0].legend()
    fig.tight_layout()
    save(fig, "ts1_unstructured_convergence.pdf")

    tex = [r"\begin{tabular}{llr cc cc}", r"\toprule",
           r" & & finest & \multicolumn{2}{c}{Cartesian} & \multicolumn{2}{c}{unstructured} \\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
           r"problem & variable & cells & finest pair & fit & finest pair & fit \\", r"\midrule"]
    tex += [" & ".join(r) + r" \\" for r in lines]
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_table("ts1_unstructured_orders.tex", "\n".join(tex) + "\n")

    # copy the per-problem convergence tables and solution plots written by the drivers
    for T, folder, _ in TS1:
        for suffix, dest in (("_convergence.tex", TAB), ("_solutions.pdf", FIG)):
            src = TESTS / folder / "convergence" / f"{T}_unstructured{suffix}"
            if src.exists():
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dest / src.name)


def t4_snapshot():
    d = load("t4_snapshot")
    if d is None:
        print("t4_snapshot: no data"); return
    tr = tri(d)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3), layout="constrained")
    vmax = max(d["Q"].max(), d["exact"].max())
    for ax, data, title in ((axes[0], d["Q"], "numerical"), (axes[1], d["exact"], "exact")):
        pc = ax.tripcolor(tr, data, vmin=0, vmax=vmax, cmap="viridis", **CELLS)
        ax.set_title(f"{title}, $t = T$")
    fig.colorbar(pc, ax=axes[:2], shrink=0.85)
    pc = axes[2].tripcolor(tr, d["Q"] - d["exact"], cmap="RdBu_r",
                           vmin=-np.abs(d["Q"] - d["exact"]).max(), vmax=np.abs(d["Q"] - d["exact"]).max(), **CELLS)
    cb = fig.colorbar(pc, ax=axes[2], shrink=0.85)
    cb.locator = matplotlib.ticker.MaxNLocator(5); cb.update_ticks()
    axes[2].set_title("error")
    axes[3].triplot(tr, lw=0.4, color="k")
    axes[3].set(xlim=(-1, 1), ylim=(-1, 1), title=f"mesh (zoom), $n = {d['n']}$")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    save(fig, "T4_unstructured_snapshot.pdf")


# ====================================================================
# TS3
# ====================================================================
def meshes():
    cases = [("t20_M0.50_n0", "T20 (nref 0), zoom", (-0.6, 1.6), (0, 1.0)),
             ("t21_n0", "T21 (nref 0)", None, None), ("t22_n0", "T22 (nref 0)", None, None)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (name, title, xl, yl) in zip(axes, cases):
        d = load(name)
        if d is None:
            continue
        ax.triplot(tri(d), lw=0.3, color="k")
        ax.set_title(f"{title}: {d['ncells']} cells")
        ax.set_aspect("equal")
        if xl:
            ax.set(xlim=xl, ylim=yl)
    save(fig, "ts3_meshes.pdf")


def t20():
    machs, nrefs = (0.5, 0.85), range(6)
    runs = {(m, n): load(f"t20_M{m:.2f}_n{n}") for m in machs for n in nrefs}
    have = {k: v for k, v in runs.items() if v is not None}
    if not have:
        print("t20: no data"); return
    finest = {m: max(n for (mm, n) in have if mm == m) for m in machs if any(mm == m for mm, _ in have)}

    # density and Mach number on the finest mesh
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.4))
    for col, m in enumerate(finest):
        d = have[(m, finest[m])]
        rho, mom, E = d["Q"][0], d["Q"][1:3], d["Q"][3]
        v2 = (mom ** 2).sum(0) / rho ** 2
        P = 0.4 * (E - 0.5 * rho * v2)
        mach = np.sqrt(v2 / (1.4 * P / rho))
        for row, (data, label, cmap) in enumerate(((rho, r"$\rho$", "viridis"), (mach, "Mach", "magma"))):
            ax = axes[row, col]
            pc = ax.tripcolor(tri(d), data, cmap=cmap, shading="flat", **CELLS)
            if label == "Mach" and m == 0.85:
                ax.tricontour(tri(d), _nodal(d, mach),
                              levels=[1.0], colors="w", linewidths=0.8)
            fig.colorbar(pc, ax=ax, shrink=0.9, label=label)
            ax.set(xlim=(-0.5, 1.5), ylim=(0, 0.9), aspect="equal",
                   title=f"$M_\\infty = {m}$, nref {finest[m]} ({d['ncells']} cells)")
    save(fig, "T20_fields.pdf")

    # surface pressure coefficient on every mesh
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, m in zip(axes, machs):
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(nrefs)))
        for n, c in zip(nrefs, colors):
            d = have.get((m, n))
            if d is not None:
                ax.plot(d["x_surf"], d["cp_surf"], "-", color=c, lw=1, label=f"nref {n} ({d['ncells']})")
        ax.set(xlabel="$x_1$", title=f"surface $C_p$, $M_\\infty = {m}$")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$C_p$")
    axes[0].invert_yaxis()
    axes[1].legend()
    save(fig, "T20_surface_cp.pdf")

    tex = [r"\begin{tabular}{rr rr rrr}", r"\toprule",
           r" & & \multicolumn{2}{c}{$M_\infty = 0.5$} & \multicolumn{3}{c}{$M_\infty = 0.85$} \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
           r"nref & cells & $c_d$ & $C_{p,\min}$ & $c_d$ & $C_{p,\min}$ & $x_\text{shock}$ \\", r"\midrule"]
    for n in nrefs:
        a, b = have.get((0.5, n)), have.get((0.85, n))
        ref = a or b
        if ref is None:
            continue
        cells = [str(n), str(ref["ncells"])]
        cells += [f"{a['cd']:.4f}", f"{a['cp_min']:.3f}"] if a else ["--", "--"]
        cells += [f"{b['cd']:.4f}", f"{b['cp_min']:.3f}", f"{b['x_shock']:.3f}"] if b else ["--"] * 3
        tex.append(" & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_table("T20_outputs.tex", "\n".join(tex) + "\n")


def _nodal(d, cell_values):
    """Average cell values to the nodes (for contour lines)."""
    nodes = d["cell_nodes"]
    acc = np.zeros(d["node_coords"].shape[1])
    cnt = np.zeros_like(acc)
    for k in range(nodes.shape[0]):
        np.add.at(acc, nodes[k], cell_values)
        np.add.at(cnt, nodes[k], 1)
    return acc / np.maximum(cnt, 1)


def explosion(tag, nrefs, T):
    runs = {n: load(f"{tag}_n{n}") for n in nrefs}
    have = {n: d for n, d in runs.items() if d is not None}
    if not have:
        print(f"{tag}: no data"); return
    fine = have[max(have)]
    tr = tri(fine)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2 if tag == "t21" else 5.6))
    for k, ax in enumerate(axes.ravel(), start=1):
        rho = fine["Q"][k][0]
        pc = ax.tripcolor(tr, rho, cmap="viridis", shading="flat", **CELLS)
        fig.colorbar(pc, ax=ax, shrink=0.8)
        ax.set_title(f"t = {k}T/8 = {fine['t'][k]:.4g}")
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{tag.upper()} density, nref {max(have)} ({fine['ncells']} cells)")
    fig.tight_layout()
    save(fig, f"{tag.upper()}_snapshots.pdf")

    # output quantity: kinetic energy at t = T on every mesh
    tex = [r"\begin{tabular}{rrr rr rr}", r"\toprule",
           r"nref & cells & $h$ & $K(T)$ & rel.\ change & mass drift & energy drift \\", r"\midrule"]
    prev = None
    for n in sorted(have):
        d = have[n]
        tot = d["totals"]
        K = tot[-1]["kinetic"]
        dm = abs(tot[-1]["mass"] - tot[0]["mass"]) / tot[0]["mass"]
        de = abs(tot[-1]["energy"] - tot[0]["energy"]) / tot[0]["energy"]
        change = "--" if prev is None else f"{abs(K - prev) / abs(K):.2e}"
        tex.append(f"{n} & {d['ncells']} & {d['h']:.4f} & {K:.6f} & {change} & {dm:.1e} & {de:.1e}" + r" \\")
        prev = K
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_table(f"{tag.upper()}_outputs.tex", "\n".join(tex) + "\n")
    return {n: (have[n]["h"], have[n]["totals"][-1]["kinetic"]) for n in sorted(have)}


def outputs_figure(t21, t22):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, data, title in ((axes[0], t21, "T21"), (axes[1], t22, "T22")):
        if not data:
            continue
        h = np.array([v[0] for v in data.values()])
        K = np.array([v[1] for v in data.values()])
        ax.plot(h, K, "o-")
        ax.set(xlabel="$h = \\sqrt{|\\Omega| / N}$", ylabel="$K(T)$", title=f"{title}: kinetic energy at $t = T$")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "TS3_kinetic_energy.pdf")


def bug_demo():
    src = ROOT / "tests" / "Part4_tests" / "inject_bug_results.txt"
    if src.exists():
        TAB.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, TAB / src.name)


def main():
    print("report folder:", REPORT)
    ts1()
    t4_snapshot()
    meshes()
    t20()
    k21 = explosion("t21", range(8), 1.5)
    k22 = explosion("t22", range(3), 0.3)
    outputs_figure(k21, k22)
    bug_demo()


if __name__ == "__main__":
    main()
