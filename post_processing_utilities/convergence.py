from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NORMS = ("L1", "L2", "Linf")


# ====================================================================
# Helpers
# ====================================================================
def periodic_wrap(x, lower, upper):
    """Map x into [lower, upper), for exact solutions on periodic domains."""
    return (np.asarray(x) - lower) % (upper - lower) + lower


def mesh_size(mesh):
    """Characteristic mesh size h = (|Omega| / ncells)^(1/d)."""
    return float((mesh.cell_volumes.sum() / mesh.ncells) ** (1.0 / mesh.dim))


def observed_order(errors, h):
    """Observed order between consecutive levels: log(e_i / e_{i+1}) / log(h_i / h_{i+1})."""
    errors, h = np.asarray(errors, dtype=float), np.asarray(h, dtype=float)
    h = h.reshape(h.shape + (1,) * (errors.ndim - 1))          # (nlevels, 1) for (nlevels, n_vars)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(errors[:-1] / errors[1:]) / np.log(h[:-1] / h[1:])


def fitted_order(errors, h):
    """Least-squares slope of log(error) vs log(h) over all levels."""
    errors, h = np.asarray(errors), np.asarray(h)
    if not (np.isfinite(errors).all() and (errors > 0).all()):
        return float("nan")
    return float(np.polyfit(np.log(h), np.log(errors), 1)[0])


def _as_vars(values, n_vars, npts):
    values = np.asarray(values, dtype=float)
    if values.shape == (npts,):
        values = values[None]
    return np.broadcast_to(values, (n_vars, npts))


def exact_cell_averages(exact, t, mesh, n_vars, n_quad=3):
    """Exact solution averaged over each cell, shape (n_vars, ncells).

    Tensor Gauss-Legendre quadrature on Cartesian meshes, cell centers otherwise
    (or if n_quad <= 1). In 1D, optional ``exact.breakpoints(t)`` wave
    locations split the quadrature into smooth pieces.
    """
    if mesh.grid_coords is None or n_quad <= 1:
        return _as_vars(exact(t, *mesh.cell_centers), n_vars, mesh.ncells)

    xi, w = np.polynomial.legendre.leggauss(n_quad)          # on [-1, 1], weights sum to 2
    xi, w = 0.5 * (xi + 1.0), 0.5 * w                        # on [0, 1], weights sum to 1
    # Per direction: cell lower edge and width, flattened in mesh order (first axis fastest)
    idx = np.indices(mesh.grid_shape).reshape(mesh.dim, -1, order="F")
    lo = np.array([g[i] for g, i in zip(mesh.grid_coords, idx)])          # (d, ncells)
    dx = np.array([np.diff(g)[i] for g, i in zip(mesh.grid_coords, idx)])

    # Optional known 1D wave locations: integrate each smooth piece separately.
    # Whole-cell Gauss rules otherwise misrepresent a shock inside a cell.
    if mesh.dim == 1 and hasattr(exact, "breakpoints"):
        cuts = np.sort(np.unique(np.asarray(exact.breakpoints(t), dtype=float)))
        if not np.isfinite(cuts).all():
            raise ValueError("exact-solution breakpoints must be finite")
        cuts = cuts[(cuts > mesh.grid_coords[0][0]) & (cuts < mesh.grid_coords[0][-1])]
        edges = np.r_[mesh.grid_coords[0][0], cuts, mesh.grid_coords[0][-1]]
        avg = np.zeros((n_vars, mesh.ncells))
        for left, right in zip(edges[:-1], edges[1:]):
            lower = np.maximum(lo[0], left)
            width = np.maximum(0.0, np.minimum(lo[0] + dx[0], right) - lower)
            for point, weight in zip(xi, w):
                values = _as_vars(exact(t, lower + point * width), n_vars, mesh.ncells)
                avg += weight * values * (width / dx[0])
        return avg

    avg = np.zeros((n_vars, mesh.ncells))
    for q in np.ndindex(*(n_quad,) * mesh.dim):
        pts = lo + xi[list(q)][:, None] * dx
        avg += np.prod(w[list(q)]) * _as_vars(exact(t, *pts), n_vars, mesh.ncells)
    return avg


def error_norms(Q, Q_exact, volumes):
    """Volume-weighted L1, L2 and max errors per variable: {norm: (n_vars,)}."""
    e = np.abs(Q - Q_exact)
    V = volumes / volumes.sum()
    return {"L1": (e * V).sum(axis=1),
            "L2": np.sqrt((e ** 2 * V).sum(axis=1)),
            "Linf": e.max(axis=1)}


# ====================================================================
# Study
# ====================================================================
def convergence_study(build, exact, T_end, levels, *,
                      name="problem", out_dir="convergence",
                      dt_over_h=None, n_quad=3, var_names=None,
                      expected_order=None, plot=True, save_solutions=False, verbose=True,
                      order_tol=None, order_norm="L1", refine_factor=2, max_levels=8,
                      max_ncells=None, n_keep=None, min_levels=4):
    """Run ``build(n)`` for every n in ``levels`` to ``T_end`` and measure the error.

    Parameters
    ----------
    build : callable n -> TimeStepper, ready to run.
    exact : callable (t, x0, x1, ...) -> (n_vars, npts) or (npts,).
    T_end : time at which the error is measured (Remark 11: T, or t*/2 for T8).
    levels : at least two refinement parameters (the spec asks for >= 4), coarse to fine.
        In adaptive mode these are the starting levels.
    dt_over_h : fix dt = dt_over_h * h_min on every level (Remark 13); None uses CFL.
    n_quad : Gauss points per direction for exact cell averages (1 = cell centers).
    var_names : labels for the components of Q (default: claw.var_names).
    expected_order : drawn as a reference slope and checked in the summary.
    save_solutions : also write each level's solution.npz to out_dir/<name>_n<n>/.

    Adaptive refinement (enabled by ``order_tol``)
    ----------------------------------------------
    order_tol : after ``levels`` are run, keep refining (n -> refine_factor * n) until the
        observed ``order_norm`` order changes by less than order_tol between the last two
        level pairs (max over variables). The given levels are always all run.
    max_levels : hard cap on the total number of levels run.
    min_levels : never stop on a settled order before this many levels (spec: >= 4).
    max_ncells : do not run a level whose mesh has more cells than this.
    n_keep : thin the levels to this many (log-evenly spaced in h, coarsest and finest
        always kept) for the table, fit and plots. Default: 4 in adaptive mode, all
        otherwise. The full set is always written to <name>_convergence_full.txt and
        returned under res["all"].

    Returns
    -------
    dict with keys
        "n", "h", "ncells"           : per level
        "errors"[norm]               : (nlevels, n_vars)
        "order"[norm]                : (nlevels - 1, n_vars) observed order between levels
        "fit"[norm]                  : (n_vars,) least-squares slope over all levels
        "x", "Q", "Q_exact"          : per-level cell centers, final solution, exact averages
        "var_names", "converged" (adaptive: order settled), "all" (unthinned results)
    Also writes <name>_convergence.pdf, <name>_solutions.pdf (1D/2D), and a text table
    <name>_convergence.txt plus a LaTeX table <name>_convergence.tex into out_dir.
    """
    levels = list(levels)
    if len(levels) < 2:
        raise ValueError("need at least two refinement levels")
    adaptive = order_tol is not None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {"n": levels, "h": [], "ncells": [], "x": [], "Q": [], "Q_exact": [],
           "errors": {k: [] for k in NORMS}, "failed_levels": []}

    while queue and len(raw["n"]) < max_levels:
        n = queue.pop(0)
        stepper = build(n)
        claw, mesh = stepper.claw, stepper.claw.mesh
        if max_ncells is not None and mesh.ncells > max_ncells and len(raw["n"]) >= 2:
            if verbose:
                print(f"[{name}] n = {n}: {mesh.ncells} cells > max_ncells = {max_ncells}, stopping")
            break
        h = mesh_size(mesh)
        if dt_over_h is not None:
            dt_fixed = dt_over_h * float(mesh.cell_widths.min())
            stepper.compute_minimum_dt = lambda dt_fixed=dt_fixed: dt_fixed

        level_dir = out_dir / f"{name}_n{n}"
        t_final = stepper.run(T_end=T_end, output_dir=level_dir, output_times=[T_end])
        if not save_solutions:
            (level_dir / "solution.npz").unlink(missing_ok=True)
            try:
                level_dir.rmdir()
            except OSError:
                pass

        Q = np.asarray(claw.Q, dtype=float)
        Q_ex = exact_cell_averages(exact, t_final, mesh, claw.n_vars, n_quad)
        errs = error_norms(Q, Q_ex, mesh.cell_volumes)
        if not (np.isfinite(Q).all() and all(np.isfinite(v).all() for v in errs.values())):
            res["failed_levels"].append(n)
            errs = {k: np.full(claw.n_vars, np.nan) for k in NORMS}
            print(f"[{name}] FAILED at n={n}: non-finite state or error; order unavailable", flush=True)

        raw["n"].append(n)
        raw["h"].append(h)
        raw["ncells"].append(mesh.ncells)
        raw["x"].append(mesh.cell_centers)
        raw["Q"].append(Q)
        raw["Q_exact"].append(Q_ex)
        for k in NORMS:
            raw["errors"][k].append(errs[k])

        msg = ""
        if adaptive and len(raw["n"]) >= 3:
            order = observed_order(np.array(raw["errors"][order_norm]), np.array(raw["h"]))
            change = float(np.nanmax(np.abs(order[-1] - order[-2])))
            converged = bool(np.isfinite(change) and change < order_tol
                             and len(raw["n"]) >= min_levels)
            msg = f"  {order_norm} order = {np.nanmax(order[-1]):.3f}  change = {change:.3f}"
        if verbose:
            print(f"[{name}] n = {n:>6}  ncells = {mesh.ncells:>8}  h = {h:.3e}  "
                  + "  ".join(f"{k} = {errs[k].max():.3e}" for k in NORMS) + msg)
        if adaptive and not queue:
            if converged:
                break
            queue.append(int(round(n * refine_factor)))

    if adaptive and not converged and verbose:
        print(f"[{name}] warning: {order_norm} order did not settle to within {order_tol} "
              f"in {len(raw['n'])} levels")

    raw["h"] = np.array(raw["h"])
    raw["errors"] = {k: np.array(v) for k, v in raw["errors"].items()}         # (nlevels, n_vars)
    meta = {"var_names": list(var_names or getattr(claw, "var_names", None)
                              or [f"q{i}" for i in range(claw.n_vars)]),
            "T_end": t_final, "expected_order": expected_order}

    full = _finish(raw, range(len(raw["n"])), meta)
    if n_keep is None:
        n_keep = 4 if adaptive else len(raw["n"])
    res = _finish(raw, thin_indices(raw["h"], n_keep), meta)
    res["all"] = full
    res["converged"] = converged if adaptive else None

    table = format_table(res, name)
    (out_dir / f"{name}_convergence.txt").write_text(table)
    (out_dir / f"{name}_convergence.tex").write_text(format_latex(res, name))
    if len(full["n"]) != len(res["n"]):
        (out_dir / f"{name}_convergence_full.txt").write_text(format_table(full, name + " (all levels)"))
    if verbose:
        print(table)
    if plot:
        plot_convergence(res, name, out_dir / f"{name}_convergence.pdf")
        plot_solutions(res, name, out_dir / f"{name}_solutions.pdf")
    return res


def thin_indices(h, n_keep):
    """Indices of about n_keep levels, evenly spaced in log(h); first and last always kept."""
    nlev = len(h)
    if n_keep >= nlev:
        return list(range(nlev))
    n_keep = max(n_keep, 2)
    logh = np.log(np.asarray(h, dtype=float))
    targets = np.linspace(logh[0], logh[-1], n_keep)
    keep = {0, nlev - 1}
    for t in targets[1:-1]:
        free = [i for i in range(nlev) if i not in keep]
        keep.add(min(free, key=lambda i: abs(logh[i] - t)))
    return sorted(keep)


def _finish(raw, idx, meta):
    """Results restricted to levels idx, with orders and fits recomputed on that subset."""
    idx = list(idx)
    res = {"n": [raw["n"][i] for i in idx], "h": raw["h"][idx],
           "ncells": [raw["ncells"][i] for i in idx],
           "x": [raw["x"][i] for i in idx], "Q": [raw["Q"][i] for i in idx],
           "Q_exact": [raw["Q_exact"][i] for i in idx],
           "errors": {k: v[idx] for k, v in raw["errors"].items()}, **meta}
    res["order"] = {k: observed_order(v, res["h"]) for k, v in res["errors"].items()}
    res["fit"] = {k: np.array([fitted_order(v[:, i], res["h"]) for i in range(v.shape[1])])
                  for k, v in res["errors"].items()}
    return res


# ====================================================================
# Reporting
# ====================================================================
def format_table(res, name="problem"):
    lines = [f"Convergence study: {name}   (t = {res['T_end']:.6g})"]
    if res.get("failed_levels"):
        lines.append(f"FAILED: non-finite state/error at levels {res['failed_levels']}; nan means unavailable.")
    for i, var in enumerate(res["var_names"]):
        lines.append(f"\nvariable {var}")
        head = f"{'n':>7} {'ncells':>9} {'h':>11}" + "".join(f" {k + ' err':>12} {'order':>7}" for k in NORMS)
        lines += [head, "-" * len(head)]
        for j, n in enumerate(res["n"]):
            row = f"{n:>7} {res['ncells'][j]:>9} {res['h'][j]:>11.4e}"
            for k in NORMS:
                order = "" if j == 0 else f"{res['order'][k][j - 1, i]:.3f}"
                row += f" {res['errors'][k][j, i]:>12.4e} {order:>7}"
            lines.append(row)
        lines.append("least-squares fit: " + ", ".join(f"{k} {res['fit'][k][i]:.3f}" for k in NORMS))
        if res.get("expected_order") is not None:
            p = res["expected_order"]
            lines.append(f"expected order {p}: finest-pair L1 order = {res['order']['L1'][-1, i]:.3f}")
    return "\n".join(lines) + "\n"


def latex_variable(var, var_names):
    """Typeset conserved component names, omitting the velocity index in 1D."""
    if var == "rho":
        return r"$\rho$"
    if var == "rhoE":
        return r"$\rho E$"
    if var.startswith("rho_v") and var[5:].isdigit():
        index = "" if sum(v.startswith("rho_v") for v in var_names) == 1 else "_{" + var[5:] + "}"
        return r"$\rho v" + index + "$"
    return r"$\mathrm{" + var.replace("_", r"\_") + "}$"


def format_latex(res, name="problem"):
    """One booktabs table per variable, ready to \\input into the report."""
    sub = {"L1": "1", "L2": "2", "Linf": r"\infty"}
    header = r"$n$ & $h$ & " + " & ".join(r"$\|e\|_{" + sub[k] + "}$ & order" for k in NORMS) + r" \\"
    multi = len(res["var_names"]) > 1
    if multi:
        header = "var. & " + header
    out = []
    if res.get("failed_levels"):
        out.append(f"% FAILED: non-finite state/error at levels {res['failed_levels']}; nan means unavailable.")
    for i, var in enumerate(res["var_names"]):
        out += [r"\begin{tabular}{" + ("l" if multi else "") + "rr" + "rr" * len(NORMS) + "}", r"\toprule", header, r"\midrule"]
        for j, n in enumerate(res["n"]):
            cells = [f"{n}", f"{res['h'][j]:.3e}"]
            if multi:
                cells.insert(0, latex_variable(var, res["var_names"]) if j == 0 else "")
            for k in NORMS:
                cells += [f"{res['errors'][k][j, i]:.3e}",
                          "--" if j == 0 else f"{res['order'][k][j - 1, i]:.2f}"]
            out.append(" & ".join(cells) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}",
                f"% {name}, variable {var}, t = {res['T_end']:.6g}", ""]
    return "\n".join(out)


def plot_convergence(res, name="problem", save=None):
    """log-log error vs h for each norm and variable, with reference slopes."""
    h = res["h"]
    n_vars = len(res["var_names"])
    fig, axes = plt.subplots(1, n_vars, figsize=(5.5 * n_vars, 4.5), squeeze=False)
    for i, ax in enumerate(axes[0]):
        if res.get("failed_levels"):
            ax.text(0.5, 0.5, f"Failed levels: {res['failed_levels']}\nNon-finite state/error; orders unavailable there",
                    transform=ax.transAxes, ha="center", va="center", fontsize=8)
        for k, marker in zip(NORMS, "osd"):
            e = res["errors"][k][:, i]
            ax.loglog(h, e, marker + "-", label=f"{k} (fit {res['fit'][k][i]:.2f})")
        # reference slopes anchored at the coarsest L1 error
        e0 = res["errors"]["L1"][0, i]
        slopes = sorted({1, 2} | ({res["expected_order"]} if res.get("expected_order") else set()))
        for p, ls in zip(slopes, ("--", ":", "-.")):
            ax.loglog(h, e0 * (h / h[0]) ** p * 0.5, "k" + ls, lw=1, label=f"slope {p}")
        ax.set(xlabel="h", ylabel="error", title=f"{name}: {res['var_names'][i]}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200)
        plt.close(fig)
    return fig


def plot_solutions(res, name="problem", save=None):
    """Remark 12: 1D -> every level and the exact solution on one plot per variable.
    2D -> finest numerical solution, exact solution and error (first variable)."""
    dim = res["x"][0].shape[0]
    n_vars = len(res["var_names"])
    if dim == 1:
        fig, axes = plt.subplots(1, n_vars, figsize=(5.5 * n_vars, 4.5), squeeze=False)
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(res["n"])))
        for i, ax in enumerate(axes[0]):
            for j, c in enumerate(colors):
                if res["n"][j] in res.get("failed_levels", []):
                    ax.plot([], [], color=c, label=f"n = {res['n'][j]}: FAILED")
                    continue
                x = res["x"][j][0]
                o = np.argsort(x)
                ax.plot(x[o], res["Q"][j][i, o], "o", ms=2.5, color=c,
                        label=f"n = {res['n'][j]}")
            x = res["x"][-1][0]
            o = np.argsort(x)
            ax.plot(x[o], res["Q_exact"][-1][i, o], "k-", lw=1.2, label="exact")
            ax.set(xlabel="x", ylabel=res["var_names"][i], title=f"{name} at t = {res['T_end']:.4g}")
            ax.legend(fontsize=8)
    elif dim == 2:
        x, y = res["x"][-1]
        Q, Qe = res["Q"][-1][0], res["Q_exact"][-1][0]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, data, title in zip(axes, (Q, Qe, Q - Qe), ("numerical", "exact", "error")):
            if not np.isfinite(data).all():
                ax.text(0.5, 0.5, "FAILED: non-finite state/error", transform=ax.transAxes, ha="center")
                continue
            tc = ax.tricontourf(x, y, data, levels=30)
            fig.colorbar(tc, ax=ax)
            ax.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal",
                   title=f"{name} {title} (n = {res['n'][-1]}, t = {res['T_end']:.4g})")
    else:
        return None
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200)
        plt.close(fig)
    return fig
