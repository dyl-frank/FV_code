"""Deterministic T20 baseline: steady subsonic (M = 0.5) and transonic (M = 0.85) flow over NACA 0012.

The outline of tests/P3.20/p3.20.py, run through the UQ model (airfoil_model.py): steady state by
local time stepping and the characteristic far field. These are the nominal inputs of the UQ study
(gamma = 1.4, t_c = 0.12). Plots as in the project's Figures 14 and 15.

    python airfoil_base.py [--nref 0..5] [--mach 0.5 0.85]       # -> BASE.NREF.<n>/
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import airfoil_model as model
from airfoil_runs import HERE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nref", type=int, default=0)
    ap.add_argument("--mach", type=float, nargs="+", default=[0.5, 0.85])
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--thickness", type=float, default=model.TC_MESH)
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    out_dir = HERE / f"BASE.NREF.{a.nref}"
    out_dir.mkdir(exist_ok=True)

    for mach in a.mach:
        print(f"M = {mach}: marching to steady state on nref {a.nref} ...")
        q, claw = model.run_case(mach, a.gamma, a.thickness, nref=a.nref, tol=a.tol, verbose=True)
        mesh = claw.mesh
        rho, _, v, P = claw._prim(claw.Q)
        print(f"  {q['iterations']} iterations, residual {q['residual']:.1e}, {q['seconds']:.0f} s | "
              f"cd = {q['cd']:.4f}, cp_min = {q['cp_min']:.3f}, x_shock = {q['x_shock']:.3f}, "
              f"max Mach = {q['mach_max']:.3f}")
        tag = f"M{mach:.2f}"
        np.savez(out_dir / f"solution_{tag}.npz", Q=claw.Q, rho=rho, v=v, P=P,
                 node_coords=mesh.node_coords, cell_nodes=mesh.cell_nodes,
                 x_surf=q["x_surf"], cp_surf=q["cp_surf"],
                 **{k: q[k] for k in model.SCALAR_QOIS + ("iterations", "residual")})

        # density field (Figure 14), zoomed on the airfoil
        fig, ax = plt.subplots(figsize=(8, 3.6))
        tc = ax.tripcolor(mesh.node_coords[0], mesh.node_coords[1], mesh.cell_nodes.T, facecolors=rho,
                          cmap="viridis", shading="flat")
        fig.colorbar(tc, ax=ax, label=r"$\rho$")
        ax.set(xlim=(-0.5, 1.5), ylim=(0, 0.9), aspect="equal", xlabel="$x_1$", ylabel="$x_2$",
               title=f"NACA 0012, M = {mach}, steady density (nref {a.nref})")
        fig.tight_layout()
        fig.savefig(out_dir / f"density_{tag}.pdf")
        plt.close(fig)

        # surface pressure (Figure 15 plots -P; Cp is also shown)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        P_surf = model.P_INF + q["cp_surf"] * 0.5 * model.RHO_INF * mach ** 2 * a.gamma * model.P_INF
        axes[0].plot(q["x_surf"], -P_surf, "o", ms=3)
        axes[0].set(xlabel="$x_1$", ylabel="$-P$", title=f"surface pressure, M = {mach}")
        axes[1].plot(q["x_surf"], q["cp_surf"], "o", ms=3)
        axes[1].invert_yaxis()
        axes[1].axvline(q["x_shock"], color="r", lw=0.8, ls="--", label=f"x_shock = {q['x_shock']:.3f}")
        axes[1].set(xlabel="$x_1$", ylabel="$C_p$", title=f"$c_d$ = {q['cd']:.4f}")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"surface_pressure_{tag}.pdf")
        plt.close(fig)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
