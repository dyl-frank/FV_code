"""Export the tsunami run to ParaView (VTK XML structured grids + .pvd time series).

Writes into <output_dir>/paraview/ :
    terrain.vts                  static seabed + land, z = elevation * BATHY_EXAG   (km)
    sea_surface_NNNN.vts + sea_surface.pvd
                                 free surface, z = eta * ETA_EXAG                    (km)
        point data: eta [m], max_eta [m] (running max |eta|), arrival_time [min] (first |eta| > 0.3 m,
                    -1 if not yet), speed [m/s], velocity [m/s], H [m], froude, elevation [m], ocean (0/1)
    gauges.vtk                   gauge markers at the top of their poles, z = GAUGE_POLE_KM + k GAUGE_POLE_STEP
        point data: kind (index in tohoku.gauges.GAUGE_KINDS), deterministic (0/1), name
    gauge_poles.vtk              vertical line from sea level to the marker, one per gauge
    gauges.csv                   name, x, y, z, kind of every marker (for the labels in tsunami_scene.py)
x, y are kilometres from the domain center (isotropic), time in the .pvd is in minutes.

    python -m tohoku.vtk_export [OUTPUT_DIR]      (from extension/; default tsunami/output_tsunami)
"""
import struct
from pathlib import Path

import numpy as np

BATHY_EXAG = 15.0       # vertical exaggeration of terrain/bathymetry (km of z per km of elevation)
ETA_EXAG = 4.0          # km of z per metre of wave height
ARRIVAL_THRESHOLD = 0.3  # m
GAUGE_POLE_KM = 45.0     # lowest gauge marker height above sea level, in scene units (km of z)
GAUGE_POLE_STEP = 28.0   # poles are staggered in 4 heights (by latitude) so nearby labels separate


def _write_vts(path, nx, ny, points, point_data):
    """points (N,3); point_data: dict name -> (N,) or (N,3) float arrays. Raw appended float32."""
    arrays = [("Points", points)] + list(point_data.items())
    blobs, offsets, off = [], [], 0
    for _, a in arrays:
        b = np.ascontiguousarray(a, dtype="<f4").tobytes()
        blobs.append(struct.pack("<I", len(b)) + b)
        offsets.append(off)
        off += len(blobs[-1])

    def da(name, a, offset):
        nc = 1 if a.ndim == 1 else a.shape[1]
        return (f'<DataArray type="Float32" Name="{name}" NumberOfComponents="{nc}" '
                f'format="appended" offset="{offset}"/>')

    head = ['<?xml version="1.0"?>',
            '<VTKFile type="StructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt32">',
            f'<StructuredGrid WholeExtent="0 {nx - 1} 0 {ny - 1} 0 0">',
            f'<Piece Extent="0 {nx - 1} 0 {ny - 1} 0 0">',
            '<Points>', da("Points", points, offsets[0]), '</Points>', '<PointData>']
    head += [da(n, a, o) for (n, a), o in zip(arrays[1:], offsets[1:])]
    head += ['</PointData>', '</Piece>', '</StructuredGrid>', '<AppendedData encoding="raw">']
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n_").encode())
        for b in blobs:
            fh.write(b)
        fh.write(b"\n</AppendedData>\n</VTKFile>\n")


def export_paraview(output_dir, bathy_exag=BATHY_EXAG, eta_exag=ETA_EXAG):
    output_dir = Path(output_dir)
    sol = np.load(output_dir / "solution.npz")
    geo = np.load(output_dir / "geometry.npz")
    XC, YC, elev, ocean = geo["XC"] / 1e3, geo["YC"] / 1e3, geo["elev"], geo["ocean"]
    ny, nx = elev.shape
    N = nx * ny
    out = output_dir / "paraview"
    out.mkdir(exist_ok=True)
    for old in out.glob("sea_surface_*.vts"):
        old.unlink()

    # terrain (static)
    pts = np.column_stack([XC.ravel(), YC.ravel(), elev.ravel() / 1e3 * bathy_exag])
    _write_vts(out / "terrain.vts", nx, ny, pts, {
        "elevation": elev.ravel(),
        "depth_below_sea": np.where(ocean, -elev, 0.0).ravel(),
    })

    # sea surface time series
    t = sol["t"]
    eta = sol["f_eta"] * ocean.ravel()[None]                        # (nsnap, N), land -> 0
    v = sol["f_v"]                                                  # (nsnap, 2, N)
    H, fr, sp = sol["f_H"], sol["f_froude"], sol["f_speed"]
    run_max = np.maximum.accumulate(np.abs(eta), axis=0)
    arrival = np.full(N, -1.0)
    entries = []
    for i, ti in enumerate(t):
        hit = (np.abs(eta[i]) > ARRIVAL_THRESHOLD) & (arrival < 0)
        arrival[hit] = ti / 60.0
        pts = np.column_stack([XC.ravel(), YC.ravel(), eta[i] * eta_exag])
        vel = np.column_stack([v[i, 0], v[i, 1], np.zeros(N)]) * ocean.ravel()[:, None]
        name = f"sea_surface_{i:04d}.vts"
        _write_vts(out / name, nx, ny, pts, {
            "eta": eta[i], "max_eta": run_max[i], "arrival_time": arrival.copy(),
            "speed": sp[i] * ocean.ravel(), "velocity": vel, "H": H[i], "froude": fr[i] * ocean.ravel(),
            "elevation": elev.ravel(), "ocean": ocean.ravel().astype(float),
        })
        entries.append(f'<DataSet timestep="{ti / 60.0:.4f}" file="{name}"/>')
    export_gauges(out, geo)
    (out / "sea_surface.pvd").write_text(
        '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
        + "\n".join(entries) + "\n</Collection>\n</VTKFile>\n")
    print(f"ParaView files: {out}  ({len(t)} snapshots, {nx}x{ny} points)")
    return out


def export_gauges(out, geo, pole=GAUGE_POLE_KM, step=GAUGE_POLE_STEP):
    """Gauges of tohoku.gauges.gauge_table() inside the run's domain, in the scene coordinates
    (km from the domain centre, read off the run's own geometry)."""
    from .gauges import GAUGE_KINDS, gauge_table
    LON, LAT, XC, YC = geo["LON"], geo["LAT"], geo["XC"], geo["YC"]
    bounds = (LON.min(), LON.max(), LAT.min(), LAT.max())
    table = [g for g in gauge_table(bounds) if g["in_domain"]]
    x = np.array([np.interp(g["lon"], LON[0], XC[0]) for g in table]) / 1e3       # grid is linear in lon/lat
    y = np.array([np.interp(g["lat"], LAT[:, 0], YC[:, 0]) for g in table]) / 1e3
    n = len(table)
    order = np.argsort([g["lat"] for g in table])
    z = np.empty(n)
    z[order] = pole + step * (np.arange(n) % 4)                    # neighbours in latitude get different heights
    kind = [GAUGE_KINDS.index(g["kind"]) for g in table]
    det = [int(g["deterministic"]) for g in table]
    head = "# vtk DataFile Version 3.0\n{}\nASCII\nDATASET POLYDATA\n"
    pts = "".join(f"{a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in zip(x, y, z))
    (out / "gauges.vtk").write_text(
        head.format("tsunami gauges") + f"POINTS {n} float\n" + pts
        + f"VERTICES {n} {2 * n}\n" + "".join(f"1 {i}\n" for i in range(n))
        + f"POINT_DATA {n}\nSCALARS kind int 1\nLOOKUP_TABLE default\n" + "".join(f"{k}\n" for k in kind)
        + "SCALARS deterministic int 1\nLOOKUP_TABLE default\n" + "".join(f"{d}\n" for d in det)
        + f"FIELD FieldData 1\nname 1 {n} string\n" + "".join(f"{g['name']}\n" for g in table))
    (out / "gauge_poles.vtk").write_text(
        head.format("tsunami gauge poles") + f"POINTS {2 * n} float\n"
        + "".join(f"{a:.4f} {b:.4f} 0.0\n{a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in zip(x, y, z))
        + f"LINES {n} {3 * n}\n" + "".join(f"2 {2 * i} {2 * i + 1}\n" for i in range(n)))
    (out / "gauges.csv").write_text("name,x,y,z,kind\n" + "".join(
        f"{g['name']},{a:.4f},{b:.4f},{c:.4f},{g['kind']}\n" for g, a, b, c in zip(table, x, y, z)))
    return n


if __name__ == "__main__":
    import sys
    from .paths import TSUNAMI_OUT
    export_paraview(sys.argv[1] if len(sys.argv) > 1 else TSUNAMI_OUT)
