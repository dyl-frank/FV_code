"""distmesh2d examples (run with ``python -m cfdedu_py.mesh.distmesh.meshdemo2d``)."""
import numpy as np

from cfdedu_py.mesh.distmesh.distance_functions import (dcircle, ddiff, dpoly, drectangle,
                                                        huniform)
from cfdedu_py.mesh.distmesh.distmesh2d import distmesh2d
from cfdedu_py.mesh.distmesh.mesh_utils import simpqual
from cfdedu_py.mesh.distmesh.simpplot import simpplot


def main(show=True):
    import matplotlib.pyplot as plt

    def fstats(p, t):
        print(f"{p.shape[0]} nodes, {t.shape[0]} elements, min quality {simpqual(p, t).min():.2f}")
        if show:
            plt.figure()
            simpplot(p, t)
            plt.show(block=False)

    print("Uniform Mesh on Unit Circle")
    fd = lambda p: np.sqrt((p ** 2).sum(axis=1)) - 1
    fstats(*distmesh2d(fd, huniform, 0.2, [[-1, -1], [1, 1]], None, rng=1))

    print("Rectangle with circular hole, refined at circle boundary")
    fd = lambda p: ddiff(drectangle(p, -1, 1, -1, 1), dcircle(p, 0, 0, 0.5))
    fh = lambda p: 0.05 + 0.3 * dcircle(p, 0, 0, 0.5)
    fstats(*distmesh2d(fd, fh, 0.05, [[-1, -1], [1, 1]], [[-1, -1], [-1, 1], [1, -1], [1, 1]], rng=1))

    print("Polygon")
    pv = np.array([[-0.4, -0.5], [0.4, -0.2], [0.4, -0.7], [1.5, -0.4], [0.9, 0.1],
                   [1.6, 0.8], [0.5, 0.5], [0.2, 1], [0.1, 0.4], [-0.7, 0.7], [-0.4, -0.5]])
    fstats(*distmesh2d(dpoly, huniform, 0.1, [[-1, -1], [2, 1]], pv, np.inf, pv, rng=1))

    print("Ellipse")
    fd = lambda p: p[:, 0] ** 2 / 2 ** 2 + p[:, 1] ** 2 / 1 ** 2 - 1
    fstats(*distmesh2d(fd, huniform, 0.2, [[-2, -1], [2, 1]], None, rng=1))

    print("Square, with size function point and line sources")
    fd = lambda p: drectangle(p, 0, 1, 0, 1)
    fh = lambda p: np.minimum(np.minimum(0.01 + 0.3 * np.abs(dcircle(p, 0, 0, 0)),
                                         0.025 + 0.3 * np.abs(dpoly(p, np.array([[0.3, 0.7], [0.7, 0.5]])))), 0.15)
    fstats(*distmesh2d(fd, fh, 0.01, [[0, 0], [1, 1]], [[0, 0], [1, 0], [0, 1], [1, 1]], rng=1))

    print("NACA0012 airfoil")
    hlead, htrail, hmax, circx, circr = 0.01, 0.04, 2, 2, 4
    a = 0.12 / 0.2 * np.array([0.2969, -0.1260, -0.3516, 0.2843, -0.1036])
    poly = [a[4], a[3], a[2], a[1], 0]
    fd = lambda p: ddiff(dcircle(p, circx, 0, circr),
                         (np.abs(p[:, 1]) - np.polyval(poly, p[:, 0])) ** 2 - a[0] ** 2 * p[:, 0])
    fh = lambda p: np.minimum(np.minimum(hlead + 0.3 * dcircle(p, 0, 0, 0),
                                         htrail + 0.3 * dcircle(p, 1, 0, 0)), hmax)
    fixx = 1 - htrail * np.cumsum(1.3 ** np.arange(5))
    fixy = a[0] * np.sqrt(fixx) + np.polyval(poly, fixx)
    fix = np.vstack([np.column_stack([circx + np.array([-1, 1, 0, 0]) * circr,
                                      [0, 0, -circr, circr]]),
                     [[0, 0], [1, 0]], np.column_stack([fixx, fixy]), np.column_stack([fixx, -fixy])])
    box = [[circx - circr, -circr], [circx + circr, circr]]
    fstats(*distmesh2d(fd, fh, min(hlead, htrail, hmax), box, fix, rng=1))
    if show:
        plt.show()


if __name__ == "__main__":
    main()
