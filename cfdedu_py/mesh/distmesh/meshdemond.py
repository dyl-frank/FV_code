"""distmeshnd examples (run with ``python -m cfdedu_py.mesh.distmesh.meshdemond``)."""
import numpy as np

from cfdedu_py.mesh.distmesh.distance_functions import dsphere, ddiff, dintersect, huniform
from cfdedu_py.mesh.distmesh.distmeshnd import distmeshnd
from cfdedu_py.mesh.distmesh.simpplot import simpplot


def fd10(p):
    r = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
    z = p[:, 2]
    d1 = r - 1
    d2 = z - 1
    d3 = -z - 1
    d4 = np.sqrt(d1 ** 2 + d2 ** 2)
    d5 = np.sqrt(d1 ** 2 + d3 ** 2)
    d = dintersect(dintersect(d1, d2), d3)
    ix = (d1 > 0) & (d2 > 0)
    d[ix] = d4[ix]
    ix = (d1 > 0) & (d3 > 0)
    d[ix] = d5[ix]
    return ddiff(d, dsphere(p, 0, 0, 0, 0.5))


def fh10(p):
    return np.minimum(4 * np.sqrt((p ** 2).sum(axis=1)) - 1, 2)


def main(show=True):
    import matplotlib.pyplot as plt

    print("(9) 3-D Unit ball")
    fd = lambda p: np.sqrt((p ** 2).sum(axis=1)) - 1
    p, t = distmeshnd(fd, huniform, 0.2, [[-1, -1, -1], [1, 1, 1]], None, rng=1)
    if show:
        simpplot(p, t, lambda q: q[:, 1] > 0)
    print("(10) Cylinder with hole")
    p, t = distmeshnd(fd10, fh10, 0.1, [[-1, -1, -1], [1, 1, 1]], None, rng=1)
    if show:
        simpplot(p, t, lambda q: q[:, 1] > 0)
        plt.show()


if __name__ == "__main__":
    main()
