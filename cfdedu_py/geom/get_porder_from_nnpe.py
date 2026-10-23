from math import comb


def get_porder_from_nnpe(etype, ndim, nnpe):
    """Polynomial degree from number of nodes per element."""
    if etype.lower() == "hcube":
        return int(round(nnpe ** (1 / ndim) - 1))
    elif etype.lower() == "simp":
        porder = 0
        while comb(porder + ndim, ndim) != nnpe:
            porder += 1
        return porder
    raise ValueError(f"etype = {etype} not supported")
