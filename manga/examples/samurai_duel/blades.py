"""The two katana blades drawn as smooth curves (round 3). Traced, their edges came out bumpy: the screen's dots
touch the thin edge lines. Here each blade's two edges are measured from the reference's dark ridges inside a
corridor round a hand-read centre line (reference px), fitted as smooth offsets along it, and inked as single
long strokes: a thin back line and a heavier cutting edge, as an inker would rule them."""
import numpy as np
from scipy import ndimage as nd
from manga import geom

# centre lines read off tools.gridcrop (reference px), hilt end first; hw = corridor half-width
BLADES = {
    'raised': dict(pts=[(458, 290), (550, 318), (647, 360), (780, 420), (890, 485), (975, 560)], hw=17),
    'block': dict(pts=[(588, 612), (610, 540), (640, 450), (680, 370), (705, 325), (760, 220), (810, 155),
                       (837, 122)], hw=13),
}


def edges(name, ridge_r, dark_r):
    """The blade's two edges as (N, 2) point arrays in reference px: (side -1, side +1), each with its width.
    ridge_r, dark_r: bool arrays at reference scale (dark ridges; dark pixels)."""
    b = BLADES[name]
    C = geom.resample(geom.catmull(np.array(b['pts'], float), 16), 2.0)[0]
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.column_stack([-T[:, 1], T[:, 0]])
    s = geom.arclen(C)
    ys, xs = np.nonzero(ridge_r & dark_r)
    P = np.column_stack([xs, ys]).astype(float)
    # nearest centre point for each candidate pixel (brute force on a coarse grid is fine at this size)
    from scipy.spatial import cKDTree
    d, i = cKDTree(C).query(P, distance_upper_bound=b['hw'] * 1.6)
    ok = np.isfinite(d)
    P, i = P[ok], i[ok]
    off = np.einsum('ij,ij->i', P - C[i], N[i])
    keep = np.abs(off) <= b['hw']
    P, i, off = P[keep], i[keep], off[keep]
    out = {}
    for side in (-1, 1):
        m = (np.sign(off) == side) & (np.abs(off) > 2.0)
        if m.sum() < 20:
            continue
        t, o = s[i[m]], off[m]
        # robust smooth fit of the offset along the blade: a cubic, refitted without the worst outliers
        w = np.ones_like(t)
        for _ in range(3):
            c = np.polyfit(t, o, 3, w=w)
            r = o - np.polyval(c, t)
            w = 1.0 / (1.0 + (r / 1.5) ** 2)
        t0, t1 = np.percentile(t, 1), np.percentile(t, 99)
        sel = (s >= t0) & (s <= t1)
        oo = np.polyval(c, s[sel])
        # density of ridge support along the blade: where the edge has no support (hidden, or lost in the spark)
        hist, be = np.histogram(t, bins=np.arange(0, s[-1] + 8, 8))
        sup = np.interp(s[sel], (be[:-1] + be[1:]) / 2, nd.uniform_filter1d((hist > 0).astype(float), 3))
        out[side] = (C[sel] + N[sel] * oo[:, None], sup)
    return out
