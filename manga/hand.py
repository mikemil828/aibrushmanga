"""Ink a hand over its construction (sketch.hand): the outline of each part where nothing nearer covers it.

    from manga import pose, sketch, hand
    h = sketch.hand(sh, pose.place(joints, centre=(600, 800), size=300), width=0.85)
    hand.ink(sh, h)

The parts are inked nearest first (sketch.hand sorts them), and a farther part's outline stops where a nearer
part covers it, so an overlap reads as one line ending against another, as an inker draws it. The hand's outer
edge gets the full pen and the lines inside the silhouette (a finger over the palm, a finger over a finger)
a lighter one.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from . import geom


def _raster(polys, W, H):
    im = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        if len(p) > 2:
            d.polygon([tuple(q) for q in np.asarray(p, float)], fill=255)
    return np.asarray(im) > 127


def masks(h, W, H):
    """Each part's filled mask (base px), in the order of h['parts'] (nearest first), and the silhouette."""
    ms = [_raster(p.get('polys', [p['poly']]), W, H) for p in h['parts']]
    return ms, np.logical_or.reduce(ms)


def ink(sh, h, pen='g_pen', pressure=0.6, inner=0.65, creases=0.35, gap=1.5, min_len=6.0, soft=0.3, seed=None):
    """Ink the hand built by sketch.hand.

    pressure -- outer silhouette; inner -- lines inside the silhouette, as a fraction of it.
    creases  -- short joint creases across the fingers' middle joints (0 = none), as a fraction of pressure.
    gap      -- px a farther outline stops short of the nearer part's edge.
    soft     -- how much a part's outline is rounded (joints swell into each other), in finger radii.
    Returns the silhouette mask (base px) for tone or a white fill under the hand."""
    W, H = sh.W0, sh.H0
    ms, sil = masks(h, W, H)
    edge = sil & ~nd.binary_erosion(sil, iterations=2)
    covered = np.zeros((H, W), bool)
    rng = np.random.default_rng(seed)
    for p, m in zip(h['parts'], ms):
        f = nd.gaussian_filter(m.astype(float), max(1.0, soft * p.get('r', 6.0)))
        vis = ~nd.binary_dilation(covered, iterations=max(1, int(round(gap)))) if covered.any() else np.ones_like(m)
        for c in geom.outlines(f, 0.5, min_len=min_len):
            # start a closed outline where it is hidden, so a run does not break at an arbitrary point
            C = np.asarray(c, float)
            xi = np.clip(C[:, 0].astype(int), 0, W - 1)
            yi = np.clip(C[:, 1].astype(int), 0, H - 1)
            hid = np.nonzero(~vis[yi, xi])[0]
            if np.hypot(*(C[0] - C[-1])) < 3 and len(hid):
                C = np.roll(C[:-1], -hid[0], axis=0)
            for run in geom.visible_runs(C, vis, step=2.0, min_len=0):
                R = np.asarray(run)
                if len(R) < 2 or geom.arclen(R)[-1] < min_len:
                    continue
                xi = np.clip(R[:, 0].astype(int), 0, W - 1)
                yi = np.clip(R[:, 1].astype(int), 0, H - 1)
                outer = edge[yi, xi].mean() > 0.5
                sh.stroke([tuple(q) for q in R], pen=pen, pressure=pressure * (1.0 if outer else inner),
                          seed=int(rng.integers(1 << 30)))
        covered |= m
    if creases > 0:
        P, rad = h['joints'], h['radius']
        cov_by = {}
        acc = np.zeros((H, W), bool)
        for p, m in zip(h['parts'], ms):
            cov_by[p['name']] = acc.copy()
            acc |= m
        for name, j in (('index', 6), ('middle', 10), ('ring', 14), ('little', 18), ('thumb', 3)):
            a, b = P[j - 1], P[j + 1]
            d = b - a
            n = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-6)
            seg = [P[j] + n * rad[j] * s for s in np.linspace(-0.45, 0.45, 5)]
            for run in geom.visible_runs(seg, ~cov_by.get(name, np.zeros((H, W), bool)), step=2.0,
                                         min_len=0):
                sh.stroke(run, pen=pen, pressure=pressure * creases, seed=int(rng.integers(1 << 30)))
    return sil
