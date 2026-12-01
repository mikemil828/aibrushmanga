"""Drawn surface textures: patterns an inker draws stroke by stroke where tracing a reference gives scribble.

    texture.weave_rings(sh, fr, (cx, cy, rx, ry), visible, value)   # woven straw: staggered dash rings

First used on the cherry-blossom panel's straw hat (after Michael's straw-hat sheet): the traced weave came out
as scribble, the drawn rings read as plaited straw.
"""
import numpy as np

from .humanize.core import in_part


@in_part('body')
def weave_rings(sh, fr, ellipse, visible, value=None, t=(0.36, 1.0), ring_ref=3.6, dash=7, gap=2, step_ref=1.2,
                pen='maru', pressure=(0.25, 0.85), seed=11, reserve=False):
    """Woven straw as on Michael's hat sheet: rings round a centre made of short dashes, each ring's dashes
    staggered against the last like plaited straw, so a brim reads as weave and not as scribble.

    ellipse: (cx, cy, rx, ry) in reference px, the rings' centre and outer radii (the crown's middle and the
    brim's edge); rings run from t[0] to t[1] of it, ring_ref reference px apart. visible: page mask where a
    dash may go (leave out the brim's traced edge lines and anything in front). value: page lightness 0..1 (the
    reference's); darker places get heavier dashes. dash, gap: in samples of step_ref reference px."""
    cx, cy, rx, ry = ellipse
    vis = np.asarray(visible, bool)
    H, W = vis.shape
    rng = np.random.default_rng(seed)
    n_strokes = 0
    for ring, tt in enumerate(np.arange(t[0], t[1], ring_ref / ry)):
        circ = 2 * np.pi * tt * (rx + ry) / 2
        n = int(circ / step_ref)
        th = np.linspace(-np.pi, np.pi, n, endpoint=False)
        x = fr.ox + (cx + tt * rx * np.cos(th)) * fr.s
        y = fr.oy + (cy + tt * ry * np.sin(th)) * fr.s
        xi, yi = np.clip(x.astype(int), 0, W - 1), np.clip(y.astype(int), 0, H - 1)
        ok = vis[yi, xi]
        phase = (ring % 2) * (dash + gap) // 2 + int(rng.integers(0, 2))
        for i0 in range(-phase, n, dash + gap):
            i1 = i0 + dash + int(rng.integers(-1, 2))
            idx = list(range(max(i0, 0), min(i1, n)))
            if len(idx) < 4 or not ok[idx].all():
                continue
            if value is None:
                pr = 0.5 * (pressure[0] + pressure[1])
            else:
                v = value[yi[idx[len(idx) // 2]], xi[idx[len(idx) // 2]]]
                pr = float(np.clip(0.3 + (0.9 - v) * 2.0, *pressure))
            sh.stroke([(x[q], y[q]) for q in idx[::2] + [idx[-1]]], pen=pen, pressure=pr, taper=(0.12, 0.12))
            n_strokes += 1
    if reserve and hasattr(sh, 'reserve'):
        sh.reserve(vis)
    return n_strokes
