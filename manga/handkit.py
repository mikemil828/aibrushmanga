"""Hands drawn from traced shapes, not built from cylinders.

sketch.hand builds a hand from capsules and a palm slab: right for construction, and the reason inked hands
read as mannequin parts. A hand's silhouette (the knuckle bumps, the web of the thumb, fingers that taper and
overlap) is hard to construct and easy to trace, so the shapes here were traced once from the hand library's
own photos (examples/pose_library/build_hand_shapes.py -> pose_library/hand_shapes.json): the outline and a
handful of inner lines (finger edges over the palm, gaps between touching fingers, a main crease), in the
library's units. A placed pose carries them onto the page with the similarity that fits its joints.

    from manga import pose, handkit
    hp = pose.hand_pose('wave', centre=c, size=s, angle=a, mirror=False)
    hk = handkit.place('wave', hp['points'])            # None if the pose has no traced shape
    m = hk['mask'](sh)                                  # bool mask at the sheet's size
    handkit.draw(sh, hk, width=line_px)                 # paper fill, contour, inner lines

It only works for the library's own poses (a pose bent further with pose.curl keeps the traced shape of the
unbent one); for anything else use sketch.hand.
"""
import json
import os

import numpy as np
from scipy import ndimage as nd

from . import contour
from .sheet import _poly_mask

SHAPES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pose_library', 'hand_shapes.json')
_CACHE = {}


def shapes():
    if 'lib' not in _CACHE:
        with open(SHAPES) as fh:
            J = json.load(fh)
        _CACHE['lib'] = {k: v for k, v in J.items() if not k.startswith('_')}
    return _CACHE['lib']


def _fit(A, B, reflect):
    A = A * np.array([-1, 1]) if reflect else A
    ca, cb = A.mean(0), B.mean(0)
    a, b = A - ca, B - cb
    U, S, Vt = np.linalg.svd(a.T @ b)
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1
    R = (U @ D @ Vt).T
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    err = np.linalg.norm(a @ R.T * s - b, axis=1).mean()

    def f(P):
        P = np.asarray(P, float)
        P = P * np.array([-1, 1]) if reflect else P
        return (P - ca) @ R.T * s + cb
    return f, err, s


def place(name, points):
    """The traced shape of library pose `name`, laid on a placed pose's joints `points` (21, 2). Returns
    {'outline', 'lines', 'wrist_cut', 'scale', 'mask'} or None when the pose has no traced shape."""
    lib = shapes()
    if name not in lib:
        return None
    from . import pose
    L = np.asarray(pose.hand_pose(name)['points'], float)
    B = np.asarray(points, float)
    f, err, s = min((_fit(L, B, r) for r in (False, True)), key=lambda t: t[1])
    e = lib[name]
    out = f(np.asarray(e['outline'], float))
    lines = [f(np.asarray(pl, float)) for pl in e['lines']]
    # the outline's cut across the wrist (where the forearm carries on): points behind the wrist joint
    u = L[9] - L[0]
    u = u / np.linalg.norm(u)
    along = np.asarray(e['outline'], float) @ u
    cut = along < -6.0

    def mask(sh):
        return _poly_mask([tuple(p) for p in out], sh.W, sh.H, sh.k) > 0.5

    return {'outline': out, 'lines': lines, 'wrist_cut': cut, 'scale': s, 'err': err / (100 * s), 'mask': mask}


def draw(sh, hk, width=3.0, light=(0.6, -0.8), vis=None, line_k=0.55, fill=True, seed=0):
    """Ink a placed hand: paper inside, the outline by manga.contour (not across the wrist cut), the inner
    lines with the maru pen, tapered at both ends and kept inside the hand."""
    m = hk['mask'](sh)
    if fill:
        sh.fill(m, mode='white')
    H, W = m.shape
    # where the outline may show: not along the wrist cut
    cutm = np.zeros_like(m)
    for (x, y), c in zip(hk['outline'], hk['wrist_cut']):
        if c:
            xi, yi = int(round(x * sh.k)), int(round(y * sh.k))
            if 0 <= xi < W and 0 <= yi < H:
                cutm[yi, xi] = True
    cutm = nd.binary_dilation(cutm, iterations=max(3, int(1.2 * width)))
    v = ~cutm if vis is None else (~cutm & vis)
    contour.ink(sh, m, width=width, light=light, vis=v, seed=seed, gap=0.15, max_len=40 * width, step=2.0,
                polys=[hk['outline']])
    inner = nd.binary_erosion(m, iterations=max(2, int(1.5 * width)))
    p = float(contour.pressure_for(width * line_k, 'maru', sh.ppm0))
    for pl in hk['lines']:
        keep = [tuple(q) for q in pl if inner[min(H - 1, max(0, int(q[1]))), min(W - 1, max(0, int(q[0])))]]
        if len(keep) > 3:
            sh.stroke(keep, pen='maru', pressure=p, taper=(1.2, 1.6))
    return m
