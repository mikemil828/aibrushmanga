"""Limbs as anatomical contours, not tubes.

A tube arm is the clearest mannequin sign: two parallel lines with a round end. A drawn arm swells and
narrows where the muscles are, and the two sides are not mirror images: on the upper arm the deltoid makes
a shoulder bulge on the outside that tucks in a third of the way down, the biceps swells the inside; on the
forearm the muscle mass sits high, just below the elbow, on the thumb side (brachioradialis) and a little
lower on the inside (flexors), and both run into a slim wrist. The elbow is narrower than either.

    from manga import limbs
    upper, fore, elbow_fill = limbs.arm(shoulder, elbow, wrist, r_upper, r_fore, body_c=torso_centre)
    mask = poly_mask(upper) | poly_mask(fore) | poly_mask(elbow_fill)     # closed polygons (page px)

The profiles are half-widths along each segment in units of its radius (the radius a tube arm would have),
read from anime figure references and anatomy drawing; ARM_UPPER/ARM_FORE can be changed per character
(a boy's forearm swells more, a small child's hardly at all).
"""
import numpy as np

from . import geom

# (t along the segment 0..1, outer side, inner side): outer = away from the body
ARM_UPPER = [(0.0, 1.08, 0.92), (0.12, 1.2, 0.95), (0.3, 1.12, 1.0), (0.45, 0.98, 1.02), (0.65, 0.94, 0.96),
             (0.85, 0.86, 0.84), (1.0, 0.8, 0.78)]
ARM_FORE = [(0.0, 0.86, 0.8), (0.12, 1.02, 0.94), (0.25, 1.08, 1.0), (0.45, 0.98, 0.92), (0.7, 0.8, 0.74),
            (0.9, 0.66, 0.62), (1.0, 0.62, 0.6)]
LEG_THIGH = [(0.0, 1.05, 1.0), (0.2, 1.1, 1.05), (0.5, 1.0, 0.95), (0.8, 0.82, 0.8), (1.0, 0.72, 0.7)]
LEG_SHIN = [(0.0, 0.74, 0.7), (0.2, 0.92, 0.84), (0.35, 0.95, 0.86), (0.6, 0.78, 0.72), (0.85, 0.58, 0.56),
            (1.0, 0.55, 0.55)]


def segment(a, b, r, profile, out=1.0, n=24, cap=0.6):
    """A closed outline from a to b, half-widths r * profile on each side; `out` (+1/-1) says which side of
    a->b (its left normal) is the outer one. The ends are rounded by `cap` (share of a half circle)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / (np.linalg.norm(b - a) + 1e-9)
    nl = np.array([-u[1], u[0]]) * out                       # toward the outer side
    T = np.array([p[0] for p in profile])
    t = np.linspace(0, 1, n)
    wo = np.interp(t, T, [p[1] for p in profile]) * r
    wi = np.interp(t, T, [p[2] for p in profile]) * r
    axis = a[None] + (b - a)[None] * t[:, None]
    outer = axis + nl * wo[:, None]
    inner = axis - nl * wi[:, None]

    def end(c, w0, w1, d, k=7):
        # a rounded end from one side to the other, bulging along d
        q = np.linspace(0, np.pi, k)[1:-1]
        mid = (w0 - w1) / 2
        rad = (w0 + w1) / 2
        return [c + nl * (mid + rad * np.cos(x)) + d * rad * cap * np.sin(x) for x in q]

    ring = list(outer) + end(b, wo[-1], wi[-1], u) + list(inner[::-1]) + end(a, -wi[0], -wo[0], -u)[::-1]
    ring = [tuple(p) for p in geom.catmull([tuple(p) for p in ring] + [tuple(ring[0])], per=3)]
    return ring


def _outer_sign(a, b, body_c):
    a, b, c = (np.asarray(v, float) for v in (a, b, body_c))
    u = b - a
    nl = np.array([-u[1], u[0]])
    return -1.0 if (c - a) @ nl > 0 else 1.0              # the outer side faces away from the body


def arm(shoulder, elbow, wrist, r_upper, r_fore, body_c, upper=ARM_UPPER, fore=ARM_FORE):
    """The upper arm and forearm outlines (closed polygons). r_upper / r_fore: tube radii (the widths a
    capsule arm would use); body_c: a point in the torso, to tell outer from inner."""
    so = _outer_sign(shoulder, elbow, body_c)
    fo = _outer_sign(elbow, wrist, body_c)
    up, fo_ = segment(shoulder, elbow, r_upper, upper, so), segment(elbow, wrist, r_fore, fore, fo)
    return up, fo_, joint(up, fo_, elbow, 1.1 * r_upper)


def joint(a, b, c, reach):
    """The convex hull of two outlines' points within `reach` of the joint c: fills the notch where two
    segments meet at an angle (add it to their mask)."""
    from .sketch import _hull
    c = np.asarray(c, float)
    pts = np.array([p for p in list(a) + list(b) if np.hypot(p[0] - c[0], p[1] - c[1]) < reach])
    return [tuple(p) for p in _hull(pts)] if len(pts) >= 3 else []


def leg(hip, knee, ankle, r_thigh, r_shin, body_c, thigh=LEG_THIGH, shin=LEG_SHIN):
    """Thigh and shin outlines, as arm()."""
    th = segment(hip, knee, r_thigh, thigh, _outer_sign(hip, knee, body_c))
    sn = segment(knee, ankle, r_shin, shin, _outer_sign(knee, ankle, body_c))
    return th, sn, joint(th, sn, knee, 1.1 * r_thigh)
