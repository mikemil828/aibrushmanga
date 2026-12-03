"""Hair as locks, for a character drawn without a reference.

A manga artist does not draw hair as a helmet with lines scratched into it. They draw it as locks: tapered
ribbons that leave a parting or the crown whorl, lie over the shell of the skull, leave it at its widest and
fall, each ending in a point. The fringe is a fan of such locks from the parting over the forehead, with
forehead showing between the tips; long hair is a sheet of them, ending in a ragged row of points. In the
published look a black-haired character's hair is solid black, the locks told apart by thin white gaps where
one lies over another, and the light is a ring of short white slivers across the crown.

This module builds the locks in the head's own 3D space (head units: cranium radius 1, y down, z toward the
viewer, as manga.sketch.head builds the head) and projects them through the head, so the same hairstyle holds
from facing us to a profile and when the head looks up or down.

    from manga import sketch, hairkit
    h = sketch.head(sh, c, r, turn=0.4, draw=False)
    hk = hairkit.Hair('long', seed=3)
    hk.draw(sh, h, layer='back')          # behind the head: back hair and the far side's locks
    ...                                   # face, neck, body
    hk.draw(sh, h, layer='front')         # fringe and the locks in front of the shoulders
    hk.mask(h, layer='back')              # bool masks for halos, figure masks and shadows

Styles: STYLES holds the presets ('long', 'bob', 'short'); pass your own dict of the same shape to change one.
fill='black' (published look) or 'line' (light hair: paper inside, an ink line round each lock).
"""
import numpy as np
from scipy import ndimage as nd

from .sheet import _poly_mask

HAIR_TOP = 1.25      # the hair's top above the cranium centre (cranium radii): anime hair has volume


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _sph(theta, phi, rad):
    """A point on a sphere: theta from the top (0) down, phi round from the front (0) to the viewer's right."""
    t, p = np.deg2rad(theta), np.deg2rad(phi)
    return rad * np.array([np.sin(t) * np.sin(p), -np.cos(t), np.sin(t) * np.cos(p)])


def _shell(d):
    """The hair shell's radius in direction d (unit): HAIR_TOP on top, closer to the skull at the sides and on
    the forehead, so the hair has volume on the crown and lies flat lower down."""
    d = _unit(d)
    up = np.clip(-d[..., 1], 0, 1)
    front = np.clip(d[..., 2], 0, 1) * (1 - up)
    return 1.1 + (HAIR_TOP - 1.1) * up ** 1.5 - 0.04 * front


def _slerp(a, b, n):
    """n points from a to b over the shell (directions interpolated on the sphere, radius from _shell)."""
    ua, ub = _unit(a), _unit(b)
    om = np.arccos(np.clip(ua @ ub, -1, 1))
    t = np.linspace(0, 1, n)[:, None]
    if om < 1e-4:
        d = ua + (ub - ua) * t
    else:
        d = (np.sin((1 - t) * om) * ua + np.sin(t * om) * ub) / np.sin(om)
    d = _unit(d)
    return d * _shell(d)[:, None]


# ---------------------------------------------------------------------------------------------------- styles
# Each lock group: kind, how many, and ranges the locks are spread over. Angles in degrees (phi round from the
# front to the viewer's right), lengths in head units below the cranium centre (the chin is at about 1.4).
STYLES = {
    # long and straight, past the chest, a fringe parted a little to one side, a lock each side framing the face
    'long': {
        'crown': (14, 180),               # crown whorl: theta, phi (behind the top)
        'part': (24, -14),                # fringe parting: theta, phi
        'groups': [
            # the back sheet: from the whorl over the skull, leaving it at its widest, falling to the hem
            {'kind': 'fall', 'n': 15, 'phi': (-150, 150), 'leave': 104, 'end': (4.1, 4.9), 'w': 0.24,
             'flare': 0.25, 'layer': 'back', 'from': 'crown'},
            # side locks behind the ears, a little shorter
            {'kind': 'fall', 'n': 6, 'phi': (-112, 112), 'skip': (-60, 60), 'leave': 100, 'end': (3.4, 4.2),
             'w': 0.2, 'flare': 0.2, 'layer': 'back', 'from': 'part'},
            # the top: locks from the parting back over the crown (cover the join of fringe and back hair)
            {'kind': 'cap', 'n': 9, 'phi': (-120, 120), 'skip': (-28, 28), 'leave': 70, 'w': 0.26,
             'layer': 'back', 'from': 'part'},
            # face-framing locks in front of the ears, over the shoulders to the chest
            {'kind': 'frame', 'n': 2, 'side': (-1, 1), 'x': 0.86, 'end': (2.7, 3.3), 'w': 0.15, 'flare': -0.05,
             'layer': 'front'},
            # the fringe: a fan from the parting, tips between the brows and the eyes
            {'kind': 'fringe', 'n': 7, 'x': (-0.85, 0.85), 'tip': (0.04, 0.3), 'w': 0.15, 'layer': 'front'},
        ],
    },
    # chin-length bob: the back sheet ends at the jaw, its tips curling in under it
    'bob': {
        'crown': (14, 180),
        'part': (22, 8),
        'groups': [
            {'kind': 'fall', 'n': 15, 'phi': (-150, 150), 'leave': 98, 'end': (1.45, 1.7), 'w': 0.30,
             'flare': 0.08, 'curl': -0.14, 'layer': 'back', 'from': 'crown'},
            {'kind': 'fall', 'n': 6, 'phi': (-110, 110), 'skip': (-60, 60), 'leave': 96, 'end': (1.35, 1.6),
             'w': 0.25, 'flare': 0.05, 'curl': -0.16, 'layer': 'back', 'from': 'part'},
            {'kind': 'cap', 'n': 9, 'phi': (-120, 120), 'skip': (-28, 28), 'leave': 70, 'w': 0.26,
             'layer': 'back', 'from': 'part'},
            {'kind': 'frame', 'n': 2, 'side': (-1, 1), 'x': 0.84, 'end': (1.35, 1.5), 'w': 0.17, 'flare': -0.06,
             'curl': -0.1, 'layer': 'front'},
            {'kind': 'fringe', 'n': 8, 'x': (-0.9, 0.9), 'tip': (0.12, 0.3), 'w': 0.14, 'layer': 'front'},
        ],
    },
    # short boy's hair: spiky locks off the crown, a short ragged fringe, the nape just showing
    'short': {
        'crown': (16, 180),
        'part': (20, 0),
        'groups': [
            {'kind': 'fall', 'n': 11, 'phi': (-150, 150), 'leave': 96, 'end': (0.6, 0.95), 'w': 0.3,
             'flare': 0.3, 'curl': 0.22, 'layer': 'back', 'from': 'crown'},
            {'kind': 'cap', 'n': 9, 'phi': (-140, 140), 'skip': (-24, 24), 'leave': 92, 'w': 0.3,
             'lift': 0.32, 'layer': 'back', 'from': 'part'},
            {'kind': 'frame', 'n': 2, 'side': (-1, 1), 'x': 0.9, 'end': (0.55, 0.7), 'w': 0.16, 'flare': 0.04,
             'layer': 'front'},
            {'kind': 'fringe', 'n': 6, 'x': (-0.95, 0.95), 'tip': (-0.04, 0.2), 'w': 0.19, 'layer': 'front',
             'kink': 0.08},
        ],
    },
}


class Lock:
    """One lock: a spine of 3D points (root to tip) in head units, a half-width and a layer."""

    def __init__(self, spine, w, layer, kind, rng, leave=None):
        self.spine = np.asarray(spine, float)
        self.leave = leave            # index where the lock leaves the head and hangs (None: lies on the head)
        self.w = float(w)
        self.layer = layer
        self.kind = kind
        self.split = rng.random() < 0.45 and kind in ('fall', 'fringe')    # a forked tip
        self.edge_seed = int(rng.integers(1 << 30))

    def width(self, t):
        """Half-width along the lock (t 0 root .. 1 tip): full soon after the root, swelling a little, then a
        long taper to a point (the last third)."""
        t = np.asarray(t, float)
        rise = np.clip(t / 0.08, 0, 1) ** 0.5 * 0.7 + 0.3
        # fringe locks taper over their last 55%: neighbours that touch at the root part in deep V's, the
        # forehead showing between the points
        tl = 0.55 if self.kind == 'fringe' else 0.4
        taper = np.clip((1 - t) / tl, 0, 1) ** 0.85
        return self.w * rise * (1 + 0.12 * np.sin(np.pi * np.clip(t / 0.7, 0, 1))) * taper


def _resample(P, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, P[:, k]) for k in range(P.shape[1])], 1)


def _fall(top, leave_pt, end_y, flare, curl, n=40, out=None):
    """A lock that runs over the shell from `top` to `leave_pt`, then falls to height end_y, drifting outward
    by `flare` (head units at the tip), the tip bent by `curl` (+ outward, - in under)."""
    on = _slerp(top, leave_pt, 18)
    if out is None:
        out = _unit(np.array([leave_pt[0], 0.0, leave_pt[2]]))
    drop = max(end_y - leave_pt[1], 0.05)
    t = np.linspace(0, 1, 22)[1:]
    # the hair leaves the shell tangentially, then hangs: drift grows with the square of the drop
    tang = _unit(on[-1] - on[-3])
    # just below the shell the hair follows the skull's curve in a little before it hangs straight
    hang = leave_pt + np.outer(t * drop, [0, 1, 0]) + np.outer(0.12 * np.sin(np.pi * np.clip(t * drop / 1.2, 0, 1)), tang)
    hang = hang + np.outer(flare * np.clip((t - 0.35) / 0.65, 0, 1) ** 1.5, out)
    hang = hang + np.outer(curl * np.clip((t - 0.8) / 0.2, 0, 1) ** 2, out)
    sp = _resample(np.vstack([on, hang]), n)
    # where it leaves the shell (the hanging part turns with gravity, not with the head: see Hair._spine)
    d_on = np.linalg.norm(np.diff(on, axis=0), axis=1).sum()
    d_all = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sp, axis=0), axis=1))]
    _fall.leave = int(np.searchsorted(d_all, d_on))
    return sp


def build(style='long', seed=0):
    """The locks of a hairstyle (a STYLES name or a dict of the same shape), jittered by `seed`."""
    st = STYLES[style] if isinstance(style, str) else style
    rng = np.random.default_rng(seed)
    crown = _sph(*st['crown'], 1.0)
    crown = crown * _shell(_unit(crown))
    part = _sph(*st['part'], 1.0)
    part = part * _shell(_unit(part))
    locks = []
    for g in st['groups']:
        n, kind = g['n'], g['kind']
        jit = lambda a, s: a + rng.uniform(-s, s)
        if kind in ('fall', 'cap'):
            phis = np.linspace(g['phi'][0], g['phi'][1], n)
            if 'skip' in g:
                phis = phis[(phis < g['skip'][0]) | (phis > g['skip'][1])]
            step = (g['phi'][1] - g['phi'][0]) / max(n - 1, 1)
            for ph in phis:
                ph = jit(ph, 0.3 * step)
                root = crown if g.get('from', 'crown') == 'crown' else part
                if kind == 'fall':
                    lv = _sph(jit(g['leave'], 4), ph, 1.0)
                    lv = lv * _shell(_unit(lv))
                    end = rng.uniform(*g['end'])
                    # the front of the sheet (toward the face) is shorter: hair parts over the shoulders
                    end -= 0.45 * max(0.0, np.cos(np.deg2rad(ph))) * (end - 1.2) * 0.5
                    sp = _fall(root, lv, end, g.get('flare', 0.1) * rng.uniform(0.6, 1.3), g.get('curl', 0.0))
                    leave = _fall.leave
                else:
                    leave = None
                    lv = _sph(jit(g['leave'], 6), ph, 1.0)
                    lv = lv * _shell(_unit(lv)) * (1 + g.get('lift', 0.0))
                    sp = _slerp(root, lv, 30)
                    if g.get('lift'):
                        sp = sp * (1 + g['lift'] * np.linspace(0, 1, len(sp))[:, None] ** 2)
                w = g['w'] * rng.uniform(0.8, 1.15)
                locks.append(Lock(sp, w, g['layer'], kind, rng, leave))
        elif kind == 'frame':
            for s in g['side']:
                x = s * g['x']
                a = np.array([x, -0.05, 0.5])
                a = _unit(a) * _shell(_unit(a))
                lv = np.array([s * 0.92, 0.25, 0.42])
                lv = _unit(lv) * _shell(_unit(lv))
                end = rng.uniform(*g['end'])
                sp = _fall(part, lv, end, g.get('flare', 0.0), g.get('curl', 0.0), out=np.array([s, 0, 0.3]))
                # a frame lock hugs the cheek, then swings out over the shoulder: bow it toward the face
                t = np.linspace(0, 1, len(sp))
                sp[:, 0] -= s * 0.06 * np.sin(np.pi * np.clip((t - 0.3) / 0.5, 0, 1))
                lv1 = _fall.leave
                locks.append(Lock(sp, g['w'] * rng.uniform(0.9, 1.15), g['layer'], kind, rng, lv1))
                # a thin second lock beside it, a little behind and shorter
                sp2 = _fall(part, lv * np.array([1.04, 1, 0.9]), end - rng.uniform(0.2, 0.5),
                            g.get('flare', 0.0) + 0.05 * s, g.get('curl', 0.0), out=np.array([s, 0, 0.3]))
                locks.append(Lock(sp2, g['w'] * 0.7, g['layer'], kind, rng, _fall.leave))
        elif kind == 'fringe':
            xs = np.linspace(g['x'][0], g['x'][1], n)
            step = (g['x'][1] - g['x'][0]) / max(n - 1, 1)
            px = part[0]
            for i, x in enumerate(xs):
                x = jit(x, 0.25 * step)
                # longer near the middle and on the side the fringe sweeps to, a long lock between the eyes
                y = g['tip'][0] + (g['tip'][1] - g['tip'][0]) * rng.uniform(0.3, 1.0)
                if abs(x) < 0.2:
                    y = g['tip'][1] + 0.05
                # the tip sweeps away from the parting
                d = np.array([x, y, 0.0])
                z = np.sqrt(max(1.12 ** 2 - x ** 2 - y ** 2, 0.15))
                tip = np.array([x + 0.08 * np.sign(x - px), y, z])
                mid = _unit(np.array([0.6 * x + 0.4 * px, -0.35, 1.0]))
                mid = mid * _shell(mid)
                a = _slerp(part, mid, 12)
                b = _slerp(mid, np.array([tip[0], min(y, 0.0), z]), 10)[1:]
                fall = np.array([[tip[0], yy, max(z - 0.03 * (yy - min(y, 0.0)), 0.3)] for yy in
                                 np.linspace(min(y, 0.0), y, 8)[1:]]) if y > 0 else np.zeros((0, 3))
                sp = np.vstack([a, b, fall])
                if g.get('kink'):
                    sp[-6:, 0] += g['kink'] * np.sign(x - px) * np.linspace(0, 1, 6) ** 2
                locks.append(Lock(_resample(sp, 36), g['w'] * rng.uniform(0.75, 1.2), g['layer'], kind, rng))
    return locks


class Hair:
    """A hairstyle's locks, drawn through a head from manga.sketch.head (draw=False is fine)."""

    def __init__(self, style='long', seed=0, fill='black', light=(-0.55, -0.8)):
        self.locks = build(style, seed)
        self.seed = seed
        self.fill = fill
        self.light = light            # the light ring's direction on the shell, (x, y) of the lit side

    # ---------------------------------------------------------------- geometry on the page
    def _gravity(self, head):
        """The page's down in the head's own 3D space (unit), so hanging hair falls down the page whatever
        the head's tilt and nod."""
        key = id(head)
        if getattr(self, '_gkey', None) != key:
            r = head['cranium'][1]
            E = np.eye(3)
            p0 = np.asarray(head['project'](np.zeros((1, 3))), float)[0]
            M = (np.asarray(head['project'](E), float) - p0) / r                  # 3 x 2
            f = np.asarray(head['facing'](E), float)                             # 3
            A = np.vstack([M[:, 0], M[:, 1], f])
            g = np.linalg.solve(A, np.array([0.0, 1.0, 0.0]))
            self._g = _unit(g)
            self._gkey = key
            self._sp = {}
        return self._g

    def _spine(self, head, lk):
        """The lock's spine with its hanging part (after it leaves the head) turned from the head's down to the
        page's down."""
        g = self._gravity(head)
        k = id(lk)
        if k in self._sp:
            return self._sp[k]
        sp = lk.spine
        if lk.leave is not None and 0 < lk.leave < len(sp) - 1:
            a = np.array([0.0, 1.0, 0.0])
            v = np.cross(a, g)
            c = float(a @ g)
            if np.linalg.norm(v) > 1e-6:
                vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                R = np.eye(3) + vx + vx @ vx / (1 + c)
                sp = sp.copy()
                o = sp[lk.leave]
                sp[lk.leave:] = o + (sp[lk.leave:] - o) @ R.T
        self._sp[k] = sp
        return sp

    def _outline(self, head, lk, widen=1.0, n=None):
        """The lock's outline on the page: left edge root to tip, right edge back."""
        P2 = np.asarray(head['project'](self._spine(head, lk)), float)
        r = head['cranium'][1]
        t = np.linspace(0, 1, len(P2))
        tan = np.gradient(P2, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
        w = lk.width(t) * r * widen
        L, R = P2 + nrm * w[:, None], P2 - nrm * w[:, None]
        if lk.split:
            # a forked tip: the last 22% splits into two points with a notch between
            k = int(0.78 * len(P2))
            notch = P2[k:] + nrm[k:] * (0.15 * w[k:, None]) * 0
            ends_L = L[k:]; ends_R = R[k:]
            mid_back = P2[-1] - tan[-1] * 0.16 * (np.linalg.norm(P2[-1] - P2[k]) + 1e-6)
            tipL = P2[-1] + nrm[-1] * 0.35 * lk.w * r * widen
            tipR = P2[-1] - nrm[-1] * 0.35 * lk.w * r * widen + tan[-1] * -0.1 * lk.w * r
            left = np.vstack([L[:k], tipL])
            right = np.vstack([R[:k], tipR])
            return np.vstack([left, mid_back, right[::-1]]), P2, nrm, w
        return np.vstack([L, R[::-1]]), P2, nrm, w

    def _depth(self, head, lk):
        return float(np.mean(head['facing'](self._spine(head, lk))))

    def _ordered(self, head, layer):
        ls = [lk for lk in self.locks if layer in (None, lk.layer)]
        return sorted(ls, key=lambda lk: self._depth(head, lk))     # far first

    def mask(self, head, shape, layer=None, k=1.0):
        """The hair's bool mask at `shape` (H, W) of sheet px (k: sheet px per base px)."""
        H, W = shape
        m = np.zeros((H, W), np.float32)
        for lk in self._ordered(head, layer):
            poly, *_ = self._outline(head, lk)
            m = np.maximum(m, _poly_mask(poly, W, H, k))
            body = self._body(head, lk)
            if body is not None:
                m = np.maximum(m, _poly_mask(body, W, H, k))
        return m > 0.5

    def _body(self, head, lk):
        """The widened upper part of a back lock, so the sheet of hair has no paper between its locks except
        between the tips."""
        if lk.kind not in ('fall', 'cap'):
            return None
        poly, P2, nrm, w = self._outline(head, lk)
        n = len(P2)
        t = np.linspace(0, 1, n)
        # widened by 45% near the root, easing back to the lock's own width by 70% of its length
        k = 1 + 0.45 * np.clip(1 - t / 0.7, 0, 1) ** 1.5
        L = P2 + nrm * (w * k)[:, None]
        R = P2 - nrm * (w * k)[:, None]
        return np.vstack([L, R[::-1]])

    # ---------------------------------------------------------------- inking
    def draw(self, sh, head, layer=None, gaps=0.55, ring=True, strays=2, pen_p=0.5):
        """Ink the locks of `layer` ('back', 'front' or None for all), far ones first.

        gaps   -- share of the locks' edges that get a thin white gap where they lie over earlier hair
        ring   -- the light ring: short white slivers across the locks where the shell faces the light
        strays -- loose single hairs off the silhouette, per layer
        """
        rng = np.random.default_rng(self.seed * 31 + (0 if layer == 'back' else 1))
        r = head['cranium'][1]
        # the white gap is about 1% of the head's height (3 px on the reference's 430 px head): g_pen width in
        # mm is 0.06 + 0.79 p^1.7, so solve for the pressure
        lw = max(1.0, 0.03 * r)
        gap_p = float(np.clip(((lw / sh.ppm0 - 0.06) / 0.79), 0.01, 1) ** (1 / 1.7))
        self._ring_p = float(np.clip(((1.2 * lw / sh.ppm0 - 0.06) / 0.79), 0.01, 1) ** (1 / 1.7))
        W, H, kk = sh.W, sh.H, sh.k
        done = np.zeros((H, W), bool)
        for lk in self._ordered(head, layer):
            poly, P2, nrm, w = self._outline(head, lk)
            m = _poly_mask(poly, W, H, kk) > 0.5
            body = self._body(head, lk)
            if body is not None:
                m |= _poly_mask(body, W, H, kk) > 0.5
            over = m & done
            if self.fill == 'black':
                sh.fill(m)
                # white gaps along this lock's edges, only where it lies over hair already drawn (a white line on
                # paper is nothing), offset just outside the lock so the lock keeps its full width
                if over.any():
                    for side in (1, -1):
                        front = lk.kind in ('fringe', 'frame')
                        if not front and rng.random() > gaps:
                            continue
                        # the fringe and the front locks are told from the hair behind them along their whole
                        # length; in the back sheet a gap runs only part of the way
                        a, b = (rng.uniform(0.3, 0.5), rng.uniform(0.8, 0.9)) if front else sorted(rng.uniform(0.1, 0.95, 2))
                        if b - a < 0.25:
                            b = min(0.97, a + 0.35)
                        n = len(P2)
                        idx = np.arange(int(a * n), int(b * n))
                        e = P2[idx] + side * nrm[idx] * (w[idx, None] + 0.5 * lw)
                        if len(e) > 3:
                            sh.stroke([tuple(q) for q in e], pen='g_pen', pressure=gap_p, mode='white',
                                      taper=(1.5, 2.0))
            else:
                sh.fill(m, mode='white')
                for side in (1, -1):
                    e = P2 + side * nrm * w[:, None]
                    sh.stroke([tuple(q) for q in e[int(0.05 * len(e)):]], pen='g_pen', pressure=pen_p,
                              taper=(1.0, 2.5))
            done |= m
            # light ring: where the spine passes the lit latitude, 1-3 slivers along it
            if ring and lk.kind in ('fall', 'cap'):
                self._ring(sh, head, lk, P2, nrm, w, rng)
            # strand lines inside light hair
            if self.fill != 'black' and lk.kind != 'cap':
                for f in rng.uniform(-0.5, 0.5, 1):
                    a, b = sorted(rng.uniform(0.15, 0.9, 2))
                    idx = np.arange(int(a * len(P2)), int(b * len(P2)))
                    if len(idx) > 4:
                        sh.stroke([tuple(q) for q in P2[idx] + nrm[idx] * (f * w[idx, None])], pen='maru',
                                  pressure=0.3)
        # stray hairs off the tips of the outermost locks
        ls = [lk for lk in self._ordered(head, layer) if lk.kind in ('fall', 'frame')]
        for lk in rng.permutation(ls)[:strays] if ls else []:
            P2 = np.asarray(head['project'](self._spine(head, lk)), float)
            k = int(0.55 * len(P2))
            side = rng.choice([-1, 1])
            tan = P2[-1] - P2[k]
            nrm = np.array([-tan[1], tan[0]]) / (np.linalg.norm(tan) + 1e-9)
            if np.linalg.norm(tan) > 3 * r:          # only off short tips: a long stray reads as a scratch
                continue
            pts = [P2[k] + nrm * side * lk.w * r * 0.9 * s ** 1.4 + (P2[-1] - P2[k]) * s * 1.05
                   for s in np.linspace(0, 1, 12)]
            sh.stroke([tuple(q) for q in pts], pen='maru', pressure=0.35, taper=(2.0, 3.0))

    def _ring(self, sh, head, lk, P2, nrm, w, rng):
        """White slivers where the lock crosses the light ring: on the crown's lit side, lying along the lock."""
        sp = self._spine(head, lk)
        d = _unit(sp)
        lx, ly = self.light
        # the ring: a band round the top of the head (direction's y about -0.55), brightest toward the light
        band = np.exp(-((d[:, 1] + 0.62) / 0.13) ** 2)
        lit = np.clip(0.55 + 0.45 * (d[:, 0] * lx + d[:, 2] * 0.6), 0, 1)
        vis = head['facing'](d) > 0.15
        s = band * lit * vis
        if s.max() < 0.35:
            return
        i0 = int(np.argmax(s))
        n = len(P2)
        for j in range(rng.integers(3, 7)):
            off = rng.uniform(-0.8, 0.8)
            ln = rng.integers(2, 5)
            c = int(np.clip(i0 + rng.integers(-2, 3), ln, n - ln - 1))
            idx = np.arange(c - ln, c + ln)
            e = P2[idx] + nrm[idx] * (off * w[idx, None])
            sh.stroke([tuple(q) for q in e], pen='g_pen', pressure=self._ring_p * min(1.0, 1.3 * s.max()), mode='white',
                      taper=(0.8, 0.8))
