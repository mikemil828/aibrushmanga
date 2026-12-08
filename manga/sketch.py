"""Pencil construction on the sketch layer: decide the drawing before any ink goes down.

Everything here draws with the pencil (Sheet.pencil, mode='sketch'), which is shown in non-photo blue under
the ink on request (Sheet.png(..., sketch=True), replay --sketch on) and never printed.

The helpers also return the points they constructed, so the inking pass can follow the decided sketch
instead of guessing again:

    sh = Sheet(1200, 1600)
    h = sketch.head(sh, (600, 520), 230, turn=0.3, tilt=-5)     # cranium, jaw, centre and feature lines
    sketch.ellipse(sh, h['eye_r'], *h['eye_size'])             # rough eye
    ...look at sh.png('s.png', sketch='only'), move things, then ink along h['jaw'], h['eye_r'], ...

Coordinates are base px, like every other call.
"""
import numpy as np

# manga head proportions, in cranium radii below the cranium centre (top of head = -1)
HEAD = {'hairline': -0.42, 'brow': 0.12, 'eye': 0.36, 'nose': 0.82, 'mouth': 1.12, 'chin': 1.52}


def _rng(sh, seed):
    return np.random.default_rng(seed if seed is not None else (sh.seed * 7907 + sh._n * 104729) & 0x7fffffff)


def line(sh, a, b, pressure=0.3, overshoot=0.04, seed=None):
    """A ruled guide line from a to b, run a little past both ends as a hand does."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) * overshoot
    sh.pencil([tuple(a - d), tuple(b + d)], pressure=pressure, smooth=False, seed=seed)


def ellipse(sh, c, rx, ry=None, rot=0.0, pressure=0.4, passes=2, loose=0.03, seed=None):
    """A loose freehand ellipse: `passes` overlapping laps, each a little off, overshooting its start."""
    ry = rx if ry is None else ry
    rng = _rng(sh, seed)
    cr, sr = np.cos(np.deg2rad(rot)), np.sin(np.deg2rad(rot))
    for k in range(passes):
        a0 = rng.uniform(0, 2 * np.pi)
        t = a0 + np.linspace(0, 2 * np.pi * 1.08, 40)
        jx = 1 + loose * rng.standard_normal()
        jy = 1 + loose * rng.standard_normal()
        off = rng.standard_normal(2) * loose * min(rx, ry) * 0.5
        x, y = rx * jx * np.cos(t), ry * jy * np.sin(t)
        pts = [(c[0] + off[0] + cr * xi - sr * yi, c[1] + off[1] + sr * xi + cr * yi) for xi, yi in zip(x, y)]
        sh.pencil(pts, pressure=pressure * (1.0 if k == 0 else 0.75), seed=int(rng.integers(1 << 30)))


def curve(sh, pts, pressure=0.45, seed=None):
    """A free pencil line through points (gesture lines, rough contours, hair flow)."""
    sh.pencil([tuple(p) for p in pts], pressure=pressure, seed=seed)


# Loomis construction in head units (cranium radius = 1; x to the head's own left as we see it facing us,
# y down, z toward the viewer). The ball is sliced flat on both sides at |x| = SIDE: the side plane, a disc of
# radius sqrt(1 - SIDE^2). Its centre is where the brow line crosses it, the ear sits just behind its vertical
# line between the brow and nose lines, and the jaw drops from below it to the chin.
SIDE = 0.82
# profile of the face down its centre line: depth (z) at each height (y)
PROFILE = ([-1.0, HEAD['hairline'], HEAD['brow'], HEAD['eye'], 0.66, HEAD['nose'], 0.9, HEAD['mouth'], 1.28,
            1.42, HEAD['chin']],
           [0.0, 0.91, 0.99, 0.94, 0.99, 1.04, 0.93, 0.92, 0.85, 0.86, 0.76])
# cheek down the front edge of the side plane to the jaw corner (below the plane's vertical line), then to the chin
CHEEK = [(0.82, HEAD['brow'], 0.55), (0.81, 0.45, 0.42), (0.76, 0.8, 0.22), (0.69, 1.02, 0.02)]
# the jaw leaves its corner steeply and rounds off toward the chin, so it bows down and out (never a ruler line)
JAW = [(0.69, 1.02, 0.02), (0.64, 1.16, 0.2), (0.5, 1.31, 0.4), (0.3, 1.43, 0.58), (0.13, 1.49, 0.7),
       (0.0, HEAD['chin'], 0.76)]
RAMUS = (0.8, 0.8, -0.1)          # the back of the jaw rises from its corner to just under the ear
EYE_SPAN, EYE_OUT, EYE_SET, EYE_LOW = 65.0, 22.0, 1.1, 0.8  # opening half-width on the ball (deg), outward aim, depth, lower lid
CHEEKBONE = 0.05     # how far the far cheekbone swells past the limb in a turn (in head radii)
CHEEK_ROUND = 1.75    # how fully the cheek's cross-section rounds its corner (2 = a quarter ellipse)
FACE_CURVE = 0.9     # how fast the front of the face falls back toward the sides: z = profile - FACE_CURVE * x^2


def _face_z(x, y):
    return np.interp(y, *PROFILE) - FACE_CURVE * x * x


def _upper_envelope(x, y):
    """y raised to its concave upper hull over x (x need not be sorted); the order of the points is kept."""
    order = np.argsort(x)
    hull = []
    for i in order:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = (x[hull[-2]], y[hull[-2]]), (x[hull[-1]], y[hull[-1]])
            if (x2 - x1) * (y[i] - y1) - (y2 - y1) * (x[i] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    hx, hy = x[hull], y[hull]
    return np.maximum(y, np.interp(x, hx, hy))


def _hull(pts):
    """Convex hull of 2D points, counter-clockwise (monotone chain)."""
    pts = sorted(map(tuple, np.asarray(pts, float)))
    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _resample(pts, n):
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, pts[:, k]) for k in range(pts.shape[1])], 1)


def head(sh, c, r, turn=0.0, tilt=0.0, nod=0.0, pressure=0.35, draw=True, seed=None, _points_only=False):
    """Construct a manga head the Loomis way: a ball for the cranium, sliced flat at the sides (the side
    planes), a centre line and a brow line wrapped round it, the jaw hung from below the side plane to the
    chin, and feature lines across the face. It is built in 3D and turned, so it holds from facing us to a
    full profile and when the head looks up or down.

    c, r  -- cranium centre and radius (base px). The chin lands about 1.5 r below the centre.
    turn  -- -1..1, how far the face turns to the viewer's right: sin of the angle (0 = facing us,
             0.5 = 30 degrees, 0.71 = a true three-quarter, 1 = profile facing right).
    tilt  -- degrees the head leans (positive = clockwise on the page).
    nod   -- -2..2 in units of 30 degrees, positive looks down (1 = 30 degrees, 2 = 60): feature lines bow
             downward round the face; past 1 the jaw outline turns to run across the page.

    Returns a dict of constructed points for inking: 'eye_l', 'eye_r' (centres, viewer's left/right),
    'eye_size' (rx, ry) facing us and 'eye_size_l', 'eye_size_r' foreshortened by the turn, 'eye_vis_l',
    'eye_vis_r', 'eye_shape_l/r' (opening outline), 'eye_upper_l/r' and 'eye_lower_l/r' (lids, inner corner to
    outer, None when hidden), 'brow_l', 'brow_r', 'nose', 'mouth', 'chin', 'jaw' (the face outline, viewer's left side
    top to chin, then the right side back up; on the far side it follows the profile of brow, nose, mouth and
    chin wherever that stands out past the cheek), 'ear_l', 'ear_r' (centres, None when hidden), 'ear_shape_l',
    'ear_shape_r' (outlines), 'side_l', 'side_r' (side-plane discs, None when facing away), 'centre' (centre
    line polyline), 'profile' (the centre line below the brow), 'hairline', 'cranium' (c, r), 'far' (+1 when
    the far side is the viewer's right), 'lines' (brow, eye, nose and mouth lines across the face),
    'eye_ball_l/r' ((centre, radius) on the page), and 'project' / 'facing': the head's own projection of
    head-unit 3D points, and a test of whether normals face the viewer, for building hair and features on it.

    _points_only -- internal (pose's angle grid): skip the side planes, ears and eye outlines and stop once the
             eye centres, brows, nose, mouth and chin are placed, returning only those (exactly as a full call
             places them).
    """
    c = np.asarray(c, float)
    yaw = np.arcsin(np.clip(turn, -1.0, 1.0))
    pitch = np.deg2rad(30.0) * float(np.clip(nod, -2, 2))
    roll = np.deg2rad(tilt)
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    # the head turns about the neck, not the cranium centre: pivot a little below and behind it
    pivot = np.array([0.0, 0.5, -0.1])

    def rot(v):
        v = np.asarray(v, float)
        x, y, z = v[..., 0], v[..., 1], v[..., 2]
        x, z = cy * x + sy * z, -sy * x + cy * z                  # turn
        y, z = cp * y + sp * z, -sp * y + cp * z                  # nod (positive: chin toward the chest)
        out = np.empty(v.shape[:-1] + (3,))
        out[..., 0], out[..., 1], out[..., 2] = x, y, z
        return out

    rot_pivot0 = rot(pivot) * 0

    def proj(v):
        v = rot(np.asarray(v, float) - pivot) + rot_pivot0 + pivot
        x, y = v[..., 0] * r, v[..., 1] * r
        out = np.empty(v.shape[:-1] + (2,))
        out[..., 0], out[..., 1] = c[0] + cr * x - sr * y, c[1] + sr * x + cr * y
        return out, v[..., 2]

    def facing(n):
        return rot(n)[..., 2]

    def P(x, y):
        """Point on the front of the face, its screen position and whether it faces us."""
        z = _face_z(x, y)
        n = np.array([2 * FACE_CURVE * x, 0.0, 1.0])
        p, _ = proj([x, y, z])
        return p, facing(n / np.linalg.norm(n)) > 0.05

    def across(y, half, n=17):
        # P() for every x at once (the normals still normalised one by one, as P does)
        xs = np.linspace(-half, half, n)
        p, _ = proj(np.stack([xs, np.full(n, float(y)), _face_z(xs, y)], 1))
        nrm = np.stack([2 * FACE_CURVE * xs, np.zeros(n), np.ones(n)], 1)
        nrm /= np.array([np.linalg.norm(v) for v in nrm])[:, None]
        vis = facing(nrm) > 0.05
        return [tuple(q) for q, v in zip(p, vis) if v]

    out = {'cranium': (tuple(c), r), 'far': 1 if turn > 0 else -1}
    # centre line: a meridian over the ball, then down the profile to the chin
    ys = np.linspace(-0.97, HEAD['chin'], 26)
    cen3 = np.stack([np.zeros_like(ys), ys,
                     np.where(ys < HEAD['hairline'], np.sqrt(np.clip(1 - ys * ys, 0, 1)), np.interp(ys, *PROFILE))], 1)
    cen2, _ = proj(cen3)
    cen_vis = facing(np.array([0.0, 0.0, 1.0])) > -0.25        # the centre line shows until the head turns away
    out['centre'] = [tuple(p) for p in cen2]
    out['profile'] = [tuple(p) for p, y in zip(cen2, ys) if y >= HEAD['brow']]
    # side planes and ears
    rad = np.sqrt(1 - SIDE * SIDE)
    th = np.linspace(0, 2 * np.pi, 41)
    for e, sx in ((('l', -1), ('r', 1)) if not _points_only else ()):
        n_side = np.array([sx, 0.0, 0.0])
        vis = facing(n_side) > 0.02
        disc = np.stack([np.full_like(th, sx * SIDE), rad * np.sin(th), rad * np.cos(th)], 1)
        out['side_' + e] = [tuple(p) for p in proj(disc)[0]] if vis else None
        # the ear: just behind the plane's vertical line, brow line to nose line, its back edge flared out
        ec = np.array([sx * (SIDE + 0.02), (HEAD['brow'] + HEAD['nose']) / 2, -0.17])
        hdir = np.array([sx * np.sin(np.deg2rad(25)), 0.0, -np.cos(np.deg2rad(25))])
        a, b = 0.2, (HEAD['nose'] - HEAD['brow']) / 2
        t = np.linspace(0, 2 * np.pi, 33)
        # a little egg: wider at the top
        shape = ec + np.outer(a * np.cos(t) * (1 - 0.25 * np.sin(t)), hdir) + np.outer(b * np.sin(t), [0, 1, 0])
        # (past a 30-degree nod the far ear drops behind the jaw sooner)
        ear_vis = facing(n_side) > -0.35 + 0.3 * float(np.clip(abs(nod) - 1, 0, 1))
        out['ear_' + e] = tuple(proj(ec)[0]) if ear_vis else None
        out['ear_shape_' + e] = [tuple(p) for p in proj(shape)[0]] if ear_vis else None
    # eyes: each is an eyeball set into its socket behind the face surface. The opening (lids) lies on the
    # ball and faces forward and a little outward (EYE_OUT), so the outer corner sits further back than the
    # inner one. Its outline on the page is the hull of the projected lids: an almond facing us, a wedge
    # opening toward the nose in profile, set back from the nose line by the socket's depth.
    eye_dx, ex, ey = 0.42, 0.3, 0.29
    out['eye_size'] = (ex * r, ey * r)
    span = np.deg2rad(EYE_SPAN)
    re = ex / np.sin(span)                                   # ball radius so the opening is 2 ex wide facing us
    for e, sx in (('l', -1), ('r', 1)):
        x = sx * eye_dx
        p, vis = P(x, HEAD['eye'])
        phi = np.linspace(-span, span, 21)                   # across the opening, inner corner (-) to outer (+)
        tt = np.linspace(0, 1, 21)
        # manga lids: the upper one full and arched, highest a little toward the outer corner; the lower
        # one shallower, lowest a little toward the inner corner
        lid_up = np.sin(np.pi * tt ** 0.85) ** 0.6
        lid_lo = np.sin(np.pi * tt ** 1.15) ** 0.8
        a = phi + np.deg2rad(EYE_OUT)                       # aim of each lid point round the ball, from forward
        # shift the ball inward so that, facing us, the opening is centred on the eye's place on the face
        bx = x - sx * re * (np.sin(a[-1]) + np.sin(a[0])) / 2
        zc = _face_z(bx, HEAD['eye']) - EYE_SET * re
        ball = np.array([bx, HEAD['eye'], zc])
        lx = ball[0] + sx * re * np.sin(a)
        lz = ball[2] + re * np.cos(a)
        up = np.stack([lx, ball[1] - ey * lid_up, lz], 1)
        lo = np.stack([lx, ball[1] + EYE_LOW * ey * lid_lo, lz], 1)
        # the cornea bulges a little in front of the ball between the lids: in profile the front of the
        # opening rounds forward instead of being cut off flat
        cy_ = np.linspace(-0.8 * ey, 0.55 * ey, 7)
        bulge = 1 + 0.12 * np.cos(np.pi * (cy_ - cy_.mean()) / (cy_[-1] - cy_[0]))
        cornea = np.stack([np.full(7, ball[0]), ball[1] + cy_, ball[2] + re * bulge], 1)
        # the centre is the middle of the opening mirrored top to bottom, so it stays on the eye line
        box = proj(np.r_[up, up * [1, -1, 1] + [0, 2 * ball[1], 0]])[0]
        lo2, hi2 = box.min(0), box.max(0)
        tan = np.array([1.0, 0.0, -2 * FACE_CURVE * x])
        tan /= np.linalg.norm(tan)
        shrink = np.linalg.norm(rot(tan)[:2])
        # the centre follows the opening: in a turn the near eye's middle slides back from the nose line
        ctr = (lo2 + hi2) / 2 if vis else p
        out['eye_' + e] = (float(ctr[0]), float(ctr[1]))
        out['eye_vis_' + e] = bool(vis)
        out['eye_size_' + e] = (ex * r * max(shrink, 0.15), ey * r * max(abs(cp), 0.5))
        if _points_only:
            out['brow_' + e] = tuple(P(x, HEAD['brow'])[0])
            continue
        hull = _hull(proj(np.r_[up, lo[::-1], cornea])[0])
        # the lids themselves, inner corner to outer, only where the ball under them faces us (in profile
        # the half toward the nose turns edge-on and drops out, leaving the wedge's two sides)
        nrm = np.stack([np.sin(a) * sx, np.zeros_like(a), np.cos(a)], 1)
        show = facing(nrm) > -0.05
        U2, L2 = proj(up)[0][show], proj(lo)[0][show]
        if vis and len(U2) > 1:
            # Where the ball turns away, the lids stop short of their corner; close the gap along the
            # eyeball's own edge on the page (its limb: a circle of the ball's radius round its projected
            # centre), half to each lid, so they meet in a soft corner that wraps the ball.
            mid = np.r_[U2, L2].mean(0)
            bc = proj(ball)[0]
            rb = re * r
            def close(a_, b_):
                if np.linalg.norm(b_ - a_) < 0.04 * r:
                    return None
                da, db = a_ - bc, b_ - bc
                t0, t1 = np.arctan2(da[1], da[0]), np.arctan2(db[1], db[0])
                away = (a_ + b_) / 2 - mid
                ta = np.arctan2(away[1], away[0])
                d = (t1 - t0 + np.pi) % (2 * np.pi) - np.pi          # the short way round...
                mid_t = t0 + d / 2
                if np.cos(mid_t - ta) < 0:                            # ...unless that runs through the eye
                    d = d - np.sign(d) * 2 * np.pi
                t = np.linspace(0, 1, 9)
                ang = t0 + d * t
                ra = np.linalg.norm(da) * (1 - t) + np.linalg.norm(db) * t
                ra = ra + 0.35 * (np.maximum(rb, ra) - ra) * np.sin(np.pi * t)   # swell gently toward the limb
                return bc + np.stack([np.cos(ang), np.sin(ang)], 1) * ra[:, None]
            outer = close(U2[-1], L2[-1]) if not show[-1] else None
            inner = close(U2[0], L2[0]) if not show[0] else None
            if outer is not None:
                U2, L2 = np.r_[U2, outer[1:5]], np.r_[L2, outer[7:3:-1]]
            if inner is not None:
                U2, L2 = np.r_[inner[4:0:-1], U2], np.r_[inner[4:8], L2]
        # the opening's outline: the two lids where they show, else the hull of the projected lids
        shape = np.r_[U2, L2[::-1]] if vis and len(U2) > 1 else hull
        out['eye_shape_' + e] = [tuple(q) for q in shape] if vis else None
        for name, q in (('upper', U2), ('lower', L2)):
            out['eye_%s_%s' % (name, e)] = [tuple(v) for v in q] if vis and len(q) > 1 else None
        out['brow_' + e] = tuple(P(x, HEAD['brow'])[0])
        out['eye_ball_' + e] = (tuple(proj(ball)[0]), re * r)     # eyeball centre and radius on the page
    for k in ('nose', 'mouth', 'chin'):
        out[k] = tuple(P(0.0, HEAD[k])[0])
    if _points_only:
        return out
    out['hairline'] = across(HEAD['hairline'], 0.62)
    out['lines'] = {k: across(HEAD[k], 0.78 if k in ('brow', 'eye') else 0.42) for k in ('brow', 'eye', 'nose', 'mouth')}
    # face outline. Each side: cheek then jaw, seen where its surface faces us; on the side turned away, the
    # silhouette is whichever stands further out, that cheek or the profile down the centre line.
    contour = _resample(CHEEK + JAW[1:], 30)
    sides = {}
    for e, sx in (('l', -1), ('r', 1)):
        if facing(np.array([sx, 0.0, 0.0])) > 0.12:
            # this side plane faces us, so its cheek is inside the face: the outline there is the jaw, from
            # its corner up toward the ear (the ramus, which the ear and hair cover) and down to the chin
            pts3 = _resample([RAMUS] + JAW, 30)
        else:
            pts3 = contour
        sides[e] = proj(pts3 * np.array([sx, 1, 1]))[0]
    def prof_for(pts3):
        return proj(np.stack([np.zeros(len(pts3)), pts3[:, 1], np.interp(pts3[:, 1], *PROFILE)], 1))[0]
    prof2 = prof_for(contour)
    # which way is "out" on the screen for the far side: from the face centre toward that side
    right = np.array([cr, sr])
    far = 'r' if turn > 0 else 'l'
    s_out = 1.0 if far == 'r' else -1.0
    if abs(turn) > 1e-6:
        # On the side turned away the outline is the limb of the cheek, not its edge: across each height the
        # face rounds from the centre line (profile depth) out to the cheek/jaw contour like a quarter
        # ellipse, and the outline is where that cross-section stands out furthest on the page. It follows
        # the cheekbone and swings in toward the chin as a curve, where the bare contour gave a ruler line.
        sxf = 1.0 if far == 'r' else -1.0
        # The search starts 45 degrees off the centre line (the centre is the profile, added below with its nose
        # and lips) and narrows to the contour itself as the head nears profile, where the cheek falls behind
        # the nose and lips and the full cross-section would hide them.
        th0 = np.deg2rad(45 + 45 * np.clip((abs(turn) - 0.75) / 0.2, 0, 1))
        th = np.linspace(th0, np.pi / 2, 24)
        # past a 30-degree nod the jaw runs across the page, not down it, and its outline is the lowest point
        # of each cross-section, not the one furthest out to the side: lean the search direction from "out"
        # toward the contour's own outward normal on the page (no change up to a 30-degree nod)
        w_nod = float(np.clip(abs(nod) - 1, 0, 1))
        cpage = proj(contour * np.array([1.0 if far == 'r' else -1.0, 1, 1]))[0]
        tang = np.gradient(cpage, axis=0)
        nrm_p = np.stack([tang[:, 1], -tang[:, 0]], 1)
        nrm_p /= np.maximum(np.linalg.norm(nrm_p, axis=1, keepdims=True), 1e-9)
        face_c = proj([0.0, HEAD['nose'], 0.0])[0]
        nrm_p *= np.sign(((cpage - face_c) * nrm_p).sum(1, keepdims=True) + 1e-12)
        limb = []
        for i_c, (xe, ye, ze) in enumerate(contour):
            dirn = (1 - w_nod) * right * s_out + w_nod * nrm_p[i_c]
            dirn = dirn / max(np.linalg.norm(dirn), 1e-9)
            # the cheek rounds toward the face's broad front, not toward the nose and lips (those would put
            # lumps in the cheek): a smooth front depth
            zf = np.interp(ye, [HEAD['brow'], HEAD['eye'], HEAD['mouth'], HEAD['chin']], [0.97, 0.94, 0.88, 0.76])
            w = abs(xe)
            # a flattened quarter (superellipse, CHEEK_ROUND < 2): the face turns its corner less fully than a
            # ball, so from about 45 degrees the nose tip can stand past it
            u = np.sin(th)
            cand = np.stack([sxf * w * u, np.full_like(th, ye),
                             ze + (zf - ze) * (1 - u ** CHEEK_ROUND) ** (1 / CHEEK_ROUND)], 1)
            q = proj(cand)[0]
            limb.append(q[np.argmax((q - c) @ dirn)])
        sides[far] = np.array(limb)
        # near profile, and nodding, the jaw corner drops behind the cheek: there keep the outer envelope
        down = np.array([-sr, cr])
        rel = sides[far] - c
        dn, ou = rel @ down, rel @ right * s_out
        env = _upper_envelope(dn, ou)
        # Away from profile the limb is already the outline row by row and may hollow below the cheekbone;
        # near profile, and nodding, the jaw corner drops behind the cheek, so there take the envelope. The
        # profile (nose, lips) breaks the outline only then: further round, the cheek hides it, which keeps
        # lumps of lip out of a hollow cheek (a manga simplification).
        near_profile = th0 > np.deg2rad(60) or abs(nod) > 0.3
        if near_profile:
            # past a 30-degree nod the outline is no longer a function of height: ease off the envelope
            ou = (1 - w_nod) * env + w_nod * ou
        else:
            # the jaw corner's sudden depth leaves a small knot in the limb: ease it out
            k = np.ones(7) / 7
            ou = np.convolve(np.pad(ou, 3, mode='edge'), k, mode='valid')
        # the cheekbone: seen turned away, the far outline swells just below the eye and eases in toward the
        # mouth (manga draws that swell; the smooth limb alone reads as a ruler line from temple to chin)
        ys_c = contour[:, 1]
        k_cb = np.clip((abs(turn) - 0.3) / 0.3, 0, 1) * (1 - np.clip((abs(turn) - 0.85) / 0.1, 0, 1))
        ou = ou + CHEEKBONE * r * k_cb * np.exp(-((ys_c - 0.66) / 0.24) ** 2)
        cheek = c + np.outer(dn, down) + np.outer(ou * s_out, right)
        # from about 30 degrees the tip of the nose breaks the cheek line on its own, a small point: let the
        # profile through there only (lips and chin stay hidden until near profile)
        nose_tip = (abs(turn) > 0.5) & (ys_c > HEAD['nose'] - 0.12) & (ys_c < HEAD['nose'] + 0.05)
        use_prof = ((prof2 - cheek) @ right * s_out > 0) & (near_profile | nose_tip)
        sides[far] = np.where(use_prof[:, None], prof2, cheek)
        if w_nod > 0:
            # the jaw corner's kink, and the switch between cheek and profile, throw spikes and retraces off the
            # outline once the jaw runs across the page. A silhouette seen from the face's middle sweeps round
            # one way: keep only the points that carry the sweep on, then a running median smooths the rest
            Fs = sides[far]
            a = np.unwrap(np.arctan2(*(Fs - face_c)[:, ::-1].T))
            sgn = np.sign(a[-1] - a[0]) or 1.0
            keep, best = [], -np.inf
            for i_f, ai in enumerate(a * sgn):
                if ai >= best:
                    keep.append(i_f)
                    best = ai
            Fs = Fs[keep] if len(keep) > 3 else Fs
            pad = np.pad(Fs, ((3, 3), (0, 0)), mode='edge')
            sides[far] = np.median(np.stack([pad[i:i + len(Fs)] for i in range(7)]), 0)
    if nod > 1:
        # looking far down, the jaw corner (set back in the head) rises on the page above the cheek in front of
        # it and leaves a hook at each end of the outline: the cheek above it is inside the face by then, so
        # start each side at its highest point on the page
        for e in 'lr':
            hs = (sides[e] - c) @ np.array([-sr, cr])
            hs = hs[:2 * len(hs) // 3]
            # the last point that is (nearly) as high as the highest: the cheek top and the jaw corner tie
            k0 = int(np.nonzero(hs <= hs.min() + 0.03 * r)[0][-1]) if len(hs) > 3 else 0
            sides[e] = sides[e][k0:]
    out['jaw'] = [tuple(p) for p in sides['l']] + [tuple(p) for p in sides['r'][::-1]]
    # the head's own projection, for building more on it (hair, features) in head units: x across, y down,
    # z toward the viewer, cranium radius 1; and whether a surface normal faces the viewer
    out['project'] = lambda pts3: proj(np.asarray(pts3, float))[0]
    out['facing'] = lambda n: facing(np.asarray(n, float))
    if draw:
        rng = _rng(sh, seed)
        s = lambda: int(rng.integers(1 << 30))
        ellipse(sh, c + (proj([0, 0, 0])[0] - c), r, pressure=pressure, seed=s())
        for e in 'lr':
            if out['side_' + e] is not None:
                curve(sh, out['side_' + e], pressure=pressure * 0.8, seed=s())
                # the side plane's cross: vertical line down to the jaw corner, horizontal along the brow line
                sx = -1 if e == 'l' else 1
                curve(sh, [tuple(proj([sx * SIDE, y, 0.0])[0]) for y in np.linspace(-rad, 1.02, 8)],
                      pressure=pressure * 0.6, seed=s())
            if out['ear_shape_' + e] is not None:
                curve(sh, out['ear_shape_' + e], pressure=pressure * 0.8, seed=s())
        curve(sh, out['jaw'], pressure=pressure, seed=s())
        if cen_vis:
            curve(sh, out['centre'], pressure=pressure * 0.7, seed=s())
        # brow line all the way round the ball, front part only
        bl = [proj([np.sin(a), HEAD['brow'], np.cos(a)]) for a in np.linspace(-np.pi / 2, np.pi / 2, 25)]
        bl = [tuple(p) for (p, _), a in zip(bl, np.linspace(-np.pi / 2, np.pi / 2, 25))
              if facing(np.array([np.sin(a), 0, np.cos(a)])) > 0]
        if len(bl) > 1:
            curve(sh, bl, pressure=pressure * 0.6, seed=s())
        for k, pts in out['lines'].items():
            if k != 'brow' and len(pts) > 1:
                curve(sh, pts, pressure=pressure * 0.6, seed=s())
    return out


def figure(sh, joints, head_r, pressure=0.35, seed=None, depth=None, feet=None):
    """A stick-and-bean figure: joints {'neck','chest','pelvis','l_shoulder','l_elbow','l_hand', ... 'r_foot'}.

    Draws the ribcage and pelvis as ellipses, limbs as lines and small circles at the joints. Any joint may be
    left out. Returns nothing; the joints you passed are the construction.

    With `depth` ({joint: z} in px, negative = nearer; pose.body_pose gives it as 'joint_z') the figure is built
    in 3D instead (figure3d): the ribcage and pelvis turn with the shoulders and hips and carry a centre line and
    a line across the front, the limbs are tapered tubes with a cross-contour that rounds as a limb points at us,
    and whatever a nearer part covers is left out. `feet` ({'l_heel', 'l_toe', ...: (x, y, z)}) adds the feet.
    """
    if depth is not None:
        return figure3d(sh, joints, depth, head_r, feet=feet, pressure=pressure, seed=seed)
    rng = _rng(sh, seed)
    s = lambda: int(rng.integers(1 << 30))
    J = {k: np.asarray(v, float) for k, v in joints.items()}
    if 'chest' in J and 'neck' in J:
        d = J['chest'] - J['neck']
        ang = np.degrees(np.arctan2(d[1], d[0])) - 90
        ellipse(sh, J['chest'], 1.05 * head_r, 1.25 * head_r, rot=ang, pressure=pressure, passes=1, seed=s())
        line(sh, J['neck'], J['chest'], pressure, seed=s())
    if 'pelvis' in J:
        ellipse(sh, J['pelvis'], 1.0 * head_r, 0.65 * head_r, pressure=pressure, passes=1, seed=s())
        if 'chest' in J:
            curve(sh, [J['chest'], (J['chest'] + J['pelvis']) / 2 + [0.1 * head_r, 0], J['pelvis']], pressure, s())
    for side in ('l', 'r'):
        for chain in (('neck', 'shoulder', 'elbow', 'hand'), ('pelvis', 'hip', 'knee', 'foot')):
            pts = [J[n if n in ('neck', 'pelvis') else f'{side}_{n}'] for n in chain
                   if (n if n in ('neck', 'pelvis') else f'{side}_{n}') in J]
            for a, b in zip(pts, pts[1:]):
                line(sh, a, b, pressure, overshoot=0.0, seed=s())
            for p in pts[1:]:
                ellipse(sh, p, 0.12 * head_r, pressure=pressure * 0.8, passes=1, seed=s())



# limb thickness (radius) at the start and end of each bone, in head radii; ribcage and pelvis half-axes
# (width, height, depth) in head radii
LIMB_R = {'upper_arm': (0.3, 0.22), 'forearm': (0.22, 0.15), 'thigh': (0.48, 0.3), 'shin': (0.3, 0.18)}
RIBCAGE = (1.2, 1.35, 0.85)
PELVIS = (1.0, 0.65, 0.75)


class _Ellipsoid:
    """An ellipsoid with centre C and half-axes a, b, c along the unit vectors X (her left), D (down the body), F
    (her front), in page px with z away from the viewer."""

    def __init__(self, C, X, D, F, a, b, c):
        self.C, self.ax = np.asarray(C, float), [(np.asarray(v, float), r) for v, r in ((X, a), (D, b), (F, c))]
        self.M = np.array([v / r for v, r in self.ax])

    def point(self, t, phi):
        (X, a), (D, b), (F, c) = self.ax
        return self.C + D * b * np.sin(t) + np.cos(t) * (X * a * np.sin(phi) + F * c * np.cos(phi))

    def faces_us(self, t, phi):
        (X, a), (D, b), (F, c) = self.ax
        n = D * np.sin(t) / b + np.cos(t) * (X * np.sin(phi) / a + F * np.cos(phi) / c)
        return n[2] < 0

    def front_z(self, p):
        """z of the surface nearest the viewer above page point p, or None where p is off the ellipsoid."""
        q0 = np.array([p[0], p[1], self.C[2]]) - self.C
        e = self.M @ np.array([0.0, 0.0, 1.0])
        m = self.M @ q0
        A, B, Cc = e @ e, m @ e, m @ m - 1
        disc = B * B - A * Cc
        if disc < 0:
            return None
        return self.C[2] + (-B - np.sqrt(disc)) / A

    def outline(self, n=48):
        pts = np.array([self.point(t, ph)[:2] for t in np.linspace(-np.pi / 2, np.pi / 2, 13)
                        for ph in np.linspace(0, 2 * np.pi, n, endpoint=False)])
        return _hull(pts)


class _Tube:
    """A tapered tube from a to b (3D, page px) with radius ra at a and rb at b."""

    def __init__(self, a, b, ra, rb):
        self.a, self.b, self.ra, self.rb = np.asarray(a, float), np.asarray(b, float), ra, rb

    def front_z(self, p, skip=0.0):
        """z of the tube's near surface above page point p, or None off the tube (or within `skip` of a, as a
        fraction of its length: where it grows out of the ribcage or pelvis)."""
        d = self.b[:2] - self.a[:2]
        L2 = float(d @ d)
        s = 0.0 if L2 < 1e-9 else float(np.clip((np.asarray(p) - self.a[:2]) @ d / L2, 0, 1))
        if s < skip:
            return None
        c = self.a + (self.b - self.a) * s
        r = self.ra + (self.rb - self.ra) * s
        dist = float(np.hypot(*(np.asarray(p) - c[:2])))
        if dist >= r:
            return None
        return c[2] - r * np.sqrt(1 - (dist / r) ** 2)


def _unit(v, fallback):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.asarray(fallback, float)


def figure3d(sh, joints, depth, head_r, feet=None, pressure=0.35, seed=None, head=None, draw_it=True):
    """The 3D figure construction (see figure's depth=). joints: 2D page px; depth: z per joint in px (negative =
    nearer); feet: optional {'l_heel', 'l_toe', 'r_heel', 'r_toe': (x, y, z)}; head: optional ((x, y), r, z), the
    head ball, which then hides what is behind it (it is not drawn here: see body()). With draw_it=False only the
    solids are built. Returns {'parts': {name: solid}}."""
    rng = _rng(sh, seed)
    s = lambda: int(rng.integers(1 << 30))
    r = float(head_r)
    J = {k: np.array([v[0], v[1], float(depth.get(k, 0.0))]) for k, v in joints.items()}
    solids = {}
    down = _unit(J['pelvis'] - J['neck'], (0, 1, 0)) if 'pelvis' in J and 'neck' in J else np.array([0.0, 1, 0])

    def frame(l, rt):
        X = _unit(J[l] - J[rt], (1, 0, 0)) if l in J and rt in J else np.array([1.0, 0, 0])
        X = _unit(X - down * (X @ down), (1, 0, 0))
        return X, np.cross(X, -down)
    if 'chest' in J:
        X, F = frame('l_shoulder', 'r_shoulder')
        solids['ribcage'] = _Ellipsoid(J['chest'], X, down, F, *(k * r for k in RIBCAGE))
    if 'pelvis' in J:
        X, F = frame('l_hip', 'r_hip')
        solids['pelvis'] = _Ellipsoid(J['pelvis'], X, down, F, *(k * r for k in PELVIS))
    if head is not None:
        hc, hr, hz = head
        solids['head'] = _Ellipsoid((hc[0], hc[1], hz), (1, 0, 0), (0, 1, 0), (0, 0, -1), hr, hr * 1.15, hr)
    bones = []
    for sd in 'lr':
        for a, b, key in ((f'{sd}_shoulder', f'{sd}_elbow', 'upper_arm'), (f'{sd}_elbow', f'{sd}_hand', 'forearm'),
                          (f'{sd}_hip', f'{sd}_knee', 'thigh'), (f'{sd}_knee', f'{sd}_foot', 'shin')):
            if a in J and b in J:
                ra, rb = (k * r for k in LIMB_R[key])
                solids[f'{sd}_{key}'] = _Tube(J[a], J[b], ra, rb)
                bones.append((f'{sd}_{key}', a, b, ra, rb))
    margin = 0.12 * r
    parent = {f'{sd}_{k}': ('ribcage' if k == 'upper_arm' else 'pelvis') for sd in 'lr' for k in ('upper_arm', 'thigh')}

    def hidden(p, own):
        skip = own if isinstance(own, (set, frozenset)) else {own}
        own = own if isinstance(own, str) else None
        for nm, so in solids.items():
            if nm in skip:
                continue
            z = so.front_z(p[:2], 0.45) if own and parent.get(nm) == own else so.front_z(p[:2])
            if z is not None and z < p[2] - margin:
                return True
        return False

    def draw(pts3, own, pr, keep=None):
        """Draw the runs of a 3D polyline that nothing nearer covers (and, with keep, that face us)."""
        P = np.asarray(pts3, float)
        ok = np.array([not hidden(p, own) for p in P])
        if keep is not None:
            ok &= np.asarray(keep, bool)
        run = []
        for p, v in zip(P, ok):
            if v:
                run.append(p[:2])
            elif run:
                if len(run) > 2:
                    curve(sh, run, pr, seed=s())
                run = []
        if len(run) > 2:
            curve(sh, run, pr, seed=s())

    if not draw_it:
        return {'parts': solids}
    # ribcage and pelvis: outline, centre line down the front, and a line across the front
    for nm, t0 in (('ribcage', -0.2), ('pelvis', -0.35)):
        if nm not in solids:
            continue
        E = solids[nm]
        hull = E.outline()
        ring = np.vstack([hull, hull[:1]])
        out3 = [np.r_[q, E.C[2]] for q in _resample(ring, 64)]
        draw(out3, nm, pressure)
        ts = np.linspace(-np.pi / 2, np.pi / 2, 40)
        for mer in (0.0, np.pi):        # centre line down the front, and the spine when we see the back
            draw([E.point(t, mer) for t in ts], nm, pressure * 0.6, keep=[E.faces_us(t, mer) for t in ts])
        ph = np.linspace(-np.pi, np.pi, 80)
        draw([E.point(t0, p) for p in ph], nm, pressure * 0.6, keep=[E.faces_us(t0, p) for p in ph])
    if 'neck' in J and 'chest' in J:
        line(sh, J['neck'][:2], J['chest'][:2], pressure * 0.6, seed=s())
    for c, ends in (('neck', ('l_shoulder', 'r_shoulder')), ('pelvis', ('l_hip', 'r_hip'))):
        for e in ends:      # collarbones and the hip line
            if c in J and e in J:
                line(sh, J[c][:2], J[e][:2], pressure * 0.5, overshoot=0.0, seed=s())
    if 'chest' in J and 'pelvis' in J:
        curve(sh, [J['chest'][:2], (J['chest'][:2] + J['pelvis'][:2]) / 2, J['pelvis'][:2]], pressure * 0.6, s())
    # limbs: two sides of the tube, a cross-contour half way down, a ball at each joint, and a light gesture line
    for nm, a, b, ra, rb in bones:
        A, B = J[a], J[b]
        d2 = B[:2] - A[:2]
        n2 = np.array([-d2[1], d2[0]]) / max(np.hypot(*d2), 1e-6)
        ts = np.linspace(0, 1, 14)
        for sg in (-1, 1):
            draw([np.r_[A[:2] + (B[:2] - A[:2]) * t + sg * n2 * (ra + (rb - ra) * t), A[2] + (B[2] - A[2]) * t]
                  for t in ts], nm, pressure)
        axis = _unit(B - A, (0, 1, 0))
        u = _unit(np.cross(axis, (0, 0, 1)), (1, 0, 0))
        v = np.cross(axis, u)
        M = (A + B) / 2
        rm = (ra + rb) / 2
        ph = np.linspace(0, 2 * np.pi, 40)
        ring = [M + rm * (u * np.cos(p) + v * np.sin(p)) for p in ph]
        draw(ring, nm, pressure * 0.6, keep=[(u * np.cos(p) + v * np.sin(p))[2] < 0.05 for p in ph])
        if abs(axis[2]) > 0.55:     # pointing at or away from us: the near end shows as a round cap
            E, rE = (B, rb) if B[2] < A[2] else (A, ra)
            draw([E + rE * (u * np.cos(p) + v * np.sin(p)) for p in ph], nm, pressure)
    # a ball at the shoulders, elbows and knees as thick as the limb there, a small one at the hands and feet
    for k, p in J.items():
        if k in ('chest', 'pelvis', 'neck') or k.endswith('_hip'):
            continue
        touching = {nm for nm, a, b, ra, rb in bones if k in (a, b)}
        rad = [ra if k == a else rb for nm, a, b, ra, rb in bones if k in (a, b)]
        rk = max(rad) if rad and not k.endswith(('_hand', '_foot')) else 0.12 * r
        ph = np.linspace(0, 2 * np.pi, 36)
        draw([p + rk * np.array([np.cos(q), np.sin(q), 0.0]) for q in ph], touching, pressure * 0.7)
    # feet: a wedge from the ankle to the heel and the toe
    if feet:
        for sd in 'lr':
            ank, he, to = J.get(f'{sd}_foot'), feet.get(f'{sd}_heel'), feet.get(f'{sd}_toe')
            if ank is None or he is None or to is None:
                continue
            he, to = np.asarray(he, float), np.asarray(to, float)
            for p0, p1 in ((ank, he), (he, to), (to, ank)):
                draw([p0 + (p1 - p0) * t for t in np.linspace(0, 1, 10)], f'{sd}_shin', pressure)
    return {'parts': solids}


def body(sh, b, pressure=0.35, seed=None):
    """A whole body from pose.body_pose(): the 3D figure (figure3d) and its head (head(), or an oval for a back
    view) in one depth order. A limb behind the head is left out, and where an arm passes in front of the face
    the head's pencil lines under it are rubbed out (Sheet.erase).

        b = pose.body_pose('stretch_up', at=(400, 600), torso=160)
        sketch.body(sh, b)
    Returns {'parts': ..., 'head': what head() returned, or None}."""
    rng = _rng(sh, seed)
    s = lambda: int(rng.integers(1 << 30))
    hc, hr = np.asarray(b['head_c'], float), float(b['head_r'])
    hz = float(b['joint_z'].get('head', b['joint_z'].get('neck', 0.0)))
    args = (sh, b['joints'], b['joint_z'], hr)
    kw = dict(feet=b.get('feet'), pressure=pressure, head=(hc, hr, hz))
    solids = figure3d(*args, draw_it=False, **kw)['parts']
    hd = None
    if b.get('head'):
        hd = head(sh, hc, hr, pressure=pressure, seed=s(), **b['head'])
    else:
        ellipse(sh, hc, hr, hr * 1.12, pressure=pressure, seed=s())
    # rub out the head's lines where a limb in front of it crosses it
    for nm, so in solids.items():
        if not isinstance(so, _Tube):
            continue
        run = []
        for t in np.linspace(0, 1, 24):
            c = so.a + (so.b - so.a) * t
            rad = so.ra + (so.rb - so.ra) * t
            near = np.hypot(*(c[:2] - hc)) < 1.4 * hr + rad and c[2] < hz - 0.5 * hr
            if near:
                run.append((c[:2], rad))
            if (not near or t == 1.0) and len(run) > 1:
                sh.erase([tuple(p) for p, _ in run], width_mm=2 * max(r for _, r in run) * 0.95 / sh.ppm0)
            if not near:
                run = []
    out = figure3d(*args, seed=s(), **kw)
    out['head'] = hd
    return out


# finger thickness (diameter) at the knuckle and at the tip, in palm lengths (wrist to middle knuckle)
FINGER_W = {'thumb': (0.27, 0.2), 'index': (0.21, 0.165), 'middle': (0.22, 0.17), 'ring': (0.205, 0.16),
            'little': (0.175, 0.135)}
HAND_FINGERS = {'thumb': (1, 2, 3, 4), 'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12), 'ring': (13, 14, 15, 16),
                'little': (17, 18, 19, 20)}


def _rot_between(u, v):
    """Minimal-angle 3D rotation matrix mapping direction `u` to `v`."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if lu < 1e-9 or lv < 1e-9:
        return np.eye(3)
    u, v = u / lu, v / lv
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-7:
        return np.eye(3)
    k = np.cross(u, v)
    s = float(np.linalg.norm(k))
    if s < 1e-7:
        perp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(u, perp)
        ax /= max(float(np.linalg.norm(ax)), 1e-9)
        K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
        return np.eye(3) + 2.0 * (K @ K)
    k /= s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + K * s + (K @ K) * (1.0 - c)


def _capsule(a, b, ra, rb, n=10):
    """Outline of a tapered capsule from a (radius ra) to b (radius rb): two side lines and round ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = max(np.hypot(*d), 1e-6)
    t = d / L
    ang = np.arctan2(t[1], t[0])
    end_b = [b + rb * np.array([np.cos(ang + s), np.sin(ang + s)]) for s in np.linspace(-np.pi / 2, np.pi / 2, n)]
    end_a = [a + ra * np.array([np.cos(ang + s), np.sin(ang + s)]) for s in np.linspace(np.pi / 2, 3 * np.pi / 2, n)]
    return np.array(end_b + end_a)


def _phalanx(a, b, ra, rb, *, is_tip=False, is_base=False, pad_dir=None, pack=1.0, n=10):
    """Anatomical phalanx outline: gentle shaft waisting, joint condyles, palmar pad fullness, and tapered tip."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = float(ra) * float(pack), float(rb) * float(pack)
    d = b - a
    L = max(float(np.hypot(*d)), 1e-6)
    t = d / L
    nv = np.array([-t[1], t[0]])
    stretch = float(np.clip((L - 0.5 * (ra + rb)) / max(ra + rb, 1e-6), 0.0, 1.0))
    p_sign = 0.0 if pad_dir is None else float(np.clip(np.dot(pad_dir, nv), -1.0, 1.0))

    ra_cap = ra * (1.0 + (0.0 if is_base else 0.06 * stretch))
    rb_cap = rb * (1.0 + (0.0 if is_tip else 0.06 * stretch))

    def radii_at(u):
        r0 = ra + (rb - ra) * u
        ja = 0.0 if is_base else 0.06 * stretch * np.exp(-((u / 0.18) ** 2))
        jb = 0.0 if is_tip else 0.06 * stretch * np.exp(-(((1.0 - u) / 0.18) ** 2))
        waist = -0.07 * stretch * (np.sin(np.pi * u) ** 2)
        sym = r0 * (1.0 + ja + jb + waist)
        if is_tip:
            pad_b = 0.15 * abs(p_sign) * stretch * np.sin(np.pi * u) * (0.6 + 0.6 * u)
        else:
            pad_b = 0.11 * abs(p_sign) * stretch * (np.sin(np.pi * u) ** 1.5)
        dors_t = -0.05 * abs(p_sign) * stretch * (np.sin(np.pi * u) ** 1.2)
        if p_sign >= 0.0:
            return sym + r0 * pad_b, sym + r0 * dors_t
        return sym + r0 * dors_t, sym + r0 * pad_b

    if is_tip:
        reach = rb_cap * (0.98 if L > rb_cap else 0.88)
        end_b = []
        for s in np.linspace(-np.pi / 2, np.pi / 2, n):
            cs = np.cos(s)
            lat = rb_cap * np.sin(s) * (1.0 - 0.18 * (max(cs, 0.0) ** 1.5))
            bias = -0.10 * rb_cap * p_sign * (max(cs, 0.0) ** 1.5)
            end_b.append(b + (reach * cs) * t + (lat + bias) * nv)
    else:
        end_b = [b + rb_cap * (np.cos(s) * t + np.sin(s) * nv) for s in np.linspace(-np.pi / 2, np.pi / 2, n)]

    side_pos = []
    for u in np.linspace(1.0, 0.0, n)[1:-1]:
        rp, _ = radii_at(u)
        side_pos.append(a + u * d + rp * nv)

    end_a = [a + ra_cap * (np.cos(s) * t + np.sin(s) * nv) for s in np.linspace(np.pi / 2, 3 * np.pi / 2, n)]

    side_neg = []
    for u in np.linspace(0.0, 1.0, n)[1:-1]:
        _, rn = radii_at(u)
        side_neg.append(a + u * d - rn * nv)

    return np.array(end_b + side_pos + end_a + side_neg)


def _ortho_unit(v, axis):
    v = np.asarray(v, float)
    v = v - axis * np.dot(v, axis)
    lv = float(np.linalg.norm(v))
    if lv > 1e-9:
        return v / lv
    perp = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    out = np.cross(axis, perp)
    return out / max(float(np.linalg.norm(out)), 1e-9)


def hand(sh, pts, depth=None, width=1.0, pressure=0.35, draw=True, seed=None,
         side='right', wrist=True, palm_facing=None):
    """Construct an anatomical hand from its 21 joints (MediaPipe / OpenPose order, see manga.pose): palm with
    thenar/hypothenar mounds, knuckle ridge and optional forearm wrist cuff; thumb base; anatomically shaped
    phalanges with palmar pads and tapered tips; 3D dorsal normals and sub-chain ordering for hand.ink().

    pts         -- (21, 2) joints in base px: 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; little 17-20.
    depth       -- optional (21,) relative depth, smaller = nearer; orders parts and per-phalanx overlaps.
    width       -- scales all finger and palm thickness (1 = an average adult hand; manga girls' hands ~0.85).
    side        -- 'right' or 'left' (pose.hand_pose sets this automatically when mirror=True).
    wrist       -- if True, extend the palm down into a short wrist cuff base (open by default in hand.ink).
    palm_facing -- optional override: 'palm'/'toward', 'back'/'away', or float in [-1, 1] (+1 palm toward viewer).

    Returns {'parts': [...], 'segments': [...], 'palm_len', 'joints', 'radius', 'depth', 'anatomy'}.
    """
    P = np.asarray(pts, float)
    L = float(np.hypot(*(P[9] - P[0])))
    if L < 1e-6:
        L = float(np.ptp(P, 0).max()) * 0.45
    L = max(L, 1e-3)
    rad = np.zeros(21)
    for f, idx in HAND_FINGERS.items():
        w0, w1 = FINGER_W[f]
        for k, j in enumerate(idx):
            rad[j] = 0.5 * width * L * (w0 + (w1 - w0) * k / 3)
    rad[0] = 0.5 * width * L * 0.55
    rad[1] = 0.5 * width * L * 0.42
    z = np.zeros(21) if depth is None else np.asarray(depth, float).copy()

    # 3D palm orientation (X is right-handed with -z toward the viewer)
    X = np.column_stack([P, z])
    v5 = X[5] - X[0]
    v17 = X[17] - X[0]
    n3 = np.cross(v5, v17)
    if side == 'left':
        n3 = -n3
    ln3 = float(np.linalg.norm(n3))
    n3 = n3 / ln3 if ln3 > 1e-9 else np.array([0.0, 0.0, -1.0])
    # Disambiguate curl(..., palm='away') when palm plane itself is still flat at z=0
    if depth is not None and (abs(z[5] - z[0]) + abs(z[17] - z[0])) < 1e-3:
        dzs = [float(z[list(idx[1:])].mean() - z[idx[0]]) for idx in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))]
        mdz = max(dzs, key=abs)
        if mdz * (-n3[2]) > 0.05 * L:        # fingers curled away (+z) while n3 points toward (-z), or vice versa
            n3 = -n3
    pf = float(-n3[2])
    if palm_facing is not None:
        if isinstance(palm_facing, str):
            pf = 1.0 if palm_facing in ('palm', 'toward') else -1.0
        else:
            pf = float(np.clip(palm_facing, -1.0, 1.0))
        if (pf >= 0) != (-n3[2] >= 0):
            n3 = -n3

    # Stable palm axis & edge-view-safe thumb-side orientation
    kn_mid = P[[5, 9, 13, 17]].mean(0)
    ax = kn_mid - P[0]
    ax = ax / max(float(np.hypot(*ax)), 1e-6)
    side_v = np.array([-ax[1], ax[0]])
    s5_proj = float(np.dot(P[5] - P[17], side_v))
    if abs(s5_proj) >= 0.20 * L:
        s5 = float(np.sign(s5_proj))
    else:
        t_proj = float(np.dot(P[1] - P[0], side_v))
        if abs(t_proj) < 0.08 * L:
            t_proj = float(np.dot(P[2] - P[9], side_v))
        s5 = float(np.sign(t_proj)) if abs(t_proj) > 1e-6 else (float(np.sign(s5_proj)) or 1.0)
    thumb_out = s5 * side_v

    # Compute per-finger 3D curls and transported dorsal normals
    ax3 = X[[5, 9, 13, 17]].mean(0) - X[0]
    ax3 = ax3 / max(float(np.linalg.norm(ax3)), 1e-9)
    rad3 = _ortho_unit(X[1] - X[9], n3)
    dorsal_normals = {}
    curls = {}
    for f, idx in HAND_FINGERS.items():
        if f == 'thumb':
            d_ref = X[idx[1]] - X[idx[0]]
            ld0 = max(float(np.linalg.norm(d_ref)), 1e-9)
            d_prev = d_ref / ld0
            dn0 = _ortho_unit(-0.55 * n3 + 0.83 * rad3, d_prev)
            curls_f = []
            dn_list = []
            for a, b in zip(idx[1:], idx[2:]):
                d_cur = X[b] - X[a]
                ld = max(float(np.linalg.norm(d_cur)), 1e-9)
                d_cur = d_cur / ld
                curls_f.append(float(np.degrees(np.arccos(np.clip(np.dot(d_prev, d_cur), -1.0, 1.0)))))
                dn_next = _ortho_unit(_rot_between(d_prev, d_cur) @ (dn0 if not dn_list else dn_list[-1]), d_cur)
                dn_list.append(dn_next)
                d_prev = d_cur
            # pad curls to 3 entries and match segments (2->3, 3->4)
            curls[f] = tuple([curls_f[0] if curls_f else 0.0] + curls_f + [0.0] * (2 - len(curls_f)))[:3]
            dorsal_normals[f] = dn_list
        else:
            d_prev = ax3
            dn_cur = _ortho_unit(-n3, ax3)
            curls_f = []
            dn_list = []
            for a, b in zip(idx, idx[1:]):
                d_cur = X[b] - X[a]
                ld = max(float(np.linalg.norm(d_cur)), 1e-9)
                d_cur = d_cur / ld
                curls_f.append(float(np.degrees(np.arccos(np.clip(np.dot(d_prev, d_cur), -1.0, 1.0)))))
                dn_cur = _ortho_unit(_rot_between(d_prev, d_cur) @ dn_cur, d_cur)
                dn_list.append(dn_cur)
                d_prev = d_cur
            curls[f] = tuple(curls_f)
            dorsal_normals[f] = dn_list

    mean_mcp = float(np.mean([curls[f][0] for f in ('index', 'middle', 'ring', 'little')]))
    fist_amt = float(np.clip((mean_mcp - 35.0) / 60.0, 0.0, 1.0))

    # Palm outline: wrist cuff, outer thenar mound, purlicue web, articulated knuckle ridge, hypothenar heel
    d12 = P[2] - P[1]
    n12 = np.array([-d12[1], d12[0]]) / max(float(np.hypot(*d12)), 1e-6)
    if np.dot(n12, thumb_out) < 0:
        n12 = -n12
    if abs(float(np.dot(n12, thumb_out))) < 0.35:
        n12 = n12 + thumb_out * 0.75
        n12 = n12 / max(float(np.hypot(*n12)), 1e-6)
    thenar = 0.72 * P[1] + 0.16 * P[0] + 0.12 * P[2] + n12 * rad[1] * 0.98
    thenar_hi = P[2] + n12 * rad[2] * 0.62

    w_thumb = P[0] + thumb_out * rad[0] * 0.86
    w_little = P[0] - thumb_out * rad[0] * 0.88
    w_thenar = 0.55 * w_thumb + 0.45 * thenar + thumb_out * rad[0] * 0.08
    wrist_cut = None
    if wrist:
        wf_thumb = w_thumb - ax * 0.22 * L
        wf_little = w_little - ax * 0.22 * L
        wf_mid = P[0] - ax * 0.24 * L
        wrist_pts = [wf_thumb, wf_mid, wf_little]
        wrist_cut = (wf_thumb, wf_little, wf_mid)
    else:
        wrist_pts = []

    web_mid = (P[2] + P[5]) / 2.0
    d12_len = max(float(np.hypot(*d12)), 1e-6)
    if np.dot(d12 / d12_len, ax) < 0.85 and np.hypot(*(P[2] - P[5])) > 0.35 * L:
        web_mid = web_mid - ax * 0.10 * L

    out5 = P[5] + thumb_out * rad[5] * 0.88
    kn_idx = (5, 9, 13, 17)
    knuck = []
    for k_i, j in enumerate(kn_idx):
        knuck.append(P[j] + ax * rad[j] * (0.35 + 0.25 * fist_amt))
        if k_i < len(kn_idx) - 1:
            jn = kn_idx[k_i + 1]
            r_mid = 0.5 * (rad[j] + rad[jn])
            knuck.append(0.5 * (P[j] + P[jn]) + ax * r_mid * (0.20 + 0.05 * fist_amt))
    out17 = P[17] - thumb_out * rad[17] * 1.05 - ax * rad[17] * 0.25
    hypo = 0.52 * out17 + 0.48 * w_little - thumb_out * rad[17] * 0.35

    palm_ctrl = ([w_thumb] + wrist_pts + [w_little, hypo, out17]
                 + list(reversed(knuck)) + [out5, web_mid, thenar_hi, thenar, w_thenar])
    from .geom import catmull
    palm = np.asarray(catmull(palm_ctrl + [palm_ctrl[0]], per=6))

    z_palm = float(z[[0, 5, 9, 13, 17]].mean())
    palm_part = {'name': 'palm', 'poly': palm, 'z': z_palm, 'r': float(rad[9])}
    parts = [palm_part]
    segments = [{'name': 'palm', 'finger': 'palm', 'indices': (0, 5, 9, 13, 17), 'polys': [palm],
                 'z': z_palm, 'r': float(rad[9]), 'fuse_palm': False}]
    fuse_map = {}
    finger_polys = {}

    order = {'thumb': -3, 'index': -2, 'middle': -2, 'ring': -2, 'little': -2, 'palm': 0}
    tie = {'thumb': -2e-3, 'palm': 1e-3}

    for f, idx in HAND_FINGERS.items():
        chain = idx[1:] if f == 'thumb' else idx
        c_mcp, c_pip, _ = curls[f]
        pack_f = 1.0 if f == 'thumb' else 1.0 + 0.12 * float(np.clip((c_mcp + c_pip - 70.0) / 110.0, 0.0, 1.0))
        segs_ab = list(zip(chain, chain[1:]))
        polys = []
        for k_s, (a, b) in enumerate(segs_ab):
            dn_k = dorsal_normals[f][k_s] if k_s < len(dorsal_normals[f]) else -n3
            polys.append(_phalanx(P[a], P[b], rad[a], rad[b],
                                  is_base=(k_s == 0), is_tip=(k_s == len(segs_ab) - 1),
                                  pad_dir=-dn_k[:2], pack=pack_f))
        finger_polys[f] = polys

        # Decide whether finger base blends seamlessly out of the palm
        u_prox = P[chain[1]] - P[chain[0]]
        lu_p = float(np.hypot(*u_prox))
        if f == 'thumb':
            to_palm = P[17] - P[2]
            ltp = float(np.hypot(*to_palm))
            fuse = (lu_p > 0.75 * rad[2]) and (np.dot(u_prox, to_palm) <= 0.35 * lu_p * ltp)
        else:
            out_dir = P[chain[0]] - P[0]
            lo_d = float(np.hypot(*out_dir))
            fuse = (lu_p > 0.75 * rad[chain[0]]) and (np.dot(u_prox, out_dir) > -0.15 * lu_p * lo_d)
        fuse_map[f] = bool(fuse)

        z_f = order[f] if depth is None else float(z[list(idx)].mean())
        parts.append({'name': f, 'polys': polys, 'poly': np.concatenate(polys), 'z': z_f,
                      'r': float(rad[list(idx)].mean())})

        # Split render sub-chains only at sharply bent 2D joints (keep straight fingers unsplit)
        groups = [[0]]
        for k_s in range(1, len(segs_ab)):
            a0, b0 = segs_ab[k_s - 1]
            a1, b1 = segs_ab[k_s]
            v0, v1 = P[b0] - P[a0], P[b1] - P[a1]
            l0, l1 = float(np.hypot(*v0)), float(np.hypot(*v1))
            if l0 > 1e-4 and l1 > 1e-4 and float(np.dot(v0 / l0, v1 / l1)) < 0.15:
                groups.append([k_s])
            else:
                groups[-1].append(k_s)

        for gi, grp in enumerate(groups):
            g_polys = [polys[k_s] for k_s in grp]
            g_idx = []
            for k_s in grp:
                for pt_i in segs_ab[k_s]:
                    if pt_i not in g_idx:
                        g_idx.append(pt_i)
            z_g = order[f] if depth is None else float(z[g_idx].mean())
            segments.append({
                'name': f if len(groups) == 1 else f'{f}:{gi}',
                'finger': f,
                'indices': tuple(g_idx),
                'polys': g_polys,
                'z': z_g,
                'r': float(rad[g_idx].mean()),
                'fuse_palm': bool(fuse and gi == 0),
                'mcp': chain[0],
                'u_prox': u_prox.copy(),
            })

    if depth is None:
        palm_part['z'] = order['palm']
        segments[0]['z'] = order['palm']

    parts.sort(key=lambda p: p['z'] + tie.get(p['name'], 0.0))
    segments.sort(key=lambda s: s['z'] + tie.get(s['finger'], 0.0))

    anatomy = {
        'palm_normal': n3,
        'palm_facing': pf,
        'side': side,
        'ax': ax,
        'thumb_out': thumb_out,
        'dorsal_normals': dorsal_normals,
        'curls': curls,
        'wrist_cut': wrist_cut,
        'fuse_palm': fuse_map,
        'palm_poly': palm,
        'palm_len': L,
        'finger_polys': finger_polys,
    }
    out = {'parts': parts, 'segments': segments, 'palm_len': L, 'joints': P, 'radius': rad,
           'depth': z, 'anatomy': anatomy}
    if draw:
        rng = _rng(sh, seed)
        s = lambda: int(rng.integers(1 << 30))
        curve(sh, list(palm) + [palm[0]], pressure=pressure, seed=s())
        curve(sh, [P[j] for j in (5, 9, 13, 17)], pressure=pressure * 0.7, seed=s())
        curve(sh, [w_thumb, thenar, P[2]], pressure=pressure * 0.55, seed=s())
        for f, idx in HAND_FINGERS.items():
            chain = idx                      # the thumb's chain already starts at joint 1
            curve(sh, [P[0]] + [P[j] for j in chain], pressure=pressure * 0.6, seed=s())
            for j in chain:
                ellipse(sh, P[j], rad[j] * 0.75, pressure=pressure * 0.6, passes=1, seed=s())
            for poly in finger_polys[f]:
                curve(sh, list(poly) + [poly[0]], pressure=pressure * 0.45, seed=s())
    return out


def perspective(sh, box, horizon_y, vps, rays=12, pressure=0.25, seed=None):
    """A perspective grid inside box (x0, y0, x1, y1): the horizon line and `rays` lines from each
    vanishing point (vps: list of (x, y); a point may lie outside the box). Clipped to the box."""
    rng = _rng(sh, seed)
    x0, y0, x1, y1 = box
    with sh.clip([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]):
        line(sh, (x0, horizon_y), (x1, horizon_y), pressure * 1.3, overshoot=0.0, seed=int(rng.integers(1 << 30)))
        far = 4 * max(x1 - x0, y1 - y0)
        for vp in vps:
            vp = np.asarray(vp, float)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            base = np.arctan2(cy - vp[1], cx - vp[0])
            span = np.pi * 0.9 if x0 <= vp[0] <= x1 else np.pi * 0.45
            for a in base + np.linspace(-span / 2, span / 2, rays):
                line(sh, vp, vp + far * np.array([np.cos(a), np.sin(a)]), pressure, overshoot=0.0,
                     seed=int(rng.integers(1 << 30)))
