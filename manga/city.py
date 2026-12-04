"""Drawn cities: ruled lines in perspective, rain, night skies and light.

A background artist doesn't trace a street; they rule it. Every structural edge of a building is vertical,
horizontal (a face turned to us) or runs to the vanishing point (a face running down the street). `ruled_lines`
reads a reference for exactly those edges and returns them as straight segments, so they can be inked with a
ruler-straight pen instead of as wobbly traced contours. Curved things (wires, umbrellas, cars) are left out on
purpose: they are drawn, not ruled.

    segs = city.ruled_lines(gray, vp=(1060, 470), mask=buildings)
    city.rule(sh, segs, to_page=frame.P, pen='maru')
    city.rain(sh, page_box, level=lv, rng=rng)                # streaks: white over dark, ink over light
    for x, y, r in city.stars(gray, sky): ...                 # the brightest points of a night sky
    lv = lv * (1 - city.glow(sign_mask, 18))                  # tone thins out near a light source
"""
import numpy as np
from scipy import ndimage as nd

from . import cache

FAMILIES = ('h', 'v', 'vp')


def _grid(family, shape, vp, r_ref, tilt=0.0):
    """Sampling grid for one family: rows are candidate lines, columns run along them. Returns (xs, ys, step_across)
    as arrays of shape (rows, cols); step_across is the px distance between neighbouring rows. 'h' and 'v' rows
    can be tilted by `tilt` degrees (a face turned slightly away from us)."""
    H, W = shape
    if family in ('h', 'v'):
        a = np.deg2rad(tilt + (90.0 if family == 'v' else 0.0))
        c, s = np.cos(a), np.sin(a)
        D = int(np.ceil(np.hypot(W, H)))
        i, j = np.mgrid[-D // 2:D // 2, -D // 2:D // 2].astype(np.float32)
        xs = W / 2 + j * c - i * s
        ys = H / 2 + j * s + i * c
        keep = ((xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1))
        rows, cols = np.nonzero(keep.any(1))[0], np.nonzero(keep.any(0))[0]
        sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        return xs[sl], ys[sl], np.ones_like(xs[sl])
    vx, vy = vp
    corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], float) - (vx, vy)
    rmax = float(np.hypot(*corners.T).max())
    dth = 1.0 / r_ref
    th = np.arange(-np.pi, np.pi, dth, dtype=np.float32)
    r = np.arange(4.0, rmax, 1.0, dtype=np.float32)
    TH, RR = np.meshgrid(th, r, indexing='ij')
    return vx + RR * np.cos(TH), vy + RR * np.sin(TH), RR * dth


@cache.disk
def ruled_lines(gray, vp=None, families=FAMILIES, mask=None, sigma=1.0, contrast=0.07, min_len=18, gap=3,
                r_ref=700.0, along=2.0, tilts=(-4.5, -3, -1.5, 0, 1.5, 3, 4.5), dedupe=2.0, mode='edge'):
    """Straight structural edges of a reference, as segments [(x0, y0, x1, y1, strength), ...] in its px.

    gray      -- the reference's lightness (H, W), 0..1.
    vp        -- the vanishing point (x, y) for the 'vp' family (edges running down the street).
    families  -- any of 'h' (horizontal), 'v' (vertical), 'vp'.
    mask      -- only edges whose points lie in it (e.g. the buildings; leave the sky and the road out).
    contrast  -- the lightness step across the edge that counts as an edge.
    min_len   -- shortest segment kept (px); gap -- px a line may break for and still count as one.
    r_ref     -- radius (px) at which a 'vp' row is one px apart; rows are finer nearer the point.
    along     -- smoothing along the line (px) before the test, so a dotted edge holds together.
    tilts     -- degrees the 'h' and 'v' families may lean: few fronts in a perspective street are exactly square to
                 the picture, and a line 3 degrees off breaks into stubs on an untilted grid.
    dedupe    -- px: a segment lying within this distance of a longer one already kept (the same edge found at a
                 neighbouring tilt) is dropped.
    mode      -- 'edge' finds steps in lightness (a face against a face); 'line' finds thin dark lines on a face (a
                 floor seam, a panel joint), where `contrast` is how much darker the line is than the face on both
                 sides; 'dark' finds anything darker than its surroundings: thin lines and the dark lip of a step
                 (a window frame against bright glass), so it finds frames 'line' misses, with more strays.
    Each edge is found once per grid: a row is kept only where its step is stronger than its two neighbours'.
    """
    g = nd.gaussian_filter(np.asarray(gray, np.float32), sigma)
    if mode == 'dark':
        # darker than the surroundings (a wide blur): thin lines, and also the dark lip of a step, which is what a
        # window frame against bright glass is
        g = nd.gaussian_filter(np.asarray(gray, np.float32), 4.0 * sigma + 2.0) - g
    H, W = g.shape
    m = None if mask is None else np.asarray(mask, np.float32)
    out = []
    jobs = [(f, t) for f in families if f != 'vp' for t in tilts] + [('vp', 0.0)] * ('vp' in families and
                                                                                   vp is not None)
    for fam, tilt in jobs:
        xs, ys, step = _grid(fam, (H, W), vp, r_ref, tilt)
        inside = (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1)
        v = nd.map_coordinates(g, [ys, xs], order=1, mode='nearest')
        if mode == 'dark':
            e = np.maximum(v, 0)
        elif mode == 'line':
            # a thin dark line is darker than the face on BOTH sides of it (a step is darker on one side only):
            # compare each row with the rows ~2.5 px to either side and keep the lighter of the two
            kc = np.clip(np.round(2.5 / np.maximum(step[0], 1e-3)), 1, 12).astype(int)
            e = np.zeros_like(v)
            for k in np.unique(kc):
                cols = kc == k
                up_, dn_ = np.roll(v, k, axis=0), np.roll(v, -k, axis=0)
                e[:, cols] = np.maximum(np.minimum(up_, dn_) - v, 0)[:, cols]
            e[:int(kc.max())] = 0
            e[-int(kc.max()):] = 0
        else:
            e = np.zeros_like(v)
            e[1:-1] = (v[2:] - v[:-2]) * 0.5 / np.maximum(step[1:-1], 1e-3)
        e = nd.gaussian_filter1d(e, along, axis=1)
        a = np.abs(e)
        nms = np.zeros_like(a, bool)
        nms[1:-1] = (a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:])
        ok = nms & (a > contrast) & inside
        if fam == 'vp':
            # rows closer than a px: a rasterised edge wanders across several of them, so let each detection
            # cover the rows within half a px of it (the copies are dropped by dedupe)
            kc = np.clip(np.round(0.5 / np.maximum(step[0], 1e-3)), 0, 8).astype(int)
            base = ok.copy()
            for k in range(1, int(kc.max()) + 1):
                col = kc >= k
                ok[k:] |= base[:-k] & col
                ok[:-k] |= base[k:] & col
            ok &= inside
        if m is not None:
            ok &= nd.map_coordinates(m, [ys, xs], order=0, mode='constant') > 0.5
        for i in np.nonzero(ok.any(1))[0]:
            row = ok[i]
            # close small gaps, then take runs
            if gap:
                row = nd.binary_closing(row, structure=np.ones(gap * 2 + 1, bool)) & inside[i]
            d = np.diff(np.r_[0, row.astype(np.int8), 0])
            for j0, j1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                x0, y0, x1, y1 = xs[i, j0], ys[i, j0], xs[i, j1 - 1], ys[i, j1 - 1]
                if np.hypot(x1 - x0, y1 - y0) < min_len:
                    continue
                out.append((float(x0), float(y0), float(x1), float(y1), float(a[i, j0:j1].mean())))
    return _dedupe(out, (H, W), dedupe) if dedupe else out


def _dedupe(segs, shape, r):
    """Longest first; drop a segment when most of it lies on segments already kept."""
    H, W = shape
    taken = np.zeros((H, W), bool)
    R = int(np.ceil(r))
    keep = []
    for s in sorted(segs, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        n = int(np.hypot(s[2] - s[0], s[3] - s[1])) + 1
        x = np.clip(np.round(np.linspace(s[0], s[2], n)).astype(int), 0, W - 1)
        y = np.clip(np.round(np.linspace(s[1], s[3], n)).astype(int), 0, H - 1)
        if taken[y, x].mean() > 0.5:
            continue
        keep.append(s)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                taken[np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)] = True
    return keep


def rule(sheet, segs, to_page=None, pen='maru', pressure=(0.25, 0.6), strength=(0.07, 0.3), overshoot=0.0,
         seed=0):
    """Ink segments as ruled lines (no taper, no wobble from the hand). Pressure follows each segment's strength
    between the two `strength` bounds; overshoot (px, reference) runs a line slightly past its ends, as a ruler
    line does at a corner. Returns the number of strokes."""
    tp = to_page or (lambda x, y: (x, y))
    lo, hi = strength
    n = 0
    for k, s in enumerate(segs):
        x0, y0, x1, y1 = s[:4]
        st = s[4] if len(s) > 4 else hi
        t = float(np.clip((st - lo) / max(hi - lo, 1e-6), 0, 1))
        p = pressure[0] + (pressure[1] - pressure[0]) * t if isinstance(pressure, tuple) else pressure
        if overshoot:
            d = np.array([x1 - x0, y1 - y0]); d = d / (np.hypot(*d) + 1e-9) * overshoot
            x0, y0, x1, y1 = x0 - d[0], y0 - d[1], x1 + d[0], y1 + d[1]
        sheet.stroke([tp(x0, y0), tp(x1, y1)], pen=pen, pressure=p, taper=(0, 0), smooth=False, seed=seed + k)
        n += 1
    return n


def glow(bright, radius, power=1.5):
    """How much a light source lights its surroundings: 1 on it, falling to 0 at `radius` px. Multiply a tone level
    by (1 - glow) so tone thins out around neon and windows instead of stopping dead at their edge."""
    d = nd.distance_transform_edt(~np.asarray(bright, bool))
    return np.clip(1 - d / float(radius), 0, 1) ** power


@cache.disk
def stars(gray, mask, min_contrast=0.12, size=5, max_n=600):
    """The stars of a night sky: local maxima brighter than their surroundings by min_contrast, inside mask.
    Returns [(x, y, brightness above the sky)], brightest first."""
    g = np.asarray(gray, np.float32)
    bg = nd.median_filter(g, size=size * 3)
    peak = (g == nd.maximum_filter(g, size=size)) & (g - bg > min_contrast) & np.asarray(mask, bool)
    ys, xs = np.nonzero(peak)
    b = (g - bg)[ys, xs]
    o = np.argsort(-b)[:max_n]
    return [(float(xs[i]), float(ys[i]), float(b[i])) for i in o]


def rain(sheet, box, level=None, rng=None, count=900, angle=8.0, length_mm=(3.0, 9.0), white_above=0.45,
         pressure=(0.15, 0.35), skip=None):
    """Rain as short streaks falling at `angle` degrees from vertical, inside box (x0, y0, x1, y1, page px).

    level -- the page's tone level map (page-sized array) or None: where it is darker than white_above a streak is
             scraped white, elsewhere it is a hairline in ink, so rain shows over the dark street and the bright
             shops alike. skip(x, y) -> True leaves a streak out (keep it off faces and signs).
    Returns (white, ink) counts.
    """
    rng = rng or np.random.default_rng(0)
    x0, y0, x1, y1 = box
    ppm = sheet.ppm0
    a = np.deg2rad(angle)
    d = np.array([np.sin(a), np.cos(a)])
    nw = ni = 0
    for k in range(count):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if skip is not None and skip(x, y):
            continue
        ln = rng.uniform(*length_mm) * ppm
        p0, p1 = (x, y), (x + d[0] * ln, y + d[1] * ln)
        dark = level is not None and level[int(min(max(y, 0), level.shape[0] - 1)),
                                            int(min(max(x, 0), level.shape[1] - 1))] > white_above
        pr = rng.uniform(*pressure)
        if dark:
            sheet.stroke([p0, p1], pen='maru', pressure=pr + 0.1, mode='white', taper=(0.3, 0.3), seed=k)
            nw += 1
        else:
            sheet.stroke([p0, p1], pen='maru', pressure=pr * 0.6, taper=(0.3, 0.3), seed=k)
            ni += 1
    return nw, ni


# ------------------------------------------------------------------ helpers read off a redrawn (manga) reference
def _line_open(dark, length=15, n=12):
    """Pixels of `dark` that lie on a straight run of `length` px in one of n directions (lines, not dots)."""
    out = np.zeros_like(dark)
    h = length // 2
    for a in np.linspace(0, np.pi, n, endpoint=False):
        k = np.zeros((2 * h + 1, 2 * h + 1), bool)
        for t in np.linspace(-h, h, 4 * length):
            k[int(round(h + t * np.sin(a))), int(round(h + t * np.cos(a)))] = True
        out |= nd.binary_opening(dark, structure=k)
    return out


@cache.disk
def lines_filled(gray, thr=0.4, length=15, blur=2.0, dense=0.8):
    """A reference's lightness with its thin dark lines filled in from their surroundings, and the lines' mask.

    Blurred into a tone level, a window frame or a mullion comes out as a thick soft dark band; read the tone from
    the filled image and ink the lines instead (thin, ruled: frames()). A line is dark (< thr after a 0.7 px blur)
    and lies on a straight run of `length` px; a fine stipple or screen texture is too short to count, and dense
    dark areas (`dense` share of dark around) are areas, not lines. Returns (filled, lines) at the gray's size;
    `filled` is blurred by `blur` like the tone source it replaces."""
    g = np.asarray(gray, np.float32)
    dk = nd.gaussian_filter(g, 0.7) < thr
    ln = _line_open(dk, length) & ~(nd.gaussian_filter(dk.astype(np.float32), 3) > dense)
    ln = nd.binary_dilation(ln, iterations=1)
    w = (~ln).astype(np.float32)
    ws = nd.gaussian_filter(w, blur)
    filled = nd.gaussian_filter(g * w, blur) / np.maximum(ws, 0.05)
    return np.where(ws > 0.05, filled, nd.gaussian_filter(g, blur)).astype(np.float32), ln


def frames(gray, mask, vp=None, contrast=0.07, min_len=28, trim=3.0, light=0.62, long_px=70):
    """The straight thin dark lines of building faces (window frames, mullions, floor seams, panel joints), as
    segments to rule: ruled_lines(mode='dark') on the raw reference, then

      * every segment trimmed by `trim` px at both ends (the smoothing along a line runs a mullion past the frame
        it stops at, and ruled it pokes out like a fence post);
      * a short vertical (under `long_px`) kept only where it stands in a light window (surroundings lighter than
        `light`): on a wall a short dark vertical is a rain streak, not a mullion.
    Rule them with a thin G-pen: city.rule(sh, frames(...), to_page=P, pen='g_pen', pressure=(0.35, 0.6))."""
    g = np.asarray(gray, np.float32)
    segs = ruled_lines(g, vp=vp, families=('h', 'v', 'vp') if vp is not None else ('h', 'v'), mask=mask,
                       sigma=0.8, contrast=contrast, min_len=min_len, mode='dark', along=3)
    lt = nd.gaussian_filter(g, 4)
    H, W = g.shape
    out = []
    for x0, y0, x1, y1, st in segs:
        ln = np.hypot(x1 - x0, y1 - y0)
        if abs(x1 - x0) < 0.2 * abs(y1 - y0) and ln < long_px and \
                lt[min(int((y0 + y1) / 2), H - 1), min(int((x0 + x1) / 2), W - 1)] < light:
            continue
        ux, uy = (x1 - x0) / ln * trim, (y1 - y0) / ln * trim
        out.append((x0 + ux, y0 + uy, x1 - ux, y1 - uy, st))
    return out


def reflect(mask, axis_y, squash=0.6, gap=3, streak=0.25, seed=0, bottom=None):
    """The copy of a dark shape (a walker, a car) in a wet road: mirrored about the line y = axis_y (its feet or
    wheels), squashed to `squash` of its height, starting `gap` px below, and broken into 2 px vertical streaks
    with `streak` of them missing, the way wet asphalt breaks a reflection. `bottom` is the shape's lowest row
    when it stands above the axis (drawn legs below a cut-out coat); default axis_y. Returns a mask of the same
    size; tone it (a reflection is a tone, not ink)."""
    m = np.asarray(mask, bool)
    out = np.zeros_like(m)
    ys, xs = np.nonzero(m)
    if not ys.size:
        return out
    top, yb = ys.min(), min(int(axis_y if bottom is None else bottom), m.shape[0] - 1)
    src = m[top:yb + 1]
    h2 = int(round(src.shape[0] * squash))
    if h2 < 2:
        return out
    from PIL import Image
    sq = np.asarray(Image.fromarray(src[::-1].astype(np.uint8) * 255).resize((src.shape[1], h2)), np.uint8) > 127
    y0 = int(axis_y) + gap
    y1 = min(y0 + h2, m.shape[0])
    if y1 > y0:
        out[y0:y1] = sq[:y1 - y0]
    cols = np.repeat(np.random.default_rng(seed).random(m.shape[1] // 2 + 1) > streak, 2)[:m.shape[1]]
    return out & cols[None, :]


def glyphs(gray, sign, white=0.95, outline=0.17, face_floor=0.28, erode=4, min_px=10):
    """A sign's lettering as a redrawn reference draws it: white strokes with grey outlines on a pale face.

    gray -- the raw reference lightness; sign -- one sign's mask. Returns (strokes, ink, face_level): `strokes`
    are near white (> `white` after a 1.5 px blur) inside the sign (eroded by `erode` px, so its own rim is left
    out), `ink` the outlines (darker than the face's median by `outline`, thin, specks under `min_px` dropped)
    and `face_level` the face's tone coverage (1 - its median), at least `face_floor` so the strokes read.
    A threshold at a fixed grey misses the outlines on a pale sign: they are grey, darker only than the face."""
    g = np.asarray(gray, np.float32)
    m = np.asarray(sign, bool)
    ys, xs = np.nonzero(m)
    strokes, ink = np.zeros_like(m), np.zeros_like(m)
    if not ys.size:
        return strokes, ink, face_floor
    cs = (slice(max(ys.min() - 8, 0), ys.max() + 9), slice(max(xs.min() - 8, 0), xs.max() + 9))
    gc, mc = g[cs], m[cs]
    inner = nd.binary_erosion(mc, iterations=erode)
    gw, gd = nd.gaussian_filter(gc, 1.5), nd.gaussian_filter(gc, 0.8)
    st = inner & (gw > white)
    fmed = float(np.median(gw[inner])) if inner.any() else 0.8
    ik = inner & (gd < min(0.74, fmed - outline))
    ik &= ~(nd.gaussian_filter(ik.astype(np.float32), 2.0) > 0.6)          # lines, not dark edges
    lab, n = nd.label(ik)
    if n:
        ik = np.isin(lab, 1 + np.nonzero(nd.sum(ik, lab, range(1, n + 1)) >= min_px)[0])
    face = mc & ~st & ~ik
    lvl = float(np.clip(1 - np.median(gw[face]), face_floor, 0.6)) if face.any() else face_floor
    strokes[cs], ink[cs] = st, ik
    return strokes, ink, lvl
