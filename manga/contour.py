"""Contour lines the way an inker draws them, not a mask's edge traced with one even line.

What reads as "constructed" in a figure is very often the line: one width all the way round, never lifted.
A manga inker's contour does three things the even line doesn't:

  weight   heavier on the side turned from the light and under forms (where the shadow would be), thinner
           on the lit side, and thinnest where the line turns a sharp corner;
  strokes  it is several strokes, not one: the pen lifts at corners and every so often along a long edge, so
           each stroke tapers in and out, and the next one starts a hair's width over;
  breaks   on the lit side of a long, gentle edge the line may stop altogether for a short way (the light
           "eats" it), and where a form passes behind another the line ends in a taper at the overlap.

    from manga import contour
    contour.ink(sh, mask, width=3.0, light=(-0.6, -0.8), vis=~in_front_mask)

`width` is the body line in base px (the anime preset is about 0.008 of the head's height: proportions.line_px).
"""
import numpy as np
from scipy import ndimage as nd

from . import geom
from .pens import get as get_pen


def pressure_for(width_px, pen, ppm):
    """The pen pressure that gives a line `width_px` wide at `ppm` px per mm."""
    p = get_pen(pen)
    w = np.clip(np.asarray(width_px, float) / ppm, p.min_mm, p.max_mm)
    return np.clip((w - p.min_mm) / max(p.max_mm - p.min_mm, 1e-6), 0, 1) ** (1 / p.gamma)


def _at(m, pts):
    H, W = m.shape
    x = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
    y = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
    return m[y, x]


def _resample_closed(P, step):
    P = np.vstack([P, P[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(int(d[-1] / step), 8)
    s = np.linspace(0, d[-1], n, endpoint=False)
    return np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], 1)


def _runs(keep):
    """Index runs of True in a closed boolean ring, as lists of indices (wrapping)."""
    n = len(keep)
    if keep.all():
        return [list(range(n))]
    if not keep.any():
        return []
    start = int(np.argmin(keep))            # a False: start after it so no run wraps the seam
    order = [(start + i) % n for i in range(n)]
    runs, cur = [], []
    for i in order:
        if keep[i]:
            cur.append(i)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    return runs


def strokes(mask, width=3.0, light=(-0.6, -0.8), vis=None, step=3.0, corner=50.0, max_len=None, gap=0.25,
            gap_len=None, heavy=1.7, light_k=0.55, sigma=1.2, min_len=6.0, seed=0, scale=None, polys=None):
    """The strokes that ink `mask`'s contour: a list of [(x, y, width_px), ...].

    light    -- direction toward the light on the page (x, y); the side facing away gets `heavy` x width, the
                lit side `light_k` x
    vis      -- bool mask where the line may show (False where something in front covers it): runs end there
    corner   -- turn (degrees over ~3 steps) where the pen lifts
    max_len  -- longest single stroke, px (default 60 x width): longer edges are split, overlapping slightly
    gap      -- share of the lit, gently curving edges where the line drops out (0 = never)
    gap_len  -- length of one such gap, px (default 6 x width)
    scale    -- typical size of the forms (px), for how long runs must be before a light gap is allowed
    polys    -- closed outlines to ink instead of the mask's own (for shapes with gaps narrower than a pixel or
                two, which the mask's smoothed edge would close: the slits between fingers); the mask still
                tells inside from outside
    """
    rng = np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    L = np.asarray(light, float)
    L = L / (np.linalg.norm(L) + 1e-9)
    max_len = max_len or 60.0 * width
    gap_len = gap_len or 6.0 * width
    scale = scale or 40.0 * width
    out = []
    if polys is not None:
        rings = polys
    else:
        # pad with empty paper first: a shape running off the sheet would give an open iso-line, and closing it
        # draws a straight chord across the figure; padded, the ring closes along the sheet's edge (outside the
        # panel) instead
        f = np.pad(nd.gaussian_filter(m.astype(np.float32), sigma), 2)
        rings = [r - 2.0 for r in geom.outlines(f, 0.5, min_len=30)]
    for c in rings:
        P = _resample_closed(np.asarray(c, float), step)
        n = len(P)
        if n < 6:
            continue
        tan = np.roll(P, -1, 0) - np.roll(P, 1, 0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        nrm = np.stack([tan[:, 1], -tan[:, 0]], 1)
        # make the normal point outward (by the ring's winding when given a polygon: a 2 px probe would land in
        # the slits)
        if polys is not None:
            area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
            if area < 0:
                nrm = -nrm
        elif _at(m, P + nrm * 3).mean() > _at(m, P - nrm * 3).mean():
            nrm = -nrm
        ang = np.arctan2(tan[:, 1], tan[:, 0])
        turn = np.abs(np.angle(np.exp(1j * (np.roll(ang, -2) - np.roll(ang, 2)))))
        turn = np.degrees(turn)
        shade = (1 - nrm @ L) / 2                                   # 0 lit .. 1 turned away
        wpx = width * (light_k + (heavy - light_k) * shade ** 1.3)
        wpx *= 1 - 0.45 * np.clip((turn - 20) / 60, 0, 1)          # thinner through sharp turns
        keep = np.ones(n, bool) if vis is None else _at(np.asarray(vis, bool), P)
        # light gaps: on the brightest, gently curving stretches of long runs
        if gap > 0:
            lit = (shade < 0.2) & (turn < 25)
            for run in _runs(lit):
                if len(run) * step < 0.5 * scale:
                    continue
                k = int(len(run) * step / scale * gap * 3) + (rng.random() < gap)
                for _ in range(k):
                    g = max(2, int(gap_len / step * rng.uniform(0.6, 1.3)))
                    if len(run) <= g + 2:
                        break
                    a = int(rng.integers(1, len(run) - g))
                    keep[run[a:a + g]] = False
        # pen lifts at corners
        lift = (turn > corner) & (turn >= np.roll(turn, 1)) & (turn >= np.roll(turn, -1))
        for run in _runs(keep):
            pieces, cur = [], []
            for i in run:
                cur.append(i)
                if lift[i] and len(cur) > 2:
                    pieces.append(cur); cur = [i]
                elif len(cur) * step > max_len * rng.uniform(0.7, 1.15):
                    pieces.append(cur); cur = cur[-2:]          # the next stroke starts over the last one's end
            if cur:
                pieces.append(cur)
            for pc in pieces:
                if len(pc) * step < min_len:
                    continue
                q = P[pc]
                # each stroke sits a fraction off the true edge, alternately in and out, as a hand would put it
                q = q + nrm[pc] * rng.uniform(-0.25, 0.25) * width
                out.append([(float(x), float(y), float(w)) for (x, y), w in zip(q, wpx[pc])])
    return out


def ink(sh, mask, width=3.0, pen='g_pen', taper=(0.8, 1.4), mode='ink', **kw):
    """Ink `mask`'s contour with strokes() (see there for the options). Returns the strokes."""
    ss = strokes(mask, width=width, **kw)
    for s in ss:
        pts = [(x, y, float(pressure_for(w, pen, sh.ppm0))) for x, y, w in s]
        sh.stroke(pts, pen=pen, taper=taper, mode=mode)
    return ss
