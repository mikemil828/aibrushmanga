"""Hair as flow: a dark hair mass drawn the way a manga inker draws it, not traced as a texture.

Measured on the hair and head-angle reference sheets (manga/references/): the hair is a dark stippled tone, darker
toward the underside and the back, solid black only in the deepest places; thin strand lines run inside it along
the flow; the light is a band of short white slivers, each tapered at both ends and lying along the strands; the
outline and the fringe tips are lines.

    from manga import hair
    ang = hair.flow(lum, mask)                         # strand direction everywhere in the mask (radians)
    hair.draw(sh, lum, mask, fr=FR)                    # tone by value, strands, highlights

Everything takes reference-sized arrays (`lum` 0..1, `mask` bool) and maps through `fr` (a Frame); without one
it works in page px. `flow` can also be built without a reference: `radial_flow(mask, crown)` makes strands fall
from a crown point, for a character drawn from construction.
"""
import numpy as np
from scipy import ndimage as nd

from . import geom
from .nature import _Ident, _tone, _smooth


def flow(lum, mask, sigma=5.0, fill=25.0):
    """The strand direction (radians, mod pi) inside `mask`, read from the reference's own lines and highlights
    with a structure tensor. Where the reference has no texture the direction is spread in from around it
    (`fill` px of smoothing on the doubled-angle vectors)."""
    g = nd.gaussian_filter(np.asarray(lum, np.float32), 1.0)
    gy, gx = np.gradient(g)
    jxx = nd.gaussian_filter(gx * gx, sigma); jyy = nd.gaussian_filter(gy * gy, sigma)
    jxy = nd.gaussian_filter(gx * gy, sigma)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2           # along the edges
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    m = np.asarray(mask, bool)
    w = coh * m
    c = nd.gaussian_filter(np.cos(2 * ang) * w, fill); s = nd.gaussian_filter(np.sin(2 * ang) * w, fill)
    wf = nd.gaussian_filter(w, fill) + 1e-6
    a_fill = 0.5 * np.arctan2(s / wf, c / wf)
    t = np.clip(coh * 3, 0, 1)
    c2 = t * np.cos(2 * ang) + (1 - t) * np.cos(2 * a_fill); s2 = t * np.sin(2 * ang) + (1 - t) * np.sin(2 * a_fill)
    return (0.5 * np.arctan2(s2, c2)).astype(np.float32)


def _smooth_angle(ang, sigma):
    """An axial angle field (mod pi) smoothed by `sigma` px, through the doubled-angle vectors."""
    c = nd.gaussian_filter(np.cos(2 * ang), sigma); s = nd.gaussian_filter(np.sin(2 * ang), sigma)
    return (0.5 * np.arctan2(s, c)).astype(np.float32)


def radial_flow(mask, crown):
    """Strands falling from a crown point (x, y): the direction everywhere is away from the crown."""
    H, W = np.asarray(mask).shape
    yy, xx = np.mgrid[:H, :W]
    return np.arctan2(yy - crown[1], xx - crown[0]).astype(np.float32)


def _streamline(ang, inside, x, y, step, max_len, max_turn):
    H, W = inside.shape
    pts = [(x, y)]
    d = np.array([np.cos(ang[int(y), int(x)]), np.sin(ang[int(y), int(x)])])
    for direction in (1, -1):
        px, py = x, y
        dv = d * direction
        run = []
        travelled = 0.0
        while travelled < max_len / 2:
            xi, yi = int(px), int(py)
            if not (0 <= xi < W and 0 <= yi < H) or not inside[yi, xi]:
                break
            a = ang[yi, xi]
            nv = np.array([np.cos(a), np.sin(a)])
            if nv @ dv < 0:
                nv = -nv
            if nv @ dv < np.cos(max_turn):
                break
            dv = nv
            px, py = px + dv[0] * step, py + dv[1] * step
            run.append((px, py))
            travelled += step
        if direction == 1:
            pts = pts + run
        else:
            pts = run[::-1] + pts
    return np.asarray(pts)


def strands(sh, mask, ang, fr=None, rng=None, spacing=10.0, length=(30.0, 140.0), pressure=0.2, pen='maru',
            keep=None, mode='ink', step=2.0, max_turn=0.5, seed=36000):
    """Strand lines along the flow `ang` inside `mask`: one tapered stroke per streamline, seeded on a jittered
    grid `spacing` px apart, `length` px long (random in range), stopping at the mask's edge or a sharp turn.
    `keep` (a bool mask) limits where strands may start. mode='white' draws them as scratched light strands.
    Returns the stroke count."""
    fr = fr or _Ident
    rng = rng if rng is not None else np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    inside = nd.binary_erosion(m, iterations=2)
    start = inside if keep is None else inside & np.asarray(keep, bool)
    H, W = m.shape
    n = 0
    for gy in np.arange(spacing / 2, H, spacing):
        for gx in np.arange(spacing / 2, W, spacing):
            x = gx + rng.uniform(-0.45, 0.45) * spacing; y = gy + rng.uniform(-0.45, 0.45) * spacing
            if not (0 <= int(x) < W and 0 <= int(y) < H) or not start[int(y), int(x)]:
                continue
            P = _streamline(ang, inside, x, y, step, rng.uniform(*length), max_turn)
            if len(P) < 4 or geom.arclen(P)[-1] < length[0] * 0.5:
                continue
            Q = P[::2] if len(P) > 8 else P
            sh.stroke([fr.P(*q) for q in Q], pen=pen, pressure=pressure * rng.uniform(0.75, 1.2),
                      taper=(1.0, 1.4), mode=mode, seed=seed + n)
            n += 1
    return n


def highlights(sh, lum, mask, ang, fr=None, rng=None, light=0.62, min_px=4, max_px=900, stretch=1.15,
               width=(0.5, 1.6), seed=37000):
    """The hair's light as drawn slivers: each bright blob inside `mask` in the reference (lightness above
    `light`) becomes one white stroke along the strand direction through it, tapered at both ends, a little
    longer than the blob (`stretch`). Tracing the blobs gives ragged spots; an inker scratches slivers.
    Returns the stroke count."""
    fr = fr or _Ident
    rng = rng if rng is not None else np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    br = nd.gaussian_filter(np.asarray(lum, np.float32), 0.8) > light
    br &= nd.binary_erosion(m, iterations=1)
    lab, nlab = nd.label(br)
    n = 0
    for i, sl in enumerate(nd.find_objects(lab), 1):
        ys, xs = np.nonzero(lab[sl] == i)
        if not (min_px <= len(xs) <= max_px):
            continue
        ys = ys + sl[0].start; xs = xs + sl[1].start
        cx, cy = xs.mean(), ys.mean()
        a = ang[int(cy), int(cx)]
        u = np.array([np.cos(a), np.sin(a)])
        proj = (xs - cx) * u[0] + (ys - cy) * u[1]
        perp = -(xs - cx) * u[1] + (ys - cy) * u[0]
        ln = (proj.max() - proj.min() + 2) * stretch
        wd = max(perp.max() - perp.min() + 1, 1.0)
        if ln < 4:
            continue
        mid = proj.min() + (proj.max() - proj.min()) / 2
        c = np.array([cx, cy]) + u * mid
        pts = [c - u * ln / 2, c - u * ln / 6, c + u * ln / 6, c + u * ln / 2]
        s_ = getattr(fr, 's', 1.0)
        w_mm = float(np.clip(wd * s_ / sh.ppm0, *width))
        pr = float(np.clip(w_mm / 1.6, 0.2, 1.0))
        tp = ln * 0.4 * s_ / sh.ppm0
        sh.stroke([fr.P(*p) for p in pts], pen='g_pen', pressure=pr, taper=(tp, tp), mode='white', seed=seed + n)
        n += 1
    return n


def draw(sh, lum, mask, fr=None, rng=None, levels=(0.18, 0.32, 0.5), tones=(0.92, 0.78, 0.62, 0.48), black=0.1,
         kind='noise', strand_spacing=9.0, strand_pressure=0.2, light=0.62, black_strands=0.07, outline=0.9, seed=38000):
    """A whole hair mass: tone by the reference's value in a few flat steps (`levels` split `lum` blurred 3 px;
    `tones` darkest first; `kind` 'noise' matches the stipple of the reference sheets), solid black only where
    the reference is black (below `black`), strand lines along the flow, thin white strands scratched into the
    solid black (`black_strands` pressure, 0 for none) so a black mass still reads as hair, then the light as
    white slivers. `outline` (a pen weight, 0 for none) inks the mass's edge as one smooth line, as the
    references do: a dot screen cut at the edge reads as a jagged outline.
    Returns a dict with counts and the flow field."""
    fr = fr or _Ident
    rng = rng if rng is not None else np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    L = np.asarray(lum, np.float32)
    Lb = nd.gaussian_filter(L, 3.0)
    lpi = getattr(fr, 'lpi', 60.0)
    ang = flow(L, m)
    sh.fill(fr.cov(m), mode='white')
    cls = np.digitize(Lb, levels)
    for k, t in enumerate(tones):
        reg = _smooth(m & (cls == k), 1.2) & m
        if reg.any() and t > 0.02:
            _tone(sh, fr.upm(reg, soft=1.0), t, lpi, kind=kind)
    blk = _smooth(m & (nd.gaussian_filter(L, 1.5) < black), 1.0) & m
    if blk.any():
        sh.fill(fr.cov(blk))
    ns = strands(sh, m, ang, fr, rng, spacing=strand_spacing, pressure=strand_pressure, seed=seed + 1)
    if black_strands > 0 and blk.sum() > 400:
        # few and calm: in the black the flow has no texture to read, so only gentle turns are followed
        ns += strands(sh, blk, _smooth_angle(ang, 8.0), fr, rng,
                      spacing=strand_spacing * 2.6, length=(40.0, 150.0), pressure=black_strands, mode='white',
                      max_turn=0.25, seed=seed + 3000)
    nh = highlights(sh, L, m, ang, fr, rng, light=light, seed=seed + 5000)
    if outline > 0:
        from .trace import ink_line_art
        sm = _smooth(m, 0.7) & m                       # light smoothing: open slits in a fringe stay open
        # the references edge a hair mass with a dark rim inside its outline; it also closes the slit of paper
        # a cut dot screen leaves between the tone and the line
        sh.fill(fr.cov(sm & ~nd.binary_erosion(sm, iterations=2), soft=0.6))
        edge = fr.upm(sm, soft=1.0)
        edge = edge & ~nd.binary_erosion(edge, iterations=max(2, int(round(1.6 * getattr(fr, 's', 1.0)))))
        ink_line_art(sh, edge, pens=('g_pen', 'g_pen'), weight=outline, min_px=1.2, even=0.8, smooth_px=3.0,
                     min_len_px=12, seed=seed + 9000)
    return dict(strands=ns, highlights=nh, flow=ang)
