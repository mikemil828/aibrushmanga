"""Drawn vegetation: grass blades, grass along edges, tufts, and rice seedlings standing in water.

Tracing grass or seedlings from a reference gives fat blobs; an inker draws each blade as one tapered stroke.
Everything here works in source coordinates (reference px) and maps through `to_page` (identity by default),
so it can be called with `Frame.P`. `depth(y)` returns how near a point is: < 0 skips it (out of the drawn
zone), 0 is far and 1 is the front (write it with plain arithmetic so it also takes arrays); nearer blades are longer, heavier and denser.

Density matters more than anything: on the rice-field panel, 15k blades read as a black thicket and about 6.6k
read as grass. Check the stroke count and look at the sheet before going further.
"""
import numpy as np
from scipy import ndimage as nd

from . import geom


def _ident(x, y):
    return (x, y)


def blade(sh, root, angle, length, near, seed, to_page=None, bend=0.25, pen='g_pen', pressure=(0.16, 0.24),
          taper=(0.2, 1.0, 2.0)):
    """One blade from its root: curves as it rises, tapers to a point. angle in radians from vertical."""
    tp = to_page or _ident
    x, y = root
    tip = (x + np.sin(angle) * length, y - np.cos(angle) * length)
    mid = (x + np.sin(angle) * length * 0.5 + bend * length * np.sign(angle) * 0.3, y - np.cos(angle) * length * 0.55)
    sh.stroke([tp(x, y), tp(*mid), tp(*tip)], pen=pen, pressure=pressure[0] + pressure[1] * near,
              taper=(taper[0], taper[1] + taper[2] * near), seed=seed)


def edge_grass(sh, mask, depth, to_page=None, rng=None, every=(8.0, 3.5), count=(1, 1.5), length=(3.0, 16.0),
               jitter=0.8, lean_noise=0.35, seed=20000, blade_kw=None):
    """Blades along every edge of `mask` (a bank meeting water or a path), leaning out toward the open side.

    every  -- (a, b): one cluster every a - b * near px of edge.
    count  -- (a, b): a .. a + 1 + int(b * near) blades a cluster.
    length -- (a, b): blade length a + b * near, times a random 0.6 .. 1.2.
    Returns the number of blades.
    """
    rng = rng if rng is not None else np.random.default_rng(seed)
    k = 0
    f = nd.gaussian_filter(np.asarray(mask, np.float32), 1.0)
    for Pl in geom.outlines(f, 0.5, 20):
        Q = geom.resample(Pl, 1.0)[0]
        nrm = geom.normals(Q)
        acc = 0.0
        for q, nv in zip(Q, nrm):
            x, y = q
            d = depth(y)
            if d < 0:
                continue
            near = min(d, 1.0)
            acc += 1.0
            if acc < every[0] - every[1] * near:
                continue
            acc = 0.0
            lean = np.clip(np.arctan2(nv[0], -nv[1]) * 0.5, -0.9, 0.9)
            for _ in range(rng.integers(count[0], count[0] + 2 + int(count[1] * near))):
                ln = (length[0] + length[1] * near) * rng.uniform(0.6, 1.2)
                blade(sh, (x + rng.normal(0, jitter), y), lean + rng.normal(0, lean_noise), ln, near, seed + k,
                      to_page, **(blade_kw or {}))
                k += 1
    return k


def tufts(sh, mask, depth, to_page=None, rng=None, prob=(0.0012, 0.002), blades=(3, 2), length=(4.0, 14.0),
          jitter=1.2, spread=0.45, seed=20000, blade_kw=None):
    """Tufts scattered inside `mask`: each pixel starts a tuft with probability prob[0] + prob[1] * near;
    a tuft is blades[0] + int(blades[1] * near) blades fanned around vertical. Returns the number of blades."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    ys, xs = np.nonzero(mask)
    d = np.asarray(depth(ys), float)                 # depth must accept an array (plain arithmetic does)
    ok = d >= 0
    xs, ys, near = xs[ok], ys[ok], np.clip(d[ok], 0, 1)
    pick = rng.random(len(xs)) < prob[0] + prob[1] * near
    k = 0
    for x, y, n_ in zip(xs[pick], ys[pick], near[pick]):
        for _ in range(blades[0] + int(blades[1] * n_)):
            ln = (length[0] + length[1] * n_) * rng.uniform(0.5, 1.1)
            blade(sh, (x + rng.normal(0, jitter), y), rng.normal(0, spread), ln, n_, seed + k, to_page,
                  **(blade_kw or {}))
            k += 1
    return k


def seedlings(sh, blobs, depth, to_page=None, rng=None, seed=41, leaf_seed=900, reflection_seed=5000):
    """Rice seedlings (or any tuft standing in water) drawn from a mask of small blobs, one per plant.

    Each plant: 2-5 leaves fanning up from the base, as wide as its blob; plants taller than 8 px get two or
    three short broken lines below for the reflection. depth(base_y) in 0..1. Returns the number of strokes.
    """
    tp = to_page or _ident
    rng = rng if rng is not None else np.random.default_rng(seed)
    lab, n = nd.label(blobs)
    k = 0
    for i, sl in enumerate(nd.find_objects(lab), 1):
        ys, xs = np.nonzero(lab[sl] == i)
        ys = ys + sl[0].start; xs = xs + sl[1].start
        top, base_y = ys.min(), ys.max()
        h = base_y - top + 1
        if h < 3:
            continue
        bx = xs[ys >= base_y - max(1, h * 0.15)].mean()
        w = xs.max() - xs.min() + 1
        near = float(np.clip(depth(base_y), 0, 1))
        nleaf = 2 + (h > 10) + (h > 22) + (h > 40)
        spread = np.clip(0.6 * w / h, 0.25, 0.9)
        for j in range(nleaf):
            t = (j + 0.5) / nleaf * 2 - 1
            a = t * spread + rng.normal(0, 0.08)
            ln = h * rng.uniform(0.75, 1.05) * (1 - 0.25 * abs(t))
            tip = (bx + np.sin(a) * ln, base_y - np.cos(a) * ln)
            mid = (bx + np.sin(a * 0.6) * ln * 0.5, base_y - np.cos(a * 0.6) * ln * 0.5)
            pts = [tp(bx + rng.normal(0, 0.3), base_y), tp(*mid), tp(*tip)]
            sh.stroke(pts, pen='g_pen', pressure=0.25 + 0.4 * near, taper=(0.1, 1.2 + 1.5 * near), seed=leaf_seed + k)
            k += 1
        if h > 8:
            for j in range(2 + (h > 25)):
                a = (j - 1) * spread * 0.7
                ln = h * rng.uniform(0.35, 0.55)
                pts = [tp(bx + np.sin(a) * 2, base_y + 2), tp(bx + np.sin(a) * ln, base_y + np.cos(a) * ln)]
                sh.stroke(pts, pen='maru', pressure=0.35, taper=(0.3, 1.0), seed=reflection_seed + k)
                k += 1
    return k


def _outward(mask, Q, nrm):
    """Flip normals so they point out of `mask`."""
    H, W = mask.shape
    p = Q + nrm * 2.0
    xi = np.clip(p[:, 0].astype(int), 0, W - 1); yi = np.clip(p[:, 1].astype(int), 0, H - 1)
    inside = mask[yi, xi]
    return np.where(inside[:, None], -nrm, nrm)


def scallops(sh, mask, to_page=None, rng=None, step=(5.0, 9.0), bulge=0.35, keep=None, skip=0.12, pen='maru',
             pressure=0.3, min_len=20.0, seed=31000):
    """A clumpy edge: the outline of `mask` drawn as a row of small arcs bulging outward, the way an inker draws
    the edge of moss, a bush or a cloud instead of one smooth line. Each arc spans `step` px (random in range)
    and bulges `bulge` x its span; `keep(points) -> bool` picks which stretches get arcs; `skip` leaves a few out
    so the edge breathes. Coordinates are the mask's; `to_page` maps them. Returns the number of arcs."""
    tp = to_page or _ident
    rng = rng if rng is not None else np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    f = nd.gaussian_filter(m.astype(np.float32), 1.0)
    k = 0
    for Pl in geom.outlines(f, 0.5, min_len):
        Q = geom.resample(Pl, 1.0)[0]
        if len(Q) < 4:
            continue
        nrm = _outward(m, Q, geom.normals(Q))
        ok = keep(Q) if keep is not None else np.ones(len(Q), bool)
        i = 0
        while i < len(Q) - 2:
            span = int(rng.uniform(*step))
            j = min(i + span, len(Q) - 1)
            if ok[i] and ok[j] and rng.random() > skip:
                a, b = Q[i], Q[j]
                mid = Q[(i + j) // 2] + nrm[(i + j) // 2] * bulge * np.hypot(*(b - a)) * rng.uniform(0.7, 1.2)
                sh.stroke([tp(*a), tp(*mid), tp(*b)], pen=pen, pressure=pressure * rng.uniform(0.8, 1.15),
                          taper=(0.3, 0.3), seed=seed + k)
                k += 1
            i = j
    return k


def moss(sh, mask, to_page=None, rng=None, edge=None, falloff=25.0, density=(0.0003, 0.004), size=(1.5, 3.2),
         pen='maru', pressure=0.22, seed=32000):
    """Moss texture over `mask`: small clumps of bumps (little arcs, convex up), sparse in the middle of a patch
    and denser toward `edge` (a mask: the shade it turns into; default the patch's own outline), so the marks
    model the form the way stippling does. density = (base, extra at the edge) per px. Returns the stroke count."""
    tp = to_page or _ident
    rng = rng if rng is not None else np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    d = nd.distance_transform_edt(~edge) if edge is not None else nd.distance_transform_edt(m)
    ys, xs = np.nonzero(m)
    p = density[0] + density[1] * np.clip(1 - d[ys, xs] / falloff, 0, 1)
    pick = rng.random(len(xs)) < p
    k = 0
    for x, y in zip(xs[pick], ys[pick]):
        for _ in range(rng.integers(2, 5)):
            r = rng.uniform(*size)
            cx, cy = x + rng.normal(0, r * 1.2), y + rng.normal(0, r * 0.6)
            sh.stroke([tp(cx - r, cy + r * 0.2), tp(cx, cy - r * 0.55), tp(cx + r, cy + r * 0.2)], pen=pen,
                      pressure=pressure * rng.uniform(0.8, 1.2), taper=(0.3, 0.3), seed=seed + k)
            k += 1
    return k


def clump_edge(mask, rng=None, step=(5.0, 9.0), radius=(2.5, 5.0), out=1.5, keep=None, seed=33000):
    """`mask` with a clumpy edge: a disc on every few px of its outline, pushed a little outward, so the edge
    becomes a row of bumps (moss, foliage, a bush). Lay the tone with the result and ink its outline (or use
    `scallops` on it). keep(points) -> bool picks the stretches that get bumps. Returns the new mask."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    H, W = m.shape
    out_m = m.copy()
    f = nd.gaussian_filter(m.astype(np.float32), 1.0)
    yy, xx = np.ogrid[:H, :W]
    for Pl in geom.outlines(f, 0.5, 20.0):
        Q = geom.resample(Pl, 1.0)[0]
        if len(Q) < 4:
            continue
        nrm = _outward(m, Q, geom.normals(Q))
        ok = keep(Q) if keep is not None else np.ones(len(Q), bool)
        i = 0
        while i < len(Q):
            if ok[i]:
                r = rng.uniform(*radius)
                cx, cy = Q[i] + nrm[i] * (out + rng.uniform(-0.5, 0.8) * r * 0.4)
                x0, x1 = int(max(cx - r - 1, 0)), int(min(cx + r + 2, W))
                y0, y1 = int(max(cy - r - 1, 0)), int(min(cy + r + 2, H))
                if x1 > x0 and y1 > y0:
                    out_m[y0:y1, x0:x1] |= (xx[:, x0:x1] - cx) ** 2 + (yy[y0:y1] - cy) ** 2 <= r * r
            i += int(rng.uniform(*step))
    return out_m


# ------------------------------------------------------------------ canopy and rock
class _Ident:
    """Stand-in for a Frame when the caller draws in page px: points and masks pass through."""
    lpi = 60.0
    P = staticmethod(lambda x, y: (x, y))
    s = 1.0
    upm = staticmethod(lambda m, soft=0.0: (nd.gaussian_filter(np.asarray(m, np.float32), soft) > 0.5) if soft > 0
                       else m)
    cov = staticmethod(lambda m, soft=0.8: np.clip((nd.gaussian_filter(np.asarray(m, np.float32), max(soft, 0.3))
                                                    - 0.5) * max(soft, 0.3) * 2.5 + 0.5, 0.0, 1.0))


def _tone(sh, mask, level, lpi, **kw):
    from .tone import tone
    tone(sh, mask, level=level, lpi=lpi, **kw)


def _smooth(m, s=1.2):
    return nd.gaussian_filter(np.asarray(m, np.float32), s) > 0.5


def poly_mask(pts, shape):
    """A boolean mask (shape = (H, W)) of the polygon through `pts` [(x, y), ...], for passing to `rock`."""
    from PIL import Image, ImageDraw
    im = Image.new('L', (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(im) > 0


def canopy(sh, lum, mask, fr=None, rng=None, levels=(0.34, 0.5, 0.66, 0.8), tones=(0.58, 0.42, 0.27, 0.12, 0.0),
           blur=3.0, depth=None, min_area=60, leaf_area=(40, 900), leaf_depth=0.6, leaves=True, fade=None,
           seed=34000):
    """Foliage drawn as leaf clumps, not as a tone map. Reads the reference's lightness `lum` (reference px,
    0..1) inside `mask` and builds the way an inker does it:

    * flat tone steps by value (`levels` split `lum` blurred by `blur` px; `tones` is the dot-tone level of
      each of the len(levels) + 1 classes, darkest first; 0 is paper), so the light clumps stand clear of the
      shade;
    * every lit clump gets a clumpy edge (`clump_edge`) and a row of leaf arcs along its lower and outer sides
      (light comes from above), lighter and finer with depth, so the foliage reads as leaves;
    * small bright blobs in the brightest class become single drawn leaves: pointed, along the blob's long axis,
      with an outline and a midrib, only where `depth(y) >= leaf_depth` (near enough to see single leaves).

    `fr` is a Frame (reference px -> page); without it everything is in page px. `depth(y)` is 0 far to 1 near
    (plain arithmetic, so it takes arrays); default 1 everywhere. Returns a dict: counts of 'clumps', 'arcs',
    'leaves', and 'classes' (the class map, reference size, 0 = outside the mask).

    `fade` (an array the size of `lum`, 0..1) multiplies every tone level, for haze or a glow the canopy should
    thin out toward (1 keeps the level, 0 turns it to paper).
    """
    fr = fr or _Ident
    rng = rng if rng is not None else np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    H, W = m.shape
    yy = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    dep = np.clip(np.asarray(depth(yy), np.float32), 0, 1) if depth is not None else np.ones((H, W), np.float32)
    L = nd.gaussian_filter(np.asarray(lum, np.float32), blur)
    lpi = getattr(fr, 'lpi', 60.0)
    fd = None if fade is None else np.clip(np.asarray(fade, np.float32), 0, 1)

    def lvl(t):
        if fd is None:
            return t
        a = (t * fd).astype(np.float32)
        return fr.up(a) if hasattr(fr, 'up') else a
    cls = np.where(m, np.digitize(L, levels), -1) + 1                 # 0 outside; 1..n+1 darkest..lightest
    out = dict(clumps=0, arcs=0, leaves=0, classes=cls.astype(np.uint8))
    # the base shade, then each lighter class over it
    sh.fill(fr.upm(m), mode='white')
    if tones[0] > 0.02:
        _tone(sh, fr.upm(m), lvl(tones[0]), lpi)
    regions = []
    for k in range(1, len(levels) + 1):
        reg = nd.binary_opening(m & (L >= levels[k - 1]), iterations=1)
        lab, n = nd.label(reg)
        if n == 0:
            regions.append(reg)
            continue
        area = nd.sum(reg, lab, np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = area >= min_area
        reg = _smooth(keep[lab], 1.5)
        reg = clump_edge(reg, rng, radius=(2.5, 5.0)) & m
        sh.fill(fr.upm(reg), mode='white')
        if tones[k] > 0.02:
            _tone(sh, fr.upm(reg), lvl(tones[k]), lpi)
        regions.append(reg)
        out['clumps'] += int(keep.sum())
    # leaf arcs on the clump edges: stronger on the middle classes, only on the lower and outer sides
    for k, reg in enumerate(regions, 1):
        if not reg.any():
            continue
        lab, n = nd.label(reg)
        area = nd.sum(reg, lab, np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = area >= 2 * min_area
        if not keep.any():
            continue
        yc = nd.center_of_mass(reg, lab, np.arange(1, n + 1))
        dmean = float(np.mean([dep[int(min(c[0], H - 1)), int(min(c[1], W - 1))] for c in yc])) if yc else 1.0
        fine = 0.6 + 0.4 * dmean
        out['arcs'] += scallops(sh, keep[lab], fr.P, rng, step=(4 / fine ** 0.5, 8 / fine ** 0.5), bulge=0.42,
                                skip=0.25, pressure=0.34 * (0.6 + 0.4 * dmean) * (1.0 if k < len(levels) else 0.8),
                                seed=seed + 100 * k, keep=lambda Q: geom.normals(Q)[:, 1] > -0.4)
    # single leaves from small bright blobs, near enough only
    if leaves and regions:
        bright = regions[-1] & (dep >= leaf_depth)
        lab, n = nd.label(bright)
        for i, sl in enumerate(nd.find_objects(lab), 1):
            ys, xs = np.nonzero(lab[sl] == i)
            if not (leaf_area[0] <= len(xs) <= leaf_area[1]):
                continue
            ys = ys + sl[0].start; xs = xs + sl[1].start
            cx, cy = xs.mean(), ys.mean()
            ev, evec = np.linalg.eigh(np.cov(np.vstack([xs, ys])) + np.eye(2) * 1e-3)
            ax = evec[:, 1]
            ln = 1.8 * np.sqrt(len(xs)) * rng.uniform(0.9, 1.1)
            uu = np.linspace(0, 1, 10)
            cen = np.array([cx, cy]) + ax[None] * (uu[:, None] - 0.5) * ln
            hw = ln * 0.21 * np.sin(np.pi * uu) ** 0.8
            nrm = np.array([-ax[1], ax[0]])
            poly = np.vstack([cen + nrm * hw[:, None], (cen - nrm * hw[:, None])[::-1]])
            pp = [fr.P(*p) for p in poly]
            sh.fill(pp, mode='white')
            sh.stroke(pp + pp[:1], pen='maru', pressure=0.3, taper=(0, 0), seed=seed + 5000 + i)
            if ln > 14:
                sh.stroke([fr.P(*p) for p in cen[1:8]], pen='maru', pressure=0.14, taper=(0.3, 0.8),
                          seed=seed + 6000 + i)
            out['leaves'] += 1
    return out


def rock(sh, mask, fr=None, rng=None, light=(-0.6, -0.8), planes=4, tones=(0.12, 0.82), rough=0.35, cracks=4,
         ground_shadow=0.6, sunlit=None, outline_keep=None, facets=0, seed=35000):
    """A rock built from planes, not a tone blob. `mask` is the rock's outline filled (reference px; see
    `poly_mask`), `light` the direction the light comes from, as (x, y) with y negative meaning from above.

    * Form: a height field from the distance to the edge, roughened with low-frequency noise (`rough`), gives
      a surface normal everywhere; its lighting is cut into `planes` flat steps (tone `tones[0]` on the lit
      side to `tones[1]` in shade), so the rock turns in a few faceted planes like a drawn boulder.
    * Plane borders get a thin broken line, so no two planes meet in a bare cut.
    * The outline is heavy (G-pen) on the side away from the light and thin and broken (maru) on the lit side.
    * `cracks` fissures wander in from the shade side; `ground_shadow` (0..1) lays a soft tone on the ground
      under the lower edge on the side away from the light.
    * `sunlit` (an optional mask inside the rock, e.g. a band of sun read from the reference) stays paper with
      only a thin outline.
    * `facets` > 0 cuts the rock into that many flat facets (try 8 to 14 for a boulder), each lit as one plane,
      instead of shading the rounded form.
    * `outline_keep(points) -> bool array` picks which stretches of the outline get inked (an edge hidden under
      moss or in plants gets none).
    Returns a dict: 'planes' (class map, reference size) and counts of 'cracks' and 'border_lines'.
    """
    fr = fr or _Ident
    rng = rng if rng is not None else np.random.default_rng(seed)
    m = np.asarray(mask, bool)
    H, W = m.shape
    lpi = getattr(fr, 'lpi', 60.0)
    lit_in = np.asarray(sunlit, bool) & m if sunlit is not None else np.zeros_like(m)
    dt = nd.distance_transform_edt(m)
    size = max(dt.max() * 2, 1.0)
    h = nd.gaussian_filter(np.sqrt(nd.gaussian_filter(dt, 2.0) / max(dt.max(), 1e-3)), 2.5)
    noise = nd.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), max(size / 7, 2.0))
    noise /= max(np.abs(noise).max(), 1e-6)
    h = h + rough * 0.35 * noise
    gy, gx = np.gradient(nd.gaussian_filter(h, 2.5))
    k = max(dt.max(), 1.0) * 1.4
    n = np.dstack([-gx * k, -gy * k, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    lx, ly = light
    lv = np.array([lx, ly, 0.9], np.float32); lv /= np.linalg.norm(lv)
    lam = np.clip((n * lv).sum(2), -1, 1)
    lam = nd.gaussian_filter(lam, 3.0)
    if facets:
        # cut the rock into flat facets (Voronoi cells round random seeds): each facet takes the mean normal
        # of the rounded form under it, tilted a little at random, so its lighting is one value with straight
        # borders, the way a drawn boulder is a few planes rather than a pillow
        ys_, xs_ = np.nonzero(m & (dt > 2))
        if len(xs_) > facets:
            pick = rng.choice(len(xs_), facets, replace=False)
            sx, sy = xs_[pick].astype(np.float32), ys_[pick].astype(np.float32)
            yy_, xx_ = np.nonzero(m)
            d2 = (xx_[:, None] - sx[None]) ** 2 + (yy_[:, None] - sy[None]) ** 2
            cell = np.full((H, W), -1, int)
            cell[yy_, xx_] = np.argmin(d2, 1)
            for c in range(facets):
                sel = cell == c
                if not sel.any():
                    continue
                nn = n[sel].mean(0) + rng.normal(0, 0.18, 3) * np.array([1, 1, 0.3])
                nn /= max(np.linalg.norm(nn), 1e-6)
                lam[sel] = float(nn @ lv)
    inner = m & (dt > 1)
    lo, hi = np.percentile(lam[inner], [4, 96]) if inner.any() else (-1, 1)
    t = np.clip((lam - lo) / max(hi - lo, 1e-3), 0, 0.999)
    step = np.where(m, np.floor(t * planes).astype(int), -1)           # 0 = darkest plane
    out = dict(planes=np.where(m, step + 1, 0).astype(np.uint8), cracks=0, border_lines=0)
    # tone: the planes, with a thin grey ring of the next plane's tone avoided: flat steps only
    sh.fill(fr.upm(m), mode='white')
    for p in range(planes):
        reg = m & (step == p) & ~lit_in
        reg = _smooth(reg, 1.0) & m & ~lit_in
        lvl = tones[1] + (tones[0] - tones[1]) * (p / max(planes - 1, 1))
        if reg.any() and lvl > 0.02:
            _tone(sh, fr.upm(reg), lvl, lpi)
    # plane borders: thin broken line along every step edge, so planes never meet bare
    for p in range(1, planes):
        # on dark planes an ink line is lost in the tone: the border is a thin white ridge instead, the way an
        # inker scratches the lit edge of a dark rock
        dark_side = tones[1] + (tones[0] - tones[1]) * ((p - 1) / max(planes - 1, 1))
        bmode, bpr = ('white', 0.22) if dark_side > 0.7 else ('ink', 0.24)
        reg = _smooth(m & (step >= p), 1.5) & m
        for Pl in geom.outlines(nd.gaussian_filter(reg.astype(np.float32), 1.0), 0.5, 18.0):
            Q = geom.resample(Pl, 1.0)[0]
            inside = m[np.clip(Q[:, 1].astype(int), 0, H - 1), np.clip(Q[:, 0].astype(int), 0, W - 1)] & \
                (dt[np.clip(Q[:, 1].astype(int), 0, H - 1), np.clip(Q[:, 0].astype(int), 0, W - 1)] > 4)
            i = 0
            while i < len(Q) - 3:
                j = min(i + int(rng.uniform(14, 30)), len(Q) - 1)
                if inside[i:j + 1].mean() > 0.8 and rng.random() > 0.15:
                    sh.stroke([fr.P(*q) for q in Q[i:j + 1:3]], pen='maru', pressure=bpr * rng.uniform(0.8, 1.2),
                              taper=(0.4, 0.6), mode=bmode, seed=seed + 300 + out['border_lines'])
                    out['border_lines'] += 1
                i = j + 1
    # outline: heavy away from the light, thin and broken toward it
    f = nd.gaussian_filter(m.astype(np.float32), 1.2)
    ldir = np.array([lx, ly], np.float32); ldir /= np.linalg.norm(ldir)
    for Pl in geom.outlines(f, 0.5, 20.0):
        Q = geom.resample(Pl, 1.0)[0]
        if len(Q) < 6:
            continue
        nrm = _outward(m, Q, geom.normals(Q))
        away = -(nrm @ ldir)                                         # > 0 on the shade side
        okq = outline_keep(Q) if outline_keep is not None else np.ones(len(Q), bool)
        i = 0
        while i < len(Q) - 2:
            j = min(i + int(rng.uniform(22, 40)), len(Q) - 1)
            a = float(away[i:j + 1].mean())
            if okq[i:j + 1].mean() < 0.5:
                i = j; continue
            if a > 0.0:
                pen, pr = 'g_pen', 0.45 + 0.4 * min(a, 1.0)
            elif rng.random() > 0.15:
                pen, pr = 'maru', 0.3
            else:
                i = j; continue
            sh.stroke([fr.P(*q) for q in Q[i:j + 1:2]], pen=pen, pressure=pr * rng.uniform(0.9, 1.1),
                      taper=(0.4, 0.5), seed=seed + 600 + i)
            i = j
    # sunlit band: only a thin outline
    if lit_in.any():
        for Pl in geom.outlines(nd.gaussian_filter(lit_in.astype(np.float32), 1.0), 0.5, 12.0):
            Q = geom.resample(Pl, 1.0)[0]
            sh.stroke([fr.P(*q) for q in Q[::2]], pen='maru', pressure=0.16, taper=(0.4, 0.4), seed=seed + 900)
    # cracks wander in from the shade side
    ys, xs = np.nonzero(m & (dt > 1.5) & (dt < 4) & (step <= 1))
    if len(xs):
        for c in range(cracks):
            q = rng.integers(len(xs))
            x, y = float(xs[q]), float(ys[q])
            ang = np.arctan2(*(np.array(nd.center_of_mass(m))[::-1] - (x, y))[::-1]) + rng.normal(0, 0.5)
            pts = [(x, y)]
            for _ in range(int(rng.uniform(5, 9))):
                ang += rng.normal(0, 0.45)
                x += np.cos(ang) * size * 0.045; y += np.sin(ang) * size * 0.045
                if not (0 <= int(x) < W and 0 <= int(y) < H) or dt[int(y), int(x)] < 3:
                    break
                pts.append((x, y))
            if len(pts) >= 3:
                sh.stroke([fr.P(*p) for p in pts], pen='maru', pressure=0.32, taper=(0.1, 1.0), seed=seed + 1200 + c)
                out['cracks'] += 1
    # ground shadow on the side away from the light, below the rock
    if ground_shadow > 0:
        off = int(max(size * 0.12, 3))
        dx, dy = int(-ldir[0] * off), int(abs(ldir[1]) * off * 0.5 + 1)
        sm = np.roll(np.roll(m, dy, 0), dx, 1)
        sm &= ~m
        if sm.any():
            _tone(sh, fr.upm(sm), float(np.clip(0.55 + 0.35 * ground_shadow, 0, 0.95)), lpi, soft_mm=0.8)
    return out
