"""Round 4: the background parts redrawn from the Krea 2 references Michael's ComfyUI made for them
(project files manga/samurai-duel/references/: pagoda_101, crown_00001, katana_00002, lantern_00001).

What each reference showed, and what is taken from it (all positions below are read by hand off ref.png):
  * Pagoda: a roof is a band of tile rows (white rolls with black gaps, running down the slope), its eave a row
    of round tile ends hanging over the black under the eaves. The screened reference has both, too small for
    the value to keep: here the tile rows are ruled between each band's ridge-side and eave curves, and the tile
    ends are stamped along the eave as small paper discs with a thin ring.
  * Blossom crown: hundreds of tiny five-petal flowers, read as a light mass whose clusters end in flower
    silhouettes against black. Here small paper flower shapes are packed over the crown's shaded clumps and
    over the black right at the crown's edge, so the gaps between them make the clusters (no outlines).
  * Clash: the spark is white spikes cut out of the dark around a paper core, not black lines.
  * Lantern: the lit window is a white pane in a thick double frame with a lattice, and the stone round it is
    lit by it (lighter), with clean block edges.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from manga import geom
from geo import *

# ---- pagoda roofs: (ridge-side curve, eave curve, tile slant along the band in ref px, tile step, disc step, r)
ROOFS = {
    'right': dict(top=[(900, 326), (940, 311), (970, 296), (1000, 276), (1040, 240), (1090, 220), (1128, 206)],
                  eave=[(900, 338), (940, 322), (965, 309), (990, 294), (1040, 266), (1090, 245), (1128, 230)],
                  slant=-4.0, step=4.6, disc=0, r=0),     # its tile ends are already in the value
    'left_up': dict(top=[(0, 595), (50, 605), (90, 617), (130, 628), (152, 631)],
                    eave=[(0, 612), (50, 623), (100, 635), (140, 641), (160, 638)],
                    slant=12.0, step=4.6, disc=6.5, r=1.6),
    'left_lo': dict(top=[(0, 688), (50, 698), (100, 708), (150, 718), (180, 722)],
                    eave=[(0, 712), (50, 720), (100, 728), (150, 733), (185, 728)],
                    slant=12.0, step=4.6, disc=6.5, r=1.6),
}


def _arc(Q):
    Q = geom.catmull(np.array(Q, float), 8)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    return Q, d


def _at(Q, d, s):
    return np.column_stack([np.interp(s, d, Q[:, 0]), np.interp(s, d, Q[:, 1])])


def roof_band(name):
    """The tiled band's mask at panel scale."""
    R = ROOFS[name]
    T, _ = _arc(R['top']); E, _ = _arc(R['eave'])
    im = Image.new('L', (PW, PH), 0)
    ImageDraw.Draw(im).polygon([(x * S, y * S) for x, y in np.vstack([T, E[::-1]])], fill=1)
    return np.asarray(im, bool)


def roof_tiles(name):
    """The tile-row lines (ref px polylines): from the ridge-side curve to the eave at the same fraction of the
    length, shifted along by the slant."""
    R = ROOFS[name]
    T, dt = _arc(R['top']); E, de = _arc(R['eave'])
    n = int(de[-1] / R['step'])
    out = []
    for i in range(1, n):
        f = i / n
        a = _at(T, dt, np.clip(f * dt[-1] - R['slant'], 0, dt[-1]))[0]
        b = _at(E, de, f * de[-1])[0]
        out.append(np.array([a, b]))
    return out


def roof_discs(name):
    """Tile ends: centres (ref px) just below the eave, one every disc step."""
    R = ROOFS[name]
    if not R['disc']:
        return np.zeros((0, 2)), 0
    E, de = _arc(R['eave'])
    s = np.arange(R['disc'] * 0.6, de[-1] - R['disc'] * 0.3, R['disc'])
    P = _at(E, de, s)
    Tn = np.gradient(P, axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-9
    N = np.column_stack([-Tn[:, 1], Tn[:, 0]])
    N *= np.sign(N[:, 1:2] + 1e-9)               # pointing down
    return P + N * R['r'] * 1.1, R['r']


# ---- blossom crown: small paper flowers packed over the shaded clumps and the black at the crown's edge
def flower_centres(zone, d, seed=3):
    """Dart throwing on zone (panel px) with min distance d (panel px)."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(zone)
    if not len(xs):
        return np.zeros((0, 2))
    order = rng.permutation(len(xs))
    cell = d / np.sqrt(2)
    grid = {}
    out = []
    for k in order:
        x, y = xs[k] + rng.random(), ys[k] + rng.random()
        gx, gy = int(x / cell), int(y / cell)
        ok = True
        for i in range(gx - 2, gx + 3):
            for j in range(gy - 2, gy + 3):
                q = grid.get((i, j))
                if q is not None and (q[0] - x) ** 2 + (q[1] - y) ** 2 < d * d:
                    ok = False; break
            if not ok:
                break
        if ok:
            grid[(gx, gy)] = (x, y); out.append((x, y))
    return np.array(out)


def flower_mask(C, r, seed=4):
    """Five-petal flower silhouettes (panel px), each a small rotated cluster of petal discs round a centre."""
    rng = np.random.default_rng(seed)
    im = Image.new('L', (PW, PH), 0); dr = ImageDraw.Draw(im)
    for x, y in C:
        rr = r * rng.uniform(0.8, 1.15); a0 = rng.uniform(0, 2 * np.pi)
        pr = rr * 0.48
        for k in range(5):
            a = a0 + k * 2 * np.pi / 5
            px, py = x + np.cos(a) * rr * 0.55, y + np.sin(a) * rr * 0.55
            dr.ellipse([px - pr, py - pr, px + pr, py + pr], fill=1)
        dr.ellipse([x - pr * 0.8, y - pr * 0.8, x + pr * 0.8, y + pr * 0.8], fill=1)
    return np.asarray(im, bool)


# ---- the spark: white spikes round a paper core (ref px)
def spark_spikes(c, seed=11, n=30, long_n=7):
    rng = np.random.default_rng(seed)
    out = []
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    for i, a in enumerate(ang):
        L = rng.uniform(55, 85) if i % (n // long_n) == 0 else rng.uniform(16, 45)
        w = rng.uniform(1.6, 3.2) * (1.3 if L > 50 else 1.0)
        r0 = 6.0
        d = np.array([np.cos(a), np.sin(a)]); nn = np.array([-d[1], d[0]])
        out.append(np.array([c + d * r0 + nn * w, c + d * L, c + d * r0 - nn * w]))
    return out


# ---- the lantern: window quads (ref px: tl, tr, br, bl) read at 6x, lattice fractions
LANTERN_BOX = (1045, 700, 1184, 1120)
WINDOWS = [dict(outer=[(1083, 890), (1137, 881), (1137, 950), (1083, 953)],
                inner=[(1091, 896), (1132, 889), (1132, 946), (1091, 949)], v=(1 / 3, 2 / 3), h=(1 / 3, 2 / 3)),
           dict(outer=[(1162, 882), (1184, 887), (1184, 952), (1162, 950)],
                inner=[(1167, 889), (1184, 893), (1184, 948), (1167, 946)], v=(0.55,), h=(1 / 3, 2 / 3))]


def quad_pt(Q, u, v):
    Q = np.array(Q, float)
    top = Q[0] + (Q[1] - Q[0]) * u; bot = Q[3] + (Q[2] - Q[3]) * u
    return top + (bot - top) * v


def quad_mask(Q):
    im = Image.new('L', (PW, PH), 0)
    ImageDraw.Draw(im).polygon([(x * S, y * S) for x, y in Q], fill=1)
    return np.asarray(im, bool)


def rafter_ends(name, off=4.0, step=5.0, size=(1.4, 2.2)):
    """Round 6: the rafter ends under an eave, as small paper blocks in the black (ref px polygons), one every
    step along the eave, set off below it."""
    R = ROOFS[name]
    E, de = _arc(R['eave'])
    s = np.arange(step * 0.5, de[-1] - step * 0.3, step)
    P = _at(E, de, s)
    Tn = np.gradient(P, axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-9
    N = np.column_stack([-Tn[:, 1], Tn[:, 0]]); N *= np.sign(N[:, 1:2] + 1e-9)
    w, h = size
    out = []
    for p, t, n in zip(P, Tn, N):
        c = p + n * (off + h / 2)
        out.append(np.array([c - t * w / 2 - n * h / 2, c + t * w / 2 - n * h / 2, c + t * w / 2 + n * h / 2,
                             c - t * w / 2 + n * h / 2]))
    return out
