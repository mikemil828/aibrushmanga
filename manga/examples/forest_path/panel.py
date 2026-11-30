"""A single wide manga panel drawn from the forest-path reference (ref.png, 1920 x 1080). No figure: a test of how
the engine handles a purely environmental scene.

Decided before drawing:
  * One wide panel on a landscape sheet, 8 px/mm, 10 mm margins: the reference maps in at x1.433.
  * Primary: the path and the bright gap it leads into (the eye goes there), framed by the two big trunks on
    either side of it (T3 left, D right) and the ferns in the bottom corners. Secondary: the other near trunks
    and the moss banks with their roots. Background: the canopy, the mid and far trunks, the undergrowth: broader,
    lighter and with fewer lines the further back they are.
  * Solid black only where the reference itself is black (lightness < BLACK); every other dark area is a dark dot
    tone in flat steps by the reference's value (Michael's rule, round 4).
  * Depth by value, the way an inker does a forest: near trunks dark (black only where the reference is) with the sunlit bark scraped white and
    a heavy G-pen outline, heavier on the side away from the light (upper left); mid trunks a dark dot tone with a
    thin maru outline; far trunks and canopy tone only, no lines, fading to paper toward the bright gap at the
    end of the path.
  * Canopy: dot tone in a few flat steps; the sunlit leaf clusters left as paper with a broken maru edge along
    their tops, so the canopy reads as leaves without drawing each one. Sky gaps paper.
  * Light shafts placed by hand (colour can't find them: tried), coming from the upper left: tone and black
    scraped away in soft diagonal bands, white dots over the black trunks where a shaft crosses them.
  * Ground: moss as sand (noise) tone, light where sunlit, darker in shade; the dark foreground black. Grass
    blades drawn along the sunlit bank tops. Roots: paper with a lit top edge and a G-pen underside line.
  * Path: paper, with the dappled shadow as one dot tone step and a few pebble marks; thin maru edges.
  * Ferns drawn, not traced: each frond a curved rachis with pinnae fanned toward the tip, lit fronds paper with a
    thin outline and a midrib, shaded ones in tone. A few broadleaf plants the same way with oval leaves.
  * Butterflies: small paper shapes, a thin outline where the ground behind is light, a few sparkle dots.
"""
import os, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from manga import Sheet, Frame, tone, hatch, effects, prep, geom, nature
import trunks

W, H, PPM = 2912, 1708, 8.0
OX, OY = 80, 80
RW, RH = 1920, 1080
S = 2752 / RW
LPI = 60
PANEL = [(OX, OY), (OX + 2752, OY), (OX + 2752, OY + 1548), (OX, OY + 1548)]

ref = np.asarray(Image.open('ref.png').convert('RGB'), np.float32) / 255
L = ref.mean(2)
Ls = nd.gaussian_filter(L, 1.0)
R_, G_, B_ = ref[..., 0], ref[..., 1], ref[..., 2]
Z = dict(np.load('zones.npz'))
YY, XX = np.mgrid[:RH, :RW]
VP = (955, 800)                                     # where the path disappears: the brightest, emptiest place

FR = Frame((W, H), (RW, RH), (OX, OY), S, lpi=LPI)
up, upm, P, lay = FR.up, FR.upm, FR.P, FR.lay


def rpoly(pts):
    """Reference-px polygon -> page polygon (for fill/tone, which take point lists)."""
    return [P(x, y) for x, y in pts]


BLACK = 0.08          # reference lightness below which a place is truly black (the darkest ~5 % of the image)


def dark(sh, mask, kind='dot', angle=45.0, light=None, floor=None):
    """A dark area, honest to the reference: solid black only where the reference is black; elsewhere a dark
    tone whose level follows the reference's value continuously (0.58 at L 0.24, near solid at BLACK) and is
    blurred over a few px, so the tone darkens into the black the way gradation tone does, with no hard step.
    light=(L1, level1) extends the ramp up to lighter places (e.g. shaded moss: 0.36 at L 0.40); floor is a
    minimum level map (the foreground corners kept dark)."""
    Ld = nd.gaussian_filter(L, 2.5)
    m = np.asarray(mask, bool)
    blk = smooth(m & (Ld < BLACK - 0.015), 2.0) & m
    xs, ys = [BLACK, 0.24], [0.96, 0.58]
    if light:
        xs.append(light[0]); ys.append(light[1])
    lv = np.interp(Ld, xs, ys)
    if floor is not None:
        lv = np.maximum(lv, floor)
    lv = np.where(blk, 1.0, lv)
    w = nd.gaussian_filter(m.astype(np.float32), 5.0)
    lv = nd.gaussian_filter(np.where(m, lv, 0).astype(np.float32), 5.0) / np.maximum(w, 1e-3)
    lv = np.clip(lv, ys[-1] - 0.05, 0.97)
    rest = m & ~blk
    sh.fill(upm(rest), mode='white')
    lay(sh, rest, lv, kind=kind, angle=angle)
    sh.fill(upm(blk))


def haze():
    """0 at the bright gap, 1 far from it: the further from the gap, the more tone a thing may carry."""
    d = np.hypot((XX - VP[0]) / 1.0, (YY - VP[1]) / 0.55)
    return np.clip((d - 60) / 560, 0, 1) ** 0.8


HZ = haze()


# ------------------------------------------------------------------ background: canopy, far trunks, undergrowth
# CANOPY=helper (default) draws the canopy with nature.canopy; CANOPY=old keeps the round-10 canopy
CANOPY = os.environ.get('CANOPY', 'helper')


def background(sh):
    back = Z['back']
    # broad masses up in the canopy (the drawn edges carry the detail); finer near the gap, where the far trunks
    # and bushes are only a few px wide
    near_gap = np.clip(1.6 - 1.6 * HZ, 0, 1) * (YY > 380)
    Lb = nd.gaussian_filter(L, 3.5) * (1 - near_gap) + nd.gaussian_filter(L, 1.2) * near_gap
    # flat steps by value, then thinned toward the gap
    lv = np.select([Lb > 0.84, Lb > 0.72, Lb > 0.60, Lb > 0.48, Lb > 0.34], [0.0, 0.1, 0.2, 0.3, 0.4], 0.52)
    lv = lv * (0.7 + 0.15 * HZ)                    # kept light, so the dark trunks stand clear of it
    glow = np.clip(1 - np.hypot(XX - VP[0], (YY - VP[1]) * 1.3) / 260, 0, 1) ** 1.5
    lv = lv * (1 - 0.65 * glow)                     # the light at the end of the path
    lv = lv + 0.14 * np.clip(1 - YY / 320, 0, 1) * (Lb < 0.62)
    lv = np.where(lv < 0.04, 0.0, lv)
    # far trunks: vertical structure darker than what's around it, one step darker, kept upright
    Lv = nd.gaussian_filter(L, (14, 1.5))
    far = back & (Lv < nd.gaussian_filter(L, 12) - 0.06) & (YY > 250) & (YY < 820)
    far = nd.binary_opening(far, structure=np.ones((9, 1)))
    lv = np.where(far, np.clip(lv + 0.14, 0.24, 0.62), lv)
    if CANOPY == 'helper':
        # the canopy with nature.canopy: flat steps by value, the sunlit (yellow-green) clumps lifted toward
        # paper, leaf arcs on the clumps' lower sides, single leaves near the top; thinned by the same haze and
        # glow as the rest of the background, so it still opens toward the gap
        Gs = nd.gaussian_filter(G_ - B_, 2.5)
        cm = back & ~far & (YY < 520)
        lay(sh, back & ~cm, lv)
        lum = np.clip(L + 1.2 * np.clip(Gs - 0.05, 0, 0.3), 0, 1)
        fade = (0.85 + 0.15 * HZ) * (1 - 0.65 * glow)
        # no seam where the canopy ends (y 520): over its last 90 px its levels ease toward the background's own
        t = np.clip((YY - 430) / 90.0, 0, 1)
        fade = fade * (1 - t) + np.clip(lv / 0.6, 0.15, 1.0) * t
        r = nature.canopy(sh, lum, cm, FR, np.random.default_rng(121), levels=(0.42, 0.58, 0.7),
                          tones=(0.6, 0.42, 0.16, 0.07), blur=2.5, fade=fade,
                          depth=lambda y: np.clip(1.25 - y / 420, 0, 1), leaf_area=(40, 700), seed=12000)
        # pure paper only where the reference is white: the sky showing through (Michael's white rule); the
        # sunlit leaves keep a light tone
        sky = smooth(cm & (nd.gaussian_filter(L, 2.0) > 0.85), 1.5)
        sh.fill(upm(sky), mode='white')
        print('canopy', r['clumps'], 'clumps', r['arcs'], 'arcs', r['leaves'], 'leaves')
    if CANOPY == 'old':
        # the canopy's sunlit masses (yellow-green in the reference) kept nearly paper and the shaded foliage between
        # them a step darker, so the canopy reads as lit clumps against shade, not one even grey
        Gs = nd.gaussian_filter(G_ - B_, 2.5)
        litmass = nd.binary_opening(back & (Gs > 0.12) & (Lb > 0.42) & (YY < 560), iterations=2) & ~far
        litmass = nature.clump_edge(smooth(litmass, 1.5), np.random.default_rng(121), radius=(2.5, 5.0)) & back & ~far
        shade_c = back & ~litmass & ~far & (YY < 520) & (lv > 0.05)
        lv = np.where(litmass, 0.06 * (0.5 + 0.5 * HZ), lv)
        lv = np.where(shade_c, np.clip(lv + 0.1 * np.clip(1 - YY / 520, 0, 1) + 0.04, 0, 0.6), lv)
        lay(sh, back, lv)
        # the canopy's sunlit leaves: each one paper, scraped out of the tone. Near the top (closest to us, biggest)
        # each gets a closed maru outline; deeper in, the shapes alone, so the canopy recedes
        Lf = nd.gaussian_filter(L, 0.8)
        leaf = back & (Lf > 0.55) & (G_ > B_ + 0.02) & (YY < 520)
        leaf = nd.binary_opening(leaf, iterations=1)
        lab, n = nd.label(leaf)
        area = nd.sum(leaf, lab, np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = (area >= 40) & (area < 2500)
        leaf = smooth(keep[lab], 1.0)
        sh.fill(upm(leaf), mode='white')
        # near the top (closest to us) the light catches single leaves: each blob becomes a drawn leaf, pointed,
        # along the blob's long axis, with an outline and a midrib
        lab, n = nd.label(leaf & (YY < 330))
        rng = np.random.default_rng(120)
        nleaf = 0
        for i, sl in enumerate(nd.find_objects(lab), 1):
            ys, xs = np.nonzero(lab[sl] == i)
            if len(xs) < 40 or len(xs) > 700:
                continue
            ys = ys + sl[0].start; xs = xs + sl[1].start
            cx, cy = xs.mean(), ys.mean()
            cov = np.cov(np.vstack([xs, ys])) + np.eye(2) * 1e-3
            ev, evec = np.linalg.eigh(cov)
            ax = evec[:, 1]
            ln = 2.2 * np.sqrt(len(xs)) * rng.uniform(0.9, 1.1)
            w = ln * 0.42
            uu = np.linspace(0, 1, 10)
            cen = np.array([cx, cy]) + ax[None] * (uu[:, None] - 0.5) * ln
            hw = w * 0.5 * np.sin(np.pi * uu) ** 0.8
            nrm = np.array([-ax[1], ax[0]])
            poly = np.vstack([cen + nrm * hw[:, None], (cen - nrm * hw[:, None])[::-1]])
            pp = rpoly(poly)
            sh.fill(pp, mode='white')
            sh.stroke(pp + pp[:1], pen='maru', pressure=0.3, taper=(0, 0), seed=12000 + i)
            if ln > 14:
                FR.line(sh, cen[1:8], pen='maru', pressure=0.14, taper=(0.3, 0.8), seed=13000 + i)
            nleaf += 1
        # deeper in, leaves are drawn as clusters: the edge of each lit clump and of each lighter mass of foliage
        # becomes a row of small arcs (the inker's foliage shorthand), lighter with depth
        deep = leaf & (YY >= 330)
        lab, n = nd.label(deep)
        area = nd.sum(deep, lab, np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = area >= 60
        rng = np.random.default_rng(130)
        nature.scallops(sh, keep[lab], P, rng, step=(4, 7), bulge=0.4, pressure=0.4, seed=14000)
        mass = smooth(back & (Lb > 0.45) & (YY < 470) & ~leaf & (HZ > 0.4), 2.0)
        lab, n = nd.label(mass)
        area = nd.sum(mass, lab, np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = area >= 150
        nature.scallops(sh, keep[lab], P, rng, step=(5, 9), bulge=0.45, skip=0.3, pressure=0.32, seed=15000,
                        keep=lambda Q: geom.normals(Q)[:, 1] < 0.3)
        # the lit masses' edges: rows of leaf arcs along their lower and outer sides (light comes from above)
        lab, n = nd.label(litmass)
        area = nd.sum(litmass, lab, np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = area >= 80
        nature.scallops(sh, keep[lab], P, np.random.default_rng(131), step=(4, 7), bulge=0.45, skip=0.25,
                        pressure=0.3, seed=16000, keep=lambda Q: geom.normals(Q)[:, 1] > -0.4)
        print('canopy leaves', nleaf)
    # the undergrowth's lit leaves: tops only
    lit = back & (Lb > 0.62) & (G_ > B_) & (YY >= 560)
    f = nd.gaussian_filter(lit.astype(np.float32), 1.2)
    prep.ink_contour(sh, f, min_len=14, keep=lambda Q: (geom.normals(Q)[:, 1] < -0.2), min_run=3, tol=0.6,
                     simplify_first=True, piece=14, pen='maru', pressure=0.22, to_page=P, seed=110)
    litfar = back & (Lv > nd.gaussian_filter(L, 12) + 0.06) & (YY > 300) & (YY < 800) & (G_ < R_ + 0.05)
    litfar = nd.binary_opening(litfar, structure=np.ones((15, 1))) & nd.binary_opening(litfar, structure=np.ones((1, 3)))
    sh.fill(upm(litfar), mode='white')
    lf = nd.gaussian_filter(smooth(litfar, 1.0).astype(np.float32), 1.0)
    prep.ink_contour(sh, lf, min_len=30, keep=lambda Q: np.abs(geom.normals(Q)[:, 0]) > 0.8, min_run=10, tol=0.6,
                     simplify_first=True, piece=30, pen='maru', pressure=0.16, to_page=P, seed=165)
    ff = nd.gaussian_filter(smooth(far, 1.5).astype(np.float32), 1.0)
    prep.ink_contour(sh, ff, min_len=30, keep=lambda Q: np.abs(geom.normals(Q)[:, 0]) > 0.8, min_run=10, tol=0.6,
                     simplify_first=True, piece=30, pen='maru', pressure=0.2, to_page=P, seed=160)
    return far


# ------------------------------------------------------------------ trunks
def trunk(sh, name, t):
    m = Z['label'] == list(trunks.TRUNKS).index(name) + 1
    pm_ = upm(m)
    rng = np.random.default_rng(len(name) * 7 + ord(name[-1]))
    if t['depth'] == 'near':
        # the shadow side as one clean shape (heavy blur), the bark flecks from the reference, kept small
        Lsh = nd.gaussian_filter(L, 3.0)
        shadow = m & (Lsh < 0.37)
        shadow = nd.gaussian_filter(shadow.astype(np.float32), 2.0) > 0.5
        Lf = nd.gaussian_filter(L, 1.0)
        fl_w = shadow & (Lf > 0.52)                          # lit flecks inside the shadow -> scraped white
        fl_w = nd.binary_opening(fl_w, iterations=1)
        fl_b = m & ~shadow & (Lf < 0.40)                     # dark flecks on the lit side -> a soft dark tone
        fl_b = nd.binary_opening(fl_b, iterations=1)
        lit = m & ~shadow
        sh.fill(pm_, mode='white')
        tone(sh, upm(lit), level=0.16, lpi=LPI * 0.8, kind='line', angle=0)   # sunlit bark: a vertical grain
        dark(sh, shadow, kind='line', angle=0)        # bark: a vertical line screen, so trunks part from the dotted forest
        sh.fill(upm(fl_w & ~streak_field(m)), mode='white')
        sun_streaks(sh, m)
        fb = nd.gaussian_filter(fl_b.astype(np.float32), 1.5)     # soft-edged, not a black cut-out (not black in the ref)
        lay(sh, lit & (fb > 0.08), np.clip(0.15 + 0.6 * fb, 0, 0.75), kind='line', angle=0)
        bark_lines(sh, t, upm(lit), rng)
        prep.ink_outline(sh, pm_, pen='g_pen', pressure=(0.45, 0.95), seed=200 + len(name))
    else:
        fade = 0.75 + 0.25 * float(HZ[m].mean())
        Lsh = nd.gaussian_filter(L, 2.5)
        shadow = m & (Lsh < 0.42)
        shadow = nd.gaussian_filter(shadow.astype(np.float32), 1.5) > 0.5
        sh.fill(pm_, mode='white')
        tone(sh, pm_, level=0.22 * fade, lpi=LPI)
        tone(sh, upm(shadow), level=0.62 * fade, lpi=LPI)
        prep.ink_outline(sh, pm_, pen='maru', pressure=(0.25, 0.55), seed=300 + len(name))


def streak_field(m):
    """The sun flecks on a near trunk's bark: warm spots clearly lighter than the bark around them."""
    Lf = nd.gaussian_filter(L, 1.0)
    fl = nd.binary_erosion(m, iterations=3) & (Lf > nd.gaussian_filter(L, 8) + 0.07) & (R_ > B_ + 0.05)
    return nd.binary_opening(fl, iterations=1)


def sun_streaks(sh, m):
    """Sun flecks drawn as the reference paints them: pointed streaks, each a lens laid along the fleck's own
    long axis (a little longer than the fleck, so it reads as a stroke of light, not a spot). The few big
    patches (where a whole stretch of bark is in sun) are scraped as their smoothed shape."""
    fl = streak_field(m)
    lab, n = nd.label(fl)
    for i, sl in enumerate(nd.find_objects(lab), 1):
        ys, xs = np.nonzero(lab[sl] == i)
        if len(xs) < 5:
            continue
        ys = ys + sl[0].start; xs = xs + sl[1].start
        if len(xs) > 500:
            big = nd.gaussian_filter((lab == i).astype(np.float32), 1.5) > 0.5
            sh.fill(upm(big & m), mode='white')
            continue
        c = np.array([xs.mean(), ys.mean()])
        w, v = np.linalg.eigh(np.cov(np.c_[xs, ys].T) + np.eye(2) * 0.25)
        ax = v[:, 1]
        if ax[1] < 0:
            ax = -ax                                        # point down the trunk
        half = 2.2 * np.sqrt(w[1]) * 1.15
        wid = max(1.0, 1.9 * np.sqrt(w[0]))
        if w[1] < 4 * w[0]:                                 # a round fleck: lay it along the flecks' usual slant
            ax = np.array([np.cos(np.radians(60)), np.sin(np.radians(60))])
            wid = max(1.0, 1.4 * np.sqrt(w[0]))
        half = max(half, 2.6 * wid)
        u = np.linspace(-1, 1, 14)
        prof = wid * np.clip(1 - u ** 2, 0, None) ** 0.7 * (1.15 - 0.3 * u)   # fatter at the top, a point below
        nr = np.array([-ax[1], ax[0]])
        cen = c[None] + ax[None] * (u * half)[:, None]
        poly = np.vstack([cen + nr * prof[:, None], (cen - nr * prof[:, None])[::-1]])
        sh.fill(rpoly(poly), mode='white')


def bark_lines(sh, t, visible, rng):
    """Bark: long broken lines down the lit side, following the trunk (between its edges), a few short ones."""
    rows = np.array(t['rows'], float)
    keep = rows[:, 0] < rows[-1, 0] - 60 if len(rows) > 4 else np.ones(len(rows), bool)
    rows = rows[keep] if keep.sum() >= 3 else rows
    for k in range(16):
        u = rng.uniform(0.04, 0.55)
        y0 = rng.uniform(rows[0, 0], rows[-1, 0] - 80)
        ln = rng.uniform(60, 180)
        ys = np.linspace(y0, y0 + ln, 6)
        xl = np.interp(ys, rows[:, 0], rows[:, 1]); xr = np.interp(ys, rows[:, 0], rows[:, 2])
        xs = xl + (xr - xl) * (u + rng.normal(0, 0.008, len(ys)))
        pts = FR.pts(np.c_[xs, ys])
        effects.ink_visible(sh, pts, visible, margin=2, pen='maru', pressure=rng.uniform(0.3, 0.55),
                            taper=(0.6, 1.0), seed=int(rng.integers(1e6)))


def undergrowth(sh):
    """A band of low undergrowth behind the path, with a lumpy top: the mid trunks' feet stand in it."""
    C = geom.catmull(Z['ground_line'].astype(float), 10)
    gl = np.interp(np.arange(RW), C[:, 0], C[:, 1])
    rng = np.random.default_rng(71)
    xs = np.arange(RW)
    lump = 22 + 14 * np.sin(xs / 23.0 + 1.3) + 9 * np.sin(xs / 9.0) + nd.gaussian_filter1d(rng.normal(0, 9, RW), 3)
    top = gl - np.clip(lump, 6, 60)
    band = (YY > top[None, :]) & (XX > 560) & (XX < 1380) & ~Z['ground'] & ~Z['near']
    lay(sh, band, 0.12)
    pts = np.c_[xs[560:1380:2], top[560:1380:2]]


# branches read off the reference (ref px), from the trunk out to the tip; drawn before the near trunks so each
# trunk covers its branch's root
BRANCHES = [   # (points from the trunk outward, ref px; parent trunk; half width at the base)
    ([(125, 125), (95, 85), (60, 50), (25, 25)], 'T1', 7), ([(130, 95), (115, 50), (100, 0)], 'T1', 7),
    ([(140, 205), (175, 165), (210, 130), (240, 110)], 'T1', 5),
    ([(545, 110), (512, 72), (482, 36), (455, -5)], 'T3', 16),          # the fork: two limbs
    ([(585, 105), (625, 70), (670, 35), (715, -5)], 'T3', 16),
    ([(500, 100), (450, 80), (400, 65), (370, 55)], 'T3', 6),
    ([(700, 160), (740, 115), (780, 80), (820, 55)], 'M1', 5),
    ([(705, 195), (750, 165), (800, 140), (845, 125)], 'M1', 4),
    ([(1372, 140), (1330, 110), (1290, 80), (1245, 40), (1210, 10)], 'D', 11),
    ([(1630, 160), (1590, 135), (1540, 110), (1490, 85), (1460, 75)], 'E', 9),
    ([(1765, 205), (1805, 180), (1845, 150), (1880, 115), (1900, 95)], 'F', 9),
    ([(1150, 105), (1115, 70), (1080, 45), (1045, 30)], 'G', 7),
]
TWIGS = [([(655, 45), (700, 38), (760, 34), (810, 40)], 3)]       # off the right limb


def leaf(sh, c, axis, ln, lit, seed):
    """One leaf (ref px): pointed oval along `axis`, paper with an outline when lit, mid tone in shade."""
    ax = np.asarray(axis, float); ax = ax / (np.hypot(*ax) + 1e-9)
    nrm = np.array([-ax[1], ax[0]])
    uu = np.linspace(0, 1, 9)
    cen = np.asarray(c, float)[None] + ax[None] * uu[:, None] * ln
    hw = ln * 0.22 * np.sin(np.pi * uu) ** 0.8
    poly = np.vstack([cen + nrm * hw[:, None], (cen - nrm * hw[:, None])[::-1]])
    pp = rpoly(poly)
    sh.fill(pp, mode='white')
    if not lit:
        tone(sh, pp, level=0.5, lpi=LPI)
    sh.stroke(pp + pp[:1], pen='maru', pressure=0.3, taper=(0, 0), seed=seed)


def branches(sh, parent):
    """Branches drawn before the trunks: each starts inside its trunk, so the trunk's outline crosses the branch
    where it grows out (it reads as attached), flares at the base, tapers out, and carries leaf clusters along
    its outer half and at the tip, lit on top and shaded below."""
    for k, (br, par, w0) in enumerate(BRANCHES):
        if par != parent:
            continue
        rng = np.random.default_rng(170 + k)
        limb(sh, br, w0, k, rng, leaves=True)
        if par == 'T3':
            for j, (tw, tw0) in enumerate(TWIGS if k == 4 else []):
                limb(sh, tw, tw0, 40 + j, rng, inside=0)


def limb(sh, br, w0, k, rng, leaves=True, inside=28):
    if True:
        br = np.array(br, float)
        d0 = br[0] - br[1]; d0 /= np.hypot(*d0)
        br = np.vstack([br[0] + d0 * inside, br]) if inside else br      # start deep inside the trunk
        C = geom.catmull(br, 8)
        n = len(C)
        t = np.linspace(0, 1, n)
        nr = geom.normals(C)
        hw = (w0 * (1 - t) ** 1.3 + 1.0 + 0.5 * w0 * np.clip(0.12 - t, 0, 1) / 0.12)[:, None]   # flare at the base
        poly = np.vstack([C + nr * hw, (C - nr * hw)[::-1]])
        pp = rpoly(poly)
        sh.fill(pp, mode='white')
        tone(sh, pp, level=0.82, lpi=LPI)
        # outline the two sides only: no cap at the base, where the trunk covers it
        FR.line(sh, (C + nr * hw)[1:], pen='maru', pressure=0.4, taper=(0, 0.8), seed=17000 + k)
        FR.line(sh, (C - nr * hw)[1:], pen='maru', pressure=0.4, taper=(0, 0.8), seed=17050 + k)
        FR.line(sh, (C - nr * hw * 0.55)[4:-3], pen='white', mode='white', pressure=0.1, taper=(0.5, 1.5),
                seed=17100 + k)
        # twigs and leaf clusters
        L_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(C, axis=0).T))])
        tot = L_[-1]
        spots = ([tot] + list(rng.uniform(0.4, 0.95, 5) * tot)) if leaves else [tot]
        for j, sp in enumerate(spots):
            i = min(int(np.searchsorted(L_, sp)), n - 1)
            base = C[i]
            tang = C[min(i + 1, n - 1)] - C[max(i - 1, 0)]; tang /= np.hypot(*tang) + 1e-9
            side = rng.choice([-1, 1])
            tw = base + (tang * 0.6 + np.array([-tang[1], tang[0]]) * side * 0.8) * rng.uniform(10, 18)
            if j:                                                   # a twig off the branch
                FR.line(sh, [base, tw], pen='maru', pressure=0.3, taper=(0.2, 1.0), seed=17200 + 10 * k + j)
            else:
                tw = base
            for m in range(int(rng.integers(8, 14))):
                a = rng.uniform(-np.pi, np.pi)
                ax = np.array([np.cos(a), np.sin(a) * 0.7 + 0.35])         # leaves hang a little
                c = tw + rng.normal(0, 7.0, 2)
                lit = (ax[1] < 0.3) and rng.random() < 0.75
                leaf(sh, c, ax, rng.uniform(11, 18), lit, 17400 + 100 * k + 10 * j + m)


def bushes(sh):
    """The sunlit undergrowth in front of the mid trunks' feet, so they stand in it instead of on a ruled line."""
    Lb = nd.gaussian_filter(L, 2.0)
    m = (YY > 520) & ~Z['ground'] & ~Z['near'] & (G_ > R_ + 0.03) & (Lb > 0.40)
    m = smooth(m, 2.5) & ~Z['near'] & ~Z['ground']
    lab, n = nd.label(m)
    keep = np.zeros(n + 1, bool); keep[1:] = nd.sum(m, lab, np.arange(1, n + 1)) > 80
    m = keep[lab]
    sh.fill(upm(m), mode='white')
    # inside the bushes: the leaf clumps by value, each lighter clump with a leafy edge, so the bush has the
    # reference's structure instead of one flat shape
    Lf = nd.gaussian_filter(L, 1.2)
    lv = np.select([Lf > 0.76, Lf > 0.64, Lf > 0.52], [0.0, 0.1, 0.2], 0.32)
    lay(sh, m, lv)
    rng = np.random.default_rng(151)
    nature.scallops(sh, m, P, rng, step=(4, 8), bulge=0.4, pressure=0.3, seed=15500,
                    keep=lambda Q: geom.normals(Q)[:, 1] < 0.35)
    for j, th in enumerate((0.76, 0.64)):
        c = smooth(m & (Lf > th), 0.8)
        lab, n = nd.label(c)
        keep = np.zeros(n + 1, bool); keep[1:] = nd.sum(c, lab, np.arange(1, n + 1)) > 25
        nature.scallops(sh, keep[lab], P, rng, step=(3, 6), bulge=0.45, pressure=0.22, skip=0.25,
                        seed=15600 + 100 * j, keep=lambda Q: geom.normals(Q)[:, 1] < 0.2)
    # a few blades rising out of the lit bushes
    nature.tufts(sh, nd.binary_erosion(m, iterations=3), lambda y: 0.0 * y + 0.35, P, rng, prob=(0.0003, 0.0),
                 blades=(3, 1), length=(6.0, 6.0), seed=15800)


def all_trunks(sh, which=None):
    for name, t in trunks.TRUNKS.items():
        if t['depth'] == 'mid' and (which is None or name in which):
            branches(sh, name)
            trunk(sh, name, t)
    bushes(sh)
    undergrowth(sh)
    for name, t in trunks.TRUNKS.items():
        if t['depth'] == 'near' and (which is None or name in which):
            branches(sh, name)
            trunk(sh, name, t)


# ------------------------------------------------------------------ light shafts (hand placed, ref px)
# (start, end, width at start, width at end, strength)
SHAFTS = [((300, 60), (590, 450), 26, 46, 0.85), ((365, 30), (720, 520), 16, 34, 0.6),
          ((215, 170), (520, 610), 36, 70, 0.75), ((640, 110), (950, 480), 22, 42, 0.6),
          ((700, 260), (1010, 640), 14, 30, 0.45), ((1120, 250), (1390, 540), 18, 34, 0.45)]


def shaft_field():
    out = np.zeros((RH, RW), np.float32)
    for (a, b, w0, w1, s) in SHAFTS:
        a, b = np.array(a, float), np.array(b, float)
        d = b - a; ln = np.hypot(*d); u = d / ln
        t = ((XX - a[0]) * u[0] + (YY - a[1]) * u[1]) / ln
        dist = np.abs((XX - a[0]) * -u[1] + (YY - a[1]) * u[0])
        w = w0 + (w1 - w0) * np.clip(t, 0, 1)
        along = np.clip((t + 0.3) * 2.5, 0, 1) * np.clip((1.2 - t) * 1.4, 0, 1)
        out = np.maximum(out, s * along * np.clip(1 - dist / w, 0, 1) ** 0.7)
    return out


def shafts(sh):
    f = shaft_field()
    f = np.where(Z['ground'] & (YY > 820), 0, f)
    m = f > 0.05
    near = Z['near']
    # over the canopy and far trunks: scrape the tone away, softly
    tone(sh, upm(m & ~near), level=up(np.where(near, 0, f)), lpi=LPI, mode='white')
    # over the black trunks: white dots (a reversed screen)
    tone(sh, upm((f > 0.2) & near), level=up(np.where(near, np.clip(f - 0.15, 0, 1) * 0.5, 0)), lpi=LPI, mode='white')


# ------------------------------------------------------------------ ground
def smooth(m, sigma):
    return nd.gaussian_filter(np.asarray(m, np.float32), sigma) > 0.5


def mossy_bases():
    """Moss climbing the near trunks' feet: a lumpy band above the ground line, inside each near trunk."""
    C = geom.catmull(Z['ground_line'].astype(float), 10)
    gl = np.interp(np.arange(RW), C[:, 0], C[:, 1])
    rng = np.random.default_rng(81)
    xs = np.arange(RW)
    h = 45 + 18 * np.sin(xs / 31.0) + nd.gaussian_filter1d(rng.normal(0, 14, RW), 4)
    h += 150 * np.exp(-((xs - 1395) / 45.0) ** 2)            # the big right trunk: moss runs up its root flare
    h += 35 * ((xs > 300) & (xs < 680))                       # T3's flare sits deeper in the moss
    h -= 15 * (xs < 300)                                      # T1/T2: only a low, lumpy cushion (a flat-topped
                                                              # band there read as a white patch with a ruled top)
    band = Z['near'] & (YY > (gl - np.clip(h, 10, 110))[None, :])
    band &= Z['label'] != list(trunks.TRUNKS).index('T1') + 1     # the edge trunk goes down into the plants instead
    return nature.clump_edge(band, rng, radius=(3.0, 6.0)) & (Z['near'] | Z['ground'])


def ground(sh):
    base = mossy_bases()
    g = (Z['ground'] | base) & ~Z['path']
    # where the moss climbs a near trunk, its top 30 px is a cross-fade: the bark's line screen is kept and the
    # moss's dot screen comes in over it, thin at the top and full below, so the two patterns don't meet at a cut
    top = np.where(base.any(0), base.argmax(0), RH)
    depth_b = YY - top[None, :]
    fringe = base & Z['near'] & (depth_b < 30)
    fade = np.clip(depth_b / 30.0, 0, 1)
    sh.fill(upm((Z['ground'] | base) & ~fringe), mode='white')
    Lg = nd.gaussian_filter(L, 4.0)
    lit = smooth(g & (Lg > 0.40) & (G_ > R_ - 0.02), 7) & g
    lab, nl = nd.label(lit)
    big = np.zeros(nl + 1, bool); big[1:] = nd.sum(lit, lab, np.arange(1, nl + 1)) > 500
    lit = big[lab]
    over = nd.binary_dilation(Z['ground'], iterations=14) & ~Z['near'] & ~Z['mid'] & ~Z['path']
    lit = nature.clump_edge(lit, np.random.default_rng(35), radius=(4.0, 9.0), out=3.0) & (g | over)
    sh.fill(upm(lit & ~g), mode='white')
    global LIT_MOSS
    LIT_MOSS = lit
    corner = smooth((YY > 880) & ((XX < 600) | (XX > 1400)), 14)   # the foreground corners stay dark behind the ferns
    lit &= ~corner
    dark_m = smooth(g & (Lg < 0.19), 5) & g & ~lit
    dark_m |= g & ~lit & smooth((YY > 900) & ((XX < 600) | (XX > 1400)), 14)    # the foreground corners: dark, no camouflage
    shade = g & ~lit & ~dark_m
    # lit moss stays paper; the shade one tone that deepens with the reference into the dark foreground
    # (no flat steps: those read as camouflage blobs), its edge against the lit moss a row of clumps
    cf = nd.gaussian_filter(((YY > 900) & ((XX < 600) | (XX > 1400))).astype(np.float32), 25) * 0.78
    dark(sh, (shade | dark_m) & ~fringe, light=(0.40, 0.38), floor=cf)
    lay(sh, fringe & (shade | dark_m), (np.interp(Lg, [BLACK, 0.24, 0.40], [0.9, 0.58, 0.38]) * fade ** 0.8))
    rng = np.random.default_rng(34)
    # dappled shade on the sunlit moss: a light tone, clumpy edged, from the reference's darker greens
    L2 = nd.gaussian_filter(L, 2.5)
    dap = smooth(lit & (L2 < 0.50), 3) & lit
    lab, nl = nd.label(dap)
    big = np.zeros(nl + 1, bool); big[1:] = nd.sum(dap, lab, np.arange(1, nl + 1)) > 120
    dap = nature.clump_edge(big[lab], np.random.default_rng(36), radius=(2.0, 4.0)) & lit
    tone(sh, upm(dap), level=0.2, lpi=LPI)
    prep.ink_contour(sh, nd.gaussian_filter(lit.astype(np.float32), 0.7), min_len=12, min_run=4, tol=0.3,
                     piece=24, pen='maru', pressure=0.38, to_page=P, seed=410)
    nm = nature.moss(sh, lit, P, rng, edge=~lit & g, falloff=26, density=(0.0008, 0.006), seed=32000)
    rng = np.random.default_rng(33)
    depth = lambda y: (y - 760) / 320
    # grass: blades along the ground line where it's lit, and tufts on the sunlit moss, bigger toward the front
    top = lit & ~nd.binary_erosion(Z['ground'], iterations=3)
    k = nature.edge_grass(sh, top | (lit & nd.binary_dilation(Z['path'], iterations=3) & ~Z['path']), depth, P,
                          rng, every=(9.0, 4.0), length=(5.0, 14.0), seed=20000)
    # tall grass along the lit bank tops nearest us (the reference's long blades against the light)
    tall = top & (YY > 700) & ((XX < 820) | (XX > 1080))
    k += nature.edge_grass(sh, tall, depth, P, rng, every=(16.0, 6.0), count=(2, 2.0), length=(14.0, 22.0),
                           seed=21000)
    k += nature.tufts(sh, nd.binary_erosion(lit, iterations=4), depth, P, rng, prob=(0.0004, 0.0006),
                      blades=(3, 2), length=(4.0, 10.0), seed=20000 + k)
    n = nm
    return k + n


def path(sh):
    p = Z['path']
    Lp = nd.gaussian_filter(L, 1.5)
    sh.fill(upm(p), mode='white')
    shadow = smooth(p & (Lp < 0.50), 1.0) & p
    lab, n = nd.label(shadow)
    keep = np.zeros(n + 1, bool); keep[1:] = nd.sum(shadow, lab, np.arange(1, n + 1)) > 12
    shadow = nature.clump_edge(keep[lab], np.random.default_rng(401), step=(3, 6), radius=(1.5, 3.5), out=0.5) & p
    lay(sh, p & ~shadow, 0.08)                                 # the sunlit earth: a breath of tone
    # the shaded earth as sand (noise) tone, so the path parts from the dot-toned moss banks beside it
    lay(sh, shadow, np.where(YY > 960, 0.45, 0.3), kind='noise')
    # sun dapples on the shaded lower path: the reference's tan spots, scraped back to paper, clumpy edged
    dp = p & (nd.gaussian_filter(L, 1.0) > 0.42) & (YY > 930) & nd.binary_erosion(p, iterations=3)
    dp = nd.binary_opening(dp, iterations=1)
    lab, n = nd.label(dp)
    keep = np.zeros(n + 1, bool); keep[1:] = nd.sum(dp, lab, np.arange(1, n + 1)) > 10
    dp = nature.clump_edge(keep[lab], np.random.default_rng(403), step=(2, 4), radius=(1.0, 2.5), out=0.8) & p
    sh.fill(upm(dp & shadow), mode='white')
    lay(sh, dp & shadow, 0.08)
    nature.scallops(sh, shadow & (YY > 860), P, np.random.default_rng(402), step=(3, 6), bulge=0.3,
                    pressure=0.2, skip=0.4, seed=4100)
    # the path's edges: broken, the moss spilling over them
    f = nd.gaussian_filter(p.astype(np.float32), 1.5)
    prep.ink_contour(sh, f, min_len=20, min_run=5, tol=0.6, simplify_first=True, piece=10, pen='maru',
                     pressure=0.35, to_page=P, seed=400,
                     keep=lambda Q: np.random.default_rng(int(Q[0, 0] * 7 + Q[0, 1])).random(len(Q)) > 0.0)
    # the left bank's lip over the lower path: one firm, broken G-pen line, so bank and path part
    gl = nd.gaussian_filter(p.astype(np.float32), 2.0)
    for Pl in geom.outlines(gl, 0.5, 40):
        Pl = np.asarray(Pl, float)
        sel = (Pl[:, 1] > 900) & (Pl[:, 0] < np.interp(Pl[:, 1], [900, 1085], [930, 960]))
        idx = np.nonzero(sel)[0]
        if len(idx) < 10:
            continue
        for run in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
            if len(run) > 10:
                FR.line(sh, [tuple(q) for q in Pl[run][::3]], pen='g_pen', pressure=0.55, taper=(0.4, 0.8), seed=4500)
    # a few pebbles in the sunlit patches, smaller and fewer further away
    rng = np.random.default_rng(44)
    ys, xs = np.nonzero(p & ~shadow & (YY > 880))
    for i in rng.choice(len(xs), size=40, replace=False):
        x, y = xs[i], ys[i]
        r = 1.2 + 2.5 * (y - 880) / 200
        sh.stroke([P(x - r, y), P(x, y + r * 0.4), P(x + r, y)], pen='maru', pressure=0.3, taper=(0.3, 0.3),
                  seed=4400 + int(i) % 1000)


# ------------------------------------------------------------------ roots (hand placed, ref px)
# centre line (ref px), half width at the start and the end, lit (paper) or in shade (tone)
ROOTS = [
    dict(c=[(1440, 818), (1400, 840), (1367, 870), (1333, 887), (1300, 893), (1267, 898), (1240, 905), (1213, 917),
            (1187, 937), (1167, 947), (1133, 963), (1100, 973), (1067, 987), (1035, 995)], w=(11, 5), lit=True),
    dict(c=[(1333, 890), (1328, 912), (1320, 947), (1313, 973), (1300, 1000), (1285, 1030)], w=(12, 6), lit=True),
    dict(c=[(1300, 995), (1267, 1000), (1240, 1008), (1213, 1013), (1187, 1023), (1160, 1037), (1120, 1060),
            (1090, 1080)], w=(8, 5), lit=True),
    # the left trunk's roots (read off the reference): one main root runs out of the trunk's flare down to the
    # path, the others branch off it. Each branch starts inside its parent and the parent is drawn last, so the
    # joins are hidden; the main root starts inside the trunk and is clipped by it, so it grows out of the trunk.
    dict(c=[(598, 892), (590, 930), (600, 975), (615, 1030), (628, 1085)], w=(10, 2), lit=False),
    dict(c=[(648, 918), (652, 965), (675, 1015), (720, 1055), (760, 1085)], w=(10, 2), lit=False),
    dict(c=[(708, 955), (740, 995), (800, 1045), (860, 1082)], w=(8, 1.5), lit=False),
    dict(c=[(500, 780), (535, 820), (565, 857), (600, 890), (645, 917), (700, 952), (760, 985), (830, 1010),
            (900, 1032), (960, 1046)], w=(18, 1.5), lit=False),
]


def FR_mask(poly):
    """A page-size bool mask of a ref-px polygon (scallops then work in page px, to_page=None)."""
    return FR.poly(poly, smooth=0)


def root(sh, c, w, lit, seed):
    C = geom.catmull(np.array(c, float), 8)
    nr = geom.normals(C)
    t = np.linspace(0, 1, len(C))
    rn = np.random.default_rng(seed + 9)
    knob = 1 + 0.28 * nd.gaussian_filter1d(rn.normal(0, 1, len(C)), 6) / 0.16
    hw = ((w[0] + (w[1] - w[0]) * t) * np.clip(knob, 0.7, 1.4))[:, None]
    up_ = C + nr * hw; dn = C - nr * hw
    if nr[:, 1].mean() > 0:                      # make `up_` the upper edge
        up_, dn = dn, up_
    poly = np.vstack([up_, dn[::-1]])
    pp = rpoly(poly)
    sh_dn = dn + np.array([0.0, 1.0]) * hw * 1.3                 # the shadow the root casts on the bank below
    tone(sh, rpoly(np.vstack([dn, sh_dn[::-1]])), level=0.7, lpi=LPI, soft_mm=0.6)
    sh.fill(pp, mode='white')
    lower = np.vstack([C, dn[::-1]])
    tone(sh, rpoly(lower), level=0.30 if lit else 0.7, lpi=LPI)
    if not lit:
        tone(sh, rpoly(np.vstack([up_, C[::-1]])), level=0.42, lpi=LPI)
    FR.line(sh, dn, pen='g_pen', pressure=0.55, taper=(0.4, 1.0), seed=seed)
    if not lit:                                                 # in shade: the top catches a thin rim of light
        FR.line(sh, up_, pen='maru', pressure=0.3, taper=(0.4, 1.0), seed=seed + 1)
        FR.line(sh, up_ - nr * 0 + (dn - up_) * 0.12, pen='white', mode='white', pressure=0.12, taper=(0.6, 1.2),
                seed=seed + 2)
    else:                                                       # moss over the top: a clumpy edge, broken
        nature.scallops(sh, FR_mask(poly), None, np.random.default_rng(seed), step=(4, 7), bulge=-0.3,
                        keep=None, pressure=0.25, seed=seed * 10)
    # bark: a few short lines along the root
    rng = np.random.default_rng(seed + 3)
    for j in range(len(C) // 25):
        i = rng.integers(2, len(C) - 12)
        off = rng.uniform(-0.4, 0.4)
        FR.line(sh, (C[i:i + 10] + nr[i:i + 10] * hw[i:i + 10] * off), pen='maru', pressure=0.18, taper=(0.5, 0.5),
                seed=seed + 20 + j)


def roots(sh):
    # roots grow out of the trunk and from under the sunlit moss: both cover their starts
    with sh.clip(~upm(Z['near'] | (LIT_MOSS & (XX < 700)))):
        for k, r in enumerate(ROOTS):
            root(sh, r['c'], r['w'], r['lit'], 500 + 10 * k)


# the right rock: a slab leaning back under the mossy bank, its face crossed by a band of sunlight broken by
# leaf shadows; the bottom hidden by the plants (ref px)
ROCK_R = [(1318, 1020), (1335, 975), (1352, 930), (1368, 905), (1420, 896), (1475, 900), (1505, 925), (1520, 965),
          (1522, 1020), (1505, 1085), (1312, 1085)]
ROCK_LIT = [(1350, 940), (1378, 916), (1430, 904), (1462, 906), (1462, 921), (1428, 940), (1408, 968), (1382, 982),
            (1356, 990)]


# ROCK=helper (default) builds the rocks with nature.rock (faceted planes, plane-border lines, cracks);
# ROCK=old keeps the round-10 drawing (one graded tone plus form arcs), for comparison
ROCK = os.environ.get('ROCK', 'helper')


def rocks(sh):
    lab, n = nd.label(Z['rock'])
    cx = nd.center_of_mass(Z['rock'], lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = [c[1] < 350 for c in cx]
    m = smooth(keep[lab], 2.0)
    pale = smooth(m & (nd.gaussian_filter(L, 1.5) > 0.55), 1.5)
    if ROCK == 'helper':
        # the small rocks on the left bank: three planes each, the pale tops left as sunlit paper
        lab2, n2 = nd.label(m)
        for i in range(1, n2 + 1):
            nature.rock(sh, lab2 == i, FR, np.random.default_rng(610 + i), planes=3, tones=(0.3, 0.75),
                        cracks=1, ground_shadow=0.0, sunlit=pale & (lab2 == i), seed=6100 + 100 * i)
    else:
        pm_ = upm(m)
        sh.fill(pm_, mode='white')
        tone(sh, pm_, level=0.55, lpi=LPI)
        sh.fill(upm(pale), mode='white')
        prep.ink_outline(sh, upm(pale), pen='maru', pressure=(0.2, 0.4), seed=610)
        prep.ink_outline(sh, pm_, pen='g_pen', pressure=(0.4, 0.8), seed=600)
    right_rock(sh)


MOSS_CAP = [(1325, 870), (1540, 870), (1540, 925), (1515, 912), (1495, 902), (1470, 898), (1440, 896),
            (1410, 898), (1385, 902), (1365, 910), (1348, 930), (1333, 960)]


def right_rock(sh):
    rp = np.asarray(FR.poly(ROCK_R, smooth=6))
    # the sunlit band, taken from the reference: warm and light on the rock's face
    Lr = nd.gaussian_filter(L, 1.0)
    band = (Lr > 0.5) & (R_ > B_) & (XX > 1335) & (XX < 1480) & (YY > 895) & (YY < 1010)
    lit_r = smooth(nd.binary_closing(band, iterations=1), 0.8)
    lit = upm(lit_r) & rp
    if ROCK == 'helper':
        # a boulder in four faceted planes, lit from the upper left; the sunlit band stays paper. Only the
        # left edge is outlined: the top is under the moss, the bottom in the plants
        m = nature.poly_mask(ROCK_R, (RH, RW))
        m = smooth(m, 3.0)
        nature.rock(sh, m, FR, np.random.default_rng(632), light=(-0.6, -0.8), planes=4, tones=(0.62, 0.92),
                    cracks=3, ground_shadow=0.0, sunlit=lit_r & m, seed=6300, facets=10,
                    outline_keep=lambda Q: (Q[:, 0] < 1372) & (Q[:, 1] > 905))
        prep.ink_outline(sh, lit, pen='maru', pressure=(0.15, 0.3), seed=631, min_len=6)
        moss_cap(sh, rp, lit)
        return
    sh.fill(rp, mode='white')
    # a boulder, not a slab: the tone deepens away from the sunlit upper left, so the form turns
    Yp, Xp = np.mgrid[:H, :W]
    lx, ly = FR.P(1385, 925)
    d = np.hypot(Xp - lx, (Yp - ly) * 1.1) / (S * 150)
    tone(sh, rp & ~lit, level=np.clip(0.42 + 0.4 * d, 0.42, 0.85).astype(np.float32), lpi=LPI)
    # form lines on the shadow side: arcs round the boulder's centre, broken, only where the rock is in shade
    rng = np.random.default_rng(632)
    vis = rp & ~nd.binary_dilation(lit, iterations=4)
    for k in range(7):
        r = rng.uniform(75, 120)
        a0, a1 = np.radians(rng.uniform(-40, -5)), np.radians(rng.uniform(25, 70))
        aa = np.linspace(a0, a1, 14)
        pts = FR.pts(np.c_[1418 + r * np.cos(aa), 1000 + 0.8 * r * np.sin(aa)])
        effects.ink_visible(sh, pts, vis, margin=2, pen='maru', pressure=rng.uniform(0.25, 0.4),
                            taper=(0.5, 0.8), seed=6320 + k)
    # the leaf shadows on the sunlit band, from the reference: dark stripes and spots
    prep.ink_outline(sh, lit, pen='maru', pressure=(0.15, 0.3), seed=631, min_len=6)
    # outline: only the slab's left edge stands clear; its top is under the moss, its bottom in the plants
    f = nd.gaussian_filter(rp.astype(np.float32), 1.5)
    prep.ink_contour(sh, f, min_len=20, min_run=6, tol=0.6, simplify_first=True, piece=30, pen='g_pen',
                     pressure=0.7, keep=lambda Q: geom.normals(Q)[:, 0] < -0.25, seed=640)
    moss_cap(sh, rp, lit)


def moss_cap(sh, rp, lit):
    # the mossy bank hangs over the rock's top: paper moss with a clumpy lower edge and its shadow on the rock
    cap = nature.clump_edge(np.asarray(FR.poly(MOSS_CAP, smooth=4)), np.random.default_rng(650), step=(6, 11),
                            radius=(6.0, 12.0), keep=lambda Q: Q[:, 1] > FR.P(0, 895)[1])
    shade = nd.binary_dilation(cap, iterations=6) & ~cap & rp & ~lit
    tone(sh, shade & ~cap, level=0.8, lpi=LPI, soft_mm=0.8)
    sh.fill(cap, mode='white')
    tone(sh, cap, level=0.12, lpi=LPI)
    rng = np.random.default_rng(651)
    nature.scallops(sh, cap, None, rng, step=(7, 12), bulge=0.4, pressure=0.35, seed=6600,
                    keep=lambda Q: Q[:, 1] > FR.P(0, 890)[1])
    nature.moss(sh, cap, None, rng, density=(0.0004, 0.002), size=(4.0, 7.0), seed=6700)


# ------------------------------------------------------------------ ferns and plants (drawn)
# rachis points tip -> base (ref px), longest pinna (ref px), lit share
FERNS = [
    dict(r=[(50, 802), (82, 855), (95, 910), (100, 965), (102, 1020), (105, 1085)], plen=58, lit=0.55, seed=1),
    dict(r=[(395, 865), (350, 877), (300, 910), (260, 940), (225, 980), (190, 1030), (165, 1085)], plen=48,
         lit=0.9, seed=2),
    dict(r=[(520, 995), (450, 990), (390, 1000), (330, 1020), (280, 1050), (250, 1085)], plen=38, lit=0.9, seed=3),
    dict(r=[(1725, 800), (1760, 830), (1790, 870), (1815, 910), (1835, 960), (1850, 1010), (1865, 1060),
            (1870, 1085)], plen=62, lit=0.6, seed=4),
    dict(r=[(1550, 891), (1610, 910), (1660, 940), (1700, 975), (1740, 1020), (1770, 1060), (1780, 1085)],
         plen=42, lit=0.8, seed=5),
]


def frond(sh, rachis, plen, lit=0.8, seed=0, angle=64, width=0.36, gap=1.1, shade_level=0.5, oval=False, start=0.10,
          under=0.3):
    """One fern frond. Pinnae alternate along the rachis, lance-shaped, angled `angle` degrees off the rachis
    toward the tip and curving forward, longest a third of the way up, with a gap between neighbours.
    The base part (1 - lit of the length) is in shade: tone, no midrib."""
    rng = np.random.default_rng(seed)
    C = geom.catmull(np.array(rachis[::-1], float), 10)          # base -> tip
    Q = geom.resample(C, 1.0)[0]
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
    total = s[-1]
    FR.line(sh, rachis[::-1], pen='g_pen', pressure=0.3, taper=(0.2, 3.0), seed=seed * 100)
    an = np.radians(angle)
    sp = total * start
    k = 0
    while sp < total * 0.97:
        t = sp / total
        env = min(1.0, (t - 0.04) / 0.26) * min(1.0, (1 - t) / 0.7)
        l = plen * max(env, 0.10) * rng.uniform(0.92, 1.06)
        w = width * l
        i = min(max(int(np.searchsorted(s, sp)), 1), len(Q) - 2)
        base = Q[i]
        T = Q[i + 1] - Q[i - 1]; T = T / np.hypot(*T)
        Nn = np.array([-T[1], T[0]])
        for side in (1, -1):
            b0 = base + T * (0.5 * w * gap * 0.5 * (side > 0))
            ax = T * np.cos(an) + Nn * side * np.sin(an)
            uu = np.linspace(0, 1, 12)
            bend = (T - ax * (T @ ax)) * 0.12 * l                  # curve forward, toward the tip
            cen = b0[None] + ax[None] * (uu[:, None] * l) + bend[None] * uu[:, None] ** 2
            hw = w * 0.5 * (np.sin(np.pi * uu) ** 0.75 * (1 - 0.25 * uu) if oval else
                            np.where(uu < 0.25, (uu / 0.25) ** 0.5, ((1 - uu) / 0.75) ** 0.85))
            hw[0] = w * 0.12
            d = np.gradient(cen, axis=0); d /= np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9
            nrm = np.c_[-d[:, 1], d[:, 0]]
            poly = np.vstack([cen + nrm * hw[:, None], (cen - nrm * hw[:, None])[::-1]])
            pp = rpoly(poly)
            litp = t > 1 - lit
            sh.fill(pp, mode='white')
            if not litp:
                tone(sh, pp, level=shade_level, lpi=LPI)
            elif under and l > 12:
                # the underside half of a lit pinna in shadow (the reference's two-tone leaflets)
                lo = 1 if (nrm[:, 1] * hw).sum() > 0 else -1
                half = np.vstack([cen + lo * nrm * hw[:, None], cen[::-1]])
                tone(sh, rpoly(half), level=under, lpi=LPI)
            sh.stroke(pp + pp[:1], pen='maru', pressure=0.3 if litp else 0.22, taper=(0, 0), seed=seed * 100 + k)
            if litp and l > 18:
                FR.line(sh, cen[1:9], pen='maru', pressure=0.14, taper=(0.3, 1.0), seed=seed * 100 + 50 + k)
            k += 1
        sp += w * gap


# broadleaf plants: a stem with oval leaflets in pairs (ref px, tip -> base)
PLANTS = [dict(r=[(1535, 975), (1540, 1010), (1546, 1050), (1550, 1088)], plen=70, seed=11),
          dict(r=[(1440, 990), (1442, 1030), (1446, 1088)], plen=58, seed=12),
          dict(r=[(185, 808), (184, 850), (182, 900), (180, 945)], plen=42, seed=13),
          dict(r=[(612, 722), (604, 755), (596, 790), (592, 812)], plen=34, seed=14)]


# ferns and plants in shadow behind the lit ones (dark green over the black in the reference): tone only
FERNS_BACK = [dict(r=[(0, 960), (40, 990), (80, 1030), (110, 1085)], plen=40, seed=21),
              dict(r=[(360, 1000), (320, 1030), (290, 1060), (280, 1085)], plen=34, seed=22),
              dict(r=[(1920, 880), (1890, 940), (1870, 1000), (1860, 1085)], plen=55, seed=23),
              dict(r=[(1600, 990), (1660, 1020), (1710, 1060), (1730, 1085)], plen=40, seed=24)]
PLANTS_BACK = [dict(r=[(640, 1000), (600, 1030), (570, 1060), (560, 1085)], plen=40, seed=25),
               dict(r=[(1840, 770), (1870, 820), (1890, 870)], plen=30, seed=26)]


def ferns(sh):
    for f in FERNS_BACK:
        frond(sh, f['r'], f['plen'] * 1.2, 0.0, f['seed'], shade_level=0.55)
    for p in PLANTS_BACK:
        frond(sh, p['r'], p['plen'], 0.0, p['seed'], angle=72, width=0.48, gap=1.5, oval=True, start=0.2,
              shade_level=0.55)
    for f in FERNS:
        frond(sh, f['r'], f['plen'] * 1.2, f['lit'], f['seed'])
    for p in PLANTS:
        frond(sh, p['r'], p['plen'], 0.95, p['seed'], angle=72, width=0.48, gap=1.5, oval=True, start=0.2)


# ------------------------------------------------------------------ butterflies (hand placed, ref px)
BUTTERFLIES = [((488, 934), 27, -0.2), ((1528, 946), 29, 0.15), ((1312, 878), 16, 0.2), ((1100, 820), 15, -0.1),
               ((1162, 631), 8, 0.0), ((1223, 626), 9, 0.2), ((1298, 718), 8, 0.1), ((852, 425), 7, 0.0)]


def butterfly(sh, c, r, tilt, seed):
    cx, cy = c
    ca, sa = np.cos(tilt), np.sin(tilt)
    rot = lambda x, y: (cx + x * ca - y * sa, cy + x * sa + y * ca)
    # wings raised in a V, seen from the side: the near pair large, the far pair peeking out behind
    fore = [(0.03, 0.0), (0.12, -0.45), (0.45, -0.92), (0.92, -0.95), (0.86, -0.5), (0.25, 0.02)]
    hind = [(0.04, 0.04), (0.48, 0.08), (0.5, 0.36), (0.3, 0.52), (0.08, 0.38)]
    mirror = lambda w, k: [(-x * k, y * k) for x, y in w]
    # far wings first (a little smaller: the body is turned), then the near ones
    wings = [mirror(hind, 0.85), mirror(fore, 0.85), hind, fore]
    shapes = [FR.poly([rot(x * r, y * r) for x, y in w], smooth=2) for w in wings]
    m = np.logical_or.reduce(shapes)
    L0 = float(nd.gaussian_filter(L, 6)[int(cy), int(cx)])
    if L0 > 0.35:                                      # on a light ground: a thin paper gap so it lifts off
        sh.fill(nd.binary_dilation(m, iterations=2), mode='white')
    for k, w in enumerate(wings):
        pm_ = FR.poly([rot(x * r, y * r) for x, y in w], smooth=2)
        sh.fill(pm_, mode='white')
        prep.ink_outline(sh, pm_, pen='maru', pressure=(0.18, 0.3), seed=seed + k, min_len=4)
    FR.line(sh, [rot(0, -0.2 * r), rot(0, 0.42 * r)], pen='g_pen', pressure=0.3, seed=seed + 5)
    # a few sparkles round the big ones
    if r > 15:
        rng = np.random.default_rng(seed)
        for j in range(4):
            a_ = rng.uniform(0, 2 * np.pi); d_ = rng.uniform(1.4, 2.0) * r
            q = (cx + np.cos(a_) * d_, cy + np.sin(a_) * d_)
            sh.fill(FR.disc(q, rng.uniform(0.8, 1.4)), mode='white')


def butterflies(sh):
    for k, (c, r, tl) in enumerate(BUTTERFLIES):
        butterfly(sh, c, r, tl, 800 + 10 * k)


def draw(sh):
    t0 = time.time()
    background(sh); print('back', round(time.time() - t0))
    all_trunks(sh); print('trunks', round(time.time() - t0))
    shafts(sh); print('shafts', round(time.time() - t0))
    ng = ground(sh); path(sh); print('ground', ng, round(time.time() - t0))
    rocks(sh); roots(sh)
    ferns(sh); print('ferns', round(time.time() - t0))
    butterflies(sh)


if __name__ == '__main__':
    t0 = time.time()
    sh = Sheet(W, H, px_per_mm=PPM, journal=sys.argv[1] if len(sys.argv) > 1 else None, seed=7)
    with sh.clip(PANEL):
        draw(sh)
    effects.border(sh, PANEL, 0.8)
    sh.png('panel.png')
    print('strokes', sh.stats['strokes'], round(time.time() - t0), 's')
