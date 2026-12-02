"""Head-angles sheet: a bob-haired girl from six angles, re-inked from Michael's reference sheet.

Decisions, before drawing (the reference is already black-and-white manga line art, so the job is an inker's
re-inking, not a colour translation):

  * Primary: the hair (it is most of every frame and carries the angle), then eyes and face lines. Secondary:
    the T-shirt, drawn with lines and one stipple shadow, nothing more.
  * Hair: `manga.hair.draw`: stipple (noise) tone in three flat steps by the reference's value, darker toward
    the underside and the back; solid black only where the reference is black; strand lines along the flow
    read from the reference; the light as tapered white slivers lying along the strands, not traced spots.
  * Lines: the reference's own line art, followed into pen strokes (`trace.ink_line_art`): maru for thin inner
    lines, G-pen where the line is heavier (outline, lashes). Stipple specks are not lines.
  * Skin and cloth: paper. Shadows (neck, under the chin, cloth folds) are one stipple tone each with a hard edge,
    as in the reference.
  * Frames: ruled borders from the reference's own boxes.

    python3 manga/examples/head_angles/panel.py [page.jsonl]
    python3 -m manga.build manga/examples/head_angles/panel.py --print 2
"""
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import Sheet, Frame, tone, trace, effects, hair, hatch  # noqa: E402

REF = os.path.join(HERE, '..', '..', 'references', 'head-angles.png')
ref = np.asarray(Image.open(REF).convert('L'), np.float32) / 255
RH, RW = ref.shape
W, PPM = 2912, 8.0
S = (W - 160) / RW
H = int(round(RH * S)) + 160
LPI = 60
FR = Frame((W, H), (RW, RH), (80, 80), S, lpi=LPI)
L = ref
Lf = nd.gaussian_filter(L, 0.7)
Lb = nd.gaussian_filter(L, 3.0)
KIND = os.environ.get('KIND', 'dot')                 # the stipple of the reference: 'dot' read better than 'noise'
HAIR_TONES = (0.88, 0.74, 0.6, 0.46, 0.28)           # the last: the lit rim, a light stipple
HAIR_LEVELS = (0.18, 0.32, 0.5, 0.64)
# Michael's colour version of the same sheet (same drawing, 1920x1080, resized onto the B&W one): its flat colours
# separate hair, skin, skin shadow and cloth shadow cleanly, where the B&W stipple only gives a blurred grey
COLOUR_REF = os.path.join(HERE, '..', '..', 'references', 'head-angles-colour.png')
USE_COLOUR = os.environ.get('COLOUR', '1') == '1' and os.path.exists(COLOUR_REF)
if USE_COLOUR:
    _c = np.asarray(Image.open(COLOUR_REF).convert('RGB').resize((RW, RH), Image.LANCZOS), np.float32) / 255
    _mx, _mn = _c.max(2), _c.min(2)
    CV = nd.gaussian_filter(_mx, 1.0)                                   # value
    CS = nd.gaussian_filter((_mx - _mn) / (_mx + 1e-6), 1.5)            # saturation
    _r, _g, _b = _c[..., 0], _c[..., 1], _c[..., 2]
    BLUE = nd.gaussian_filter(_b - _r, 1.5)                             # cloth shade is bluish, skin is warm
HATCH = os.environ.get('HATCH', 'tone')              # 'tone': ruled line tone (closest to the reference's fine hatch); 'pen': loose hand hatching
CLOTH_LEVEL = 0.1                                    # the shirt's folds: a light stipple, as on the sheet
HATCH_ANGLE = float(os.environ.get('HATCH_ANGLE', '-55'))


def frames():
    """The six frame boxes, from the long dark rows and columns of the reference (ref px)."""
    dark = L < 0.45
    rows = np.nonzero(dark.mean(1) > 0.85)[0]
    cols = np.nonzero(dark.mean(0) > 0.85)[0]

    def runs(v):
        out, s = [], None
        for a, b in zip(v, list(v[1:]) + [None]):
            s = a if s is None else s
            if b is None or b != a + 1:
                out.append((s + a) / 2); s = None
        return out
    return runs(rows), runs(cols)


# the eyes, read off tools.gridcrop (centre x, y, radius x, y; ref px). Their lash bands and iris tops touch the
# fringe, so by darkness alone they join the hair; they are cut out of it by hand and drawn as eyes.
EYES = [(270, 222, 34, 28), (410, 222, 34, 28),          # front
        (843, 224, 24, 28), (940, 212, 36, 30),          # three-quarter
        (1660, 225, 22, 26),                             # profile
        (1540, 662, 32, 18), (1640, 660, 32, 18)]        # looking up
YY, XX = np.mgrid[:RH, :RW]


def eye_mask(grow=1.0, top=1.0):
    """The eye ellipses; `top` < 1 cuts each ellipse's top off at that fraction of its radius, so the fringe just
    above the lash line stays hair."""
    m = np.zeros((RH, RW), bool)
    for cx, cy, rx, ry in EYES:
        m |= (((XX - cx) / (rx * grow)) ** 2 + ((YY - cy) / (ry * grow)) ** 2 <= 1) & (YY > cy - ry * top)
    return m


def zones():
    # hair: the big dark masses (the darkest large parts of each frame), closed so strands and slivers stay inside
    big = nd.gaussian_filter(L, 6) < 0.5
    lab, n = nd.label(big)
    area = nd.sum(big, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area > 6000
    hair_m = nd.binary_closing(keep[lab], iterations=4)
    hair_m = nd.binary_fill_holes(hair_m & ~(nd.gaussian_filter(L, 4) > 0.8)) & ~(nd.gaussian_filter(L, 6) > 0.75)
    hair_m = nd.binary_opening(hair_m, iterations=2)
    # the hair's dark extends a little past the soft mask: take the dark pixels touching it too
    hair_m |= nd.binary_dilation(hair_m, iterations=3) & (Lf < 0.4)
    # and the stippled rim between the soft mask and the hair's outline (grey once the specks are blurred)
    hair_m |= nd.binary_dilation(hair_m, iterations=7) & (nd.gaussian_filter(L, 2.0) < 0.72)
    # but not into the eyes, whose lash band and iris top touch the fringe: an eye is dark only in a small patch,
    # so seen through a wide blur it is much lighter than hair
    hair_m &= ~eye_mask(1.08, top=0.7)
    # paper that reaches into the hair from the face or the background (the slits between fringe locks, the
    # forehead under the fringe tips) is not hair, even where the soft mask closed over it; light patches held
    # inside the hair (the highlights) are not connected to that paper and stay
    light = nd.gaussian_filter(L, 1.0) > 0.8
    lab, n = nd.label(light)
    area = nd.sum(light, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area > 20000
    # a patch of paper cut off from the face only by a thin line (a brow line under the fringe) is paper too:
    # a highlight has hair all round it, wider than a line
    near = nd.binary_dilation(keep[lab], iterations=5)
    touch = np.zeros(n + 1, bool)
    touch[np.unique(lab[near & light])] = True
    keep |= touch & np.r_[False, area >= 60]
    hair_m &= ~nd.binary_dilation(keep[lab], iterations=1)
    hair_m = nd.binary_opening(hair_m, iterations=2)
    if USE_COLOUR:
        hair_m = colour_hair()
    # line art: thin marks darker than what is round them (so faint lines count too: nose, mouth, folds),
    # outside the hair's inside; stipple specks (tiny components) are not lines
    local = nd.uniform_filter(L, 9)
    lines = ((Lf < 0.5) | ((Lf < 0.78) & (Lf < local - 0.12))) & ~nd.binary_erosion(hair_m, iterations=3)
    lab, n = nd.label(lines, structure=np.ones((3, 3)))
    area = nd.sum(lines, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area >= 12
    lines = keep[lab]
    # the hair's edge is inked by manga.hair as one smooth outline: its traced copy would double it
    lines &= ~nd.binary_dilation(hair_m, iterations=6 if USE_COLOUR else 2)
    if USE_COLOUR:
        # inside an iris nothing is a line: its dark top and pupil are drawn by the eye pass (the line tracer would
        # fill them as one black blob)
        ic = eye_mask(1.05) & (CS > 0.45) & (BLUE < -0.15) & (CV > 0.3)
        ic = nd.binary_fill_holes(nd.binary_closing(ic, iterations=3)) & eye_mask(1.05)
        lines &= ~nd.binary_erosion(ic, iterations=3)            # the iris's own rim stays a line
        # the faint rim line just outside the hair breaks into dashes when traced; short pieces there are dropped
        near = nd.binary_dilation(hair_m, iterations=16)
        lab, n = nd.label(lines, structure=np.ones((3, 3)))
        area = nd.sum(lines, lab, np.arange(1, n + 1))
        inside = nd.sum(lines & near, lab, np.arange(1, n + 1))
        drop = np.zeros(n + 1, bool); drop[1:] = (area < 60) & (inside > 0.8 * area)
        lines &= ~drop[lab]
    # the frame borders are ruled separately
    ys, xs = frames()
    yy, xx = np.mgrid[:RH, :RW]
    for v in ys:
        lines &= np.abs(yy - v) > 9
    for v in xs:
        lines &= np.abs(xx - v) > 9
    # stipple shadows outside the hair: places that read grey once the specks are blurred, minus the lines
    grey = (nd.gaussian_filter(L, 4) < 0.9) & ~nd.binary_dilation(lines, iterations=5) & \
        ~nd.binary_dilation(hair_m, iterations=6)
    grey = nd.binary_opening(grey, iterations=3)
    # a shadow is a shape with a clean edge, not a ragged patch: smooth its edge and drop the crumbs
    grey = nd.gaussian_filter(grey.astype(np.float32), 3.0) > 0.5
    lab, n = nd.label(grey)
    area = nd.sum(grey, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area >= 300
    grey = keep[lab]
    # a shadow runs up to the line that casts it (under the jaw, along a fold), with no paper slit before it
    grey |= nd.binary_dilation(grey, iterations=6) & ~nd.binary_dilation(lines, iterations=1) & \
        nd.binary_dilation(lines, iterations=6) & ~nd.binary_dilation(hair_m, iterations=3) & \
        (nd.gaussian_filter(L, 2) < 0.93)
    grey = nd.binary_closing(grey, iterations=2) & ~lines
    for v in ys:
        grey &= np.abs(yy - v) > 8
    for v in xs:
        grey &= np.abs(xx - v) > 8
    # small dark-grey places held inside lines: irises, the pupils' surround, the ear's hollow
    small = (nd.gaussian_filter(L, 2.0) < 0.62) & ~hair_m & ~lines
    small = nd.binary_opening(small, iterations=1)
    lab, n = nd.label(small)
    area = nd.sum(small, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = (area >= 20) & (area < 3000)
    small = keep[lab]
    if USE_COLOUR:
        grey, levels = colour_shadows(hair_m, lines, ys, xs)
        # the small grey pieces are eye and ear parts (coloured), never the white shirt
        small &= (CS > 0.12) & ~(grey[0] | grey[1])
        return hair_m, lines, grey, small, levels
    return hair_m, lines, grey, small, None


def colour_hair():
    """The hair from the colour sheet: its flat dark colour gives the exact silhouette, fringe slits and lock
    ends, with no stipple to blur it; holes are filled except where the sheet is light (skin, background)."""
    dark = nd.binary_closing(CV < 0.42, iterations=2)
    lab, n = nd.label(dark)
    area = nd.sum(dark, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area > 6000
    h = nd.binary_fill_holes(keep[lab]) & ~nd.binary_opening(CV > 0.75, iterations=2)
    h &= ~eye_mask(1.08, top=0.7)
    # but the ellipse's outer ends reach past the eye into the side locks: give those back, or the lock shows a
    # white notch (dark there, and beyond the lash wing)
    side = np.zeros((RH, RW), bool)
    for cx, cy, rx, ry in EYES:
        side |= (np.abs(XX - cx) > 0.92 * rx) & (np.abs(YY - cy) < ry * 1.1)
    h |= side & eye_mask(1.08, top=0.7) & (CV < 0.3) & nd.binary_dilation(h, iterations=3)
    # the thin outer rim line beyond the sheen is not hair mass: kept, it broke the outline into dashes
    h = nd.binary_opening(h, iterations=2)
    # the hair's lit rim is a lighter blue in the colour sheet (a light stipple on the B&W one): it is hair too
    rim = (BLUE > 0.08) & (CV < 0.75) & (CS > 0.2) & nd.binary_dilation(h, iterations=14) & ~h
    h |= nd.binary_opening(rim, iterations=1)
    h = nd.binary_closing(h, iterations=1)
    lab, n = nd.label(h)
    area = nd.sum(h, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area > 400
    return keep[lab]


def colour_shadows(hair_m, lines, ys, xs):
    """Skin and cloth shadows read from the colour sheet: skin shadow is the deep warm skin (saturated, darker),
    cloth shadow the blue in the white shirt. Each is one flat shape with a clean edge; the level is one step,
    a little darker for the deep skin shadow (under the chin, the neck looking up)."""
    skin_sh = (CS > 0.33) & (CV < 0.9) & (BLUE < -0.1) & (CV > 0.45)
    cloth_sh = (BLUE > 0.035) & (CS > 0.05) & (CV > 0.6)
    out = []
    for m in (skin_sh, cloth_sh):
        m = m & ~nd.binary_dilation(hair_m, iterations=2) & ~lines
        m = nd.binary_opening(m, iterations=2)
        m = nd.gaussian_filter(m.astype(np.float32), 2.0) > 0.5
        lab, n = nd.label(m)
        area = nd.sum(m, lab, np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = area >= 120
        m = keep[lab] & ~lines
        yy, xx = np.mgrid[:RH, :RW]
        for v in ys:
            m &= np.abs(yy - v) > 8
        for v in xs:
            m &= np.abs(xx - v) > 8
        out.append(m)
    skin_sh, cloth_sh = out
    cloth_sh &= ~skin_sh
    deep = skin_sh & (CV < 0.78)
    levels = np.where(deep, 0.34, np.where(skin_sh, 0.24, CLOTH_LEVEL)).astype(np.float32)
    return (skin_sh, cloth_sh), levels


def draw(sh):
    t0 = time.time()
    hair_m, lines, big, small, clv = zones()
    # shadows on skin and cloth: one stipple step each, by value
    Lg = nd.gaussian_filter(L, 2.5)
    lv = np.select([Lg < 0.55, Lg < 0.78], [0.5, 0.26], 0.14).astype(np.float32)
    small_lv = lv
    if clv is not None:
        lv = clv
    # the reference hatches its skin and cloth shadows by hand: fine pen strokes on a slant, which end on their
    # own at the shadow's edge (a ruled line tone would be cut there); the small grey places inside the eyes and
    # the ear stay tone
    if HATCH == 'pen' and clv is None:
        hatch(sh, FR.up(np.where(big, lv, 0).astype(np.float32)), FR.upm(big, soft=1.0), pen='maru',
              angle=HATCH_ANGLE, spacing_mm=0.24, layers=((0.05, 0.0),), pressure=(0.12, 0.32),
              stroke_mm=(6.0, 14.0), min_mm=0.6, jitter=0.05, angle_jitter=1.0, bow=0.05, seed=21)
    elif clv is not None:
        # the sheet hatches skin shadows and stipples cloth: line tone on the skin, a light dot tone on the shirt
        skin_sh, cloth_sh = big
        FR.lay(sh, skin_sh, lv, kind='line', angle=60.0)
        FR.lay(sh, cloth_sh, lv, kind=KIND)
    else:
        FR.lay(sh, big, lv, kind='line', angle=60.0)
    FR.lay(sh, small, small_lv, kind='line', angle=60.0)
    # the hair
    r = hair.draw(sh, L, hair_m, FR, np.random.default_rng(5), kind=KIND, tones=HAIR_TONES, levels=HAIR_LEVELS,
                  strand_spacing=13.0, strand_pressure=0.16)
    print('hair', r['strands'], 'strands', r['highlights'], 'highlights', round(time.time() - t0), 's')
    # the eyes: the lash bands and pupils solid where the reference is black
    em = eye_mask(1.05)
    Le = nd.gaussian_filter(L, 1.5)
    iris = nd.binary_opening(em & (Le < 0.72) & (Le > 0.22), iterations=1)
    if USE_COLOUR:
        # the colour sheet tells iris (warm, saturated), eye white and skin apart; the B&W grey alone takes the
        # hair's shadow round the eye for iris too
        em = em & ~hair_m
        iris = em & (CS > 0.45) & (BLUE < -0.15) & (CV > 0.3)
        iris = nd.binary_fill_holes(nd.binary_closing(iris, iterations=3)) & em
    sh.fill(FR.cov(iris), mode='white')
    if USE_COLOUR:
        # dark iris above, the lit lower iris a light grey: by the colour's value
        upper = iris & (CV <= 0.6)
        tone(sh, FR.upm(upper, soft=1.0), level=0.42, lpi=LPI)
        tone(sh, FR.upm(iris & ~upper, soft=1.0), level=0.18, lpi=LPI)
    else:
        tone(sh, FR.upm(iris, soft=1.0), level=0.42, lpi=LPI)
    # the lower iris is a light grey with the reflection in it, not paper
    low = em & (Le >= 0.72) & (Le < 0.9) & nd.binary_dilation(iris, iterations=4) & ~nd.binary_dilation(lines, iterations=1)
    low = nd.binary_opening(low, iterations=1)
    tone(sh, FR.upm(low, soft=1.0), level=0.2, lpi=LPI)
    eb = em & (nd.gaussian_filter(L, 1.0) < 0.22)
    if USE_COLOUR:
        eb = em & (nd.gaussian_filter(CV, 0.5) < 0.22)            # the lash line and pupil only: the iris is brown
    sh.fill(FR.cov(nd.binary_opening(eb, iterations=1)))
    # catch-lights: the white spots inside the iris stay paper
    cl = em & (nd.gaussian_filter(L, 1.0) > 0.85) & nd.binary_dilation(iris, iterations=3)
    if USE_COLOUR:
        cl = em & (CV > 0.92) & (CS < 0.15) & nd.binary_dilation(iris, iterations=2) & \
            ~nd.binary_dilation(~nd.binary_dilation(iris, iterations=2) & em, iterations=0)
    sh.fill(FR.cov(cl), mode='white')
    # the line art, over everything
    n, _ = trace.ink_line_art(sh, FR.upm(lines), pens=('maru', 'g_pen'), split_mm=0.3, even=0.6, weight=0.85,
                              min_px=1.0, smooth_px=2.5, seed=11)
    print('lines', n, round(time.time() - t0), 's')
    # frames
    ys, xs = frames()
    print('frame rows', [round(v) for v in ys], 'cols', [round(v) for v in xs])
    for i in range(0, len(ys) - 1, 2):
        for j in range(0, len(xs) - 1, 2):
            y0, y1, x0, x1 = ys[i], ys[i + 1], xs[j], xs[j + 1]
            effects.border(sh, FR.pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), 0.35)


if __name__ == '__main__':
    t0 = time.time()
    sh = Sheet(W, H, px_per_mm=PPM, journal=sys.argv[1] if len(sys.argv) > 1 else None, seed=7)
    draw(sh)
    sh.png(os.path.join(HERE, 'panel.png'))
    print('strokes', sh.stats['strokes'], round(time.time() - t0), 's')
