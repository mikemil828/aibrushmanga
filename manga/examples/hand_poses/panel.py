"""Hand-poses sheet: six hands (open palm, relaxed, peace sign, pointing, fist, holding a pencil), re-inked from
Michael's reference sheet.

Decisions, before drawing (the reference is clean manga line art with stipple cast shadows, so this is an inker's
re-inking):

  * Primary: the contour of each hand and the finger separations, since they carry the anatomy. The lines are
    the reference's own, followed into pen strokes (`trace.ink_line_art`): maru for the thin inner lines (palm
    creases, knuckles, nails), G-pen where the line is heavier (the outer contour).
  * Secondary: the cast shadows (between fingers, under the thumb, on the wrist, inside the fist), each one
    stipple tone with a hard, smoothed edge, by the reference's value: no gradients, no black.
  * The pencil is lines plus one tone step along its shaded side.
  * Frames: rounded ruled borders from the reference's own boxes. The handwritten labels are left off.

    python3 manga/examples/hand_poses/panel.py [page.jsonl]
    python3 -m manga.build manga/examples/hand_poses/panel.py --print 2
"""
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import Sheet, Frame, trace, effects  # noqa: E402

REF = os.path.join(HERE, '..', '..', 'references', 'hand-poses.png')
ref = np.asarray(Image.open(REF).convert('L'), np.float32) / 255
RH, RW = ref.shape
W, PPM = 2912, 8.0
S = (W - 160) / RW
H = int(round(RH * S)) + 160
LPI = 60
FR = Frame((W, H), (RW, RH), (80, 80), S, lpi=LPI)
L = ref
Lf = nd.gaussian_filter(L, 0.7)
KIND = os.environ.get('KIND', 'dot')
# Michael's colour version of the same sheet (1920x1080, resized onto the B&W one): its flat skin-shadow colour
# gives each cast shadow's exact shape, where the B&W stipple only gives a blurred grey
COLOUR_REF = os.path.join(HERE, '..', '..', 'references', 'hand-poses-colour.png')
USE_COLOUR = os.environ.get('COLOUR', '1') == '1' and os.path.exists(COLOUR_REF)
if USE_COLOUR:
    _c = np.asarray(Image.open(COLOUR_REF).convert('RGB').resize((RW, RH), Image.LANCZOS), np.float32) / 255
    _mx, _mn = _c.max(2), _c.min(2)
    CV = nd.gaussian_filter(_mx, 1.0)
    CS = nd.gaussian_filter((_mx - _mn) / (_mx + 1e-6), 1.5)
    PINK = nd.gaussian_filter(_c[..., 2] / (_c[..., 0] + 1e-6), 1.5)     # skin keeps its blue; the pencil's wood is orange

# the six frame boxes (x0, y0, x1, y1; ref px): the bounding boxes of the reference's six big line components
BOXES = [(75, 65, 645, 514), (674, 65, 1247, 514), (1276, 65, 1845, 514),
         (75, 577, 645, 1024), (674, 577, 1247, 1024), (1276, 577, 1845, 1024)]
RADIUS = 42                                           # corner radius of the boxes (ref px)
YY, XX = np.mgrid[:RH, :RW]


def rounded(box, r=RADIUS, inset=1.0, n=10):
    """A rounded rectangle as a closed polygon (ref px), drawn on the line's centre (`inset` px in)."""
    x0, y0, x1, y1 = box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return pts


def inside_boxes(margin):
    """Pixels inside the rounded boxes, `margin` px clear of their borders."""
    m = np.zeros((RH, RW), bool)
    for x0, y0, x1, y1 in BOXES:
        a0, b0, a1, b1 = x0 + margin, y0 + margin, x1 - margin, y1 - margin
        r = max(RADIUS - margin, 1)
        box = (XX >= a0) & (XX <= a1) & (YY >= b0) & (YY <= b1)
        for cx, cy in ((a0 + r, b0 + r), (a1 - r, b0 + r), (a0 + r, b1 - r), (a1 - r, b1 - r)):
            corner = (np.abs(XX - cx) <= r) & (np.abs(YY - cy) <= r) & \
                ((XX - cx) * np.sign(cx - (a0 + a1) / 2) > 0) & ((YY - cy) * np.sign(cy - (b0 + b1) / 2) > 0)
            box &= ~(corner & ((XX - cx) ** 2 + (YY - cy) ** 2 > r * r))
        m |= box
    return m


def zones():
    inner = inside_boxes(9)
    # line art: thin marks darker than what is round them (faint creases too), inside the boxes; stipple specks
    # (tiny components) are not lines
    local = nd.uniform_filter(L, 9)
    lines = ((Lf < 0.5) | ((Lf < 0.75) & (Lf < local - 0.14))) & inner
    lab, n = nd.label(lines, structure=np.ones((3, 3)))
    area = nd.sum(lines, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area >= 14
    lines = keep[lab]
    # a dark band wider than a pen line (the pencil's shaded side) is tone, not a line
    band = nd.binary_opening(lines & (Lf < 0.45), iterations=2)
    lab, n = nd.label(band)
    area = nd.sum(band, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area >= 400          # a long band, not a nail tip or a knuckle
    band = keep[lab]
    band &= lines
    lines &= ~band
    # but the band's edge against the paper is the object's contour, and stays a line (the pencil's underside)
    paper = nd.gaussian_filter(L, 1.0) > 0.8
    lines |= band & ~nd.binary_erosion(band, iterations=2) & nd.binary_dilation(paper, iterations=2)
    # stipple shadows: places that read grey once the specks are blurred, away from the lines, as clean shapes
    grey = (nd.gaussian_filter(L, 4) < 0.9) & ~nd.binary_dilation(lines, iterations=2) & inside_boxes(8)
    grey = nd.binary_opening(grey, iterations=2)
    grey = nd.gaussian_filter(grey.astype(np.float32), 2.5) > 0.5
    lab, n = nd.label(grey)
    area = nd.sum(grey, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area >= 150
    grey = keep[lab]
    # a shadow reaches the line that bounds it (no paper slit between tone and contour)
    grey |= nd.binary_dilation(grey, iterations=3) & nd.binary_dilation(lines, iterations=1) & inner
    if USE_COLOUR:
        # the shadow shapes from the colour sheet: skin darker and more saturated than the lit skin
        sh_ = (CS > 0.19) & (CV < 0.94) & (PINK > 0.6) & inside_boxes(8) & ~nd.binary_dilation(lines, iterations=1)
        sh_ = nd.binary_opening(sh_, iterations=2)
        sh_ = nd.gaussian_filter(sh_.astype(np.float32), 1.5) > 0.5
        lab, n = nd.label(sh_)
        area = nd.sum(sh_, lab, np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = area >= 120
        grey = keep[lab] & ~lines & ~band
        # the pencil's wood (orange, not skin): its own tone, darker on the shaded side
        wood = (CS > 0.3) & (PINK < 0.6) & (CV > 0.25) & inside_boxes(8) & ~lines
        wood = nd.binary_opening(wood, iterations=1)
        grey |= wood
    return lines, grey, band


def draw(sh):
    t0 = time.time()
    lines, grey, band = zones()
    # shadows: one stipple step each, by value (the reference's cast shadows are two greys at most)
    Lg = nd.gaussian_filter(L, 3.0)
    lv = np.select([Lg < 0.7], [0.36], 0.2).astype(np.float32)
    if USE_COLOUR:
        lv = np.where(CV < 0.78, 0.36, 0.2).astype(np.float32)
        lv = np.where((PINK < 0.6) & (CS > 0.3), np.where(CV < 0.7, 0.55, 0.3), lv).astype(np.float32)      # the deep shadow inside the fist, one step darker
    FR.lay(sh, grey, lv, kind=KIND)
    FR.lay(sh, band, np.full(L.shape, 0.7, np.float32), kind=KIND)
    print('shadows', round(time.time() - t0), 's')
    # beta_px 6: a nail tip (two lines nearly touching) is drawn as lines, not filled as a black blob
    n, _ = trace.ink_line_art(sh, FR.upm(lines), pens=('maru', 'g_pen'), split_mm=0.3, even=0.6, weight=1.0, beta_px=6.0,
                              min_px=1.0, smooth_px=2.5, seed=11)
    print('lines', n, round(time.time() - t0), 's')
    for b in BOXES:
        effects.border(sh, FR.pts(rounded(b)), 0.3)


if __name__ == '__main__':
    t0 = time.time()
    sh = Sheet(W, H, px_per_mm=PPM, journal=sys.argv[1] if len(sys.argv) > 1 else None, seed=7)
    draw(sh)
    sh.png(os.path.join(HERE, 'panel.png'))
    print('strokes', sh.stats['strokes'], round(time.time() - t0), 's')
