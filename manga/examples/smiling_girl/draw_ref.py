"""The smiling girl, round 2: drawn over a reference generated in ComfyUI, so she looks drawn, not constructed.

Round 1 (draw.py) built her from the pose libraries alone; Michael asked for her to look drawn rather than
constructed and for references to be generated for the weak parts. ref/ holds the pick (Krea 2 JANK anime, seed
812): ref-colour.png and ref-manga.png (the same picture img2img'd to manga, lined up exactly).

Plan, decided before drawing:
  primary    eyes: lash band and pupil solid where the colour is black; the iris a manga iris (mostly paper, dark
             top, catch-lights scraped back) on the colour's iris shape; the lower lid a thin line
  then       face: skin paper; the reference's own lines (nose, jaw, ear, brows through the fringe) followed into
             pen strokes; the open mouth from the colour's classes (black inside, tongue in light tone, teeth paper);
             blush hatching on the cheeks
  then       hair: manga.hair on the colour's value: dark stipple steps, solid black only where the colour is
             black, strands along the flow read from the picture, white slivers for the sheen; one smooth outline
  then       the waving hand and arms: the reference's lines (knuckle and palm creases included), skin paper
  secondary  uniform: white blouse paper with its folds as lines and one light stipple for its blue shade; the
             navy collar a mid tone with its stripes left paper; the scarf solid black with a scratched fold;
             the navy skirt a dark tone with pleat lines
  background a light dot gradient behind her, cut off by a white halo; the silhouette inked last with weight
             that follows the light (heavier on the shadow side), in hand-length strokes
Humanize 0.15 (eyes spared). Run from this folder: python3 draw_ref.py   (about 1 min)
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import Sheet, Frame, tone, trace, effects, hair, face, prep   # noqa: E402

C = np.asarray(Image.open(os.path.join(HERE, 'ref', 'ref-colour.png')).convert('RGB'), np.float32) / 255
M = np.asarray(Image.open(os.path.join(HERE, 'ref', 'ref-manga.png')).convert('L'), np.float32) / 255
RH, RW = M.shape
S, PAD, PPM, LPI = 1.5, 60, 8.0, 60
W, H = int(RW * S) + 2 * PAD, int(RH * S) + 2 * PAD
FR = Frame((W, H), (RW, RH), (PAD, PAD), S, lpi=LPI)
OUT = os.environ.get('OUT', HERE)
V = C.max(2)
SAT = (V - C.min(2)) / (V + 1e-6)
R_, G_, B_ = C[..., 0], C[..., 1], C[..., 2]
YY, XX = np.mgrid[:RH, :RW]
Mf = nd.gaussian_filter(M, 0.7)

# eyes, read off a grid crop of the reference (centre x, y, radius x, y; ref px)
EYES = [(498, 238, 44, 24), (641, 274, 36, 26)]
MOUTH = (515, 330, 602, 395)             # box round the open mouth
CHEEKS = [(486, 272, 22), (650, 312, 14)]  # blush centres and half-widths


def ell(cx, cy, rx, ry, grow=1.0):
    return ((XX - cx) / (rx * grow)) ** 2 + ((YY - cy) / (ry * grow)) ** 2 <= 1


def keep_big(m, n_min):
    lab, n = nd.label(m)
    if n == 0:
        return m
    area = nd.sum(m, lab, np.arange(1, n + 1))
    k = np.zeros(n + 1, bool)
    k[1:] = area >= n_min
    return k[lab]


def smooth(m, s=1.2):
    return nd.gaussian_filter(np.asarray(m, np.float32), s) > 0.5


def zones():
    z = {}
    eyes = np.zeros((RH, RW), bool)
    for e in EYES:
        eyes |= ell(*e, grow=1.1)
    z['eyes'] = eyes
    # background: light, low-saturation paper reaching the picture's edge, with the manga lines as barriers
    light = (V > 0.8) & (SAT < 0.16) & (Mf > 0.55)
    lab, n = nd.label(light)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.isin(lab, edge[edge > 0])
    bg = nd.binary_opening(bg, iterations=2)
    fig = nd.binary_fill_holes(~bg)
    fig = keep_big(smooth(fig, 1.5), 20000)
    z['figure'] = fig
    navy = (B_ - R_ > 0.04) & (V < 0.55)
    dark = (V < 0.3) & ~navy
    dark = nd.binary_closing(dark, iterations=1)
    # the scarf: the dark piece on the chest under the collar's knot; everything else dark and large is hair
    lab, n = nd.label(dark)
    scarf = np.zeros_like(dark)
    hair_m = np.zeros_like(dark)
    for i, sl in enumerate(nd.find_objects(lab), 1):
        piece = lab == i
        a = piece.sum()
        if a < 60:
            continue
        cy, cx = nd.center_of_mass(piece)
        if 560 < cx < 780 and 660 < cy < 1000 and a > 2000:
            scarf |= piece
        elif a > 400:
            hair_m |= piece
    hair_m = nd.binary_fill_holes(hair_m) & ~nd.binary_opening((V > 0.75) & (SAT > 0.08), iterations=1)
    hair_m &= ~eyes & ~nd.binary_dilation(navy & (V > 0.12), iterations=1)
    hair_m = keep_big(nd.binary_opening(hair_m, iterations=1), 500)
    z['hair'] = hair_m & fig
    z['scarf'] = smooth(scarf, 1.0)
    navy = keep_big(nd.binary_opening(navy, iterations=1), 80)
    z['skirt'] = smooth(navy & (YY > 1040), 1.0)
    z['collar'] = smooth(navy & ~z['skirt'], 0.8)
    # the collar's stripes: white lines held inside the navy
    z['stripes'] = (V > 0.75) & (SAT < 0.2) & nd.binary_dilation(z['collar'], iterations=3) & \
        ~nd.binary_dilation(~nd.binary_dilation(z['collar'], iterations=3), iterations=1) & (YY < 700)
    skin = (R_ > G_) & (G_ > B_) & (SAT > 0.08) & (V > 0.5) & (R_ - B_ > 0.08) & fig & ~hair_m
    z['skin'] = skin
    # skin shadow: the deeper, more saturated skin (under the chin, the neck, inside the arm)
    sh_skin = skin & (SAT > 0.3) & (V < 0.93)
    z['skin_shadow'] = keep_big(smooth(nd.binary_opening(sh_skin, iterations=2), 2.0), 150)
    # the blouse's blue shade: one light stipple shape
    cloth = (B_ - R_ > 0.02) & (V > 0.55) & (V < 0.96) & fig & ~navy & ~hair_m & ~z['scarf']
    z['cloth_shadow'] = keep_big(smooth(nd.binary_opening(cloth, iterations=3), 4.0), 900)
    # the mouth
    mb = (XX > MOUTH[0]) & (XX < MOUTH[2]) & (YY > MOUTH[1]) & (YY < MOUTH[3])
    inside = mb & (R_ - G_ > 0.2) & ~skin | mb & (R_ - G_ > 0.28) & (V < 0.92)
    inside = nd.binary_fill_holes(nd.binary_closing(inside, iterations=2)) & mb
    teeth = mb & (V > 0.88) & (SAT < 0.15) & nd.binary_dilation(inside, iterations=4)
    vin = V[inside & ~teeth]
    cut = float(np.median(vin)) if vin.size else 0.84
    z['mouth_inside'] = keep_big(inside & ~teeth & (nd.gaussian_filter(V, 1.5) < cut), 30)
    z['tongue'] = keep_big(inside & ~teeth & ~z['mouth_inside'] & (YY > (MOUTH[1] + MOUTH[3]) / 2 - 8), 30)
    z['teeth'] = keep_big(teeth, 10)
    z['mouth'] = nd.binary_dilation(inside | teeth, iterations=2)
    # line art from the manga picture: thin dark marks (faint ones too where darker than round them), outside the
    # filled masses; the eyes and mouth are drawn by their own passes
    local = nd.uniform_filter(M, 9)
    lines = ((Mf < 0.45) | ((Mf < 0.8) & (Mf < local - 0.1)))
    filled = nd.binary_erosion(hair_m, iterations=3) | nd.binary_erosion(z['scarf'], iterations=2) | \
        nd.binary_erosion(z['collar'], iterations=2) | nd.binary_erosion(z['skirt'], iterations=2)
    lines &= ~filled & ~ell(*EYES[0], grow=1.0) & ~ell(*EYES[1], grow=1.0) & ~z['mouth'] & fig
    lines &= ~nd.binary_dilation(hair_m, iterations=4)          # the hair's edge is manga.hair's own outline
    lines &= ~z['skirt'] & ~nd.binary_dilation(z['skirt'], iterations=2)
    lines &= nd.binary_erosion(fig, iterations=5)             # the silhouette is inked by its own pass
    lines = keep_big(lines, 30)
    z['lines'] = lines
    # the skirt's pleats: the manga version's dark folds inside the skirt, drawn as lines over one flat tone
    sk_in = nd.binary_erosion(z['skirt'], iterations=3)
    mb = nd.gaussian_filter(Mf, 1.0)
    z['pleats'] = keep_big(sk_in & (mb > 0.16) & (mb > nd.uniform_filter(mb, 11) + 0.04), 25)
    return z


IRISES = [(496, 237, 21, 20), (629, 274, 19, 19)]     # read off the colour picture: round, hung from the upper lid


def draw_eyes(sh, z):
    for (cx, cy, rx, ry), (ix, iy, irx, iry) in zip(EYES, IRISES):
        em = ell(cx, cy, rx, ry, 1.05) & ~z['hair']
        disc = ell(ix, iy, irx, iry)
        dark = em & ((nd.gaussian_filter(V, 1.0) < 0.3) | (nd.gaussian_filter(Mf, 0.8) < 0.3))
        # the lash band: the dark outside the iris, and the lid line across the iris's top
        lash = dark & (~disc | (YY < iy - 0.72 * iry))
        lash = keep_big(smooth(lash, 0.8), 25)
        white = em & ~lash & (V > 0.55) & ~disc
        iris = disc & em & ~lash
        iris = smooth(nd.binary_fill_holes(iris), 0.8)
        lights = iris & (V > 0.85) & (SAT < 0.12)
        pupil = iris & (nd.gaussian_filter(V, 1.5) < 0.22) & ell(ix, iy, 0.6 * irx, 0.7 * iry)
        with sh.part('eyes'):
            sh.fill(FR.cov(em & ~lash), mode='white')
            face.manga_iris(sh, FR.upm(iris, soft=1.0), pupil=FR.upm(pupil, soft=1.0) if pupil.sum() > 6 else None,
                            lights=FR.upm(lights, soft=0.6) if lights.any() else None, solid=0.42, fade=0.95,
                            peak=0.72, pupil_r=0.2, sparkles=2, rim=0.75, lpi=LPI, seed=int(cx))
            sh.fill(FR.cov(lash))


def draw(sh):
    z = zones()
    print('zones done')
    page_fig = FR.upm(z['figure'], soft=1.0)
    with sh.part('background'):
        tone(sh, None, level=(0.0, 0.2, (W * 0.85, H * 0.1), (W * 0.1, H * 0.95)), lpi=LPI)
        effects.halo(sh, page_fig, width_mm=1.6)
        sh.fill(page_fig, mode='white')
    # shadows: skin (one step, line tone, as the head sheet does), the blouse's shade (light stipple)
    with sh.part('body'):
        FR.lay(sh, z['skin_shadow'] & ~z['mouth'], 0.24, kind='line', angle=60.0)
        FR.lay(sh, z['cloth_shadow'], 0.12)
        # navy collar: a mid tone, its stripes paper; the skirt darker; the scarf solid black with a light fold
        FR.lay(sh, z['collar'] & ~z['stripes'], 0.55)
        sh.fill(FR.cov(z['skirt']))          # the manga version's skirt is black; its pleats are thin light lines
        sh.fill(FR.cov(z['scarf']))
        prep.ink_outline(sh, FR.upm(z['collar'] | z['scarf'], soft=1.0), pressure=(0.45, 0.8), seed=3)
    # the hair, on the colour's value
    # the manga version says the hair is black (85 % of it under 0.25): solid black with scratched strands, tone
    # only where its sheen greys it
    hv = Mf[z['hair']]
    with sh.part('hair'):
        r = hair.draw(sh, Mf, z['hair'], FR, np.random.default_rng(5), kind='dot', tones=(0.8, 0.64, 0.5, 0.36),
                      levels=(0.3, 0.45, 0.62), black=0.27, strand_spacing=11.0, strand_pressure=0.2,
                      black_strands=0.09, light=float(np.quantile(hv, 0.985)))
    print('hair', r['strands'], 'strands', r['highlights'], 'slivers')
    draw_eyes(sh, z)
    with sh.part('face'):
        face.open_mouth(sh, FR.upm(z['mouth_inside'], soft=1.0), tongue=FR.upm(z['tongue'], soft=1.0),
                        teeth=FR.upm(z['teeth'], soft=1.0), tongue_level=0.28, lpi=LPI, lip=(0.4, 0.7))
        for cx, cy, w in CHEEKS:
            face.blush(sh, FR.P(cx, cy), w * S, 0.35 * w * S, n=6 if w > 15 else 4, seed=int(cx))
    # the reference's lines, over everything (hand creases, folds, ear, nose, brows, the lower lids)
    n, _ = trace.ink_line_art(sh, FR.upm(z['lines']), pens=('maru', 'g_pen'), split_mm=0.3, even=0.6, weight=0.85,
                              min_px=1.0, smooth_px=2.5, seed=11)
    print('lines', n)
    # each pleat: one scratched white line along the light streak's long axis, thin and tapered
    lab, n = nd.label(z['pleats'])
    with sh.part('body'):
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            if len(xs) < 25:
                continue
            c = np.c_[xs, ys].astype(float); mu = c.mean(0)
            u = np.linalg.svd(c - mu, full_matrices=False)[2][0]
            t = (c - mu) @ u
            a, b = mu + u * t.min(), mu + u * t.max()
            if np.hypot(*(b - a)) < 18:
                continue
            sh.stroke([FR.P(*a), FR.P(*((a + b) / 2)), FR.P(*b)], pen='maru', pressure=0.45, mode='white', seed=200 + i)
    # the silhouette: weight follows the light, in hand-length strokes, over the halo's edge
    with sh.part('body'):
        prep.ink_outline(sh, page_fig, pen='g_pen', pressure=(0.5, 1.0), sigma=2.0, max_seg_mm=30.0, seed=9)
    return z


if __name__ == '__main__':
    sh = Sheet(W, H, px_per_mm=PPM, journal=os.path.join(OUT, 'page-r2.jsonl'), seed=7)
    if os.environ.get('HUMANIZE', '1') != '0':
        sh.humanize(strength=0.15)
    panel = [(30, 30), (W - 30, 30), (W - 30, H - 30), (30, H - 30)]
    with sh.clip(panel):
        z = draw(sh)
    effects.border(sh, panel)
    sh.png(os.path.join(OUT, 'page-r2.png'))
    sh.close()
