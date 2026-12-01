"""Cherry-blossom girl: one tall manga panel drawn from ref.png (1184 x 1760), Michael's first reference in the
published-manga house style (made with his QWEN-Manga ComfyUI workflow).

    python3 prep.py                                   # measures the reference -> parts.npz (about 6 s)
    python3 -m manga.build manga/examples/cherry_blossom/panel.py --print 2

Decided before drawing (what an inker would do with this page):
  * The reference is already a screened manga page, so its values are already the sparse published look: the
    job is to redraw it with pens and tone, not to translate colour. Its value (screen blurred away, lines taken
    out first) sets the tone; its ink lines become pen strokes with the reference's own widths.
  * Primary: the eyes, then the face and the hair round it, then the hat, blouse, skirt and hand; the trees,
    blossoms and ground last, drawn more broadly.
  * Eyes by hand (not traced): the upper lash band solid black, the heaviest mark on the face, from the
    reference's own black; the iris mostly paper (`face.manga_iris`): black only in a thin band under the lid,
    a tone fading out by two thirds down, the reference's tall oval pupil and round catch-light, a firm rim.
    The dots under each eye kept as dots.
  * Face: skin paper. Nose one tick, the mouth black in its corners with a toned tongue and paper teeth (as
    traced). Freckles as single small dots at the reference's places; the blush as a few short thin maru
    strokes (traced one by one), never as tone.
  * Hair: a dark dot tone following the reference's value, so its dark streaks stay streaks; solid black only
    where the reference is black; the white highlight strands scraped out as long thin white strokes; strand
    lines in ink where the reference has them.
  * Hat: paper crown and band; the straw brim a light tone from the value plus the reference's weave lines.
  * Blouse: paper with the reference's light fold tone and fold lines. Skirt: the reference's black and dark
    tone, sheer folds lighter, pleat lines kept.
  * Background: tone by value in one 60 lpi dot screen; blossoms paper with their outlines; trunks black only
    where the reference is black; the falling petals paper with a thin outline.
  * Solid black only where the reference's blurred lightness is under 0.08, paper only where it is over 0.85
    (Michael's rules); between them the tone follows the value continuously, so tones never meet in a bare cut.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from manga import Sheet, Frame, tone, trace, effects, face, geom, prep
from geo import *
import prep as zones
import blossoms

FR = Frame((W, H), (RW, RH), (M, M), S, lpi=LPI)
PANEL = [(M, M), (M + PW, M), (M + PW, M + PH), (M, M + PH)]
P = dict(np.load('parts.npz'))
Rd, Rl, Lp = (P[k].astype(np.float32) for k in ('Rd', 'Rl', 'Lp'))
Lr, V, Vplain = P['Lr'], P['V'], P['Vplain']
BLACK, PAPER = 0.08, 0.85      # Michael (round 3): the lightly dotted areas go to paper; tone ramps from 0 there
YY, XX = np.mgrid[:PH, :PW]


def full(m):
    """Panel-sized array -> page-sized (the panel sits at M, M)."""
    out = np.zeros((H, W), m.dtype); out[M:M + PH, M:M + PW] = m; return out


def pm(m):
    """Reference-sized mask -> panel-sized mask."""
    return np.asarray(Image.fromarray(np.asarray(m, np.uint8) * 255).resize((PW, PH), Image.BILINEAR)) > 127


def pv(a):
    return np.asarray(Image.fromarray(np.asarray(a, np.float32), 'F').resize((PW, PH), Image.BILINEAR))


def big(m, area):
    lab, n = nd.label(m, np.ones((3, 3)))
    sz = nd.sum(m, lab, np.arange(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(sz >= area)[0])


def long_(m, minlen):
    """Keep pieces whose bounding box is at least minlen px long (strands, not screen specks)."""
    lab, n = nd.label(m, np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for k, s in enumerate(nd.find_objects(lab), 1):
        keep[k] = max(s[0].stop - s[0].start, s[1].stop - s[1].start) >= minlen
    return keep[lab]


def ellipse(c, rx, ry, grow=0.0):
    """Panel mask of an ellipse given in reference px."""
    cx, cy = c[0] * S, c[1] * S
    return ((XX - cx) / (rx * S + grow)) ** 2 + ((YY - cy) / (ry * S + grow)) ** 2 <= 1


# ---- zones at panel scale
FACE = pm(P['face']); HAIRZ = pm(P['hairz']); DOTZ = pm(P['dotz']); BLUSH = pm(P['blush'])
SKIRT = pm(P['skirt']); MOUTH = pm(P['mouth']); CROWN = pm(P['crown']); BRIM = pm(P['brim']) & ~(pm(P['hairz']) & (pv(V) < 0.5))
VP = pv(nd.gaussian_filter(V, 1.5)); VPP = pv(Vplain)   # the stochastic screen leaves a blotchy value: smooth it
BL = nd.gaussian_filter((VPP < BLACK).astype(np.float32), 1.2) > 0.5          # the reference's true blacks
# hair: a near-black dot tone with its pinholes, not a black slab, so the strands read; solid only at the darkest
# black hair the way Michael's hair sheet draws it: a solid black mass (where the reference is black) with the
# shine scraped out as white strands, the rest a dark tone; the black's edge smoothed so it has no ragged islands
BL = np.where(HAIRZ, nd.gaussian_filter(VPP, 3) < 0.12, BL)   # the bangs' near-black too: one mass, no grey holes
# the skirt is black where the reference is, with its edge eased (no ragged islands), pleat streaks scraped out
BL = np.where(SKIRT, nd.gaussian_filter(VPP, 4) < 0.075, BL)
IRIS = {k: ellipse(v[:2], v[2], v[3]) for k, v in zones.IRIS.items()}
IRIS_ALL = IRIS['left'] | IRIS['right']
EYEBOX = np.zeros((PH, PW), bool)
for x0, y0, x1, y1 in zones.EYEZ.values():
    EYEBOX[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)] = True
BLOUSE = np.zeros((PH, PW), bool); BLOUSE[int(640 * S):int(1180 * S), int(330 * S):int(1060 * S)] = True
_c = np.asarray(Image.open('ref-colour.png').convert('RGB').resize((RW, RH), Image.BICUBIC), np.float32) / 255
_blue = nd.binary_opening((_c[..., 2] > _c[..., 0] + 0.12) & (_c.mean(2) > 0.3), iterations=2)
_blue[:int(600), :] = False
BLUE = pm(nd.binary_closing(_blue, iterations=3)) & BLOUSE
CB = pv(nd.gaussian_filter(_c.mean(2), 2.0))
CS = pv(nd.gaussian_filter(_c.mean(2), 1.5))
CB_FLAT = float(np.median(CB[BLUE])) - 0.015
FACE_EYE = nd.binary_dilation(FACE, iterations=int(2 * S))        # the eye box only where it lies on the face
EYEBOX &= FACE_EYE

# ---- the reference's ink lines (dark ridges), without screen specks
LINES = big((Rd > 0.09) & (nd.gaussian_filter(Lp, 1.2) < 0.62), 60)
LINES &= ~nd.binary_dilation(IRIS_ALL, iterations=int(5 * S)) & ~BLUSH   # the irises draw their own round rim & ~(DOTZ & ~EYEBOX)
# inside the hair the screen is dark too: only long strand lines count there
LINES = (LINES & ~HAIRZ) | (long_((Rd > 0.10) & HAIRZ, 38) & HAIRZ)     # round 5: more of the fine strands
# white strands in the hair
# the sheer skirt's fold lines: only long ones, so the stipple texture doesn't make them bumpy
LINES = (LINES & ~SKIRT) | (long_(LINES & SKIRT, 70) & SKIRT)
# inside the straw brim the woven rings replace the traced texture; its scalloped edge stays traced
BRIM_IN = nd.binary_erosion(BRIM, iterations=int(7 * S)) & ~HAIRZ
# blossoms in front of the brim (Michael, round 3 comment): white petal areas, grown over their outlines, keep
# their traced lines and get no weave
FRONT = nd.binary_dilation(big(nd.binary_opening(pv(nd.gaussian_filter(V, 2.0)) > 0.87, iterations=3), 400),
                           iterations=int(4 * S)) & BRIM
BRIM_IN &= ~FRONT
LINES &= ~BRIM_IN
# white strands in the hair and the light streaks of the sheer skirt
GLINT = long_(((Rl > 0.11) & HAIRZ | (Rl > 0.08) & SKIRT) & (nd.gaussian_filter(Lp, 4) < 0.5), 40)
# ---- fallen petals on the path: the small paper ovals in the ground's stipple, scraped back to paper
_Lg = nd.gaussian_filter(Lr, 1.0)
_g = (_Lg > 0.88) & (np.arange(RH)[:, None] > 1060) & ~P['skirt'] & ~P['hairz']
_lab, _n = nd.label(_g)
_sz = nd.sum(_g, _lab, np.arange(1, _n + 1))
_bg = nd.gaussian_filter(Lr, 8)
_keep = (_sz >= 8) & (_sz <= 260)
GROUND_PETALS = pm(np.isin(_lab, 1 + np.nonzero(_keep)[0]) & (_bg < 0.8))

# ---- eye parts: the lash band from the reference's own black; pupil and catch-light read off at 6x (the pupil
#      joins the dark top of the iris and the lash band in the reference, so colour can't part them)
Ls = nd.gaussian_filter(Lp, 0.8)
EYE_BLACK = (Ls < 0.30) & EYEBOX & FACE          # not the hair beside the eye
LASH = EYE_BLACK & ~nd.binary_erosion(IRIS_ALL, iterations=int(2 * S))
LASH = big(nd.binary_closing(LASH, iterations=1), 40)
_lab, _n = nd.label(LASH, np.ones((3, 3)))                        # only pieces that reach the iris: not a bang tip
_near = nd.binary_dilation(IRIS_ALL, iterations=int(5 * S))
LASH = np.isin(_lab, np.unique(_lab[_near & LASH]))
PUPIL = {k: ellipse(v[:2], v[2], v[3]) for k, v in zones.PUPIL.items()}
LIGHT = {k: ellipse(v[:2], v[2], v[2]) for k, v in zones.LIGHT.items()}
IRIS_VIS = {k: ir for k, ir in IRIS.items()}     # whole iris: the lash band is inked over it, no paper gap

# ---- freckles and the dots under the eyes: small dark specks
spk = (Ls < 0.45) & DOTZ & FACE & ~IRIS_ALL & ~nd.binary_dilation(LASH, iterations=3)
lab, n = nd.label(spk)
DOTS = []
for j, s in enumerate(nd.find_objects(lab), 1):
    a = (lab[s] == j).sum()
    if 4 <= a <= 160:
        cy, cx = nd.center_of_mass(lab == j)
        DOTS.append((cx, cy, np.sqrt(a / np.pi)))
# ---- blush: the short strokes, traced as thin lines
BLUSH_L = big((Rd > 0.06) & BLUSH & (Ls < 0.75), 25)


_lines_r = np.asarray(Image.fromarray(LINES.astype(np.uint8) * 255).resize((RW, RH), Image.BILINEAR)) > 60
FLOWERS = blossoms.find(Lr, P['blossomz'], _lines_r)


def weave(sh):
    """The straw brim woven as on Michael's hat sheet: rings round the crown made of short dashes, each ring's
    dashes staggered against the last like plaited straw, so the brim reads as weave and not as scribble. Dash
    weight follows the value (heavier in the brim's shade); only on the brim, not over its traced lines."""
    cx, cy, rx, ry = zones.HAT_C
    vis = BRIM & ~FRONT & (VP < 0.95) & ~nd.binary_dilation(LINES, iterations=3)
    rng = np.random.default_rng(11)
    for ring, t in enumerate(np.arange(0.36, 1.0, 3.6 / ry)):
        circ = 2 * np.pi * t * (rx + ry) / 2                     # ref px round this ring
        n = int(circ / 1.2)
        th = np.linspace(-np.pi, np.pi, n, endpoint=False)
        x = (cx + t * rx * np.cos(th)) * S
        y = (cy + t * ry * np.sin(th)) * S
        xi, yi = np.clip(x.astype(int), 0, PW - 1), np.clip(y.astype(int), 0, PH - 1)
        ok = vis[yi, xi]
        dash, gap = 7, 2                                         # samples: about 8 and 2.5 ref px
        phase = (ring % 2) * (dash + gap) // 2 + int(rng.integers(0, 2))
        for i0 in range(-phase, n, dash + gap):
            i1 = i0 + dash + int(rng.integers(-1, 2))
            idx = [i for i in range(max(i0, 0), min(i1, n))]
            if len(idx) < 4 or not ok[idx].all():
                continue
            v = VP[yi[idx[len(idx) // 2]], xi[idx[len(idx) // 2]]]
            pr = float(np.clip(0.3 + (0.9 - v) * 2.0, 0.25, 0.85))
            sh.stroke([(x[q] + M, y[q] + M) for q in idx[::2] + [idx[-1]]], pen='maru', pressure=pr,
                      taper=(0.12, 0.12))


def eye(sh, k):
    """One iris drawn the way Michael's eye sheet does it (round 4): a heavy rim, a dark outer band under a
    lighter inner ring, the darkest tone under the lid, a light crescent low in the iris with thin scraped
    streaks fanning down from the pupil, a tall oval pupil, one big catch-light and two small ones. A finer
    screen (85 lpi) than the page's, so the eye is the sharpest thing on it."""
    ix, iy, irx, iry = zones.IRIS[k]
    px, py, prx, pry = zones.PUPIL[k]
    m = IRIS_VIS[k]
    yy, xx = YY / S, XX / S                                   # reference px
    u, v = (xx - ix) / irx, (yy - iy) / iry
    r = np.sqrt(u * u + v * v)
    lv = np.where(r > 0.72, 0.72, 0.46)                        # dark outer band, lighter ring inside
    lv = np.where(v < -0.25, np.maximum(lv, 0.78 - 0.5 * (v + 0.25)), lv)      # darkest under the lid
    cres = np.clip(1 - np.hypot((xx - px) / (0.62 * irx), (yy - (py + 0.55 * iry)) / (0.38 * iry)), 0, 1)
    lv = lv * (1 - 0.85 * np.clip(cres * 2.2, 0, 1))           # the light crescent low in the iris
    lv = nd.gaussian_filter(lv.astype(np.float32), 1.2)
    sh.fill(full(m), mode='white')
    tone(sh, full(m), level=full(np.where(m, lv, 0).astype(np.float32)), lpi=85)
    rng = np.random.default_rng(13 if k == 'left' else 17)
    for a in np.linspace(0.18 * np.pi, 0.82 * np.pi, 9) + rng.normal(0, 0.05, 9):      # streaks, scraped white
        r0, r1 = 0.42, rng.uniform(0.66, 0.8)
        p0 = FR.P(px + r0 * irx * np.cos(a), py + r0 * iry * np.sin(a))
        p1 = FR.P(px + r1 * irx * np.cos(a), py + r1 * iry * np.sin(a))
        sh.stroke([p0, p1], pen='maru', pressure=0.3, mode='white', taper=(0.2, 0.4))
    face.ink_shape(sh, full(PUPIL[k] & m), sigma=1.0)
    # the rim: one true circle, inked only where the lash band doesn't cover it (no bends from a traced mask)
    th = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    ring = np.column_stack([ix + 0.96 * irx * np.cos(th), iy + 0.96 * iry * np.sin(th)])
    vis = full(~nd.binary_dilation(LASH, iterations=2))
    pts = FR.pts(ring)
    ok = np.array([vis[int(round(y)), int(round(x))] for x, y in pts])
    k0 = int(np.argmin(ok)) if not ok.all() else 0
    pts = pts[k0:] + pts[:k0]; ok = np.roll(ok, -k0)
    run = []
    for p, o in zip(pts + ([pts[0]] if ok.all() else []), list(ok) + ([True] if ok.all() else [])):
        if o:
            run.append(p)
        elif len(run) > 3:
            sh.stroke(run, pen='g_pen', pressure=1.0, taper=(0.6, 0.6)); run = []
        else:
            run = []
    if len(run) > 3:
        sh.stroke(run, pen='g_pen', pressure=1.0, taper=(0.6, 0.6))
    lx, ly, lr = zones.LIGHT[k]
    sh.fill(full(ellipse((lx, ly), lr * 1.15, lr * 1.05)), mode='white')
    for dx, dy, rr in ((0.45, 0.42, 0.11), (-0.40, 0.30, 0.07)):                       # two small lights
        sh.fill(full(ellipse((ix + dx * irx, iy + dy * iry), rr * irx, rr * irx) & m), mode='white')


def draw(sh):
    o = M
    with sh.clip(PANEL):
        # 1. tone by value, everywhere except where something else owns the place
        lv = np.clip((PAPER - VP) / (PAPER - BLACK), 0, 1)
        lv = np.where(FACE & ~MOUTH, np.where(VP < 0.6, lv, 0), lv)  # skin paper, only real shadow toned
        lv = np.where(BLUSH | (EYEBOX & FACE), 0, lv)
        # in the hair the tone darkens smoothly into the black mass (blend rule): lift it toward the black nearby
        near_black = nd.gaussian_filter((BL & HAIRZ).astype(np.float32), 10)
        lv = np.where(HAIRZ & (VP < 0.5), np.minimum(np.maximum(nd.gaussian_filter(lv, 5), 0.97 * np.clip(near_black * 2.2, 0, 1)), 0.97), lv)
        lv = np.where(BRIM, lv * 0.8, lv)                             # the weave lines carry the rest
        # the blouse: its fold shading as soft shapes, not specks (round 5)
        bl = BLOUSE & ~HAIRZ & ~FACE & ~SKIRT
        # Michael (round 6): folds darker, closer to the reference. The blouse gets its own paper point, so
        # its fold shading (value 0.75-0.86) becomes a light-to-mid tone and only its flat lit cloth is paper
        # The colour original (ref-colour.png, same framing) has the folds as clean smooth shading, so they are
        # read from it: the blue cloth's flat value stays paper, the folds darker than it become tone
        lv = np.where(BLUE, np.clip((CB_FLAT - CB) / 0.16, 0, 1) * 0.55, lv)
        lv = np.where(BLUE & (lv < 0.04), 0, lv)
        # the sheer skirt (round 6): its value from the colour original, smooth where the screened one is choppy
        lv = np.where(SKIRT & ~BL, 0.15 + 0.72 * np.clip((0.30 - CS) / 0.30, 0, 1), lv)
        lv = np.where(SKIRT & (nd.gaussian_filter(VP, 3) > 0.8), 0, lv)                     # the fallen petals on it stay paper
        BLk = BL | (SKIRT & (nd.gaussian_filter(CS, 3) < 0.045))     # the skirt's black core as one mass
        tone(sh, full((lv > 0.02) & ~BLk), level=full(lv.astype(np.float32)), lpi=LPI)
        sh.fill(full(nd.gaussian_filter(GROUND_PETALS.astype(np.float32), 1.2) > 0.45), mode='white')
        # 2. the true blacks
        sh.fill(full(BLk & ~(EYEBOX & FACE)))
        # 2b. the straw brim: concentric weave rings, drawn (not traced) round the crown
        with sh.part('body'):
            weave(sh)
        # 3. hair: white strands scraped out of the tone
        with sh.part('hair'):
            gl = nd.gaussian_filter(GLINT.astype(np.float32), 0.8) > 0.35
            sh.fill(full(gl), mode='white')
            # the skirt's shine streaks a little darker (Michael, round 6): a light tone back over them
            tone(sh, full(gl & SKIRT), level=0.55, lpi=LPI)
        # 4. ink lines with the reference's widths
        trace.ink_line_art(sh, full(LINES & ~BL & ~SKIRT), pens=('maru', 'g_pen'), split_mm=0.22, weight=1.0, even=0.4)
        trace.ink_line_art(sh, full(LINES & ~BL & SKIRT), pens=('maru', 'g_pen'), split_mm=0.22, weight=1.0,
                           even=0.85, tol=1.2)
        # 4b. the small blossoms the traced lines miss, drawn one by one
        with sh.part('background'):
            blossoms.draw(sh, FLOWERS, FR.P, S, (RH, RW), (H, W), far=lambda x, y: x > 1010 and y > 330,
                          heart_tone=lambda m: tone(sh, m, level=0.12, lpi=LPI))
        # 4c. the path's outline where Michael marked it: one saji line each side, stopping at the figure
        with sh.part('background'):
            fig = full(nd.binary_dilation(pm(P['skirt']) | (HAIRZ & (VP < 0.5)), iterations=4))
            for E in zones.PATH_EDGES:
                Q = geom.catmull(np.array(E, float), 12)
                effects.ink_visible(sh, FR.pts(Q), ~fig, pen='saji', pressure=0.8, taper=(0.8, 1.2))
        # 5. eyes
        with sh.part('eyes'):
            for k in IRIS:
                eye(sh, k)
            face.ink_shape(sh, full(LASH), sigma=1.3)
        # 6. freckles, dots and blush
        with sh.part('face'):
            for cx, cy, r in DOTS:
                rr = max(r * 0.9, 1.6)
                sh.fill(full(((XX - cx) ** 2 + (YY - cy) ** 2) <= rr * rr))
            # the blouse button: a paper disc with one round line (read at 6x)
            th = np.linspace(0, 2 * np.pi, 40)
            sh.fill(full(ellipse((599, 864), 11, 12)), mode='white')
            sh.stroke(FR.pts(np.column_stack([599 + 11 * np.cos(th), 864 + 12 * np.sin(th)])), pen='g_pen',
                      pressure=0.42, taper=(0, 0))
            sh.stroke(FR.pts(zones.NOSE), pen='g_pen', pressure=0.35, taper=(0.3, 0.6))
            trace.ink_line_art(sh, full(BLUSH_L), pens=('maru', 'maru'), split_mm=9, weight=0.9, min_px=1.1)
    effects.border(sh, PANEL)


if __name__ == '__main__':
    t0 = time.time()
    sh = Sheet(W, H, px_per_mm=PPM, journal=sys.argv[1] if len(sys.argv) > 1 else 'page.jsonl', seed=7)
    draw(sh)
    sh.png('panel.png'); sh.close()
    print(f'{time.time() - t0:.0f} s')
