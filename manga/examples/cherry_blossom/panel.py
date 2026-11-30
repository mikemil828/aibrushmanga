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
from manga import Sheet, Frame, tone, trace, effects, face
from geo import *
import prep as zones

FR = Frame((W, H), (RW, RH), (M, M), S, lpi=LPI)
PANEL = [(M, M), (M + PW, M), (M + PW, M + PH), (M, M + PH)]
P = dict(np.load('parts.npz'))
Rd, Rl, Lp = (P[k].astype(np.float32) for k in ('Rd', 'Rl', 'Lp'))
Lr, V, Vplain = P['Lr'], P['V'], P['Vplain']
BLACK, PAPER = 0.08, 0.965     # paper only where the reference is white: its light stipple stays a light tone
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
BL = np.where(HAIRZ, nd.gaussian_filter(VPP, 3) < 0.08, BL)
# the skirt is black where the reference is, with its edge eased (no ragged islands), pleat streaks scraped out
BL = np.where(SKIRT, nd.gaussian_filter(VPP, 4) < 0.075, BL)
IRIS = {k: ellipse(v[:2], v[2], v[3]) for k, v in zones.IRIS.items()}
IRIS_ALL = IRIS['left'] | IRIS['right']
EYEBOX = np.zeros((PH, PW), bool)
for x0, y0, x1, y1 in zones.EYEZ.values():
    EYEBOX[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)] = True
FACE_EYE = nd.binary_dilation(FACE, iterations=int(2 * S))        # the eye box only where it lies on the face
EYEBOX &= FACE_EYE

# ---- the reference's ink lines (dark ridges), without screen specks
LINES = big((Rd > 0.09) & (nd.gaussian_filter(Lp, 1.2) < 0.62), 60)
LINES &= ~nd.binary_dilation(IRIS_ALL, iterations=2) & ~BLUSH & ~(DOTZ & ~EYEBOX)
# inside the hair the screen is dark too: only long strand lines count there
LINES = (LINES & ~HAIRZ) | (long_((Rd > 0.13) & HAIRZ, 45) & HAIRZ)
# white strands in the hair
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
IRIS_VIS = {k: ir & ~nd.binary_dilation(LASH, iterations=1) for k, ir in IRIS.items()}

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


def weave(sh):
    """The straw brim as rings of short maru strokes round the crown, only on the brim and only where its value
    is a tone (the reference's lit part is lighter: there the rings are thinner and broken more often)."""
    cx, cy, rx, ry = zones.HAT_C
    vis = BRIM & (VP < 0.93) & ~nd.binary_dilation(LINES, iterations=2)
    rng = np.random.default_rng(11)
    th = np.linspace(-np.pi, np.pi, 1400)
    for t in np.arange(0.36, 1.0, 4.2 / ry):
        wob = 1 + 0.004 * np.sin(th * rng.integers(5, 11) + rng.uniform(0, 6))
        x = (cx + t * rx * wob * np.cos(th)) * S
        y = (cy + t * ry * wob * np.sin(th)) * S
        ok = vis[np.clip(y.astype(int), 0, PH - 1), np.clip(x.astype(int), 0, PW - 1)]
        i = 0
        while i < len(th) - 1:
            if not ok[i]:
                i += 1; continue
            n = int(rng.integers(14, 34))                          # a hand-length stroke, then a small gap
            j = i
            while j < min(i + n, len(th) - 1) and ok[j + 1]:
                j += 1
            if j - i >= 4:
                v = VP[int(np.clip(y[(i + j) // 2], 0, PH - 1)), int(np.clip(x[(i + j) // 2], 0, PW - 1))]
                pr = float(np.clip(0.32 + (0.85 - v) * 1.4, 0.22, 0.7))
                sh.stroke([(x[q] + M, y[q] + M) for q in range(i, j + 1, 3)], pen='maru', pressure=pr)
            i = j + int(rng.integers(1, 4))


def draw(sh):
    o = M
    with sh.clip(PANEL):
        # 1. tone by value, everywhere except where something else owns the place
        lv = np.clip((PAPER - VP) / (PAPER - BLACK), 0, 1)
        lv = np.where(FACE & ~MOUTH, np.where(VP < 0.6, lv, 0), lv)  # skin paper, only real shadow toned
        lv = np.where(BLUSH | (EYEBOX & FACE), 0, lv)
        lv = np.where(HAIRZ, np.minimum(lv, 0.95), lv)
        lv = np.where(BRIM, lv * 0.6, lv)                             # the weave lines carry the rest
        tone(sh, full((lv > 0.02) & ~BL), level=full(lv.astype(np.float32)), lpi=LPI)
        sh.fill(full(nd.gaussian_filter(GROUND_PETALS.astype(np.float32), 1.2) > 0.45), mode='white')
        # 2. the true blacks
        sh.fill(full(BL & ~(EYEBOX & FACE)))
        # 2b. the straw brim: concentric weave rings, drawn (not traced) round the crown
        with sh.part('body'):
            weave(sh)
        # 3. hair: white strands scraped out of the tone
        with sh.part('hair'):
            sh.fill(full(nd.gaussian_filter(GLINT.astype(np.float32), 0.8) > 0.35), mode='white')
        # 4. ink lines with the reference's widths
        trace.ink_line_art(sh, full(LINES & ~BL), pens=('maru', 'g_pen'), split_mm=0.22, weight=1.0, even=0.4)
        # 5. eyes
        with sh.part('eyes'):
            for k in IRIS:
                face.manga_iris(sh, full(IRIS_VIS[k]), pupil=full(PUPIL[k]),
                                lights=None, solid=0.16, fade=0.8, peak=0.74, pupil_r=0.001, sparkles=0,
                                rim=0.8, seed=3)
                face.ink_shape(sh, full(PUPIL[k] & IRIS_VIS[k]), sigma=1.2)
                sh.fill(full(LIGHT[k]), mode='white')
            face.ink_shape(sh, full(LASH), sigma=1.3)
        # 6. freckles, dots and blush
        with sh.part('face'):
            for cx, cy, r in DOTS:
                rr = max(r * 0.9, 1.6)
                sh.fill(full(((XX - cx) ** 2 + (YY - cy) ** 2) <= rr * rr))
            sh.stroke(FR.pts(zones.NOSE), pen='g_pen', pressure=0.35, taper=(0.3, 0.6))
            trace.ink_line_art(sh, full(BLUSH_L), pens=('maru', 'maru'), split_mm=9, weight=0.9, min_px=1.1)
    effects.border(sh, PANEL)


if __name__ == '__main__':
    t0 = time.time()
    sh = Sheet(W, H, px_per_mm=PPM, journal=sys.argv[1] if len(sys.argv) > 1 else 'page.jsonl', seed=7)
    draw(sh)
    sh.png('panel.png'); sh.close()
    print(f'{time.time() - t0:.0f} s')
