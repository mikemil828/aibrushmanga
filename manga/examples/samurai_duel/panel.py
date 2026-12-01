"""Samurai duel: one tall manga panel drawn from ref.png (1184 x 1760), Michael's QWEN-Manga ComfyUI reference,
with its colour original ref-colour.png (registered to it by prep.py).

    python3 manga/examples/samurai_duel/prep.py                          # measures the reference (about 8 s)
    python3 -m manga.build manga/examples/samurai_duel/panel.py --print 2

Decided before drawing (what an inker would do with this page):
  * Primary: the two faces (the shouting samurai's eye and open mouth, the white-robed one's narrowed profile
    eye), then the hair, the hands on the hilts and the crossed blades with the spark: that is where the panel's
    story is. Then the two robes (black against white: the panel's big value contrast). Pagodas, pine, cherry
    tree, lantern and wet stones last, broader.
  * The reference is already a screened manga page, so its values are the published look: redraw it with pens
    and one 60 lpi dot tone. Its ink lines (dark ridges) become pen strokes with their own widths.
  * Solid black only where the reference is black (blurred lightness < 0.08), paper where it is white or only
    lightly dotted (> 0.85); between them the tone follows the value continuously (blend rule).
  * Faces and hands: skin paper, only the real shadow toned (under the jaw, the neck, the inside of the mouth).
  * Black robe: a black mass with its white fold highlights kept from the reference's own light shapes and light
    ridges, so it reads as cloth, not a hole.
  * White robe: paper, with its fold shading read from the colour original (smooth where the screened stipple
    is blotchy) as a light tone, and the reference's fold lines in ink.
  * Hair: black mass with the shine scraped out as white strands.
  * Blades: paper with their traced edges; the spark a paper burst with thin radial flash lines; the moon a
    paper disc.
  * Background: tone by value; the falling petals stay paper with their traced outlines.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from manga import Sheet, Frame, tone, trace, effects, blossom, prep as mprep
from geo import *
import prep as zones

FR = Frame((W, H), (RW, RH), (M, M), S, lpi=LPI)
PANEL = [(M, M), (M + PW, M), (M + PW, M + PH), (M, M + PH)]
P = dict(np.load('parts.npz'))
Rd, Rl, Lp = (P[k].astype(np.float32) for k in ('Rd', 'Rl', 'Lp'))
Lr, V, Vplain = P['Lr'], P['V'], P['Vplain']
BLACK, PAPER = 0.08, 0.85
PAPER_BG = float(os.environ.get('PAPER_BG', 0.94))   # the background's paper point: the night's light stipple
                                                     # (wet stones, lit sky) stays a light tone, not paper
ROBE_PAPER = float(os.environ.get('ROBE_PAPER', 0.93))   # the white robe: its light stipple is the fold shading
ROBE_PEAK = float(os.environ.get('ROBE_PEAK', 0.55))
YY, XX = np.mgrid[:PH, :PW]


def full(m):
    out = np.zeros((H, W), m.dtype); out[M:M + PH, M:M + PW] = m; return out


def pm(m):
    return np.asarray(Image.fromarray(np.asarray(m, np.uint8) * 255).resize((PW, PH), Image.BILINEAR)) > 127


def pv(a):
    return np.asarray(Image.fromarray(np.asarray(a, np.float32), 'F').resize((PW, PH), Image.BILINEAR))


def big(m, area):
    lab, n = nd.label(m, np.ones((3, 3)))
    sz = nd.sum(m, lab, np.arange(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(sz >= area)[0])


def long_(m, minlen):
    lab, n = nd.label(m, np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for k, s in enumerate(nd.find_objects(lab), 1):
        keep[k] = max(s[0].stop - s[0].start, s[1].stop - s[1].start) >= minlen
    return keep[lab]


# ---- zones at panel scale
FACE, HAIR, ROBE, SKIN = pm(P['face']), pm(P['hair']), pm(P['robe']), pm(P['skin'])
VP = pv(nd.gaussian_filter(V, 1.5)); VPP = pv(Vplain)
CM = pv(nd.gaussian_filter(P['Cm'], 1.5))
BL = nd.gaussian_filter((VPP < BLACK).astype(np.float32), 1.2) > 0.5
# fine light detail inside the black masses (pagoda brackets and tiles, cloth seams, hair strands) stays out of
# the black (round 2: the hair was one black slab; the reference's strands have light gaps between them)
BL &= ~(nd.gaussian_filter(Lp, 1.0) > 0.40)
SKINZ = SKIN & (VP > 0.45) & ~ROBE                      # lit skin (faces, arms, hands, feet)
TREE = pm(P['tree'])
FIG = FACE | SKINZ | ROBE                               # where the figures' paper point holds
FACEZ = nd.binary_dilation(FACE, iterations=int(6 * S))

# ---- the reference's ink lines (dark ridges), without screen specks
LINES = big((Rd > 0.09) & (nd.gaussian_filter(Lp, 1.2) < 0.62), 60)
LINES = (LINES & ~HAIR) | (long_((Rd > 0.10) & HAIR, 38) & HAIR)
# the faces: the ridge filter swells their thin lines into blobs at this small size, so the faces take the
# reference's own dark pixels instead (thin, as drawn), without screen specks
# (round 2): in the figures (faces, hair, skin, the white robe) the reference's dark pixels are clean lines
FIGZ = nd.binary_dilation(FIG | FACE | HAIR, iterations=int(4 * S))
_dk = nd.gaussian_filter(Lp, 0.7)
FLINES = big((_dk < 0.55) & FIGZ & ~HAIR & ~ROBE, 30)
# hair: only the near-black strands and masses, so the dark-stippled gaps between strands stay tone
FLINES |= big((_dk < 0.30) & HAIR, 30)
# the white robe: its fold shadows are stippled, so only real (ridge-shaped) lines count there
FLINES |= big((_dk < 0.50) & (Rd > 0.05) & ROBE & ~nd.binary_dilation(HAIR, iterations=3), 40)
LINES &= ~FIGZ
# white streaks in dark places: hair shine, the black robe's fold highlights, glints on the wet stones
GLINT = long_((Rl > 0.10) & (nd.gaussian_filter(Lp, 4) < 0.45), 40)


# the cherry tree's small flowers, drawn one by one (manga.blossom) where the traced lines miss them
_lines_r = np.asarray(Image.fromarray(LINES.astype(np.uint8) * 255).resize((RW, RH), Image.BILINEAR)) > 60
BLOSSOM_SCALE = float(os.environ.get('BLOSSOM_SCALE', 0.5))   # these flowers are far smaller than the girl panel's
FLOWERS = [(x, y, r * BLOSSOM_SCALE, t) for x, y, r, t in blossom.find(Lr, P['tree'], _lines_r, min_d=9)] \
    if os.environ.get('BLOSSOM', '1') == '1' else []


def draw(sh):
    with sh.clip(PANEL):
        # 1. tone by value
        # the paper point eases from the figures' (0.85) to the background's over a few mm: no knife cut at a zone
        fz = nd.gaussian_filter((FIG | FACE).astype(np.float32), 4 * S)
        pp = PAPER * fz + PAPER_BG * (1 - fz)
        lv = np.clip((pp - VP) / (pp - BLACK), 0, 1)
        # the white robe: fold shading from the colour original, its lit cloth paper
        # the white robe: the reference's light fold stipple becomes a light tone (smoothed more, so the stochastic
        # screen gives soft shapes), deepened where the colour original's folds are darker
        vr = pv(nd.gaussian_filter(V, 3.0))
        rl = np.clip((ROBE_PAPER - vr) / (ROBE_PAPER - 0.35), 0, 1) * ROBE_PEAK
        rl = np.maximum(rl, mprep.fold_tone(CM, ROBE, depth=0.10, peak=ROBE_PEAK))
        lv = np.where(ROBE & ~BL, np.where(rl > 0.04, rl, 0), lv)
        tone(sh, full((lv > 0.02) & ~BL), level=full(lv.astype(np.float32)), lpi=LPI)
        mx, my, mr = zones.MOON                      # the moon's disc paper (the blade in front is inked later)
        sh.fill(full(((XX - mx * S) ** 2 + (YY - my * S) ** 2) <= (mr * S) ** 2), mode='white')
        # 2. the true blacks
        sh.fill(full(BL))
        # 3. white strands and highlights scraped out of the dark
        gl = nd.gaussian_filter(GLINT.astype(np.float32), 0.8) > 0.35
        sh.fill(full(gl), mode='white')
        # 4. ink lines with the reference's widths
        trace.ink_line_art(sh, full(LINES & ~BL), pens=('maru', 'g_pen'), split_mm=0.22, weight=1.0, even=0.4)
        with sh.part('figures'):
            trace.ink_line_art(sh, full(FLINES & ~BL), pens=('maru', 'g_pen'), split_mm=0.25, weight=1.0, even=0.5,
                               min_px=1.1, beta_px=2.5)
        with sh.part('background'):
            if len(FLOWERS):
                blossom.draw(sh, FLOWERS, FR, heart_tone=lambda m: tone(sh, m, level=0.12, lpi=LPI))
        # 4b. the moon: a paper disc with one thin rim
        mx, my, mr = zones.MOON
        th = np.linspace(0, 2 * np.pi, 120)
        rim = FR.pts(np.column_stack([mx + mr * np.cos(th), my + mr * np.sin(th)]))
        sky = nd.binary_dilation(pv(nd.gaussian_filter(V, 2.0)) < 0.90, iterations=int(5 * S))
        effects.ink_visible(sh, rim, full(sky), pen='maru', pressure=0.5)
        # 5. the spark: a paper burst with thin radial lines
        cx, cy = FR.P(*zones.SPARK)
        effects.flash(sh, (cx, cy), 12 * S, 70 * S, count=40, pressure=(0.2, 0.5), seed=5)
    effects.border(sh, PANEL)


if __name__ == '__main__':
    t0 = time.time()
    sh = Sheet(W, H, px_per_mm=PPM, journal=sys.argv[1] if len(sys.argv) > 1 else 'page.jsonl', seed=7)
    draw(sh)
    sh.png('panel.png'); sh.close()
    print(f'{time.time() - t0:.0f} s')
