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
from manga import Sheet, Frame, tone, trace, effects, blossom, geom, nature, prep as mprep
from geo import *
import prep as zones
import blades

FR = Frame((W, H), (RW, RH), (M, M), S, lpi=LPI)
PANEL = [(M, M), (M + PW, M), (M + PW, M + PH), (M, M + PH)]
P = dict(np.load('parts.npz'))
Rd, Rl, Lp = (P[k].astype(np.float32) for k in ('Rd', 'Rl', 'Lp'))
Lr, V, Vplain = P['Lr'], P['V'], P['Vplain']
BLACK, PAPER = 0.08, 0.85
PAPER_BG = float(os.environ.get('PAPER_BG', 0.94))   # the background's paper point: the night's light stipple
                                                     # (wet stones, lit sky) stays a light tone, not paper
ROBE_PAPER = float(os.environ.get('ROBE_PAPER', 0.86))   # the white robe: its light stipple is the fold shading
ROBE_PEAK = float(os.environ.get('ROBE_PEAK', 0.55))
ROBE_FOLD_DEPTH = float(os.environ.get('ROBE_FOLD_DEPTH', 0.18))   # colour original: this much darker = peak tone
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
BL = big(BL, 120)                    # round 3: no black specks on the stone (lantern, ground): they read as junk
# the pagodas (round 3): their roofs are fine dark texture (tile rows, bracket sets) that a blurred value turns
# into one black mass, so there the black is the reference's own near-black pixels, unblurred
PAGODA = np.zeros((PH, PW), bool)
for x0, y0, x1, y1 in ((820, 140, 1184, 640), (0, 530, 190, 800)):
    PAGODA[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)] = True
PAGODA &= pv(nd.gaussian_filter(V, 8)) < 0.45
PAGODA_BLACK = float(os.environ.get('PAGODA_BLACK', 0.08))
BL = np.where(PAGODA, nd.gaussian_filter(Lp, 1.5) < PAGODA_BLACK, BL)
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
# the pagoda roofs' tile rows and bracket edges: short light ridges, kept there as thin white lines
GLINT |= long_((Rl > 0.08) & PAGODA & (nd.gaussian_filter(Lp, 3) < 0.45), 12) & PAGODA

# ---- the blades (round 3): smooth fitted edges (blades.py) instead of traced ones
_rr = np.asarray(Image.fromarray((Rd > 0.06).astype(np.uint8) * 255).resize((RW, RH), Image.BILINEAR)) > 60
EDGES = {n: blades.edges(n, _rr, nd.gaussian_filter(Lr, 0.6) < 0.6) for n in blades.BLADES}
BLADE = np.zeros((PH, PW), bool)
from PIL import ImageDraw
_bi = Image.new('L', (PW, PH), 0); _bd = ImageDraw.Draw(_bi)
for n, e in EDGES.items():
    if -1 in e and 1 in e:
        a, b = e[-1][0], e[1][0]
        _bd.polygon([tuple(p * S) for p in np.vstack([a, b[::-1]])], fill=1)
BLADE = np.asarray(_bi, bool)
BLADEZ = nd.binary_dilation(BLADE, iterations=int(3 * S))
LINES &= ~BLADEZ; FLINES &= ~BLADEZ; GLINT &= ~BLADEZ
SPARK_R = 22.0                                  # ref px: the edges fade into the burst here
# ---- the speed arcs at top left (round 3): drawn, not traced (traced, each came out doubled)
ARCS = [[(140, 69), (220, 80), (310, 100), (400, 135), (480, 175), (560, 235), (600, 275)],
        [(555, 160), (585, 195), (610, 230), (628, 262)]]
_ai = Image.new('L', (PW, PH), 0); _ad = ImageDraw.Draw(_ai)
for A in ARCS:
    _ad.line([(x * S, y * S) for x, y in A], fill=1, width=int(10 * S))
ARCZ = np.asarray(_ai, bool)
LINES &= ~ARCZ
# ---- the lantern's lit window (round 3): paper with its frame and lattice ruled (read at 5x)
WINDOWS = [dict(box=(1090, 888, 1137, 956), v=[1113], h=[908, 932]),
           dict(box=(1160, 893, 1184, 956), v=[1172], h=[911, 934])]
WINZ = np.zeros((PH, PW), bool)
for w_ in WINDOWS:
    x0, y0, x1, y1 = w_['box']
    WINZ[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)] = True
LINES &= ~WINZ


# the cherry tree's small flowers, drawn one by one (manga.blossom) where the traced lines miss them
_lines_r = np.asarray(Image.fromarray(LINES.astype(np.uint8) * 255).resize((RW, RH), Image.BILINEAR)) > 60
BLOSSOM_SCALE = float(os.environ.get('BLOSSOM_SCALE', 0.5))   # far smaller flowers than the girl panel's
CROWN_ARCS = os.environ.get('CROWN_ARCS', '1') == '1'
BLOSSOM_D = int(os.environ.get('BLOSSOM_D', 9))              # spacing between found flowers, ref px
FLOWERS = [(x, y, r * BLOSSOM_SCALE, t) for x, y, r, t in blossom.find(Lr, P['tree'] & ~nd.binary_dilation(P['robe'], iterations=6), _lines_r, min_d=BLOSSOM_D)] \
    if os.environ.get('BLOSSOM', '1') == '1' else []


def _line_mask(Q):
    im = Image.new('L', (PW, PH), 0)
    ImageDraw.Draw(im).line([(x * S, y * S) for x, y in Q], fill=1, width=1)
    return np.asarray(im, bool)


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
        rl = np.maximum(rl, mprep.fold_tone(CM, ROBE, depth=ROBE_FOLD_DEPTH, peak=ROBE_PEAK))
        lv = np.where(ROBE & ~BL, np.where(rl > 0.04, rl, 0), lv)
        # round 3: the level eased a little, so steep value steps don't beat in the print (moire check)
        lv = np.where(BL, lv, nd.gaussian_filter(lv, 1.2 * S))
        lv = np.where(WINZ, 0, lv)
        tone(sh, full((lv > 0.02) & ~BL), level=full(lv.astype(np.float32)), lpi=LPI)
        mx, my, mr = zones.MOON                      # the moon's disc paper (the blade in front is inked later)
        sh.fill(full(((XX - mx * S) ** 2 + (YY - my * S) ** 2) <= (mr * S) ** 2), mode='white')
        # 2. the true blacks
        sh.fill(full(BL))
        # 3. white strands and highlights scraped out of the dark
        gl = nd.gaussian_filter(GLINT.astype(np.float32), 0.8) > 0.35
        sh.fill(full(gl), mode='white')
        # 3b. the blades: paper between their edges, with the reference's light streaks as a pale tone
        sh.fill(full(BLADE), mode='white')
        bv = np.clip((0.97 - VP) / 0.7, 0, 0.35)
        tone(sh, full(BLADE & (bv > 0.06)), level=full(bv.astype(np.float32)), lpi=LPI)
        # 4. ink lines with the reference's widths
        trace.ink_line_art(sh, full(LINES & ~BL), pens=('maru', 'g_pen'), split_mm=0.22, weight=1.0, even=0.4)
        with sh.part('figures'):
            trace.ink_line_art(sh, full(FLINES & ~BL), pens=('maru', 'g_pen'), split_mm=0.25, weight=1.0, even=0.5,
                               min_px=1.1, beta_px=2.5)
        with sh.part('background'):
            # the crown (round 3): the blossom mass as clusters, the way an inker suggests hundreds of tiny
            # flowers: the edges of its slightly shaded sub-clumps drawn as rows of small arcs
            if CROWN_ARCS:
                vt = pv(nd.gaussian_filter(V, 2.0))
                crown = TREE & ~nd.binary_dilation(ROBE, iterations=int(4 * S)) & (vt > 0.70)
                sub = crown & (vt < 0.86)
                sub = nd.binary_opening(sub, iterations=2)
                nature.scallops(sh, sub, to_page=lambda x, y: (x + M, y + M), step=(3.0, 6.0), bulge=0.45, pen='maru',
                                pressure=0.35, min_len=14.0, skip=0.2)
            if len(FLOWERS):
                blossom.draw(sh, FLOWERS, FR, heart_tone=lambda m: tone(sh, m, level=0.12, lpi=LPI))
        # 4a. blade edges: one long stroke each, thin back, heavier cutting edge; none inside the spark
        with sh.part('blades'):
            sp = np.array(zones.SPARK)
            for n, e in EDGES.items():
                for side, (pts, sup) in e.items():
                    vis = (np.hypot(*(pts - sp).T) > SPARK_R) & (sup > 0.3)
                    for run in np.split(np.arange(len(pts)), np.nonzero(np.diff(vis.astype(int)))[0] + 1):
                        if not vis[run[0]] or len(run) < 6:
                            continue
                        sh.stroke(FR.pts(pts[run]), pen='g_pen', pressure=0.55 if side > 0 else 0.3,
                                  taper=(1.0, 2.5))
        # 4a'. the speed arcs: a white streak with a thin line on each side, tapered at both ends
        with sh.part('effects'):
            for A in ARCS:
                Q = geom.catmull(np.array(A, float), 10)
                T = np.gradient(Q, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
                Nn = np.column_stack([-T[:, 1], T[:, 0]])
                wv = np.sin(np.linspace(0, np.pi, len(Q))) * 2.2
                sh.fill(full(nd.binary_dilation(_line_mask(Q), iterations=int(1.5 * S))), mode='white')
                for sg in (-1, 1):
                    sh.stroke(FR.pts(Q + sg * Nn * wv[:, None]), pen='maru', pressure=0.45, taper=(2.0, 3.0))
        # 4a''. the lantern window: frame and lattice, thin ruled lines
        with sh.part('background'):
            for w_ in WINDOWS:
                x0, y0, x1, y1 = w_['box']
                sh.stroke(FR.pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]), pen='g_pen', pressure=0.5,
                          taper=(0, 0))
                for x in w_['v']:
                    sh.stroke(FR.pts([(x, y0), (x, y1)]), pen='maru', pressure=0.6, taper=(0, 0))
                for y in w_['h']:
                    sh.stroke(FR.pts([(x0, y), (x1, y)]), pen='maru', pressure=0.6, taper=(0, 0))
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
