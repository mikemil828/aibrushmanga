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
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from manga import Sheet, Frame, tone, trace, effects, blossom, geom, nature, prep as mprep
from geo import *
import prep as zones
import blades
import round4 as r4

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
PAGODA_CAP = float(os.environ.get('PAGODA_CAP', 0.8))
BL = np.where(PAGODA, nd.gaussian_filter(Lp, 1.5) < PAGODA_BLACK, BL)
FLECKS = os.environ.get('FLECKS', '1') == '1'
# round 9 (Michael: the reference's fist on the white samurai's hilt had five finger rolls plus the thumb, an error
# in the reference): redrawn by hand with four fingers in the same space (read at 6x)
# round 9b (Michael: redraw the whole hand, not just the fingers): fingers, thumb, back of the hand and the hilt
# between them, all drawn by hand in one go (read at 6x)
FIST_FILL = [(549, 639), (566, 646), (580, 646), (593, 646), (601, 652), (603, 662), (601, 673), (603, 690),
             (609, 701), (592, 708), (560, 707), (543, 705), (539, 690), (541, 672), (545, 655)]
FIST_BLACK = [(572, 664), (576, 665), (581, 701), (574.5, 703)]           # the hilt between finger ends and palm
FIST_LINES = [
    # four fingers: knuckle bumps on the left, creases running right into the hilt
    ([(549, 640), (544.5, 647), (547, 655.5)], 0.55), ([(547, 655.5), (541.5, 663.5), (545, 672)], 0.55),
    ([(545, 672), (540, 680.5), (543, 689)], 0.55), ([(543, 689), (538.5, 697), (544, 705.5)], 0.55),
    ([(547.5, 656), (559, 658.5), (570, 661)], 0.4), ([(545.5, 672.5), (557, 675.5), (571, 677)], 0.4),
    ([(543.5, 689.5), (556, 692.5), (572, 694)], 0.4),
    ([(549, 640), (560, 641.5), (568, 646)], 0.55),                      # the index finger's top under the guard
    ([(544, 705.5), (558, 707.5), (574, 705)], 0.6),                    # the little finger's underside
    # the thumb over the top, its tip to the right
    ([(566, 648), (578, 646), (591, 646.5), (599, 650.5), (602, 657), (599.5, 664), (592, 666.5)], 0.6),
    ([(592, 666.5), (584, 664.5), (576, 662)], 0.45),                     # the thumb's underside
    ([(589, 650), (594, 651.5), (596, 655)], 0.3),                        # its nail
    # the back of the hand down to the wrist
    ([(600.5, 664), (601.5, 676), (603.5, 690), (609, 701)], 0.6),
    ([(581, 703), (592, 707.5), (606, 706)], 0.45),                       # the heel of the palm
]
_fi = Image.new('L', (PW, PH), 0)
ImageDraw.Draw(_fi).polygon([(x * S, y * S) for x, y in FIST_FILL], fill=1)
FIST = os.environ.get('FIST', '0') == '1'      # Michael: keep the hand as traced (the redraws did not work)
FISTZ = np.asarray(_fi, bool) & FIST
BL &= ~FISTZ
# round 9 (Michael: the pine at left was blurry): its pads are drawn crisp: the tone not eased, the branches black
# from the unblurred value, and each pad's edge a row of small needle tufts
PINE_BLACK = float(os.environ.get('PINE_BLACK', 0.12)); PINE_PAD = float(os.environ.get('PINE_PAD', 0.15))
NEEDLE_D = float(os.environ.get('NEEDLE_D', 2.2)); PINE_TONE = float(os.environ.get('PINE_TONE', 0.35))
PINE = np.zeros((PH, PW), bool)
PINE[int(740 * S):int(1100 * S), 0:int(175 * S)] = True
PINE &= ~nd.binary_dilation(ROBE | FACE | HAIR | SKIN, iterations=int(3 * S)) & ~PAGODA
_pv = nd.gaussian_filter(Lp, 1.0)
BL = np.where(PINE, big(_pv < PINE_BLACK, 40), BL)
_pads = PINE & (pv(nd.gaussian_filter(V, 3.0)) > PINE_PAD)
_pads = nd.binary_opening(_pads, iterations=2)
PINE_PADS = big(_pads, 400)
_fl = PAGODA & (nd.gaussian_filter(Lp, 0.8) > 0.55) & (nd.gaussian_filter(Lp, 5 * S) < 0.35)
_fl = big(_fl, 6) & ~big(_fl, 160)
FLECKZ = _fl
# round 5: the hair. Blurred, its dark stipple between the strands turned into one black slab and its lit strands
# into a grey tone. Now only the near-black strands are black (unblurred), the dark stipple stays a dark tone, and
# the lit strands (the rim light across the white samurai's hair) are scraped to paper.
HAIR_BLACK = float(os.environ.get('HAIR_BLACK', 0.14))
HAIR_SHINE = float(os.environ.get('HAIR_SHINE', 0.80))
HAIRZ = nd.binary_dilation(HAIR, iterations=int(4 * S)) & ~FACE
_hl = nd.gaussian_filter(Lp, 1.2)
BL = np.where(HAIRZ, big(_hl < HAIR_BLACK, 40), BL)
HAIRO = nd.binary_dilation(HAIR, iterations=int(12 * S)) & ~FACE    # the hair with its outer (rim-lit) strands
_darkhair = big(HAIRO & (_hl < 0.25), 200)
# the strands inside the dark: thin light ridges scraped out of the black as white hair lines
STRANDS = long_((Rl > float(os.environ.get('STRAND_RL', 0.05))) & HAIR & (nd.gaussian_filter(Lp, 3 * S) < 0.40), 14) & HAIR
# rim-lit strands: light shapes beside the dark hair that touch it (not the sky's light clouds nearby)
SHINE_D = float(os.environ.get('SHINE_D', 6))
SHINE_MAX = float(os.environ.get('SHINE_MAX', 20000))
_lt = HAIRO & (_hl > HAIR_SHINE) & nd.binary_dilation(_darkhair, iterations=int(8 * S))
_lab, _n = nd.label(_lt)
_touch = np.unique(_lab[nd.binary_dilation(_darkhair, iterations=int(4 * S)) & _lt])
_sz = nd.sum(_lt, _lab, np.arange(1, _n + 1))
SHINE = big(_lt & nd.binary_dilation(_darkhair, iterations=int(SHINE_D * S)), 30)
# the loose rim-lit strands out over the sky: light ridges (strand-shaped), not light patches
SHINE |= long_((Rl > float(os.environ.get('RIM_RL', 0.06))) & HAIRO & ~_darkhair & (_hl > 0.70), 20) & HAIRO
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
# round 5: only line-shaped dark in the hair (the near-black strands), not the whole dark mass: taken whole, it
# inked the hair as one black slab whatever the tone under it did
FLINES |= big((_dk < 0.30) & HAIR & (Rd > float(os.environ.get('HAIR_RIDGE', 0.08))), 30)
# round 5: the rim-lit strands outside the hair mass keep their dark outlines
FLINES |= big((_dk < 0.40) & nd.binary_dilation(HAIR, iterations=int(12 * S)) & ~HAIR & ~FACE & (Rd > 0.06), 30)
# the white robe: its fold shadows are stippled, so only real (ridge-shaped) lines count there
FLINES |= big((_dk < 0.50) & (Rd > 0.05) & ROBE & ~nd.binary_dilation(HAIR, iterations=3), 40)
LINES &= ~FIGZ
# white streaks in dark places: hair shine, the black robe's fold highlights, glints on the wet stones
GLINT = long_((Rl > 0.10) & (nd.gaussian_filter(Lp, 4) < 0.45), 40)
# the pagoda roofs' tile rows and bracket edges: short light ridges, kept there as thin white lines
GLINT |= long_((Rl > 0.08) & PAGODA & (nd.gaussian_filter(Lp, 3) < 0.45), 20) & PAGODA
# round 4 (Krea pagoda reference): the tiled bands are ruled, not traced: no black, no traced lines, no glints
BANDS = np.zeros((PH, PW), bool)
for _n in r4.ROOFS:
    BANDS |= r4.roof_band(_n)
BANDZ = nd.binary_dilation(BANDS, iterations=int(1 * S))
BL &= ~BANDS; GLINT &= ~BANDZ                 # the fascia and ridge lines stay
TILES = {n: r4.roof_tiles(n) for n in r4.ROOFS}
DISCS = {n: r4.roof_discs(n) for n in r4.ROOFS}
TILE_TONE = float(os.environ.get('TILE_TONE', 0.3))
EYE_LOWER = [(504.5, 466), (508, 473), (514, 476.5), (521, 476.5)]
EYE_PUPIL = (518.5, 470.5, 2.6)
NOSE_FILL = [(538, 484.5), (551, 485), (550, 491), (546, 499), (540.5, 499)]   # round 9c: kept inside the face edge
# round 9 (Michael: the closed outline with two dots read as a second eye): an open nose, as an inker draws one
# turned away: the tip's underside and one small nostril, no closed outline
NOSE_LINES = [([(538.8, 489), (539.5, 493.5), (542, 496.8), (546, 498.2), (549.5, 497)], 0.45),
              ([(536, 483), (539.5, 486.5)], 0.35)]      # the bridge's shadow edge from the brow
NOSTRILS = [(542.4, 491.4, 1.0)]   # round 9b: moved onto the reference's nostril (read at 14x)
RAFTERS = {'right': dict(off=5.0, step=5.5, size=(1.6, 2.6))}     # the left eaves have their tile ends already
LANTERN_EDGES = [
    ([(1098, 748), (1103, 722), (1118, 703), (1135, 700), (1150, 712), (1157, 735)], 0.45),   # the finial ball
    ([(1098, 762), (1150, 758)], 0.5), ([(1098, 762), (1098, 784)], 0.5),                    # the cap block
    ([(1100, 797), (1060, 822), (1030, 833), (995, 838), (989, 843)], 0.6),                 # the roof's sweep (round 8:
    ([(1096, 788), (1160, 784)], 0.5),                                                       #  read again at 5x; it runs
    ([(990, 846), (1040, 843), (1110, 838), (1184, 836)], 0.55),                             #  out to x 990)
    ([(990, 846), (996, 862), (1050, 866)], 0.5),
    ([(1052, 866), (1184, 866)], 0.55), ([(1060, 878), (1184, 878)], 0.45),                  # the firebox's lid
    ([(1072, 880), (1072, 964)], 0.55), ([(1085, 880), (1085, 962)], 0.35),                  # its corner post
    ([(1070, 964), (1184, 962)], 0.55), ([(1062, 976), (1184, 974)], 0.45),                  # its sill
    ([(1042, 990), (1184, 984)], 0.6), ([(1042, 990), (1042, 1022)], 0.55),                  # the platform
    ([(1042, 1022), (1184, 1015)], 0.6), ([(1060, 1040), (1184, 1035)], 0.5),
]
GLOW_K = float(os.environ.get('GLOW_K', 0.3)); GLOW_D = float(os.environ.get('GLOW_D', 7.0))   # round 7: the stone stays dark
STONE_K = float(os.environ.get('STONE_K', 1.4)); STONE_ADD = float(os.environ.get('STONE_ADD', 0.2))
TILE_P = float(os.environ.get('TILE_P', 0.6))
SPARK_LINES = os.environ.get('SPARK_LINES', '1') == '1'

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
# ---- the lantern (round 4, Krea lantern reference): the window panes paper in a double frame with a lattice,
# the stone round them lit; inside the lantern no small black blobs or short traced specks (they read as junk)
WINZ = np.zeros((PH, PW), bool)
for w_ in r4.WINDOWS:
    WINZ |= r4.quad_mask(w_['inner'])
LANZ = np.zeros((PH, PW), bool)
_x0, _y0, _x1, _y1 = r4.LANTERN_BOX
LANZ[int(_y0 * S):int(_y1 * S), int(_x0 * S):int(_x1 * S)] = True
LANZ &= ~(TREE & (pv(nd.gaussian_filter(V, 2.0)) > 0.75)) & ~nd.binary_dilation(ROBE | FACE | HAIR, iterations=int(6 * S))
BL = (BL & ~LANZ) | (big(BL & LANZ, 400) & LANZ)
LINES = (LINES & ~LANZ) | (long_(LINES & LANZ, 40) & LANZ)
_WOUT = np.zeros((PH, PW), bool)
# the lantern's stone (round 7): its outline read off the reference, figures and blossom left out
_si_ = Image.new('L', (PW, PH), 0)
ImageDraw.Draw(_si_).polygon([(x * S, y * S) for x, y in [(1096, 700), (1160, 700), (1184, 760), (1184, 1130),
                              (1085, 1130), (1085, 1040), (1040, 1025), (1040, 985), (1065, 975), (1065, 880),
                              (1050, 866), (1030, 840), (1096, 785)]], fill=1)
STONEZ = np.asarray(_si_, bool) & ~nd.binary_dilation(ROBE | FACE | HAIR, iterations=int(6 * S))
for w_ in r4.WINDOWS:
    _WOUT |= r4.quad_mask(w_['outer'])
LINES &= ~nd.binary_dilation(_WOUT, iterations=int(7 * S))      # the frames are ruled instead
BL &= ~nd.binary_dilation(_WOUT, iterations=int(2 * S))
# the lantern lies inside the figures' line zone: there too only long lines, none on the frames
FLINES = (FLINES & ~LANZ) | (big(long_(FLINES & LANZ & (Rd > 0.09), 30), 80) & LANZ)
FLINES &= ~nd.binary_dilation(_WOUT, iterations=int(7 * S))
_wd = nd.distance_transform_edt(~WINZ) / S                     # ref px from the panes
GLOW = np.where(LANZ, GLOW_K * np.exp(-_wd / GLOW_D), 0)


# the cherry tree's small flowers, drawn one by one (manga.blossom) where the traced lines miss them
_lines_r = np.asarray(Image.fromarray(LINES.astype(np.uint8) * 255).resize((RW, RH), Image.BILINEAR)) > 60
BLOSSOM_SCALE = float(os.environ.get('BLOSSOM_SCALE', 0.5))   # far smaller flowers than the girl panel's
CROWN_ARCS = os.environ.get('CROWN_ARCS', '0') == '1'
BLOSSOM_D = int(os.environ.get('BLOSSOM_D', 9))              # spacing between found flowers, ref px
FLOWERS = [(x, y, r * BLOSSOM_SCALE, t) for x, y, r, t in blossom.find(Lr, P['tree'] & ~nd.binary_dilation(P['robe'], iterations=6), _lines_r, min_d=BLOSSOM_D)] \
    if os.environ.get('BLOSSOM', '0') == '1' else []      # round 4: off (they read as stickers), see the stamps
# round 4 (Krea crown reference): small paper flower silhouettes packed over the crown's shaded clumps and over
# the black just inside the crown's edge, so the clusters end in flowers against the dark
FLOWER_R = float(os.environ.get('FLOWER_R', 3.4))          # ref px
_vt = pv(nd.gaussian_filter(V, 2.0))
_crown = TREE & ~nd.binary_dilation(ROBE, iterations=int(4 * S)) & ~BLADEZ & ~PAGODA
_lit = _crown & (_vt > 0.70) & ~BL
_shaded = _crown & (_vt > 0.55) & (_vt < 0.86) & ~BL
_edge = BL & _crown & nd.binary_dilation(_lit, iterations=int(FLOWER_R * 0.9 * S))
_lit_in = _lit & ~PAGODA & nd.binary_erosion(TREE, iterations=int(3 * S))
FLOWER_C = r4.flower_centres(_shaded | _edge | _lit_in, 1.75 * FLOWER_R * S)
FLOWERZ = r4.flower_mask(FLOWER_C, FLOWER_R * S) & (_shaded | _lit_in | nd.binary_dilation(_edge, iterations=int(FLOWER_R * S)))
CROWN_BASE = _lit_in | _shaded                                # a light tone under the flowers: it stays in the gaps
CROWN_TONE = float(os.environ.get('CROWN_TONE', 0.18))
FLOWERZ &= ~nd.binary_dilation(LINES, iterations=max(1, int(0.8 * S)))   # the branches stay drawn
# round 4 (Krea katana reference): the spark is white spikes cut out of the dark round a paper core
SPIKES = r4.spark_spikes(np.array(zones.SPARK))
_sd = np.hypot(XX - zones.SPARK[0] * S, YY - zones.SPARK[1] * S) / S
SPARK_EASE = np.clip((_sd - 9.0) / 30.0, 0, 1) ** 0.8         # the tone fades into the core


def _line_mask(Q):
    im = Image.new('L', (PW, PH), 0)
    ImageDraw.Draw(im).line([(x * S, y * S) for x, y in Q], fill=1, width=1)
    return np.asarray(im, bool)


LINES &= ~FISTZ; FLINES &= ~FISTZ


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
        lv = np.where(BL | PINE, lv, nd.gaussian_filter(lv, 1.2 * S))   # round 9: the pine stays crisp
        lv = np.where(PINE_PADS & ~BL, np.minimum(lv, PINE_TONE), lv)   # the needles carry the dark
        lv = np.where(BANDS, TILE_TONE, lv)                       # round 4: the tile bands, ruled later
        lv = np.where(CROWN_BASE & ~BL & ~STONEZ, np.maximum(lv, CROWN_TONE), lv)
        # round 7: the lantern's stone a full shade darker than the value says (it read pale beside the reference)
        _st = nd.gaussian_filter((STONEZ & ~nd.binary_dilation(_WOUT, iterations=int(2 * S))).astype(np.float32), 2 * S)
        lv = lv + _st * np.clip(lv * (STONE_K - 1) + STONE_ADD, 0, 0.6)
        lv = np.clip(lv, 0, 0.92)
        # round 8: under the pagoda eaves the reference is a mottled near-black (dark stipple with light flecks),
        # not solid: cap the tone there so the dots stay open, and the flecks show
        lv = np.where(PAGODA & ~BL & ~BANDS, np.minimum(lv, PAGODA_CAP), lv)
        lv = lv * (1 - GLOW) * SPARK_EASE
        lv = np.where(WINZ | FISTZ, 0, lv)
        tone(sh, full((lv > 0.02) & ~BL), level=full(lv.astype(np.float32)), lpi=LPI)
        mx, my, mr = zones.MOON                      # the moon's disc paper (the blade in front is inked later)
        sh.fill(full(((XX - mx * S) ** 2 + (YY - my * S) ** 2) <= (mr * S) ** 2), mode='white')
        # 2. the true blacks
        sh.fill(full(BL))
        # 3. white strands and highlights scraped out of the dark
        gl = nd.gaussian_filter(GLINT.astype(np.float32), 0.8) > 0.35
        sh.fill(full(gl | SHINE | STRANDS), mode='white')
        if FLECKS:      # round 8: the light flecks in the pagodas' dark (bracket ends, post edges)
            sh.fill(full(FLECKZ), mode='white')
        # 3a. round 4: flower silhouettes in the crown, spark spikes and core
        sh.fill(full(FLOWERZ & ~STONEZ), mode='white')
        _si = Image.new('L', (PW, PH), 0); _sdr = ImageDraw.Draw(_si)
        for sp_ in SPIKES:
            _sdr.polygon([(x * S, y * S) for x, y in sp_], fill=1)
        sh.fill(full(np.asarray(_si, bool) | (_sd < 9.0)), mode='white')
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
        if FIST:
          with sh.part('figures'):
            sh.fill(full(FISTZ), mode='white')
            _hb = Image.new('L', (PW, PH), 0)
            ImageDraw.Draw(_hb).polygon([(x * S, y * S) for x, y in FIST_BLACK], fill=1)
            sh.fill(full(np.asarray(_hb, bool)))
            for Q, pr_ in FIST_LINES:
                sh.stroke(FR.pts(geom.catmull(np.array(Q, float), 8)), pen='g_pen', pressure=pr_, taper=(1.0, 1.5))
        # 4a0. round 5: the shouting samurai's near eye, drawn by hand (read at 12x): the traced lower lid broke up
        # and the pupil was lost
        with sh.part('figures'):
            sh.stroke(FR.pts(geom.catmull(np.array(EYE_LOWER, float), 8)), pen='maru', pressure=0.45, taper=(1.5, 1.5))
            ex, ey, er = EYE_PUPIL
            sh.fill(full(((XX - ex * S) ** 2 + (YY - ey * S) ** 2) <= (er * S) ** 2))
            # round 6: his nose (turned away, its nostrils showing) had filled in as one black blob: paper with
            # its outline and two nostrils drawn
            _ni = Image.new('L', (PW, PH), 0)
            ImageDraw.Draw(_ni).polygon([(x * S, y * S) for x, y in NOSE_FILL], fill=1)
            sh.fill(full(np.asarray(_ni, bool)), mode='white')
            for Q, pr_ in NOSE_LINES:
                sh.stroke(FR.pts(geom.catmull(np.array(Q, float), 8)), pen='g_pen', pressure=pr_, taper=(1.0, 1.5))
            for nx, ny, nr in NOSTRILS:       # an oval tilted down to the right, as in the reference
                _u = (XX - nx * S) * np.cos(0.6) + (YY - ny * S) * np.sin(0.6)
                _v = -(XX - nx * S) * np.sin(0.6) + (YY - ny * S) * np.cos(0.6)
                sh.fill(full((_u / (2.4 * nr * S)) ** 2 + (_v / (1.4 * nr * S)) ** 2 <= 1))
            # the heavy underside of the brow-bridge over the nose
            sh.stroke(FR.pts([(538, 486.5), (544, 485.6), (550, 485.6)]), pen='g_pen', pressure=0.75, taper=(1.0, 0.6))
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
        # round 9: the pine pads' edges as needle tufts
        with sh.part('background'):
            nature.scallops(sh, PINE_PADS, to_page=lambda x, y: (x + M, y + M), step=(2.5, 5.0), bulge=0.6, pen='maru',
                            pressure=0.4, min_len=20.0, skip=0.1, seed=41000)
            # needles: short strokes over each pad, denser where the pad is darker (its underside), fanned a little
            # round the pad's long direction, over a light tone instead of a blurred grey
            rng = np.random.default_rng(4100)
            C = r4.flower_centres(PINE_PADS, NEEDLE_D * S, seed=4101)
            vpad = pv(nd.gaussian_filter(V, 2.5))
            for x, y in C:
                v = vpad[int(y), int(x)]
                if rng.random() > np.clip((0.95 - v) / 0.6, 0, 1):
                    continue
                a = rng.normal(0.25, 0.45)
                L = rng.uniform(2.5, 4.5) * S
                d_ = np.array([np.cos(a), np.sin(a)]) * L / 2
                sh.stroke([(x - d_[0] + M, y - d_[1] + M), (x + d_[0] + M, y + d_[1] + M)], pen='maru',
                          pressure=rng.uniform(0.25, 0.4), taper=(0.5, 0.5))
        # 4a''. round 4: pagoda tile rows and tile ends; the lantern windows' double frames and lattice
        with sh.part('background'):
            for n, rows in TILES.items():
                for Q in rows:
                    sh.stroke(FR.pts(Q), pen='maru', pressure=TILE_P, taper=(0.5, 0.8))
            for n, (C, r) in DISCS.items():
                dm = np.zeros((PH, PW), bool)
                for x, y in C:
                    dm |= ((XX - x * S) ** 2 + (YY - y * S) ** 2) <= (r * S) ** 2
                sh.fill(full(dm), mode='white')
            # round 6: the rafter ends under each eave, small paper blocks in the black (the reference's under-eave
            # detail, too fine for its value to keep)
            _ri = Image.new('L', (PW, PH), 0); _rd = ImageDraw.Draw(_ri)
            for n in RAFTERS:
                for q in r4.rafter_ends(n, **RAFTERS[n]):
                    _rd.polygon([(x * S, y * S) for x, y in q], fill=1)
            sh.fill(full(np.asarray(_ri, bool) & BL), mode='white')
            # round 7: the lantern's block edges, ruled (read at 3x off the reference): it read as a soft blob
            for Q, pr_ in LANTERN_EDGES:
                Q = np.array(Q, float)
                sh.stroke(FR.pts(geom.catmull(Q, 6) if len(Q) > 2 else Q), pen='g_pen', pressure=pr_, taper=(0.3, 0.3))
            for w_ in r4.WINDOWS:
                for q, pr_ in ((w_['outer'], 0.6), (w_['inner'], 0.45)):
                    for k in range(4):              # one stroke per side: a closed stroke rounds the corners
                        a_, b_ = np.array(q[k], float), np.array(q[(k + 1) % 4], float)
                        sh.stroke(FR.pts([a_ + (b_ - a_) * t for t in np.linspace(0, 1, 6)]), pen='g_pen',
                                  pressure=pr_, taper=(0, 0))
                for u in w_['v']:
                    sh.stroke(FR.pts([r4.quad_pt(w_['inner'], u, 0), r4.quad_pt(w_['inner'], u, 1)]), pen='maru',
                              pressure=0.4, taper=(0, 0))
                for v in w_['h']:
                    sh.stroke(FR.pts([r4.quad_pt(w_['inner'], 0, v), r4.quad_pt(w_['inner'], 1, v)]), pen='maru',
                              pressure=0.4, taper=(0, 0))
        # 4b. the moon: a paper disc with one thin rim
        mx, my, mr = zones.MOON
        th = np.linspace(0, 2 * np.pi, 120)
        rim = FR.pts(np.column_stack([mx + mr * np.cos(th), my + mr * np.sin(th)]))
        # round 9 (Michael: the line did not go round the moon): the rim goes all the way round, broken only where
        # a blade crosses in front of the disc (it used to follow the dark sky only, so the lit clouds cut it)
        effects.ink_visible(sh, rim, full(~BLADEZ), pen='maru', pressure=0.5)
        # 5. the spark: a paper burst with thin radial lines
        if SPARK_LINES:                         # round 4: a few thin lines only, outside the spikes
            cx, cy = FR.P(*zones.SPARK)
            effects.flash(sh, (cx, cy), 40 * S, 75 * S, count=14, pressure=(0.15, 0.3), seed=5)
    effects.border(sh, PANEL)


if __name__ == '__main__':
    t0 = time.time()
    sh = Sheet(W, H, px_per_mm=PPM, journal=sys.argv[1] if len(sys.argv) > 1 else 'page.jsonl', seed=7)
    draw(sh)
    sh.png('panel.png'); sh.close()
    print(f'{time.time() - t0:.0f} s')
