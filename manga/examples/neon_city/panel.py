"""A single wide manga panel drawn from the neon-city reference (ref.png, 1920 x 1080): a rainy shopping street at
night seen from above, neon signs on both sides, a crosswalk with umbrellas and a taxi, a starry sky. A test of an
urban environmental scene.

Decided before drawing:
  * One wide panel on a landscape sheet, 8 px/mm, 10 mm margins: the reference maps in at x1.433.
  * Primary: the street running to its bright vanishing point, with the crosswalk, the taxi and the umbrellas in
    the middle; the neon signs that frame it on both sides. Secondary: the building faces and their lit windows.
    Background: the sky and the far city, broad and soft.
  * Night in black and white: the light sources (signs, windows, shop fronts, the glow down the street) are paper;
    everything else is tone stepped by the reference's value. Solid black only where the reference is black
    (blurred lightness < BLACK: the two foreground buildings, the near road, a few deep facades).
  * Buildings are ruled, not traced: their edges are read from the reference as vertical, horizontal and
    vanishing-point lines (city.ruled_lines) and inked with a ruler-straight maru pen; the skyline and the main
    corners are hand data, heavier, with a G-pen weight on the foreground buildings.
  * Neon: the sign face a mid tone, the tubes (glyphs and border) scraped to paper with a thin outline, and a soft
    glow: the tone around each sign thins out toward it. Glyphs are the reference's shapes, nothing readable added.
  * Lit windows paper with their mullions ruled; the furniture inside as a light tone. Shop fronts the same.
  * Sky a soft gradation tone, lighter along the Milky Way and in the clouds; stars scraped white, the brightest
    with a small cross. The far city a flat tone with white window dots.
  * Wet road: tone smeared downward so the neon reflections become vertical streaks of paper; the lane lines and
    the crosswalk paper with ruled edges.
  * Wires, poles, lamps and traffic lights drawn: wires as long maru curves traced from the reference's thin dark
    lines; poles with a G-pen. The taxi and the pedestrians with umbrellas are hand polygons.
  * Rain over everything last: short slanted streaks, white over dark, hairline ink over light.
"""
import os, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from manga import Sheet, Frame, tone, effects, geom, city, trace, PENS, cache
import street as st
import prep as prep_

# round 20: the slow reference analysis is cached on disk, keyed on these files and the switches they read
MEMO = cache.Script(__file__, 'street.py', 'prep.py')

W, H, PPM = 2912, 1708, 8.0
SEED = 3
OX, OY = 80, 80
RW, RH = 1920, 1080
S = 2752 / RW
LPI = 60
PANEL = [(OX, OY), (OX + 2752, OY), (OX + 2752, OY + 1548), (OX, OY + 1548)]
VP = (1062, 470)
BLACK = 0.08

ref = np.asarray(Image.open('ref.png').convert('RGB'), np.float32) / 255
L = ref.mean(2)
if os.environ.get('LSRC') == 'manga':
    # the redrawn published-manga reference is the tone source; its dot screen is blurred away
    _m = np.asarray(Image.open('ref-manga.png').convert('L').resize((RW, RH), Image.LANCZOS), np.float32) / 255
    L = nd.gaussian_filter(_m, 2.0)
    MAXC = nd.gaussian_filter(_m, 1.0)
    RAWL = _m
else:
    MAXC = ref.max(2)
R_, G_, B_ = ref[..., 0], ref[..., 1], ref[..., 2]
MN = ref.min(2)
Z = dict(np.load('zones.npz'))
YY, XX = np.mgrid[:RH, :RW]

FR = Frame((W, H), (RW, RH), (OX, OY), S, lpi=LPI)
up, upm, P, lay = FR.up, FR.upm, FR.P, FR.lay
SIGN_VARIANT = os.environ.get('SIGN', 'glow')


def smooth(m, s=1.0):
    return nd.gaussian_filter(np.asarray(m, np.float32), s) > 0.5


def steps(Lb):
    """Tone level by the reference's value, in flat steps (as tone is cut from stock sheets)."""
    return np.select([Lb < 0.14, Lb < 0.22, Lb < 0.32, Lb < 0.45, Lb < 0.6, Lb < 0.74],
                     [0.8, 0.66, 0.52, 0.38, 0.24, 0.12], 0.0)


# ------------------------------------------------------------------ zones derived here
back, far, signs, tubes, lit, road, fg = (Z[k] for k in ('back', 'far', 'signs', 'tubes', 'lit', 'road', 'fg'))
sign_lab, n_signs = nd.label(signs)
build = ~back & ~road & ~fg            # building faces, shop fronts, poles: everything between sky and street
if os.environ.get('LSRC') == 'manga' and int(os.environ.get('TONEFILL', 1)):
    # round 19: the window frames and mullions are thin dark lines; blurred into the tone they came out as thick
    # dark bands. On the upper walls the tone is read with those lines filled in from their surroundings (the
    # wall's own stipple is too fine to count as a line), and the ink carries them thin.
    _dk = nd.gaussian_filter(_m, 0.7) < 0.4
    _ln = np.zeros_like(_dk)
    for _a in np.linspace(0, np.pi, 12, endpoint=False):
        _kk = np.zeros((15, 15), bool)
        for _t in np.linspace(-7, 7, 60):
            _kk[int(round(7 + _t * np.sin(_a))), int(round(7 + _t * np.cos(_a)))] = True
        _ln |= nd.binary_opening(_dk, structure=_kk)
    _ln = nd.binary_dilation(_ln & ~(nd.gaussian_filter(_dk.astype(np.float32), 3) > 0.8), iterations=1)
    _w = (~_ln).astype(np.float32)
    _fill = nd.gaussian_filter(_m * _w, 2.0) / np.maximum(nd.gaussian_filter(_w, 2.0), 0.05)
    # only the two big mid-height buildings: the far blocks' small windows turned into fence posts
    _up = nd.gaussian_filter(((build | fg) & ~signs & (YY < 560) & ((XX < 560) | (XX > 1150))).astype(np.float32), 3)
    L = _up * np.where(nd.gaussian_filter(_w, 2.0) > 0.05, _fill, L) + (1 - _up) * L
shops = nd.binary_closing(lit, iterations=6) & build & (YY > 520) & ~signs & (np.abs(XX - VP[0]) > 120)


REFLV = float(os.environ.get('REFLV', 0.55))
GLYPHS = os.environ.get('GLYPHS', '1') == '1'
GLYPHP = float(os.environ.get('GLYPHP', 0.5))
GLYPHT = float(os.environ.get('GLYPHT', 0.95))
GLYPHD = float(os.environ.get('GLYPHD', 0.17))
GLYPHF = float(os.environ.get('GLYPHF', 0.28))
FRAMES = os.environ.get('LSRC') == 'manga' and os.environ.get('FRAMES', '1') == '1'
FRAMEP = tuple(float(v) for v in os.environ.get('FRAMEP', '0.35,0.6').split(','))
NOHAND = os.environ.get('LSRC') == 'manga'    # v2: the near buildings are read from the reference, not hand shapes


def hpoly(pts):
    return np.zeros((RH, RW), bool) if NOHAND else rpoly(pts)


def rpoly(pts):
    from PIL import ImageDraw
    im = Image.new('L', (RW, RH), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=1)
    return np.asarray(im, bool)


cw = np.zeros((RH, RW), bool)
for q in st.CROSSWALKS:
    cw |= rpoly(q)
towers = rpoly(st.TOWERS) & (XX > 985) & (XX < 1175) & (YY < 470)
far = far & ~((XX > 985) & (XX < 1175) & (YY < 470))       # the end of the street is drawn, not detected
far_band = rpoly([(952, st.FAR_BAND[0] - 2), (1140, st.FAR_BAND[0] - 2), (1142, st.FAR_BAND[1] + 2),
                  (948, st.FAR_BAND[1] + 2)])
stripes = np.zeros((RH, RW), bool)
for q in st.crosswalk_stripes():
    stripes |= rpoly(q)
stripes &= cw
if NOHAND:
    # the redrawn reference's own stripes: bright shapes inside the crossing quads (their edges lean as drawn)
    stripes = cw & nd.binary_opening(nd.gaussian_filter(L, 1.2) > 0.72, iterations=2)
    # the main crossing's stripes: hand quads refitted to the redrawn reference (measured on rows 846 and 902:
    # 13 stripes, 34 px pitch at the near edge, edges to the vanishing point). Detecting them merged stripes and
    # reflections on the left into one shape.
    _main = rpoly(st.CROSSWALKS[0])
    _clean = np.zeros_like(stripes)
    _all = st.crosswalk_stripes(x0=737, pitch=34.0, n=13, w=21, top=831, side_bars={'L': (6, 0.7), 'R': (7, 0.68)})
    for _q in _all:
        _clean |= rpoly(_q)
    # the side crossings too: wide paper bars with thin dark gaps, as measured (left 6 bars, right 7)
    stripes = _clean & cw
# the neon's coloured reflections on the wet road run over the crossings (review: the stripes covered them):
# saturated, bright, smeared downward like the streaks they are
_sat = nd.gaussian_filter(ref.max(2) - ref.min(2), (10, 1.5))
crossrefl = (_sat > 0.28) & (nd.gaussian_filter(ref.max(2), (10, 1.5)) > 0.5) & cw
crossrefl = nd.binary_opening(crossrefl, iterations=2)
if NOHAND:
    crossrefl = np.zeros_like(crossrefl)


def _level_map():
    """The panel's tone levels and its solid black, both in reference px."""
    lv = np.zeros((RH, RW), np.float32)
    # sky: a soft gradation, not steps
    Ls = nd.gaussian_filter(L, 3)
    sky = back & ~far
    lv[sky] = (np.clip(1.1 - 1.35 * (Ls + 0.6 * (Ls - nd.gaussian_filter(Ls, 12))), 0.0, 0.84) if os.environ.get('LSRC') == 'manga' else np.clip(0.9 - 1.6 * Ls, 0.1, 0.72))[sky]
    # far city: flat, a step darker than the sky round it; its lit windows paper
    lv[far] = 0.62
    # the end of the street: drawn towers, dark at the top and dissolving into the glow toward the street
    tw = towers & back
    lv[tw] = np.clip(0.66 - 0.66 * np.clip((YY[tw] - 345) / 85, 0, 1) ** 0.8, 0.0, 0.66)
    hz = back & ~tw & (XX > 985) & (XX < 1175) & (YY > 330)
    lv[hz] = np.minimum(lv[hz], np.clip((440 - YY[hz]) / 110, 0, 1) * 0.45)
    # buildings and shops: tone cut area by area between the ruled lines (one stock tone per face, a shadow tone
    # and scratched highlights inside it); tone thins near a light source
    lb = trace.area_tones(1 - L, barrier(), stock=STOCK, shade=0.14, light=0.3, min_area=60, blur=1.5)
    # a face whose cut tone came out solid (median darker than the black line) is black, bounded by its ruled
    # edges, so it comes out straight instead of following the reference's streaks
    bblk = smooth((lb > 0.95) & build & ~LATTICE_BOX, 1.0)
    lb = np.where(lb > 0.95, 0.84, lb)
    gl = city.glow(signs | (lit & (nd.gaussian_filter(L, 2) > 0.7)), 14)
    lb = lb * (1 - 0.55 * gl)
    lv[build] = lb[build]
    # the warm glow down the street: paper toward the vanishing point
    d = np.hypot((XX - VP[0]) / 1.0, (YY - VP[1]) / 0.7)
    lv *= (0.45 + 0.55 * np.clip((d - 25) / 130, 0, 1) ** 0.6) * (build | road) + (~(build | road))
    GLOW_D = d
    # shop fronts at street level: a lit room behind glass reads as paper with its contents in light tone; the
    # face's cut tone would turn it into patches
    Lsh = nd.gaussian_filter(L, 1.5)
    lv[shops] = np.select([Lsh > 0.55, Lsh > 0.38, Lsh > 0.22], [0.0, 0.14, 0.3], 0.52)[shops]
    # road: smeared downward, so reflections stand as vertical streaks; wet asphalt reads darker than its value
    Lv = nd.gaussian_filter(L, (9, 1.3))
    lr = np.where(steps(Lv) > 0, np.minimum(steps(Lv) + 0.14, 0.82), 0)
    lv[road] = lr[road] * (0.35 + 0.65 * np.clip((d[road] - 20) / 110, 0, 1) ** 0.6)
    # near the viewer the wet road is dark and the neon reflections stand in it as light vertical streaks:
    # two values only, so the streaks read as streaks and not as a grey wash
    # (the neon colours are saturated, so their brightest channel finds them better than lightness)
    Lst = nd.gaussian_filter(MAXC, (14, 1.4))
    near = road & (YY > 700) & ~stripes
    streak = near & (Lst > 0.52)
    lv[near] = np.select([Lst[near] > 0.68, Lst[near] > 0.52, Lst[near] > 0.36], [0.0, 0.14, 0.5], 0.8)
    # the far road: a light tone that thins into the glow, the far crossing on a slightly darker band
    fr = road & (YY < 640)
    lv[fr] = np.maximum(lv[fr], np.clip((YY[fr] - 470) / 170, 0, 1) * 0.3)
    lv[far_band & road] = 0.34
    if NOHAND:
        # far road: the redrawn reference's own coverage (dark wet asphalt), not a thin light tone
        Lr = nd.gaussian_filter(L, 2.0)
        qr = np.round(np.clip(1.0 - Lr, 0, 1) / 0.08) * 0.08 * 0.95
        lv[fr] = qr[fr]
    # the crosswalk stripes are paper
    lv[stripes] = 0
    # foreground buildings: dark, few steps
    Lf = nd.gaussian_filter(L, 2.5)
    lv[fg] = np.select([Lf < 0.2, Lf < 0.4, Lf < 0.6], [0.8, 0.5, 0.2], 0.0)[fg]
    # light sources are paper; a lit window is paper to its frame, the furniture inside it a light tone
    lb_ = lit & (nd.gaussian_filter(L, 1.2) > 0.55)
    win = windows(lb_) & (build | fg) & ~signs
    lv[win] = np.where(nd.gaussian_filter(L, 1.2)[win] > 0.6, 0.0, 0.22)
    lv[lb_] = 0
    lv[signs] = 0
    # black only where the reference is black
    Ld = nd.gaussian_filter(L, 2.5)
    blk = smooth((Ld < BLACK) & ~back & ~signs & ~lit & ~stripes, 2.5)
    lab, n = nd.label(blk)
    area = nd.sum(blk, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area >= 250          # no black specks: those stay dark tone
    # black bands on a building face are cut straight: the reference's rain streaks would leave drips
    blk = bblk & ~shops & ~win & ~signs
    # the road: black from the downward-smeared value, so the reflections cut through it as vertical streaks
    blk |= road & ~stripes & (Lst < 0.2) & (d > 150) & ~streak
    fgb = fg & (nd.gaussian_filter(L, 6) < 0.17) & ~win
    fgb = nd.binary_opening(nd.binary_fill_holes(fgb) & ~win, iterations=4) & fg
    # the near left building is drawn from hand shapes instead
    fgl = hpoly(prep_.FG_LEFT)
    Lw_ = nd.gaussian_filter(L, 1.5)
    fgr = hpoly(st.FGR_WALL)
    fgb &= ~fgl & ~fgr
    wr = hpoly(st.FGR_WINDOW)
    blk = blk & ~fgr
    blk |= fgr & ~wr
    for q, t in ((st.FGR_PARAPET, 0.74),):
        m = rpoly(q) & fgr
        blk &= ~m
        lv[m] = t
    # a lit window is a light source: read by its brightest channel (an orange room is bright, not mid-grey)
    Mw = nd.gaussian_filter(MAXC, 1.5)
    for q in (st.FGR_WINDOW, st.FGL_WINDOW):
        wm = rpoly(q)
        lv[wm] = np.select([Mw[wm] > 0.93, Mw[wm] > 0.75, Mw[wm] > 0.5], [0.07, 0.16, 0.3], 0.5)
    wq = hpoly(st.FGL_WINDOW)
    blk = blk & ~fgl
    blk |= (hpoly(st.FGL_WALL) | hpoly(st.FGL_HOUSING)) & ~wq & ~rpoly(st.LIGHTBOX)
    par = hpoly(st.FGL_PARAPET)
    blk &= ~par
    lv[par] = 0.74
    roof = hpoly(st.FGL_ROOF) & ~blk
    lv[roof] = 0.72
    Lw = nd.gaussian_filter(L, 1.5)
    pass                                                         # the window: set with the right one above
    lv[rpoly(st.LIGHTBOX)] = 0
    blk |= fgb
    lv[blk] = 0.8
    if NOHAND:
        # the near corner buildings: tone straight from the redrawn reference's coverage, in steps of 0.08,
        # solid black only where it is black
        near = ((XX < 335) & (YY > 590)) | ((XX > 1525) & (YY > 545)) | (build & ~signs & ~far & ~back & ~towers & (YY < 640))
        Ln = nd.gaussian_filter(L, 1.0)
        # round 8: the reference's local contrast (measured 20-30% above the panel's everywhere) is kept by
        # pushing each place away from its 12 px surroundings before the tone is cut in steps
        Ln0 = Ln
        Ln = np.clip(Ln + 0.6 * (Ln - nd.gaussian_filter(Ln, 12)), 0, 1)
        q = np.round(np.clip(1.0 - Ln, 0, 1) / 0.08) * 0.08
        q = np.where(Ln0 < 0.14, 0.84, np.minimum(q, 0.84))   # round 10: was x0.95 capped 0.76, near walls too light   # black decided on the unboosted value
        lv[near] = q[near]
        # the road below the far crossing: dark wet asphalt in the reference's own coverage, its reflections paper
        rd = road & (YY >= 640) & ~stripes
        Lrd = nd.gaussian_filter(MAXC, (3.0, 1.0))
        qd = np.where(Lrd < 0.14, 0.84, np.round(np.clip(1.0 - Lrd, 0, 1) / 0.08) * 0.08 * 0.95)
        # round 15: the centre lane read grey: ask for more there, up to the tone ceiling. (Round 19 measured why:
        # the screen lays within 0.03 of what is asked; the screen preview's paper 0.96 and ink 0.07 and the 0.84
        # ceiling make the dark end look lighter than the reference's near-black stipple.)
        qd = np.where(qd > 0.4, np.minimum(qd * 1.18, 0.84), qd)
        lv[rd] = qd[rd]
        near = near | rd
        # the asphalt between the main crossing's stripes is dark road, as in the reference
        gapm = cw & ~stripes
        lv[gapm] = np.maximum(qd[gapm], 0.5)
        bn = smooth(nd.gaussian_filter(L, 2.0) < BLACK, 1.5) & near
        blk = (blk & ~near) | bn
        # round 14: the wet asphalt the reference draws solid (dense black stipple, value < 0.17) is black here too
        # smeared downward first, so its edges are the reflections' vertical streaks, not ragged holes
        # round 19: smeared longer (30 px): at 12 px the black's top edge came out as a row of rounded tombstones
        _rt, _rs = (float(v) for v in os.environ.get('ROADBK', '0.32,20').split(','))
        global ROADDK, ROADLV
        _sm = nd.gaussian_filter(L, (_rs, 1.5))
        _dk = rd & smooth(_sm < _rt, 1.5) & ~cw
        if os.environ.get('ROADKIND', 'stipple') == 'black':
            blk = blk | _dk
        else:
            # round 19: the reference draws this asphalt as dense black stipple, not solid black; solid, its top
            # edge (the dark between the tapering reflections) read as a row of tombstones. A dense stipple,
            # darkest where the reference is, keeps the streaks' soft ends.
            ROADDK = _dk
            ROADLV = np.clip(1.0 - _sm * 0.9, 0.5, 0.96)
    # pure paper only where the reference is white (Michael, round 3): everything lighter than its surroundings
    # but still coloured (the orange glow, lit rooms, a cream taxi roof) keeps at least a light tone, so the few
    # white places (tubes, the brightest windows, the heart of the glow) stand out as the brightest things
    if NOHAND:
        # round 13: the glow down the street measured 0.04-0.07 darker than the reference near the vanishing
        # point; thin the tone there (the reference's own value still sets it, this only lifts it)
        g13 = np.clip((200 - GLOW_D) / 170, 0, 1) ** 1.2
        lv = lv * (1 - 0.3 * g13)
    lv = np.where(signs, lv, np.maximum(lv, paper_floor()))     # sign faces get their own tone in neon()
    lv[stripes] = np.minimum(lv[stripes], 0.07)                  # stripes: the street's brightest marks
    # the side crossings lie on the asphalt: the gaps between their stripes are dark road, so the stripes read as
    # paint on the street and not as a grille floating over it
    for q in (st.SIDE_CROSS_L, st.SIDE_CROSS_R):
        gap = rpoly(q) & ~stripes
        lv[gap] = np.maximum(lv[gap], 0.72)
        # and the strip between the curb and the first stripe is road too
        tl, tr = q[0], q[1]
        strip = rpoly([(tl[0] - 8, tl[1] - 6), (tr[0] + 8, tr[1] - 6), (tr[0] + 8, tr[1] + 1), (tl[0] - 8, tl[1] + 1)])
        strip &= ~stripes
        lv[strip] = np.maximum(lv[strip], 0.72)
    # where a reflection crosses a crossing it lies over both stripe and gap: one light band, the stripes only
    # faintly lighter inside it
    lv[crossrefl & stripes] = 0.1
    lv[crossrefl & ~stripes] = 0.5
    return lv, blk



@MEMO
def _level_map_cached():
    lv, blk = _level_map()
    return lv, blk, ROADDK, ROADLV


def level_map():
    """The panel's tone levels and its solid black, both in reference px (cached on disk: manga.cache)."""
    global ROADDK, ROADLV
    lv, blk, ROADDK, ROADLV = _level_map_cached()
    return lv, blk

def paper_floor():
    """The least tone a place may carry, by the reference's lightness: 0 only where it is near white."""
    Lb = nd.gaussian_filter(L, 1.5)
    return np.select([Lb > PAPER, Lb > 0.76, Lb > 0.66, Lb > 0.56, Lb > 0.46], [0.0, 0.07, 0.12, 0.18, 0.26],
                     0.34).astype(np.float32)


PAPER = 0.86


def windows(lb_):
    """Lit windows as whole panes: each lit patch (the furniture cuts its lower part away) is filled out to its
    bounding box, when the patch already fills a fair part of that box and the box is window-sized."""
    m = nd.binary_closing(lb_, structure=np.ones((5, 5), bool))
    lab, n = nd.label(m)
    out = np.zeros_like(m)
    for i, sl in enumerate(nd.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        fill = (lab[sl] == i).mean()
        if 60 < h * w < 9000 and fill > 0.4 and h < 120:
            out[sl] = True
    return out | lb_


LATTICE_BOX = np.zeros((RH, RW), bool)
LATTICE_BOX[0:118, 288:510] = True


def lattice(sh):
    """The steel frame on the left roof: drawn, not a black blob (the reference's lattice is dark on dark)."""
    xs = [296, 348, 400, 452, 504]
    ys = [0, 38, 76, 112]
    n = 0
    for x in xs:
        sh.stroke([P(x, -5), P(x, 114)], pen=bar(3), taper=(0, 0), smooth=False, seed=38000 + n); n += 1
    for y in ys[1:]:
        sh.stroke([P(292, y), P(508, y)], pen=bar(2.2), taper=(0, 0), smooth=False, seed=38000 + n); n += 1
    for a, b in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            for p0, p1 in (((a, y0), (b, y1)), ((b, y0), (a, y1))):
                sh.stroke([P(*p0), P(*p1)], pen='maru', pressure=0.6, taper=(0, 0), smooth=False, seed=38000 + n)
                n += 1
    return n


# round 19: the redrawn reference's roof frame, read from ref-manga.png: light bars on the dark behind them
TRUSS_BARS = [
    ((355, -4), (355, 110)), ((434, -4), (434, 112)), ((503, -4), (503, 114)), ((475, 26), (475, 66)),   # posts
    ((355, 33), (434, 31)), ((434, 30), (503, 22)),                                    # top rail
    ((300, 73), (503, 66)), ((305, 86), (503, 79)), ((358, 94), (503, 87)),            # lower rails
]
TRUSS_BRACES = [
    ((360, 3), (391, 32)), ((399, 3), (391, 32)),                       # the small X over the top rail
    ((357, 72), (434, 33)), ((434, 33), (503, 66)), ((434, 72), (475, 28)), ((475, 26), (503, 64)),
    ((475, 64), (503, 28)), ((360, 36), (432, 70)),
    ((360, 92), (434, 80)), ((440, 80), (503, 92)), ((300, 76), (345, 86)),
]
TRUSS_BOX = (292, 0, 510, 104)


def lattice2(sh):
    """The roof frame drawn as light bars over the dark (round 19; v1's hand lattice no longer fit, and the
    traced lines there were black blobs)."""
    bx0, by0, bx1, by1 = TRUSS_BOX
    box = (XX >= bx0) & (XX < bx1) & (YY >= by0) & (YY < by1)
    # the dark behind the bars is black in the reference (bars and all, blurred it is under 0.35)
    sh.fill(upm(box & (nd.gaussian_filter(RAWL, 3) < 0.33) & (XX > 352) & build))
    n = 0
    for p0, p1 in TRUSS_BARS:
        sh.stroke([P(*p0), P(*p1)], pen=bar(3.2), mode='white', taper=(0, 0), smooth=False, seed=38500 + n); n += 1
    for p0, p1 in TRUSS_BRACES:
        sh.stroke([P(*p0), P(*p1)], pen=bar(2.2), mode='white', taper=(0, 0), smooth=False, seed=38500 + n); n += 1
    return n


STOCK = ((0.25, 0.0), (0.4, 0.12), (0.52, 0.26), (0.64, 0.42), (0.72, 0.58), (0.8, 0.72), (2.0, 0.84))
if os.environ.get('LSRC') == 'manga':
    # the redrawn reference's dot screen is its own coverage (1 - value): cut stock tones close to it
    STOCK = ((0.12, 0.0), (0.2, 0.1), (0.28, 0.2), (0.36, 0.28), (0.44, 0.36), (0.52, 0.44), (0.6, 0.52),
             (0.68, 0.6), (0.76, 0.68), (0.84, 0.76), (2.0, 0.84))
_SEGS = None


def segments():
    """The buildings' ruled edges (computed once: the tone areas and the ink both use them)."""
    global _SEGS
    if _SEGS is None:
        # v2: v1's colour zones (signs especially) sit a little off the redrawn picture and hid its edges
        msk = ~road if NOHAND else (build | fg) & ~signs
        _SEGS = city.ruled_lines(L, vp=VP, mask=msk, contrast=0.06, min_len=20)
    return _SEGS


def barrier():
    from PIL import ImageDraw
    im = Image.new('L', (RW, RH), 0)
    d = ImageDraw.Draw(im)
    for s in segments():
        d.line(s[:4], fill=1, width=2)
    bar = np.asarray(im, bool)
    src = signs | (lit & (nd.gaussian_filter(L, 1.2) > 0.55))
    return bar | (src ^ nd.binary_erosion(src)) | ~build


# ------------------------------------------------------------------ layers
BLK = None
ROADDK = np.zeros((RH, RW), bool)
ROADLV = None


def base(sh):
    global BLK
    lv, blk = level_map()
    BLK = blk
    wk = os.environ.get('WALLKIND', 'stipple') if NOHAND else 'dot'   # round 17: blue-noise stipple ('noise' read as static)
    if wk == 'dot':
        lay(sh, np.ones((RH, RW), bool), lv)
    else:
        # round 16: the reference's walls are hand stipple, not a regular screen: the building faces get a
        # random-dot ('noise') tone, the rest (sky, road, signs) keeps the dot screen
        walls = (build | fg) & ~signs & ~back & ~road
        lay(sh, ~walls & ~ROADDK, lv)
        if ROADDK.any():
            tone(sh, upm(ROADDK), level=up(np.where(ROADDK, ROADLV, 0)), lpi=LPI, kind='stipple',
                 grain_mm=float(os.environ.get('GRAIN', 0.2)))
        lw = np.where(walls, lv, 0)
        tone(sh, upm(walls), level=up(lw), lpi=LPI, kind=wk, grain_mm=float(os.environ.get('GRAIN', 0.2)))
    sh.fill(upm(blk))
    return lv, blk


def sky(sh):
    sk = back & ~far
    rng = np.random.default_rng(5)
    st = city.stars(L, sk & ~nd.binary_dilation(signs, iterations=6), min_contrast=0.045, size=4, max_n=2600)
    for k, (x, y, b) in enumerate(st):
        r = 0.08 + min(b, 0.6) * 1.0
        px, py = P(x, y)
        sh.stroke([(px, py)], pen='white', pressure=min(1, r), mode='white', seed=20000 + k)
        if b > 0.38 and k < 25:
            a = 2.2 + 6 * b
            for dx, dy in ((a, 0), (0, a)):
                sh.stroke([(px - dx, py - dy), (px + dx, py + dy)], pen='white', pressure=0.15, mode='white',
                          taper=(0.25, 0.25), seed=21000 + k)
    # far city windows, and the towers' lit windows down the street
    win = (far | towers) & (nd.gaussian_filter(L, 0.7) > nd.gaussian_filter(L, 4) + 0.12) & (YY < 420)
    sh.fill(upm(nd.binary_dilation(win)), mode='white')
    return len(st)


def neon(sh, variant=None):
    variant0 = variant or SIGN_VARIANT
    n = 0
    tb = nd.binary_dilation(tubes, iterations=1) & signs
    from manga import frame as _fr
    gw_all = nd.gaussian_filter(RAWL, 1.5)
    gd_all = nd.gaussian_filter(RAWL, 0.8)
    for i, sl in enumerate(nd.find_objects(sign_lab), 1):
        if _fr._WINDOW is not None:
            # drawing one area (manga.quick): a sign entirely outside it adds nothing there
            bx0, by0 = P(sl[1].start - 4, sl[0].start - 4)
            bx1, by1 = P(sl[1].stop + 4, sl[0].stop + 4)
            wx0, wy0, wx1, wy1 = _fr._WINDOW
            if bx1 < wx0 or bx0 > wx1 or by1 < wy0 or by0 > wy1:
                if (sign_lab[sl] == i).sum() >= 120:
                    n += 1          # keep the stroke numbering (seeds) as the full drawing has it
                continue
        m = sign_lab == i
        if m.sum() < 120:
            continue
        cs = (slice(max(sl[0].start - 8, 0), sl[0].stop + 8), slice(max(sl[1].start - 8, 0), sl[1].stop + 8))
        hue_r, hue_g, hue_b = (ref[m].mean(0))
        t = tb & m
        variant = variant0
        if NOHAND and GLYPHS:
            # round 19: the glyphs as the redrawn reference draws them (white strokes, darker face), not v1's
            # colour tubes, which sit a little off and left the glyphs as faint outlines on a pale face
            inner = np.zeros_like(m)
            inner[cs] = nd.binary_erosion(m[cs], iterations=4)       # on the sign's own box: much faster
            gw, gd = gw_all, gd_all
            # the glyphs' white strokes; v1's colour tubes added where they fit (they hold a stroke together
            # where the redrawn outline is faint)
            t = (inner & (gw > GLYPHT)) | (t & inner)
            fmed = float(np.median(gw[inner])) if inner.any() else 0.8
            # their outlines, as the reference draws them: grey on a pale face, so darker than the face, not black
            ink = inner & (gd < min(0.74, fmed - GLYPHD))
            ic = ink[cs] & ~(nd.gaussian_filter(ink[cs].astype(np.float32), 2.0) > 0.6)   # lines, not dark edges
            lab_, nl_ = nd.label(ic)
            if nl_:
                sz = nd.sum(ic, lab_, range(1, nl_ + 1))
                ic = np.isin(lab_, 1 + np.nonzero(sz >= 10)[0])
            ink = np.zeros_like(m)
            ink[cs] = ic
            face = m & ~t & ~ink
            facev = float(np.median(gw[face])) if face.any() else 0.5
            lay(sh, m & ~t, float(np.clip(1 - facev, GLYPHF, 0.6)))   # a floor so the glyphs read
            sh.fill(upm(t), mode='white')
            sh.fill(upm(ink))
            n += 1
            variant = 'none'
        if variant == 'glow':
            face = 0.34 if hue_g < 0.6 else 0.22          # pink/orange faces darker than cyan/green
            lay(sh, m & ~t, face)
        elif variant == 'dark':
            lay(sh, m & ~t, 0.62)
        # tubes: paper, with a thin outline where they meet the face
        sh.fill(upm(t), mode='white')
        if variant in ('glow', 'dark', 'ink'):
            f = up(nd.gaussian_filter(t.astype(np.float32), 0.7))
            ys, xs = np.nonzero(upm(m))
            if not ys.size:
                continue        # the sign is outside the area being drawn (manga.quick)
            y0, y1, x0, x1 = ys.min() - 3, ys.max() + 4, xs.min() - 3, xs.max() + 4
            sub = f[y0:y1, x0:x1]
            for Pl in geom.outlines(sub, 0.5, 6):
                Q = geom.simplify(Pl, 0.5)
                if len(Q) > 1:
                    pen_p = 0.18 if variant != 'ink' else 0.4
                    sh.stroke([(x + x0, y + y0) for x, y in Q[:, :2]], pen='maru', pressure=pen_p,
                              taper=(0.2, 0.2), seed=22000 + n)
                    n += 1
        # the sign's own edge
        f = up(nd.gaussian_filter(m.astype(np.float32), 1.0))
        ys, xs = np.nonzero(f > 0.5)
        if not ys.size:
            continue            # outside the area being drawn (manga.quick)
        y0, y1, x0, x1 = ys.min() - 3, ys.max() + 4, xs.min() - 3, xs.max() + 4
        for Pl in geom.outlines(f[y0:y1, x0:x1], 0.5, 20):
            Q = geom.simplify(Pl, 0.8)
            sh.stroke([(x + x0, y + y0) for x, y in Q[:, :2]], pen='maru', pressure=0.35, taper=(0.3, 0.3),
                      seed=23000 + n)
            n += 1
    return n


# ------------------------------------------------------------------ drawn street furniture
def bar(w):
    """A ruler-straight pen of a fixed width given in reference px."""
    mm = w * S / PPM * (0.75 if NOHAND else 1.0)      # v2: the redrawn poles are slimmer
    return PENS['fineliner'].with_(name='bar', min_mm=mm, max_mm=mm, wobble_mm=0.004)


def sag(p0, p1, depth, n=24):
    """A wire hanging between two points: a parabola `depth` px below the straight line at its middle."""
    t = np.linspace(0, 1, n)[:, None]
    a, b = np.array(p0, float), np.array(p1, float)
    Q = a + (b - a) * t
    Q[:, 1] += 4 * depth * t[:, 0] * (1 - t[:, 0])
    return Q


def wire_list():
    W_ = []
    for k in range(6):                                   # left pole to the left building
        W_.append(sag((678, 592 + 5 * k), (88, 652 + 9 * k), 44 + 5 * k))
    for k in range(4):                                   # left pole to the second pole
        W_.append(sag((686, 598 + 6 * k), (860, 534 + 4 * k), 10 + 3 * k))
    for k in range(3):
        W_.append(sag((864, 530 + 4 * k), (940, 500 + 3 * k), 5 + k))
    for k in range(3):
        W_.append(sag((1226, 598 + 5 * k), (1166, 532 + 4 * k), 6 + 2 * k))
    for k in range(5):                                   # right pole across the shop fronts
        W_.append(sag((1236, 603 + 6 * k), (1560, 686 + 7 * k), 26 + 4 * k))
    a = np.array([(1245, 705), (1300, 840), (1365, 965), (1440, 1060), (1452, 1085)], float)
    b = np.array([(1245, 705), (1280, 840), (1330, 965), (1380, 1080), (1382, 1085)], float)
    for t in np.linspace(0, 1, 5):                       # right pole down to the corner
        W_.append(geom.catmull(a * (1 - t) + b * t, 8))
    return W_


def wires(sh):
    rng = np.random.default_rng(31)
    n = 0
    for k, Q in enumerate(wire_list()):
        sh.stroke(FR.pts(Q), pen='g_pen', pressure=float(rng.uniform(0.3, 0.42)), taper=(0.4, 0.4), seed=30000 + k)
        n += 1
    return n


def furniture(sh):
    n = 0
    for k, (x, y0, y1, w) in enumerate(st.POLES):
        sh.stroke(FR.pts([(x, y0), (x, y1)]), pen=bar(w), taper=(0, 0), smooth=False, seed=31000 + k)
        n += 1
    for k, (arm, (hx, hy, ln)) in enumerate(st.LAMPS):
        FR.line(sh, arm, pen=bar(3.2), taper=(0, 0), seed=31100 + k)
        sh.fill(FR.poly([(hx - ln / 2, hy - 3), (hx + ln / 2, hy - 3), (hx + ln / 2 - 1, hy + 1),
                         (hx - ln / 2 + 1, hy + 1)], smooth=0))
        # the light under the head: a soft paper pool
        g = FR.disc((hx, hy + 6), ln * 0.7)
        tone(sh, g, level=0.0, lpi=LPI, mode='white', soft_mm=1.2)
        n += 2
    for k, (a0, a1, box, lamps) in enumerate(st.SIGNALS):
        sh.stroke(FR.pts([a0, a1]), pen=bar(2.5), taper=(0, 0), smooth=False, seed=31200 + k)
        x0, y0, x1, y1 = box
        sh.fill(FR.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], smooth=0))
        for j, (cx, cy, r) in enumerate(lamps):
            sh.fill(FR.disc((cx, cy), r), mode='white')
            if j == len(lamps) - 1:                       # the red one: lit, but a tone
                tone(sh, FR.disc((cx, cy), r * 0.8), level=0.35, lpi=LPI)
        n += 1
    cx, cy, r = st.ROUND_SIGN
    sh.fill(FR.disc((cx, cy), r))
    sh.fill(FR.disc((cx, cy), r - 2.2), mode='white')
    tone(sh, FR.disc((cx, cy), r - 2.2), level=0.5, lpi=LPI)
    sh.stroke(FR.pts([(cx - r * 0.6, cy + r * 0.6), (cx + r * 0.6, cy - r * 0.6)]), pen=bar(2.5), taper=(0, 0),
              smooth=False, seed=31300)
    sh.fill(FR.poly(st.BOLLARD, smooth=0))
    return n


def taxi(sh):
    """The taxi as a solid: three values by plane (lit tops, shaded side, dark glass), the planes' edges in a thin
    pen inside one heavy outline, wheels sitting in arches, and the car's own shadow on the road under it."""
    poly = lambda q, sm=0: FR.poly(q, smooth=sm)
    body = poly(st.TAXI)
    sh.fill(FR.poly([(826, 796), (950, 796), (954, 805), (822, 805)], smooth=6))        # shadow under the car
    sh.fill(body, mode='white')
    tone(sh, body, level=0.7, lpi=LPI)                                                   # the side, in shade
    # the chrome-and-paint band along the side catches the light: a lighter stripe across the doors
    band = poly([(821, 781), (950, 785), (950, 791), (821, 788)]) & body
    sh.fill(band, mode='white')
    tone(sh, band, level=0.22, lpi=LPI)
    for q, lv in ((st.TAXI_TRUNK, 0.1), (st.TAXI_HOOD, 0.1), (st.TAXI_ROOF_PLANE, 0.0),
                  (st.TAXI_SIDE_GLASS, 1.0), (st.TAXI_WINDSHIELD, 1.0)):
        m = poly(q) & body
        sh.fill(m, mode='white')
        if lv >= 1:
            sh.fill(m)
        elif lv:
            tone(sh, m, level=lv, lpi=LPI)
    # glass highlights: one diagonal streak in each pane
    for k, (a, b) in enumerate((((858, 777), (864, 765)), ((882, 777), (888, 765)), ((903, 775), (910, 765)))):
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.9, mode='white', taper=(0.3, 0.3), smooth=False,
                  seed=43000 + k)
    # plane edges, thin
    for k, q in enumerate((st.TAXI_TRUNK, st.TAXI_HOOD, st.TAXI_SIDE_GLASS, st.TAXI_WINDSHIELD)):
        FR.line(sh, q + q[:1], pen='maru', pressure=0.35, taper=(0, 0), seed=43100 + k)
    for k, (a, b) in enumerate(st.TAXI_PILLARS):
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.7, taper=(0, 0), smooth=False, seed=43200 + k)
    FR.line(sh, st.TAXI_BELT, pen='maru', pressure=0.8, mode='white', taper=(0.3, 0.3), seed=43300)    # chrome
    FR.line(sh, [(875, 780), (876, 799)], pen='maru', pressure=0.35, seed=43310)                       # door seam
    # the nose catches the shop light: a white rim down the front corner
    FR.line(sh, [(953, 771), (956, 779), (953, 791)], pen='maru', pressure=0.8, mode='white', taper=(0.3, 0.3),
            seed=43320)
    for k, (x, y, r) in enumerate(st.TAXI_WHEELS):
        sh.fill(FR.disc((x, y - 1), r + 1.6))                                            # the arch
        sh.fill(FR.disc((x, y), r * 0.45), mode='white')
        tone(sh, FR.disc((x, y), r * 0.45), level=0.4, lpi=LPI)
        sh.stroke([P(x - r * 0.25, y - r * 0.25)], pen='white', pressure=0.15, mode='white', seed=43400 + k)
    for x, y, r in st.TAXI_LIGHTS:
        sh.fill(FR.disc((x, y), r), mode='white')
    x, y, r = st.TAXI_ROOF                                                               # the roof light
    lamp = [(x - r, y + 3), (x - r * 0.7, y - r * 0.8), (x + r * 0.7, y - r * 0.8), (x + r, y + 3)]
    sh.fill(FR.poly(lamp, smooth=4), mode='white')
    FR.line(sh, lamp, pen='maru', pressure=0.45)
    sh.fill(FR.poly([(x - r - 1, y + 2), (x + r + 1, y + 2), (x + r, y + 4.5), (x - r, y + 4.5)], smooth=0))
    Q = np.array(st.TAXI + st.TAXI[:1], float)
    sh.stroke(FR.pts(Q), pen='g_pen', pressure=0.42, taper=(0, 0), smooth=False, seed=43500)
    return 1


# Taxi v2: a Crown Comfort-type sedan read from the model sheet (taxi-sheet.png) and placed where the redrawn
# reference puts it (reference px): roof lamp, three glass areas, checkered stripe along the doors, steel wheels
T2_OUT = [(819, 790), (821, 780), (826, 775), (852, 765), (862, 760), (870, 750), (905, 751), (912, 757), (925, 765),
          (936, 767), (952, 769), (958, 778), (957, 792), (950, 798), (822, 798)]
T2_ROOF = [(862, 760), (870, 750), (905, 751), (911, 757), (868, 760)]
T2_TRUNK = [(821, 780), (826, 775), (852, 765), (862, 762), (860, 773), (830, 778)]
T2_GLASS = [(860, 779), (861, 765), (869, 761), (905, 762), (912, 779)]
T2_WSHIELD = [(903, 763), (910, 756), (924, 765), (913, 779), (905, 773)]
T2_HOOD = [(913, 780), (925, 766), (952, 769), (958, 778), (951, 788), (914, 783)]
T2_WHEELS = [(848, 797, 7.5), (921, 799, 8.5)]


def taxi2(sh):
    poly = lambda q, smooth=0: FR.poly(q, smooth=smooth)
    body = poly(T2_OUT)
    sh.fill(poly([(820, 799), (960, 799), (963, 808), (824, 812)], smooth=5))                 # shadow on the road
    sh.fill(body, mode='white')
    tone(sh, body, level=0.3, lpi=LPI)                                                      # painted side, light grey
    for q, lv in ((T2_ROOF, 0.0), (T2_TRUNK, 0.1), (T2_HOOD, 0.12), (T2_WSHIELD, 0.0)):
        m = poly(q) & body
        sh.fill(m, mode='white')
        if lv:
            tone(sh, m, level=lv, lpi=LPI)
    gl = poly(T2_GLASS) & body
    sh.fill(gl, mode='white'); sh.fill(gl)                                                  # the side glass, black
    for k, (a, b) in enumerate((((863, 776), (867, 767)), ((889, 776), (894, 767)))):        # glass glints
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.8, mode='white', taper=(0.3, 0.3), smooth=False, seed=44000 + k)
    for k, (a, b) in enumerate((((881, 762), (882, 779)), ((904, 762), (908, 779)))):        # pillars
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.9, mode='white', taper=(0, 0), smooth=False, seed=44010 + k)
    # checkered stripe along the doors (from the model sheet): 3 px squares, alternate black and paper
    for i, x in enumerate(np.arange(866, 940, 3.0)):
        if i % 2 == 0:
            y0 = 783.5 + (x - 866) * 0.04
            sh.fill(FR.poly([(x, y0), (x + 3, y0 + 0.1), (x + 3, y0 + 2.8), (x, y0 + 2.7)], smooth=0))
    for k, q in enumerate((T2_TRUNK, T2_GLASS, T2_WSHIELD, T2_HOOD, T2_ROOF)):
        FR.line(sh, q + q[:1], pen='maru', pressure=0.4, taper=(0, 0), seed=44100 + k)
    FR.line(sh, [(821, 787), (890, 788), (955, 790)], pen='maru', pressure=0.55, taper=(0, 0), seed=44200)   # belt
    FR.line(sh, [(881, 783), (882, 797)], pen='maru', pressure=0.35, seed=44210)               # door seam
    FR.line(sh, [(955, 772), (957, 780), (954, 791)], pen='maru', pressure=0.8, mode='white', taper=(0.3, 0.3), seed=44220)
    for k, (x, y, r) in enumerate(T2_WHEELS):
        sh.fill(FR.disc((x, y - 1), r + 1.8))                                               # arch and tyre
        sh.fill(FR.disc((x, y), r * 0.62), mode='white')                                    # steel wheel
        tone(sh, FR.disc((x, y), r * 0.62), level=0.25, lpi=LPI)
        sh.fill(FR.disc((x, y), r * 0.2))                                                   # hub
    sh.fill(FR.disc((954, 788), 2.6), mode='white')                                         # headlamp
    lamp = [(878, 752), (878, 748), (881, 742.5), (889, 742.5), (892, 748), (892, 752)]      # TAXI roof lamp
    sh.fill(FR.poly(lamp, smooth=3), mode='white'); FR.line(sh, lamp, pen='maru', pressure=0.5)
    sh.fill(FR.poly([(876, 751.5), (894, 751.5), (894, 754), (876, 754)], smooth=0))
    Q = np.array(T2_OUT + T2_OUT[:1], float)
    sh.stroke(FR.pts(Q), pen='g_pen', pressure=0.42, taper=(0, 0), smooth=False, seed=44500)
    return 1


def umbrellas(sh):
    n = 0
    axes = []        # round 19: (x0, x1, top, axis) of each walker, so its umbrella is mirrored too
    dark = nd.gaussian_filter(L, 0.8) < 0.2
    if NOHAND:      # round 14: the redrawn figures are solid ink in the raw reference; its blur thinned them
        dark = nd.gaussian_filter(RAWL, 1.0) < 0.38
    for k, (bx0, by0, bx1, by1) in enumerate(st.WALKERS):
        # worked in the walker's box plus a margin (the same result as on the whole picture, much faster);
        # x0..y1 are the box in that crop's coordinates
        cs = (slice(max(by0 - 10, 0), by1 + 10), slice(max(bx0 - 10, 0), bx1 + 10))
        ox_, oy_ = cs[1].start, cs[0].start
        x0, y0, x1, y1 = bx0 - ox_, by0 - oy_, bx1 - ox_, by1 - oy_
        m = np.zeros((cs[0].stop - oy_, cs[1].stop - ox_), bool)
        m[y0:y1, x0:x1] = dark[by0:by1, bx0:bx1]
        if NOHAND:
            lab_, n_ = nd.label(m)
            if n_:
                m = lab_ == (1 + int(np.argmax(nd.sum(m, lab_, range(1, n_ + 1)))))
            w_ = x1 - x0
            m[:, :int(x0 + 0.12 * w_)] = False; m[:, int(x1 - 0.12 * w_):] = False
            m = nd.binary_opening(m, iterations=2)       # cut the thin joins to the stripe gaps and reflections
            lab_, n_ = nd.label(m)
            if n_:
                m = lab_ == (1 + int(np.argmax(nd.sum(m, lab_, range(1, n_ + 1)))))
            m = nd.binary_fill_holes(nd.binary_closing(m, iterations=2))
        m = smooth(nd.binary_opening(m), 0.8)
        mf = np.zeros((RH, RW), bool)
        mf[cs] = m
        m = mf
        sh.fill(upm(m))
        n += 1
        if NOHAND and m.any():
            # round 15: legs below the coat (the opening cut them off) and the figure's dark copy in the wet road
            ys_, xs_ = np.nonzero(m)
            yb, cx = ys_.max(), xs_[ys_ > ys_.max() - 4].mean()
            w_ = max(xs_.max() - xs_.min(), 6)
            leg = max(4.0, 0.16 * (yb - ys_.min()))
            for j, dx in enumerate((-0.18, 0.18)):
                sh.stroke(FR.pts([(cx + dx * w_, yb - 2), (cx + dx * w_ * 1.2, yb + leg)]), pen=bar(max(1.6, 0.13 * w_)),
                          taper=(0, 0), smooth=False, seed=32400 + 10 * k + j)
            ax = yb + leg
            axes.append((xs_.min(), xs_.max(), ys_.min(), ax))
            mir = np.zeros_like(m)
            src = m[ys_.min():yb + 1]
            h2 = int(round(src.shape[0] * 0.6))
            if h2 > 2:
                sq = np.asarray(Image.fromarray(src[::-1].astype(np.uint8) * 255).resize((src.shape[1], h2)), bool)
                y0m = int(ax) + 3
                y1m = min(y0m + h2, RH)
                mir[y0m:y1m] = sq[:y1m - y0m]
                mir = mir & ~cw | (mir & cw & stripes)          # on the crossing it shows only on the paint
                # round 19: darker (the reference's are near-black streaks on the paint), broken into
                # vertical streaks the way wet asphalt breaks a reflection
                rng_ = np.random.default_rng(900 + k)
                cols = np.repeat(rng_.random(RW // 2 + 1) > 0.25, 2)[:RW]
                mir &= cols[None, :]
                tone(sh, upm(mir), level=REFLV, lpi=LPI)

    for k, (xl, yr, xr, yt) in enumerate(st.UMBRELLAS):
        # drawn a little larger than the reference's (they read as dots otherwise), grown about the shaft top
        c = (xl + xr) / 2
        g_ = 1.0 if NOHAND else 1.25      # v2: the redrawn umbrellas are already large enough
        xl, xr, yt = c + (xl - c) * g_, c + (xr - c) * g_, yr + (yt - yr) * (1.1 if NOHAND else 1.3)
        w, h = xr - xl, yr - yt
        xc = (xl + xr) / 2
        top = [(xl, yr), (xl + 0.12 * w, yt + 0.4 * h), (xc, yt), (xr - 0.12 * w, yt + 0.4 * h), (xr, yr)]
        nr = 4
        rim = [(xl + w * i / nr, yr + 0.08 * h * np.sin(np.pi * i / nr)) for i in range(nr + 1)]
        # the rim between ribs bows up a little
        edge = []
        for i in range(nr):
            a, b = np.array(rim[i]), np.array(rim[i + 1])
            for t in np.linspace(0, 1, 5)[:-1]:
                p = a + (b - a) * t
                edge.append((p[0], p[1] - 0.07 * h * np.sin(np.pi * t)))
        edge.append(rim[-1])
        dome = geom.catmull(np.array(top, float), 6).tolist() + edge[::-1]
        sh.fill(FR.poly(dome, smooth=0), mode='white')
        if not NOHAND:                     # v2: paper domes, as in the reference
            tone(sh, FR.poly(dome, smooth=0), level=0.1, lpi=LPI)
        FR.line(sh, top, pen='maru', pressure=0.55, taper=(0.1, 0.1), seed=32000 + k)
        FR.line(sh, edge, pen='maru', pressure=0.4, taper=(0.1, 0.1), seed=32100 + k)
        for i in range(1, nr):
            FR.line(sh, [(xc, yt), (xc + (rim[i][0] - xc) * 0.6, yt + 0.55 * h), rim[i]], pen='maru',
                    pressure=0.22, taper=(0.3, 0.1), seed=32200 + 10 * k + i)
        sh.stroke(FR.pts([(xc, yt - 2), (xc, yt)]), pen='maru', pressure=0.6, seed=32300 + k)
        n += 1
        if NOHAND:
            # round 19: the umbrella's copy in the wet road, below its walker's: a pale dome, upside down
            for wx0, wx1, wtop, ax in axes:
                if wx0 - 4 <= xc <= wx1 + 4 and yr <= wtop + 6:
                    mirp = lambda q: (q[0], ax + 0.6 * (ax - q[1]) + 0.6 * (ax - wtop) * 0.0)
                    off = 0.6 * (ax - wtop) * 0.85
                    md = [(x, ax + off + 0.6 * (yr - y)) for x, y in dome]
                    sh.fill(FR.poly(md, smooth=0), mode='white')
                    tone(sh, FR.poly(md, smooth=0), level=0.22, lpi=LPI)
                    FR.line(sh, [(x, ax + off + 0.6 * (yr - y)) for x, y in top], pen='maru', pressure=0.25,
                            taper=(0.2, 0.2), seed=32500 + k)
                    n += 1
                    break
    return n


def crosswalks(sh):
    f = up(nd.gaussian_filter(stripes.astype(np.float32), 0.8))
    n = 0
    clear = ~upm(nd.binary_dilation(crossrefl, iterations=1))       # no stripe edge across a reflection
    for Pl in geom.outlines(f, 0.5, 12):
        Q = geom.simplify(Pl, 0.8)
        for run in geom.visible_runs(Q[:, :2], clear, step=2.0, min_len=4):
            sh.stroke(run, pen='maru', pressure=0.35, taper=(0, 0), seed=33000 + n)
            n += 1
    for k, c in enumerate(st.SIDE_CURBS):                    # the curb: a firm line the crossing hangs from
        FR.line(sh, c, pen='g_pen', pressure=0.7, taper=(0.4, 0.4), seed=33200 + k)
        n += 1
    y0, y1 = st.FAR_BAND
    for k, (x, w) in enumerate(st.FAR_STRIPES):
        q = [(x + 2, y0), (x + 2 + w, y0), (x + w, y1), (x, y1)]
        sh.fill(FR.poly(q, smooth=0), mode='white')
        FR.line(sh, q + q[:1], pen='maru', pressure=0.2, taper=(0, 0), seed=33300 + k)
    segs = city.ruled_lines(L, vp=VP, families=('vp',), mask=road & ~cw, contrast=0.08, min_len=30)
    n += city.rule(sh, segs, to_page=P, pen='maru', pressure=(0.2, 0.45), seed=33500)
    return n


def railings(sh):
    n = 0
    for k, (top, bot, step) in enumerate(st.RAILINGS):
        wt = 1.0 if k < 3 else 0.5                      # the far roof railing: lighter, it is further away
        t0, t1 = np.array(top, float)
        b0, b1 = np.array(bot, float)
        ln = np.hypot(*(t1 - t0))
        for i, t in enumerate(np.arange(0, 1.0001, step / ln)):
            a, b = t0 + (t1 - t0) * t, b0 + (b1 - b0) * t
            sh.stroke(FR.pts([a, b]), pen=bar(2.6 * wt), taper=(0, 0), smooth=False, seed=34000 + 100 * k + i)
            n += 1
        sh.stroke(FR.pts(top), pen=bar(4 * wt), taper=(0, 0), smooth=False, seed=34500 + k)
        sh.stroke(FR.pts(bot), pen=bar(3 * wt), taper=(0, 0), smooth=False, seed=34600 + k)
    return n


def shopdetail(sh):
    """Awnings (their shape from the reference's colour, drawn as striped canvas) and potted plants."""
    Rb, Gb, Bb = (nd.gaussian_filter(ref[..., i], 1.5) for i in range(3))
    red = (Rb > 0.55) & (Gb < 0.42) & (Bb < 0.35) & (Rb - Gb > 0.3)
    green = (Gb > Rb + 0.08) & (Gb > Bb + 0.02) & (Gb > 0.25)
    n = 0
    for k, (x0, y0, x1, y1) in enumerate(st.AWNINGS):
        m = np.zeros((RH, RW), bool)
        m[y0:y1, x0:x1] = (red | green)[y0:y1, x0:x1]
        m = nd.binary_fill_holes(nd.binary_closing(nd.binary_opening(m, iterations=1), iterations=3))
        m = smooth(m, 1.2) & ~signs
        if m.sum() < 100:
            continue
        pm = upm(m)
        sh.fill(pm, mode='white')
        tone(sh, pm, level=0.42, lpi=34, kind='line', angle=0)          # the canvas stripes
        f = up(nd.gaussian_filter(m.astype(np.float32), 0.8))
        for Pl in geom.outlines(f, 0.5, 20):
            Q = geom.simplify(Pl, 1.0)
            sh.stroke([tuple(p[:2]) for p in Q], pen='g_pen', pressure=0.45, taper=(0.3, 0.3), seed=39000 + n)
            n += 1
    for k, (back, front) in enumerate(st.HAND_AWNINGS):
        (a0, a1), (b0, b1) = back, front
        q = [a0, a1, b1, b0]
        m = FR.poly(q, smooth=0)
        sh.fill(m, mode='white')
        tone(sh, m, level=0.45, lpi=34, kind='line', angle=0)          # canvas stripes
        # the valance: a band below the front edge with a scalloped hem
        b0a, b1a = np.array(b0, float), np.array(b1, float)
        hem = []
        ns = 7
        for i in range(ns * 4 + 1):
            t = i / (ns * 4)
            p_ = b0a + (b1a - b0a) * t
            hem.append((p_[0], p_[1] + 7 + 2.5 * abs(np.sin(np.pi * t * ns))))
        val = [tuple(b0a), tuple(b1a)] + hem[::-1]
        vm = FR.poly(val, smooth=0)
        sh.fill(vm, mode='white')
        tone(sh, vm, level=0.6, lpi=34, kind='line', angle=0)
        FR.line(sh, q + q[:1], pen='g_pen', pressure=0.45, taper=(0, 0), seed=39200 + k)
        FR.line(sh, hem, pen='maru', pressure=0.45, taper=(0.2, 0.2), seed=39250 + k)
        n += 2
    # shop fronts: glass paper with the goods in light tone, a frame and mullions
    Mx = nd.gaussian_filter(MAXC, 1.5)
    for k, ((x0, y0, x1, y1), mull) in enumerate(st.SHOPFRONTS):
        m = np.zeros((RH, RW), bool); m[y0:y1, x0:x1] = True
        m &= ~signs & ~rpoly(st.LIGHTBOX)
        lvl = np.where(Mx > 0.93, 0.0, np.where(Mx > 0.75, 0.12, 0.26))
        sh.fill(upm(m), mode='white')
        lay(sh, m, np.where(m, lvl, 0))
        box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        sh.stroke(FR.pts(box), pen='maru', pressure=0.7, taper=(0, 0), smooth=False, seed=39300 + k)
        for j, x in enumerate(mull):
            sh.stroke(FR.pts([(x, y0), (x, y1)]), pen=bar(2.4), taper=(0, 0), smooth=False, seed=39310 + 10 * k + j)
        n += 1
    rng = np.random.default_rng(41)
    for k, ((cx, cy), r, pot) in enumerate(st.PLANTS):
        sh.fill(FR.poly(pot, smooth=0), mode='white')
        tone(sh, FR.poly(pot, smooth=0), level=0.66, lpi=LPI)
        FR.line(sh, pot + pot[:1], pen='maru', pressure=0.5, taper=(0, 0), seed=39500 + k)
        # the foliage: a lumpy dark mass with lit leaf clumps on its upper side
        r = float(r)
        th = np.linspace(0, 2 * np.pi, 72)
        rr = r * (1 + 0.09 * np.sin(9 * th + k) + 0.05 * np.sin(17 * th))
        bush = np.c_[cx + rr * np.cos(th), cy + 0.82 * rr * np.sin(th)]
        bm = FR.poly(bush, smooth=0)
        sh.fill(bm, mode='white')
        tone(sh, bm, level=0.7, lpi=LPI)
        for j in range(7):
            a = rng.uniform(np.pi * 1.1, np.pi * 1.9); q = rng.uniform(0.2, 0.7) * r
            x, y = cx + q * np.cos(a), cy + 0.82 * q * np.sin(a)
            c = r * rng.uniform(0.22, 0.32)
            d = FR.disc((x, y), c) & bm
            sh.fill(d, mode='white')
            tone(sh, d, level=0.18, lpi=LPI)
            ar = np.linspace(np.pi * 0.05, np.pi * 0.95, 7)
            FR.line(sh, [(x + c * np.cos(t), y + c * np.sin(t)) for t in ar], pen='maru', pressure=0.45,
                    taper=(0.2, 0.2), seed=39600 + 20 * k + j)
        sh.stroke(FR.pts(np.vstack([bush, bush[:1]])), pen='g_pen', pressure=0.4, taper=(0, 0), seed=39700 + k)
        n += 1
    return n


def farstreet(sh):
    """The end of the street: tower outlines and antennas, lane lines and stop lines into the glow."""
    n = 0
    T = st.TOWERS
    for k in range(1, len(T) - 2):
        (x0, y0), (x1, y1) = T[k], T[k + 1]
        if min(y0, y1) > 400:
            continue
        sh.stroke([P(x0, y0), P(x1, y1)], pen='maru', pressure=0.4, taper=(0, 0), smooth=False, seed=40000 + k)
        n += 1
    for k, (a, b) in enumerate(st.ANTENNAS):
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.35, taper=(0.2, 0), smooth=False, seed=40100 + k)
        n += 1
    for k, ln in enumerate(st.LANES + st.STOP_LINES):
        # fade the line out toward the glow: a run of short dashes, lighter as they recede
        a, b = np.array(ln[0], float), np.array(ln[1], float)
        for j, t in enumerate(np.linspace(0, 1, 9)[:-1]):
            p0, p1 = a + (b - a) * t, a + (b - a) * (t + 0.1)
            pr = 0.4 * (1 - 0.8 * t) if k < len(st.LANES) else 0.3
            sh.stroke([P(*p0), P(*p1)], pen='maru', pressure=pr, taper=(0, 0), smooth=False,
                      seed=40200 + 20 * k + j)
            n += 1
    return n


def near_left(sh):
    """The near left building's drawn structure: lit rims scraped white, a heavy window frame, the lightbox."""
    n = 0
    for k, (a, b) in enumerate(st.FGL_RIMS):
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.75, mode='white', taper=(0.6, 0.6), smooth=False,
                  seed=42000 + k)
        n += 1
    for k, (a, b) in enumerate(st.FGL_SEAMS):        # panel seams on the wall, barely lit
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.25, mode='white', taper=(1.0, 1.0), smooth=False,
                  seed=42050 + k)
        n += 1
    W_ = st.FGL_WINDOW
    for k in range(4):
        a, b = W_[k], W_[(k + 1) % 4]
        sh.stroke([P(*a), P(*b)], pen=bar(5), taper=(0, 0), smooth=False, seed=42100 + k)
    sh.stroke([P(*st.FGL_MULLION[0]), P(*st.FGL_MULLION[1])], pen=bar(4), taper=(0, 0), smooth=False,
              seed=42110)
    # the window's lit sill: a thin paper line just inside the bottom frame
    a, b = np.array(W_[3], float), np.array(W_[2], float)
    sh.stroke([P(*(a + (0, -6))), P(*(b + (0, -6)))], pen='maru', pressure=0.5, mode='white', taper=(0.3, 0.3),
              smooth=False, seed=42120)
    B = st.LIGHTBOX
    for k in range(3):
        a, b = B[k], B[k + 1]
        sh.stroke([P(*a), P(*b)], pen=bar(4), taper=(0, 0), smooth=False, seed=42200 + k)
    sh.stroke([P(B[3][0], B[3][1]), P(*B[0])], pen=bar(4), taper=(0, 0), smooth=False, seed=42210)
    return n + 8


def window_frames(sh):
    """Lit windows on the building faces get their frames: a thin outline round each pane group and a mullion
    wherever the reference has a dark upright inside it (review round 4: the windows read as white blobs)."""
    lb_ = lit & (nd.gaussian_filter(L, 1.2) > 0.55)
    wins = windows(lb_) & build & ~signs & ~shops
    lab, n_ = nd.label(wins)
    g = nd.gaussian_filter(L, 0.7)
    n = 0
    for i, sl in enumerate(nd.find_objects(lab), 1):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        h, w = y1 - y0, x1 - x0
        if h * w < 80 or h < 6 or w < 6:
            continue
        # only a window set in a dark face: a lit patch inside the glow down the street is not a window
        ring = g[max(y0 - 6, 0):y1 + 6, max(x0 - 6, 0):x1 + 6].copy()
        ring[6:6 + h, 6:6 + w] = np.nan
        if np.nanmedian(ring) > 0.4 or np.hypot((x0 + x1) / 2 - VP[0], ((y0 + y1) / 2 - VP[1]) / 0.7) < 230:
            continue
        box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        sh.stroke(FR.pts(box), pen='maru', pressure=0.5, taper=(0, 0), smooth=False, seed=45000 + n)
        n += 1
        prof = g[y0 + 1:y1 - 1, x0:x1].mean(0)
        base = nd.maximum_filter1d(prof, 9)
        cand = np.nonzero((prof == nd.minimum_filter1d(prof, 7)) & (base - prof > 0.12))[0]
        last = -99
        for c in cand:
            if c < 3 or c > w - 4 or c - last < 6:
                continue
            last = c
            sh.stroke(FR.pts([(x0 + c + 0.5, y0), (x0 + c + 0.5, y1)]), pen=bar(1.6), taper=(0, 0), smooth=False,
                      seed=45000 + n)
            n += 1
    return n


def near_right(sh):
    """The near right building: lit rims and seams scraped white, a heavy window frame with its mullion."""
    n = 0
    for k, (a, b) in enumerate(st.FGR_RIMS):
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.75, mode='white', taper=(0.6, 0.6), smooth=False,
                  seed=44000 + k)
        n += 1
    for k, (a, b) in enumerate(st.FGR_SEAMS):
        sh.stroke([P(*a), P(*b)], pen='maru', pressure=0.25, mode='white', taper=(1.0, 1.0), smooth=False,
                  seed=44050 + k)
        n += 1
    W_ = st.FGR_WINDOW
    for k in range(4):
        sh.stroke([P(*W_[k]), P(*W_[(k + 1) % 4])], pen=bar(5), taper=(0, 0), smooth=False, seed=44100 + k)
    sh.stroke([P(*st.FGR_MULLION[0]), P(*st.FGR_MULLION[1])], pen=bar(4), taper=(0, 0), smooth=False, seed=44110)
    a, b = np.array(W_[3], float), np.array(W_[2], float)
    sh.stroke([P(*(a + (0, -6))), P(*(b + (0, -6)))], pen='maru', pressure=0.5, mode='white', taper=(0.3, 0.3),
              smooth=False, seed=44120)
    return n + 6


# v2 round 11: the near right building read from the redrawn reference (reference px)
NR_BEAM_TOP = [(1542, 662), (1920, 882)]
NR_BEAM_BOT = [(1542, 678), (1920, 904)]
NR_EDGE = [(1543, 668), (1530, 1080)]
NR_WINDOW = [(1592, 822), (1736, 950), (1736, 1080), (1582, 962)]
NR_MULLION = [(1660, 885), (1660, 1012)]
NR_RAIL_BACK = ([(1595, 625), (1822, 625)], [1595, 1607, 1625, 1637, 1652, 1672, 1700], 692)
NR_RAIL_FRONT = ([(1600, 640), (1920, 786)], [(1600, 694), (1920, 880)], 30)
NR_BOXES = [[(1708, 720), (1708, 618), (1800, 618), (1800, 770)], [(1832, 720), (1832, 556), (1920, 556)]]


def near_right2(sh):
    n = 0
    (r0, r1), xs, yb = NR_RAIL_BACK
    sh.stroke(FR.pts([r0, r1]), pen=bar(3), taper=(0, 0), smooth=False, seed=46000); n += 1
    for k, x in enumerate(xs):
        sh.stroke(FR.pts([(x, 625), (x, yb)]), pen=bar(2.2), taper=(0, 0), smooth=False, seed=46010 + k); n += 1
    top, bot, step = NR_RAIL_FRONT
    t0, t1 = np.array(top, float); b0, b1 = np.array(bot, float)
    for i, t in enumerate(np.arange(0, 1.0001, step / np.hypot(*(t1 - t0)))):
        sh.stroke(FR.pts([t0 + (t1 - t0) * t, b0 + (b1 - b0) * t]), pen=bar(2.6), taper=(0, 0), smooth=False,
                  seed=46100 + i); n += 1
    sh.stroke(FR.pts(top), pen=bar(3.6), taper=(0, 0), smooth=False, seed=46200); n += 1
    for k, q in enumerate(NR_BOXES):
        sh.stroke(FR.pts(q), pen='g_pen', pressure=0.6, taper=(0, 0), smooth=False, seed=46300 + k); n += 1
    # the parapet beam catches the light: a light tone between its two edges, a white rim on its top
    beam = FR.poly(NR_BEAM_TOP + NR_BEAM_BOT[::-1], smooth=0)
    sh.fill(beam, mode='white'); tone(sh, beam, level=0.3, lpi=LPI); n += 1
    sh.stroke(FR.pts(NR_BEAM_TOP), pen='g_pen', pressure=0.85, taper=(0, 0), smooth=False, seed=46400)
    sh.stroke(FR.pts(NR_BEAM_BOT), pen='g_pen', pressure=0.6, taper=(0, 0), smooth=False, seed=46401)
    a, b = np.array(NR_BEAM_TOP, float)
    sh.stroke(FR.pts([a + (0, 3), b + (0, 3)]), pen='maru', pressure=0.6, mode='white', taper=(0.4, 0.4),
              smooth=False, seed=46402)
    sh.stroke(FR.pts(NR_EDGE), pen='g_pen', pressure=0.85, taper=(0, 0), smooth=False, seed=46410)
    sh.stroke(FR.pts([(1547, 680), (1535, 1080)]), pen='maru', pressure=0.5, mode='white', taper=(0.4, 0.4),
              smooth=False, seed=46411)                                   # lit rim beside the corner
    W_ = NR_WINDOW
    for k in range(4):
        sh.stroke(FR.pts([W_[k], W_[(k + 1) % 4]]), pen=bar(5), taper=(0, 0), smooth=False, seed=46500 + k)
    inner = [(1598, 830), (1730, 948), (1730, 1074), (1590, 956)]          # the frame is doubled, as drawn
    for k in range(4):
        sh.stroke(FR.pts([inner[k], inner[(k + 1) % 4]]), pen='maru', pressure=0.5, taper=(0, 0), smooth=False,
                  seed=46510 + k)
    sh.stroke(FR.pts(NR_MULLION), pen=bar(4.5), taper=(0, 0), smooth=False, seed=46520)
    return n + 12


# v2 round 12: the near left building read from the redrawn reference (reference px)
NL_BEAM_TOP = [(22, 820), (290, 721)]
NL_BEAM_BOT = [(40, 834), (290, 734)]
NL_EDGE = [(289, 724), (300, 1080)]
NL_WINDOW = [(62, 942), (235, 862), (240, 977), (92, 1075)]
NL_MULLION = [(155, 905), (170, 1024)]
NL_RAIL_FRONT = ([(20, 780), (235, 681)], [(28, 826), (235, 740)], 15)
NL_RAIL_BACK = ([(88, 674), (235, 677)], [92, 110, 122, 135, 150, 165, 180, 192, 205, 220, 233], 724)
NL_BOX = [(0, 622), (88, 626), (88, 800)]
NL_PIPE = [(48, 824), (38, 812), (26, 816), (24, 840), (28, 1080)]


def near_left2(sh):
    n = 0
    (r0, r1), xs, yb = NL_RAIL_BACK
    sh.stroke(FR.pts([r0, r1]), pen=bar(2.6), taper=(0, 0), smooth=False, seed=47000); n += 1
    for k, x in enumerate(xs):
        sh.stroke(FR.pts([(x, 676), (x, yb)]), pen=bar(2.0), taper=(0, 0), smooth=False, seed=47010 + k); n += 1
    top, bot, step = NL_RAIL_FRONT
    t0, t1 = np.array(top, float); b0, b1 = np.array(bot, float)
    for i, t in enumerate(np.arange(0, 1.0001, step / np.hypot(*(t1 - t0)))):
        sh.stroke(FR.pts([t0 + (t1 - t0) * t, b0 + (b1 - b0) * t]), pen=bar(2.4), taper=(0, 0), smooth=False,
                  seed=47100 + i); n += 1
    sh.stroke(FR.pts(top), pen=bar(3.4), taper=(0, 0), smooth=False, seed=47200); n += 1
    sh.stroke(FR.pts(NL_BOX), pen='g_pen', pressure=0.6, taper=(0, 0), smooth=False, seed=47300); n += 1
    beam = FR.poly(NL_BEAM_TOP + NL_BEAM_BOT[::-1], smooth=0)
    sh.fill(beam, mode='white'); tone(sh, beam, level=0.34, lpi=LPI); n += 1
    sh.stroke(FR.pts(NL_BEAM_TOP), pen='g_pen', pressure=0.85, taper=(0, 0), smooth=False, seed=47400)
    sh.stroke(FR.pts(NL_BEAM_BOT), pen='g_pen', pressure=0.6, taper=(0, 0), smooth=False, seed=47401)
    a, b = np.array(NL_BEAM_TOP, float)
    sh.stroke(FR.pts([a + (0, 3), b + (0, 3)]), pen='maru', pressure=0.6, mode='white', taper=(0.4, 0.4),
              smooth=False, seed=47402)
    sh.stroke(FR.pts(NL_EDGE), pen='g_pen', pressure=0.85, taper=(0, 0), smooth=False, seed=47410)
    sh.stroke(FR.pts([(285, 740), (295, 1080)]), pen='maru', pressure=0.5, mode='white', taper=(0.4, 0.4),
              smooth=False, seed=47411)
    FR.line(sh, NL_PIPE, pen='g_pen', pressure=0.7, taper=(0, 0), seed=47420)
    W_ = NL_WINDOW
    for k in range(4):
        sh.stroke(FR.pts([W_[k], W_[(k + 1) % 4]]), pen=bar(5), taper=(0, 0), smooth=False, seed=47500 + k)
    inner = [(68, 946), (229, 871), (234, 971), (96, 1066)]
    for k in range(4):
        sh.stroke(FR.pts([inner[k], inner[(k + 1) % 4]]), pen='maru', pressure=0.5, taper=(0, 0), smooth=False,
                  seed=47510 + k)
    sh.stroke(FR.pts(NL_MULLION), pen=bar(4.5), taper=(0, 0), smooth=False, seed=47520)
    return n + 12


def reflections(sh):
    """The taxi and the two umbrellas on the crossing mirrored in the wet road: a lighter, broken copy."""
    n = 0
    y_axis = 800
    sq = 0.7                                     # a reflection seen from above is shorter than the car
    if NOHAND:
        # v2: the redrawn reference shows the car mirrored dark on the wet road, glass black, the wheels as dark
        # rings and one headlight streak; short, because the road is seen from above
        ya, sq2 = 799, 0.5
        mir = lambda q: [(x, ya + sq2 * (ya - y)) for x, y in q]
        m = FR.poly(mir(T2_OUT), smooth=3)
        sh.fill(m, mode='white')
        tone(sh, m, level=0.72, lpi=LPI)
        sh.fill(FR.poly(mir(T2_GLASS), smooth=0))
        for k, (x, y, r) in enumerate(T2_WHEELS):
            yy = ya + sq2 * (ya - y)
            sh.fill(FR.disc((x, yy), r * 0.8))
            sh.fill(FR.disc((x, yy), r * 0.35), mode='white')
        sh.stroke([P(954, ya + sq2 * 11), P(955, ya + 40)], pen='white', pressure=0.5, mode='white',
                  taper=(0.3, 2.5), seed=41000)
        Tm = None
    else:
        Tm = [(x, y_axis + sq * (y_axis - y)) for x, y in st.TAXI]
    m = FR.poly(Tm, smooth=4) if Tm else None
    if Tm:
        sh.fill(m, mode='white')
        tone(sh, m, level=0.3, lpi=LPI, kind='line', angle=0)        # the copy breaks up into vertical streaks
        wm = FR.poly([(x, y_axis + sq * (y_axis - y)) for x, y in st.TAXI_WINDOWS], smooth=0)
        tone(sh, wm, level=0.55, lpi=LPI)
    for k, (x, y, r) in enumerate([] if NOHAND else st.TAXI_LIGHTS):         # headlights: long light streaks down the road
        yy = y_axis + sq * (y_axis - y)
        sh.stroke([P(x, yy), P(x + 1, yy + 34)], pen='white', pressure=0.5, mode='white', taper=(0.3, 2.5),
                  seed=41000 + k)
        n += 1
    for k in (() if NOHAND else (0, 1)):           # round 13: v1's mirrored walkers sat off the redrawn ones
        xl, yr, xr, yt = st.UMBRELLAS[k]
        x0, y0, x1, y1 = st.WALKERS[k]
        ax = y1 + 2
        dome = [(xl, 2 * ax - yr), (xl + 0.12 * (xr - xl), 2 * ax - (yt + 0.4 * (yr - yt))), ((xl + xr) / 2,
                2 * ax - yt), (xr - 0.12 * (xr - xl), 2 * ax - (yt + 0.4 * (yr - yt))), (xr, 2 * ax - yr)]
        dm = FR.poly(dome, smooth=6)
        sh.fill(dm, mode='white')
        tone(sh, dm, level=0.3, lpi=LPI)
        FR.line(sh, dome, pen='maru', pressure=0.3, taper=(0.3, 0.3), seed=41100 + k)
        # the walker's legs, mirrored: two thin dark strokes from the feet
        cx = (x0 + x1) / 2
        for j, dx in enumerate((-3, 3)):
            sh.stroke([P(cx + dx, y1), P(cx + dx * 1.3, 2 * ax - y1 + 20)], pen='maru', pressure=0.9,
                      taper=(0, 1.0), seed=41200 + 10 * k + j)
        n += 1
    return n


WIDE = float(os.environ.get('WIDE', 0.7))   # round 10: was 0.55, also took shop-front frames


@MEMO
def line_mask():
    """The reference's drawn lines apart from its dot screen: dark pixels that survive an opening with a 15 px line
    in some direction (dots are 2 px, lines are long), minus the dense dark places, which are black areas."""
    thr = np.where((YY > 560) & (XX > 330) & (XX < 1525), 0.45, float(os.environ.get('LTHR', 0.36)))  # street level: paler lines
    dark = nd.gaussian_filter(RAWL, 0.7) < thr       # round 8: a light blur joins lines the dot screen breaks
    # round 9: lines are thin dark; the rims of wide dark patches (reflections, rain blobs) were outlined as drips
    dark_thin = dark & ~((nd.gaussian_filter(dark.astype(np.float32), 2.5) > WIDE) & (YY > 560))   # street level only
    out = np.zeros_like(dark)
    for a in np.linspace(0, np.pi, 12, endpoint=False):
        k = np.zeros((15, 15), bool)
        for t in np.linspace(-7, 7, 60):
            k[int(round(7 + t * np.sin(a))), int(round(7 + t * np.cos(a)))] = True
        out |= nd.binary_opening(dark_thin, structure=k)
    dense = nd.gaussian_filter(dark.astype(np.float32), 3) > 0.8          # round 8: was 0.6, ate wall outlines
    # round 8: on the dark near buildings the traced lines are the reference's rain streaks, outlined into drips;
    # their edges come from the ruled lines instead
    nearb = ((XX < 335) & (YY > 590)) | ((XX > 1525) & (YY > 545))
    longl = np.zeros_like(dark)
    # thin dark only: opening a wide dark patch keeps the whole patch, and its rim became the drip outlines
    thin_dark = dark & nearb & ~(nd.gaussian_filter(dark.astype(np.float32), 2.5) > 0.5)
    for a in np.linspace(0, np.pi, 24, endpoint=False):
        if abs(a - np.pi / 2) < np.radians(20):
            continue          # round 9: near-vertical runs there are rain streaks; the walls' verticals are ruled
        k = np.zeros((33, 33), bool)
        for t in np.linspace(-16, 16, 130):
            k[int(round(16 + t * np.sin(a))), int(round(16 + t * np.cos(a)))] = True
        longl |= nd.binary_opening(thin_dark, structure=k)
    # there only lines straight over 33 px stay (edges, rails, frames); the curved drips go
    res = (out & ~dense & ~nearb) | (longl & ~(nd.gaussian_filter(dark.astype(np.float32), 3) > 0.9))
    if NOHAND:
        bx0, by0, bx1, by1 = TRUSS_BOX
        res &= ~((XX >= bx0) & (XX < bx1) & (YY >= by0) & (YY < by1))      # round 19: the frame is drawn
    return res


_FSEGS = None


def frame_lines():
    """Round 19: the upper walls' thin dark lines (window frames, mullions, floor seams, panel joints), found as
    straight lines (city.ruled_lines mode='line') so they can be ruled thin instead of traced thick."""
    global _FSEGS
    if _FSEGS is None:
        walls = (build | fg) & ~signs & ~back & ~road & (YY < 560) & ~(nd.gaussian_filter(RAWL, 2) < 0.15)
        walls &= (XX < 560) | (XX > 1150)        # the big buildings; the far blocks' windows are too small
        _FSEGS = city.ruled_lines(RAWL, vp=VP, families=('h', 'v', 'vp'), mask=walls, sigma=0.8, contrast=0.07,
                                  min_len=28, mode='dark', along=3)
        # rain streaks on the walls are thin dark verticals too: keep a short vertical only where it stands in a
        # light window (a mullion), long ones (corners, panel joints) anywhere
        _lt = nd.gaussian_filter(RAWL, 4)
        _k = []
        for sg in _FSEGS:
            x0, y0, x1, y1 = sg[:4]
            vert = abs(x1 - x0) < 0.2 * abs(y1 - y0)
            ln = np.hypot(x1 - x0, y1 - y0)
            if vert and ln < 70 and _lt[int((y0 + y1) / 2), int((x0 + x1) / 2)] < 0.62:
                continue
            _k.append(sg)
        _FSEGS = _k
        # the along-smoothing runs a mullion a few px past the frame it stops at: trim both ends
        _t = []
        for x0, y0, x1, y1, st_ in _FSEGS:
            d = np.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / d * 3, (y1 - y0) / d * 3
            _t.append((x0 + ux, y0 + uy, x1 - ux, y1 - uy, st_))
        _FSEGS = _t
    return _FSEGS


def frame_band():
    from PIL import ImageDraw
    im = Image.new('L', (RW, RH), 0)
    d = ImageDraw.Draw(im)
    for s in frame_lines():
        d.line(s[:4], fill=1, width=5)
    return np.asarray(im, bool)


def inklines(sh):
    m = line_mask()
    if FRAMES:
        m = m & ~frame_band()        # round 19: those are ruled (frames()), not traced
    n, beta = trace.ink_line_art(sh, upm(m), pens=('maru', 'g_pen'), min_len_px=14, seed=41000, weight=float(os.environ.get('LW', 1.25)), even=0.6,
                                  beta_px=8.0)   # round 8: thick blobs were filled as black drips
    return n


def ruled(sh):
    bld = build | fg
    fgl = rpoly(prep_.FG_LEFT)                  # drawn by hand in near_left()
    mid = lambda s: (int((s[1] + s[3]) / 2), int((s[0] + s[2]) / 2))
    fgr = rpoly(st.FGR_WALL)
    near = [s for s in segments() if fg[mid(s)] and not fgl[mid(s)] and not fgr[mid(s)]]
    rest = [s for s in segments() if not fg[mid(s)]]
    # on the foreground buildings the edges are lit rims: scraped white where they cross black, inked elsewhere
    on_black = [s for s in near if BLK[int((s[1] + s[3]) / 2), int((s[0] + s[2]) / 2)]]
    on_tone = [s for s in near if not BLK[int((s[1] + s[3]) / 2), int((s[0] + s[2]) / 2)]]
    for k, s in enumerate(on_black):
        sh.stroke([P(*s[:2]), P(*s[2:4])], pen='maru', pressure=0.55, mode='white', taper=(0.4, 0.4),
                  smooth=False, seed=35000 + k)
    city.rule(sh, on_tone, to_page=P, pen='g_pen', pressure=(0.45, 0.75), strength=(0.06, 0.25), seed=36000)
    n = len(near) + city.rule(sh, rest, to_page=P, pen='maru', pressure=(0.5, 0.95), strength=(0.06, 0.25))
    # the skyline: where the near buildings stand against the sky, one firm line (not down into the far city)
    import prep
    sk = prep.SKYLINE
    for k in range(len(sk) - 1):
        (x0, y0), (x1, y1) = sk[k], sk[k + 1]
        if y0 >= 340 and y1 >= 340:
            continue
        sh.stroke([P(x0, y0), P(x1, y1)], pen='g_pen', pressure=0.5, taper=(0, 0), smooth=False, seed=37000 + k)
        n += 1
    return n


def rain(sh, lvp):
    rng = np.random.default_rng(77)
    return city.rain(sh, (OX, OY, OX + 2752, OY + 1548), level=lvp, rng=rng, count=650, angle=6.0,
                     length_mm=(2.0, 5.0), pressure=(0.12, 0.28), skip=lambda x, y: lvp[int(y), int(x)] < 0.5
                     and rng.random() < 0.6)


def draw(sh, parts=('base', 'sky', 'neon', 'ruled', 'cross', 'wires', 'furniture', 'taxi', 'people', 'railings',
                    'rain')):
    out = {}
    with sh.clip(PANEL):
        if 'base' in parts:
            lv, blk = base(sh)
            lvp = up(np.where(blk, 1.0, lv))
        else:
            lvp = None
        if 'sky' in parts:
            out['stars'] = sky(sh)
        if 'ruled' in parts:
            out['lattice'] = 0 if NOHAND else lattice(sh)
        if 'neon' in parts:
            out['neon'] = neon(sh)
        if 'ruled' in parts and os.environ.get('LSRC') == 'manga':
            out['inklines'] = 0 if os.environ.get('NOINK') else inklines(sh)   # the reference's own lines, inked
            out['lattice'] = lattice2(sh)
            if FRAMES:
                out['frames'] = city.rule(sh, frame_lines(), to_page=P, pen=os.environ.get('FRAMEPEN', 'g_pen'), pressure=FRAMEP,
                                          strength=(0.07, 0.2))
            # round 8: the long building edges ruled too; traced, the dot screen breaks them into stubs
            out['ruled'] = city.rule(sh, [s for s in segments() if np.hypot(s[2] - s[0], s[3] - s[1]) > 40],
                                     to_page=P, pen='g_pen', pressure=(0.4, 0.75), strength=(0.06, 0.25))
        elif 'ruled' in parts:
            out['ruled'] = ruled(sh)
        if 'ruled' in parts:
            out['shops'] = 0 if NOHAND else shopdetail(sh)
        if 'ruled' in parts:
            out['far'] = farstreet(sh)
        if 'ruled' in parts:
            if NOHAND:
                out['near_right'] = near_right2(sh)
                out['near_left'] = near_left2(sh)
            if not NOHAND:
                out['near_left'] = near_left(sh)
                out['windows'] = window_frames(sh)
                out['near_right'] = near_right(sh)
        if 'cross' in parts:
            out['cross'] = crosswalks(sh)
        if 'railings' in parts:
            out['railings'] = 0 if NOHAND else railings(sh)
        if 'wires' in parts:
            out['wires'] = wires(sh)
        if 'furniture' in parts:
            out['furniture'] = furniture(sh)
        if 'taxi' in parts:
            out['reflections'] = reflections(sh)
        if 'taxi' in parts:
            out['taxi'] = taxi2(sh) if os.environ.get('LSRC') == 'manga' else taxi(sh)
        if 'people' in parts:
            out['people'] = umbrellas(sh)
        if 'rain' in parts and lvp is not None:
            out['rain'] = rain(sh, lvp)
    effects.border(sh, PANEL)
    return out


def main():
    t = time.time()
    frag = os.environ.get('FRAG')
    if frag:
        x0, y0, x1, y1 = map(float, frag.split(','))
        # round 20: only the area is drawn (tools.fragment, exact); FAST=1 is quicker and near-exact
        from manga import tools
        box = FR.page_box((x0, y0, x1, y1))
        out = {}
        crop = tools.fragment(lambda sh: out.update(draw(sh)), (W, H), box, px_per_mm=PPM, seed=SEED,
                              fast=os.environ.get('FAST') == '1')
        rc = Image.open('ref-manga.png' if os.environ.get('LSRC') == 'manga' else 'ref.png').convert('RGB').resize((RW, RH)).crop((int(x0), int(y0), int(x1), int(y1))).resize(crop.size)
        im = Image.new('RGB', (crop.width * 2 + 10, crop.height), 'white')
        im.paste(rc, (0, 0)); im.paste(crop, (crop.width + 10, 0))
        im.save(os.environ.get('OUT', 'frag.png'))
        print(out, f'{time.time() - t:.0f}s')
        return
    sh = Sheet(W, H, px_per_mm=PPM, seed=SEED, journal='page.jsonl')
    out = draw(sh)
    sh.png('panel.png')
    sh.close()
    print(out, sh.stats, f'{time.time() - t:.0f}s')


if __name__ == '__main__':
    main()
