"""Round 13: the same drawing from the body pose library ('wave_low_three_quarter') and the sailor collar
template (garment.sailor_collar) instead of shapes read off the reference by hand. LIB=0 for round 12.
Round 12: round 11's weak spots (slimmer anime hands, the blouse below the chest). R12=0 for round 11.
Round 11: round 10's weak spots (happy eyes, arm, blouse, head size). R11=0 for round 10.

Round 10: the reference's three-quarter low-camera pose (joints read by hand; POSE10=0 for round 9's).

Round 9: round 8 with the hands drawn from traced shapes by manga.handkit (HANDS=old for capsules).

Round 8: round 7 with the blouse hung on a shaped torso by manga.garment (BLOUSE=old for round 7's).

Round 7: round 6 with every outline inked by manga.contour (weighted, lifted, broken lines) and
the arms drawn as anatomical contours by manga.limbs (ARMS=old for round 6's capsules).

Round 6: round 5 with the hair drawn by manga.hairkit (locks on the 3D head) instead of masks and scratches.

Round 4: round 3 with the three-quarter wave pose (pose library 'wave_three_quarter', read from a generated
anime figure): body turned, the waving arm's elbow out to the side and the hand beside her face.

Round 3: the round 1 girl (no reference) redrawn with the measured anime proportions (manga.proportions),
so the only change from draw.py is what the 20 generated anime figures measured:
  body       pose.body_pose -> proportions.fit_body: bones to the anime lengths (shoulders 0.90 heads, legs
             longer), the head from the torso (torso 1.64 heads), the body's volumes kept apart from the head
  head       proportions.anime_face: the face below the eyes shortened (eye line 0.61 of the head from the
             crown, chin 0.39 below the eyes), the hair's top 1.25 cranium radii up (volume, not a skull cap)
  limbs      forearm 0.235 heads wide (round 1: 0.11), hand 1.7 cranium radii (round 1: 1.35)
  hair       black (the published look: 85 % of a black-haired reference is solid black), drawn by hair.draw
             on a constructed value map (black, a sheen ring round the crown); the curtain as wide as the
             references (2.4 face widths)
  eyes       a wide almond (the smile pushes the lid up less), a big iris touching the upper lid
  lines      the silhouette ~0.008 heads (round 1 was twice that): every ink pen thinned
Everything else (plan, order, pens) is round 1's, below.

A smiling girl waving, drawn without a reference, from the pose libraries and the construction helpers.

Plan, decided before drawing (thumbnails.png has the three readings of the pose; B was chosen):
  pose       the body library's 'wave' (her right hand raised beside her head, palm to us), cropped at the
             waist; the head turned a little to the viewer's right (turn 0.3) and leaning toward the waving hand
             (tilt -10): she leans into the wave, which reads friendlier than a level head
  primary    the eyes: open and happy, the lower lid pushed up by the smile (the iris tucks under it), a heavy
             upper lash band, a mostly-paper manga iris with a dark top and two catch-lights, looking at us
  then       the smile: an open mouth (upper lip line turning up at the corners, a deep lower curve, the inside
             black with the tongue in light tone and a band of upper teeth in paper); raised, arched brows; a
             one-stroke nose; blush hatching on the cheeks
  then       hair: long and straight, past the shoulders, a side-swept fringe parted on her right; a dark stipple
             tone in three flat steps (darker underneath and behind, lighter on the crown), strands along the flow
             (falling from the crown, then straight down), the light as white slivers in a ring round the crown
  then       the waving hand (hand library 'wave', inked by hand.ink) and its bare forearm, in front of everything
  secondary  body: a summer sailor blouse (short sleeves, a toned collar with a white stripe, a black scarf
             knotted at the V), plain paper with pull folds from the raised arm's armpit; the other arm hangs
  background a light dot gradient behind her, cut off by a white halo (kuchinuki)
Pens: g_pen for the silhouette, hair and lash band; maru for inner lines (nose, lids, folds); saji for cloth.
Skin stays paper; the only shading is the cast shadow under the chin and the hair's on the neck.
Outputs: sketch.png (pencil only), sketch-under-ink.png, page.png, page.jsonl. Run from this folder.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import Sheet, tone, face, effects, hand, pose, hair, geom, hairkit, contour, limbs, garment, handkit   # noqa: E402
from manga import sketch as sk                                         # noqa: E402
from manga import proportions as pr, pens   # noqa: E402

_jaw = (pr.V_JAW[0], [k * float(os.environ.get('JAW_K', 0.95)) if i < 2 else k
                                                              for i, k in enumerate(pr.V_JAW[1])])
_face = pr.anime_face(eye_w=1.15, eye_h=1.0, jaw=_jaw)          # the anime face for every sketch.head / face-table use below
_face.__enter__()
# thinner ink: the references' lines are about half round 1's weight
for _n, _k in (('g_pen', 0.55), ('saji', 0.6), ('maru', 0.75)):
    _p = pens.PENS[_n]
    pens.PENS[_n] = _p.with_(min_mm=_p.min_mm * _k, max_mm=_p.max_mm * _k)

W, H, PPM = 1300, 1440, 8.0
PEL = (720, 1340)                 # pelvis (below the panel: she is cropped at the waist)
TORSO = 660                       # pelvis to neck, px
POSE = 'wave_three_quarter'
HEAD = dict(turn=-0.22, nod=0.1, tilt=8.0)    # the library reads turn -0.14, tilt 10: a little more turn for life
LOW34 = os.environ.get('POSE10', '1') != '0'     # round 10: the reference's three-quarter, low-camera pose
LIB = os.environ.get('LIB', '1') != '0'          # round 13: library pose + collar template (LIB=0 draws round 12)
R12 = os.environ.get('R12', '1') != '0'          # round 12: slim hands, blouse drape (R12=0 draws round 11)
R11 = os.environ.get('R11', '1') != '0'          # round 11: the weak-spot fixes (R11=0 draws round 10)
if LOW34:
    TORSO = 882                   # head radius 193 px: the reference's head (161 px) at 1.2x
    HEAD = dict(turn=0.45, nod=-0.2, tilt=12.0)  # face turned to the viewer's right, tipped back, leaning
    if LIB:
        # round 13: the pose is in the body library now ('anime': fit_body keeps its joints and head); placed so
        # it lands where round 12's hand-read joints did (pelvis, and 1.2x the reference's torso)
        POSE, PEL, TORSO = 'wave_low_three_quarter', (786.4, 1547.2), 908.6
PANEL = [(40, 40), (W - 40, 40), (W - 40, H - 40), (40, H - 40)]
OUT = os.environ.get('OUT', HERE)


def poly_mask(pts):
    im = Image.new('L', (W, H), 0)
    if len(pts) > 2:
        ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in pts], fill=255)
    return np.asarray(im) > 127


def lerp(a, b, t):
    return tuple(np.add(a, np.multiply(np.subtract(b, a), t)))


def ell(c, rx, ry, a0=0, a1=360, n=40, rot=0.0):
    t = np.deg2rad(np.linspace(a0, a1, n))
    cr, sr = np.cos(np.deg2rad(rot)), np.sin(np.deg2rad(rot))
    x, y = rx * np.cos(t), ry * np.sin(t)
    return [(c[0] + cr * a - sr * b, c[1] + sr * a + cr * b) for a, b in zip(x, y)]


def smooth(m, s=1.5):
    return nd.gaussian_filter(np.asarray(m, np.float32), s) > 0.5


def at(m, p):
    return bool(m[int(np.clip(p[1], 0, H - 1)), int(np.clip(p[0], 0, W - 1))])


def spline(pts, per=8):
    return [tuple(q) for q in geom.catmull([tuple(p) for p in pts], per=per)]


def capsule(a, b, ra, rb, n=12):
    return [tuple(q) for q in sk._capsule(a, b, ra, rb, n)]


def sleeve(a, b, t, r0, r1, n=12):
    """A short sleeve on the upper arm from shoulder a toward elbow b: a round cap over the shoulder, sides
    flaring a little to a straight hem a share t of the way down."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    nrm = np.array([-u[1], u[0]])
    hem = a + u * t * np.linalg.norm(b - a)
    ang = np.arctan2(u[1], u[0])
    cap = [a + r0 * np.array([np.cos(ang + q), np.sin(ang + q)]) for q in np.linspace(np.pi / 2, 3 * np.pi / 2, n)]
    return [tuple(p) for p in cap] + [tuple(hem - nrm * r1), tuple(hem + nrm * r1)]


def cuff(sh, slv, a, b, vis, BR):
    """Round 12: a short sleeve's turned-up cuff: a line across the sleeve a little above its hem, and a
    running stitch between them, kept inside the sleeve (`vis`)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    h0, h1 = np.asarray(slv[-2], float), np.asarray(slv[-1], float)
    ext = (h1 - h0) * 0.15
    line = [tuple(h0 - ext - u * 0.15 * BR), tuple(h1 + ext - u * 0.15 * BR)]
    effects.ink_visible(sh, garment.resample(line, 2.0).tolist(), vis, pen='maru', pressure=0.3, min_len=6,
                        taper=(1.5, 1.5))
    mid = [tuple(h0 - ext - u * 0.075 * BR), tuple(h1 + ext - u * 0.075 * BR)]
    for seg in garment.stitch(mid, 0.07 * BR, 0.05 * BR):
        effects.ink_visible(sh, seg, vis, pen='maru', pressure=0.14, min_len=2, taper=(0.5, 0.5))


def hair_mass(sh, m, level, ang, spacing=30.0, strand_p=0.22, hide=None, seed=0):
    """A hair mass in the house style, from a tone map made by construction (no reference to read): dot tone
    eased from light on the crown to dark underneath (a gradual blend, no bare steps), a few strands along `ang`
    (kept out of `hide`, the crown, where they would all meet in a star)."""
    rng = np.random.default_rng(seed)
    sh.fill(m, mode='white')
    tone(sh, m, level=nd.gaussian_filter(level, 18).astype(np.float32), lpi=60)
    with sh.clip(~hide if hide is not None else np.ones((H, W), bool)):
        hair.strands(sh, m, ang, rng=rng, spacing=spacing, length=(80.0, 320.0), pressure=strand_p, seed=seed + 1)


def hair_black(sh, m, level, ang, spacing=30.0, strand_p=0.22, hide=None, seed=0):
    """Round 3: black hair the published way (round 1's grey dot tone read as light hair): solid black, thin
    white strands scratched along `ang` so the mass still reads as hair (kept off the crown, `hide`). The light
    is laid after it by light_ring. `level` and `strand_p` are round 1's arguments, unused."""
    rng = np.random.default_rng(seed)
    sh.fill(m, mode='white')
    sh.fill(smooth(m, 1.0) & m)
    with sh.clip(nd.binary_erosion(m, iterations=4) & ~(np.hypot(xx - crown[0], yy - crown[1]) < 0.3 * R)):
        # strands start outside the crown (`keep`), so they begin at scattered distances: no disc edge
        hair.strands(sh, m, ang, rng=rng, spacing=spacing * 1.2, length=(70.0, 260.0), pressure=0.08, mode='white',
                     max_turn=0.3, keep=~hide if hide is not None else None, seed=seed + 1)


def light_ring(sh, c, rad, m, a0=200, a1=340, n=34, R=100.0, seed=0):
    """The ring of light round the crown, scratched as white slivers lying along the strands (radial from the
    crown), uneven in length so its edges are jagged, clipped to the hair `m`."""
    rng = np.random.default_rng(seed)
    with sh.clip(nd.binary_erosion(m, iterations=6)):
        for a in np.linspace(a0, a1, n):
            u = np.array([np.cos(np.deg2rad(a + rng.uniform(-1.5, 1.5))), np.sin(np.deg2rad(a))])
            r0 = rad * (1 + rng.uniform(-0.04, 0.04))
            ln = rng.uniform(0.06, 0.2) * R
            p0, p1 = c + u * (r0 - 0.45 * ln), c + u * (r0 + 0.55 * ln)
            sh.stroke([tuple(p0), tuple((p0 + p1) / 2), tuple(p1)], pen='g_pen', pressure=rng.uniform(0.45, 1.0),
                      mode='white', taper=(0.45 * ln / PPM, 0.45 * ln / PPM))


# ====================================================================== construction (pencil)
sh = Sheet(W, H, px_per_mm=PPM, journal=os.path.join(OUT, 'page-r13.jsonl'), seed=7)
b = pr.fit_body(pose.body_pose(POSE, at=PEL, torso=TORSO))
b['head'] = dict(HEAD)
S_REF, O_REF = 1.2, np.array([112.0, 40.0])
if LOW34 and not LIB:
    # round 10: the reference's own pose, read by hand off ref-colour.png (896 x 1152; not traced, only joints and
    # angles): body turned toward the viewer's right, the near (raised) arm's elbow hanging low in front and
    # the forearm straight up to the hand, the far arm down behind her side, the shoulders sloping down to the far
    # side and the head tipped back a little (we look up at her)
    S_REF, O_REF = 1.2, np.array([112.0, 40.0])
    RJ = {'neck': (520, 500), 'chest': (548, 800), 'pelvis': (562, 1250),
          'r_shoulder': (372, 560), 'r_elbow': (268, 935), 'r_hand': (262, 578),
          'l_shoulder': (700, 612), 'l_elbow': (765, 905), 'l_hand': (792, 1150),
          'r_hip': (482, 1250), 'l_hip': (642, 1262), 'r_knee': (482, 1700), 'l_knee': (642, 1710),
          'r_foot': (482, 2100), 'l_foot': (642, 2110)}
    for k_, v_ in RJ.items():
        b['joints'][k_] = tuple(np.asarray(v_, float) * S_REF + O_REF)
    b['head_r'] = 161.0 * S_REF
    b['head_c'] = np.asarray((542.0, 216.0)) * S_REF + O_REF
R = b['head_r']                   # the head's cranium radius
BR = b['body_r']                  # the body's own scale (what round 1 sized the blouse, sleeves and skirt by)
WID = b['widths']
print('H', round(b['H']), 'R', round(R), 'BR', round(BR), 'forearm r', round(WID['forearm']))
J = {k: np.asarray(v, float) for k, v in b['joints'].items()}
with sh.clip(PANEL):
    built = sk.body(sh, b, seed=3)
h = built['head']
C = tuple(b['head_c'])
Pj, F = h['project'], h['facing']
# the waving hand: the library's 'wave' (a right hand, palm to us), on the wrist, along the forearm
wr, el = J['r_hand'], J['r_elbow']
fa = (wr - el) / np.linalg.norm(wr - el)
HAND_SIZE = 1.7 * R
hp = pose.hand_pose('wave', centre=wr + fa * 0.5 * HAND_SIZE * 0.82, size=HAND_SIZE, angle=-6.0)   # fingers up, as
#                                                                            the reference holds it beside her face
# move it so its wrist joint sits on the forearm's end
hp['points'] = hp['points'] + (wr + fa * 0.1 * R - hp['points'][0])
hb = sk.hand(sh, hp['points'], depth=hp['depth'], width=0.82, seed=5)
# round 4: the far hand, out by her hip (this pose holds the arm off her side): relaxed, back of the hand to us,
# fingers along the forearm (the library's hands are right hands: mirrored for her left)
le2, lh2 = J['l_elbow'], J['l_hand']
fl = (lh2 - le2) / np.linalg.norm(lh2 - le2)
hp2 = pose.hand_pose('relaxed_back', centre=lh2 + fl * 0.45 * HAND_SIZE * 0.8, size=0.8 * HAND_SIZE, mirror=True,
                     angle=float(np.degrees(np.arctan2(fl[0], -fl[1]))) + 50)   # the wrist bends it down
hp2['points'] = hp2['points'] + (lh2 - fl * 0.05 * R - hp2['points'][0])
hb2 = sk.hand(sh, hp2['points'], depth=hp2['depth'], width=0.82, seed=6)
sh.png(os.path.join(OUT, 'sketch-r13.png'), sketch='only')
if os.environ.get('STAGE') == 'sketch':
    sys.exit()

# ====================================================================== ink
# a hand draws the ink (manga/humanize: slight arcs, overshoot, rocking pressure), gentlest on the eyes
if os.environ.get('HUMANIZE', '1') != '0':
    sh.humanize(strength=0.15)
YAW = np.arcsin(HEAD['turn'])
eye_y = min(h['eye_l'][1], h['eye_r'][1])
tilt_r = np.deg2rad(HEAD['tilt'])
up = np.array([np.sin(tilt_r), -np.cos(tilt_r)])          # the head's own up on the page
crown = np.asarray(Pj([0.0, -1.05, 0.1]))
HR = pr.HAIR_TOP                                           # hair shell over the cranium, head units


def shell(x, y, rad=HR):
    return (x, y, float(np.sqrt(max(rad * rad - x * x - y * y, 0.0))))


with sh.clip(PANEL):
    # ------------------------------------------------------------------ background: light dot gradient
    bg = poly_mask(PANEL)
    with sh.part('background'):
        tone(sh, bg, level=(0.0, 0.22, (W * 0.8, H * 0.15), (W * 0.15, H * 0.95)), lpi=60, kind='dot')

    # ------------------------------------------------------------------ back hair: the hair kit's locks
    # round 6: hair as locks (manga.hairkit): the back sheet from the crown whorl, falling past the shoulders,
    # the cap from the parting, in solid black with white gaps where locks overlap and the light ring
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    HK = hairkit.Hair(os.environ.get('HAIR', 'long'), seed=int(os.environ.get('HAIR_SEED', 4)))
    back_m = HK.mask(h, (sh.H, sh.W), layer='back', k=sh.k)
    with sh.part('hair'):
        HK.draw(sh, h, layer='back')

    # ------------------------------------------------------------------ torso: the blouse
    sL, sR = J['r_shoulder'], J['l_shoulder']             # viewer's left is her right
    neck_c = np.asarray(Pj([0.0, 1.95, -0.1]))
    nb = 0.42 * BR
    waist_y = J['pelvis'][1] - 0.95 * BR                  # the blouse's hem, over the skirt's waistband
    if LOW34:
        waist_y = (J['pelvis'][1] - 1.34 * BR) if LIB else 1070 * S_REF + O_REF[1]                 # the reference's short blouse ends just above the panel's foot
    # the blouse outline: from the neck along the trapezius to the shoulder caps, round them into the armpits,
    # down the sides (inside the arms: the hanging arm is drawn over its side), a little loose at the waist
    if os.environ.get('BLOUSE') == 'old':
        blouse = [(neck_c[0] - nb, neck_c[1] - 0.05 * BR),
                  lerp((neck_c[0] - nb, neck_c[1]), sL, 0.55) + np.array([0, -0.12 * BR]),
                  (sL[0] - 0.05 * BR, sL[1] - 0.25 * BR), (sL[0] - 0.3 * BR, sL[1] + 0.1 * BR),
                  (sL[0] + 0.12 * BR, sL[1] + 0.85 * BR),
                  (sL[0] + 0.25 * BR, sL[1] + 2.0 * BR), (sL[0] + 0.28 * BR, waist_y),
                  ((sL[0] + sR[0]) / 2, waist_y + 0.1 * BR),
                  (sR[0] - 0.3 * BR, waist_y), (sR[0] - 0.15 * BR, sR[1] + 2.0 * BR),
                  (sR[0] - 0.05 * BR, sR[1] + 0.85 * BR), (sR[0] + 0.3 * BR, sR[1] + 0.1 * BR),
                  (sR[0] + 0.05 * BR, sR[1] - 0.25 * BR),
                  lerp((neck_c[0] + nb, neck_c[1]), sR, 0.55) + np.array([0, -0.12 * BR]),
                  (neck_c[0] + nb, neck_c[1] - 0.05 * BR)]
        blouse = [tuple(map(float, p)) for p in blouse]
    else:
        # round 8: the blouse hung on a shaped torso (manga.garment): the far side's outline is the chest's
        # profile then a straight drop to the hem; folds pull from the raised arm's armpit; a light tone on the
        # shadow side and under the bust
        GB = (garment.blouse(sR, sL, neck_c, waist_y, BR, far=1, raised='near', near_out=0.3 if R11 else 0.5,
                             bust=0.36 if R11 else 0.22) if LOW34 else
              garment.blouse(sL, sR, neck_c, waist_y, BR, far=-1, raised='far'))
        blouse = GB['outline']
    body_m = poly_mask(spline(blouse, per=6))
    # the hanging arm (her left, viewer's right): a short sleeve over the upper arm, the bare forearm below
    # (held a little away from her side, so a sliver of background between arm and waist keeps them apart)
    ls, le, lh = J['l_shoulder'], J['l_elbow'], J['l_hand']     # (round 4: this pose holds the arm off her side)
    sleeveL = sleeve(ls, le, 0.48, 1.12 * WID['upper_arm'], 1.2 * WID['upper_arm'])
    if os.environ.get('ARMS') == 'old':
        armL = capsule(lerp(ls, le, 0.5), le, WID['upper_arm'], 0.95 * WID['forearm'])
        fore_l = capsule(le, lh, 0.95 * WID['forearm'], WID['wrist'])
    else:
        # round 7: anatomical arm contours (manga.limbs): deltoid, biceps, forearm swell high, slim wrist
        armL, fore_l, elL = limbs.arm(ls, le, lh, 0.92 * WID['upper_arm'], 1.02 * WID['forearm'], body_c=J['chest'])
    armL_m = poly_mask(fore_l) | poly_mask(armL)
    if os.environ.get('ARMS') != 'old' and elL:
        armL_m |= poly_mask(elL)
    sleeveL_m = poly_mask(sleeveL)

    LINE = pr.line_px(b['H'])                 # the preset's body line (0.008 of the head's height)
    LIGHT = (0.6, -0.8)                       # the light comes from the top right (the background's bright corner)

    def ink_outline(m, pen='g_pen', pressure=0.7, vis=None, sigma=1.5):
        """Round 7: contours by manga.contour: heavier away from the light, lifted at corners and along long
        edges, a light gap here and there; the old pressure picks the line's weight relative to the preset."""
        if os.environ.get('LINES') == 'old':
            for c in geom.outlines(nd.gaussian_filter(m.astype(np.float32), sigma), 0.5, min_len=30):
                c = [tuple(q) for q in c]
                if vis is None:
                    sh.stroke(c + c[:1], pen=pen, pressure=pressure)
                else:
                    effects.ink_visible(sh, c + c[:1], vis, pen=pen, pressure=pressure, min_len=6)
            return
        contour.ink(sh, m, width=LINE * (0.6 + pressure * 0.7), light=LIGHT, vis=vis, sigma=sigma,
                    seed=int(m.sum()) % 997, scale=1.2 * R)

    # the skirt: from the waist under the blouse's hem, flaring, pleated; a dark tone (navy), pleats as lines
    # from a point above the waist with a light edge beside each
    xl0, xr0 = sL[0] + 0.3 * BR, sR[0] - 0.32 * BR
    skirt = [(xl0, waist_y - 0.3 * BR), (xr0, waist_y - 0.3 * BR), (xr0 + 0.35 * BR, H), (xl0 - 0.35 * BR, H)]
    skirt_m = poly_mask(skirt)
    with sh.part('body'):
        sh.fill(skirt_m, mode='white')
        tone(sh, skirt_m, level=0.58, lpi=60)
        apex = ((xl0 + xr0) / 2, waist_y - 3.0 * BR)
        for k, x in enumerate(np.linspace(xl0 - 0.2 * BR, xr0 + 0.2 * BR, 9)[1:-1]):
            p1 = (x + (x - apex[0]) * 0.12, H)
            p0 = lerp(apex, p1, (waist_y - apex[1]) / (H - apex[1]))
            effects.ink_visible(sh, [p0, p1], skirt_m, pen='maru', pressure=0.55, min_len=6, taper=(0.5, 0.0))
            q0, q1 = (p0[0] + 0.06 * BR, p0[1] + 0.25 * BR), (p1[0] + 0.07 * BR, p1[1])
            effects.ink_visible(sh, [q0, q1], skirt_m, pen='g_pen', pressure=0.35, mode='white', min_len=6,
                                taper=(2.0, 0.0))
        ink_outline(skirt_m, pen='saji', pressure=0.72, vis=(yy < H - 45))
    with sh.part('body'):
        sh.fill(body_m, mode='white')
        ink_outline(body_m, pen='saji', pressure=0.75, vis=(yy < H - 45))
        # the hanging arm's shadow on her side (light from the upper left), so arm and body read apart
        sha = np.zeros_like(armL_m)
        dsh = int(0.12 * BR)
        sha[:, :-dsh] = (armL_m | sleeveL_m)[:, dsh:]
        tone(sh, sha & body_m & ~(armL_m | sleeveL_m), level=0.2, lpi=60)
        sh.fill(armL_m | sleeveL_m, mode='white')
        ink_outline(armL_m, pen='g_pen', pressure=0.6, vis=~sleeveL_m & (yy < H - 45))
        ink_outline(sleeveL_m, pen='saji', pressure=0.72)
        if R12:
            cuff(sh, sleeveL, ls, le, nd.binary_erosion(sleeveL_m, iterations=4), BR)
        n2 = np.array([-(le - ls)[1], (le - ls)[0]]) / np.linalg.norm(le - ls)
        # the elbow: a short crease on the inside of the arm
        sh.stroke([tuple(le - n2 * 0.12 * BR + (le - ls) / np.linalg.norm(le - ls) * 0.02 * BR),
                   tuple(le - n2 * 0.02 * BR)], pen='maru', pressure=0.3, taper=(1.0, 1.0))
        # a fold where the sleeve pulls from the shoulder
        sh.stroke(spline([tuple(lerp(ls, le, 0.15) - n2 * 0.18 * BR), tuple(lerp(ls, le, 0.35) - n2 * 0.22 * BR),
                          tuple(lerp(ls, le, 0.5) - n2 * 0.15 * BR)], per=6), pen='maru', pressure=0.3,
                  taper=(2.0, 2.0))

    # ------------------------------------------------------------------ raised arm: sleeve and forearm
    rs, re_, rw = J['r_shoulder'], J['r_elbow'], J['r_hand']
    sleeveR = sleeve(rs, re_, 0.52, 1.12 * WID['upper_arm'], 1.2 * WID['upper_arm'])
    sleeveR_m = poly_mask(sleeveR)
    if os.environ.get('ARMS') == 'old':
        upperR = capsule(lerp(rs, re_, 0.5), re_, WID['upper_arm'], 0.95 * WID['forearm'])
        foreR = capsule(re_, wr + fa * 0.2 * BR, 0.95 * WID['forearm'], WID['wrist'])
    else:
        upperR, foreR, elR = limbs.arm(rs, re_, wr + fa * 0.2 * BR, 0.92 * WID['upper_arm'], 1.02 * WID['forearm'],
                                  body_c=J['chest'])
    armR_m = poly_mask(upperR) | poly_mask(foreR)
    if os.environ.get('ARMS') != 'old' and elR:
        armR_m |= poly_mask(elR)

    # ------------------------------------------------------------------ neck
    top = np.asarray(Pj([0.0, 1.0, -0.25]))
    ax_ = neck_c - top
    an = np.array([-ax_[1], ax_[0]]) / np.linalg.norm(ax_)
    nw = 0.36 * BR
    neck_l = [tuple(top - an * nw), tuple(neck_c - an * nw * 1.15 + np.array([0, 0.1 * BR]))]
    neck_r = [tuple(top + an * nw), tuple(neck_c + an * nw * 1.15 + np.array([0, 0.1 * BR]))]
    neck_m = poly_mask(neck_l + neck_r[::-1])

    # the sailor collar: lapels from behind the neck down to the V, toned, a white stripe; the scarf at the V
    V = neck_c + np.array([0.0, 1.05 * BR]) + up * 0.0
    lap = {}
    for s, sp in ((-1, sL), (1, sR)):
        o = neck_c + np.array([s * 0.5 * BR, -0.08 * BR])
        lap[s] = [tuple(o), tuple(lerp(o, sp, 0.72) + np.array([0, 0.12 * BR])),
                  tuple(lerp(lerp(o, sp, 0.72), V, 0.55) + np.array([0, 0.45 * BR])), tuple(V)]
    col_m = poly_mask(lap[-1]) | poly_mask(lap[1])
    with sh.part('body'):
        sh.fill(neck_m, mode='white')
        sh.stroke(neck_l, pen='g_pen', pressure=0.55, taper=(2.0, 0.5))
        sh.stroke(neck_r, pen='g_pen', pressure=0.5, taper=(2.0, 0.5))
        # neckline: the blouse's opening between the lapels, a modesty panel's edge
        sh.fill(col_m, mode='white')
        tone(sh, col_m, level=0.5, lpi=60)
        for s in (-1, 1):
            L = lap[s]
            sh.stroke(spline(L[:3], per=6) + [L[3]], pen='saji', pressure=0.65, taper=(0.3, 0.3))
            sh.stroke([L[0], L[3]], pen='saji', pressure=0.55, taper=(0.3, 0.3))
            a2, b2 = lerp(L[1], L[0], 0.22), lerp(L[2], L[3], 0.22)
            sh.stroke([lerp(a2, b2, 0.0), lerp(a2, b2, 1.0)], pen='white', pressure=0.35, mode='white',
                      taper=(0.5, 0.5))
        # the modesty panel's edge and collarbones
        sh.stroke([tuple(V + np.array([-0.32 * BR, -0.42 * BR])), tuple(V + np.array([0, -0.38 * BR])),
                   tuple(V + np.array([0.32 * BR, -0.42 * BR]))], pen='maru', pressure=0.4)
        for s in (-1, 1):
            sh.stroke([tuple(neck_c + np.array([s * 0.12 * BR, 0.12 * BR])),
                       tuple(neck_c + np.array([s * 0.32 * BR, 0.08 * BR]))], pen='maru', pressure=0.3,
                      taper=(1.5, 1.5))
        # the scarf: a knot at the V, two tails hanging, black
        knot = poly_mask(ell(V + np.array([0, 0.04 * BR]), 0.17 * BR, 0.13 * BR))
        tails = np.zeros((H, W), bool)
        for s, ln in ((-1, 0.95), (1, 0.85)):
            t = [tuple(V + np.array([s * 0.06 * BR, 0.08 * BR])), tuple(V + np.array([s * 0.36 * BR, ln * BR])),
                 tuple(V + np.array([s * 0.14 * BR, (ln + 0.1) * BR])), tuple(V + np.array([-s * 0.02 * BR, 0.12 * BR]))]
            tails |= poly_mask(spline(t + t[:1], per=5))
        sh.fill(smooth(knot | tails, 1.0))
        # a white fold down each tail
        for s, ln in ((-1, 0.95), (1, 0.85)):
            sh.stroke([tuple(V + np.array([s * 0.1 * BR, 0.25 * BR])), tuple(V + np.array([s * 0.2 * BR, 0.75 * BR]))],
                      pen='white', mode='white', pressure=0.3, taper=(1.5, 1.5))
        if LOW34:
            # round 10: the reference's sailor collar: a broad black band from behind the neck over the near
            # shoulder down to a low V, the far lapel narrower (turned away), two white stripes along each
            # outer edge; the scarf a big black knot with two long tails (shapes read off the reference by hand,
            # in its pixels)
            def R_(pts):
                return [tuple(np.asarray(p, float) * S_REF + O_REF) for p in pts]
            sh.fill(col_m | smooth(knot | tails, 2.0), mode='white')
        if LOW34 and LIB:
            # round 13: the collar template (manga.garment.sailor_collar) on the shoulder line, turned with the body
            SC = garment.sailor_collar(J['r_shoulder'], J['l_shoulder'], J['neck'], BR, turn=0.45)
            col_m = np.zeros((H, W), bool)
            for poly in SC['collar']:
                col_m |= poly_mask(spline(list(poly) + [poly[0]], per=4))
            col_m &= ~neck_m | (yy > neck_c[1] + 0.3 * BR)
            sh.fill(col_m)
            for ln_ in SC['stripes']:
                effects.ink_visible(sh, ln_, col_m, pen='g_pen', mode='white',
                                    pressure=float(contour.pressure_for(0.35 * LINE, 'g_pen', PPM)),
                                    min_len=6, taper=(0.5, 0.5))
            knot = poly_mask(spline(SC['knot'] + SC['knot'][:1], per=4))
            tails = np.zeros((H, W), bool)
            for poly in SC['tails']:
                tails |= poly_mask(spline(list(poly) + [poly[0]], per=4))
            sh.fill(smooth(knot | tails, 1.0))
            for ln_ in SC['folds']:
                effects.ink_visible(sh, ln_, tails, pen='g_pen', mode='white',
                                    pressure=float(contour.pressure_for(0.5 * LINE, 'g_pen', PPM)), min_len=6,
                                    taper=(2.0, 2.0))
            contour.ink(sh, col_m | knot | tails, width=LINE, light=LIGHT, seed=5, scale=R)
        elif LOW34:
            lapN = R_([(472, 462), (322, 490), (340, 528), (548, 688), (598, 704), (604, 650), (520, 540)])
            lapF = R_([(552, 500), (646, 556), (668, 606), (640, 652), (598, 704), (592, 648), (585, 560)])
            col_m = poly_mask(spline(lapN + lapN[:1], per=4)) | poly_mask(spline(lapF + lapF[:1], per=4))
            col_m &= ~neck_m | (yy > neck_c[1] + 0.3 * BR)
            sh.fill(col_m)
            for a0, b0 in (((330, 500), (572, 690)), ((655, 572), (612, 686))):
                for off in (10, 20):
                    a1, b1 = np.asarray(a0, float), np.asarray(b0, float)
                    u = (b1 - a1) / np.linalg.norm(b1 - a1)
                    nn = np.array([-u[1], u[0]])
                    if nn @ (np.array([598, 704]) - a1) < 0:
                        nn = -nn
                    p0, p1 = a1 + nn * off, b1 + nn * off
                    effects.ink_visible(sh, R_([p0, p1]), col_m, pen='g_pen', mode='white',
                                        pressure=float(contour.pressure_for(0.35 * LINE, 'g_pen', PPM)),
                                        min_len=6, taper=(0.5, 0.5))
            knot = poly_mask(spline(R_([(590, 682), (650, 676), (672, 700), (650, 724), (604, 726), (588, 706)]) +
                                    R_([(590, 682)]), per=4))
            tails = (poly_mask(spline(R_([(606, 712), (574, 948), (622, 900), (650, 722), (606, 712)]), per=4)) |
                     poly_mask(spline(R_([(640, 714), (716, 968), (744, 858), (676, 712), (640, 714)]), per=4)))
            sh.fill(smooth(knot | tails, 1.0))
            for p0, p1 in (((614, 740), (596, 900)), ((664, 736), (722, 920))):
                effects.ink_visible(sh, R_([p0, p1]), tails, pen='g_pen', mode='white',
                                    pressure=float(contour.pressure_for(0.5 * LINE, 'g_pen', PPM)), min_len=6,
                                    taper=(2.0, 2.0))
            contour.ink(sh, col_m | knot | tails, width=LINE, light=LIGHT, seed=5, scale=R)
        if os.environ.get('BLOUSE') == 'old':
            # pull folds: from the raised arm's armpit diagonally toward the waist; a few gathers at the hem side
            ap = np.asarray(sL) + np.array([0.2 * BR, 0.85 * BR])
            for k, (ln, ang_, bow, pr) in enumerate(((0.75, 28, 0.08, 0.36), (0.95, 45, 0.1, 0.32), (0.55, 62, 0.06, 0.28))):
                u = np.array([np.cos(np.deg2rad(ang_)), np.sin(np.deg2rad(ang_))])
                nrm = np.array([-u[1], u[0]])
                p0 = ap + u * 0.05 * BR * k
                p2 = p0 + u * ln * BR
                sh.stroke(spline([tuple(p0), tuple((p0 + p2) / 2 - nrm * bow * BR), tuple(p2)], per=6),
                          pen='maru', pressure=pr, taper=(0.8, 3.0))
            # gathers where the blouse is tucked at the waist
            for x, ln in ((sR[0] - 0.4 * BR, 0.5), (sR[0] - 0.75 * BR, 0.35), (sL[0] + 0.6 * BR, 0.4)):
                sh.stroke([(x, waist_y - ln * BR), (x + 0.03 * BR, waist_y + 0.04 * BR)], pen='maru', pressure=0.28,
                          taper=(2.0, 0.5))
        else:
            for poly in GB['shadow']:
                shm = poly_mask(spline(list(poly) + [poly[0]], per=5)) & body_m & ~col_m & ~smooth(knot | tails, 1.0)
                tone(sh, shm, level=0.16, lpi=60, soft_mm=1.2)
            for pts, p in GB['folds']:
                effects.ink_visible(sh, spline(pts, per=6), body_m & ~col_m, pen='maru', pressure=p,
                                    min_len=6, taper=(1.5, 3.0))
            if R12:
                # round 12: the turned-up hem (a band a little above the hem, a running stitch along it), as the
                # reference's blouse has; hidden under the hanging arm
                hem_vis = body_m & ~nd.binary_dilation(armL_m | sleeveL_m, iterations=3)
                # the raised arm lifts the blouse's side: long folds from under that sleeve down across the front
                # to the hem (the reference's blouse pulls this way), so the cloth below the chest isn't a flat box
                hx0, hx1 = GB['hem'][0][0], GB['hem'][-1][0]
                for k, (dx, ty, pr_, bow) in enumerate(((0.15, 0.45, 0.3, 0.1), (0.35, 0.3, 0.26, 0.08), (0.05, 0.62, 0.24, 0.06))):
                    a_ = J['r_shoulder'] + np.array([(0.55 + 0.1 * k) * BR, (1.0 + 0.3 * k) * BR])
                    b_ = np.array([hx1 + (hx0 - hx1) * ty, waist_y - (0.2 + dx) * BR])
                    m_ = (a_ + b_) / 2 + np.array([0.6, -0.8]) * bow * BR
                    effects.ink_visible(sh, spline([tuple(a_), tuple(m_), tuple(b_)], per=8),
                                        body_m & ~col_m & ~smooth(knot | tails, 1.0) & hem_vis, pen='maru',
                                        pressure=pr_, min_len=6, taper=(3.0, 2.0))
                hb_ = garment.hem_band(spline(GB['hem'], per=6), (0, -0.16 * BR))
                effects.ink_visible(sh, hb_, hem_vis, pen='maru', pressure=0.3, min_len=6, taper=(2.0, 2.0))
                for seg in garment.stitch(garment.hem_band(spline(GB['hem'], per=6), (0, -0.08 * BR)),
                                          0.07 * BR, 0.05 * BR):
                    effects.ink_visible(sh, seg, hem_vis, pen='maru', pressure=0.14, min_len=2, taper=(0.5, 0.5))

    # ------------------------------------------------------------------ face
    jaw = h['jaw']
    hl = [(x, -0.42 + 0.32 * (x / 0.85) ** 2) for x in np.linspace(0.85, -0.85, 15)]
    brow_top = [tuple(Pj([shell(x, y, 1.0)])[0]) for x, y in hl if F(np.array(shell(x, y, 1.0))) > 0]
    face_m = poly_mask(jaw + brow_top)
    in_face = nd.binary_erosion(face_m, iterations=2)

    def inside(pts):
        return [p for p in pts if at(in_face, p)]

    def on_face(pts2):
        out = []
        for x, y in pts2:
            z = sk._face_z(x, y)
            nrm = np.array([2 * sk.FACE_CURVE * x, 0.0, 1.0])
            if F(nrm / np.linalg.norm(nrm)) > 0.08:
                out.append(tuple(np.asarray(Pj([[x, y, z]]))[0]))
        return out

    with sh.part('face'):
        sh.fill(face_m, mode='white')
        sh.stroke([p for p in jaw if p[1] > eye_y - 0.05 * R], pen='g_pen', pressure=0.72, taper=(1.5, 2.0))

    # ------------------------------------------------------------------ eyes (primary): drawn to the reference
    # Read off the ComfyUI reference's near eye (ref/ref-manga.png, head 427 px): the opening a round arch over a
    # flat-ish bottom, 0.17 heads wide and 0.094 tall; a heavy black upper lash (0.025 heads thick at the middle)
    # running past the outer corner into a wing that points out and down; no lower lid line, only a short thin
    # lash at the outer bottom; a big iris (0.096 heads wide) from under the lash nearly to the bottom, black in
    # its top half and grey fading toward the bottom, a dark pupil, one big round catch-light; a thin crease
    # above the lash; the brows hidden under the fringe.
    openings, irises = {}, {}
    eyes_m = np.zeros((H, W), bool)
    brows = []
    HH = b['H']
    cen, wid, odir = {}, {}, {}
    for e in 'lr':
        if h['eye_vis_' + e] and h['eye_upper_' + e] is not None:
            U = np.array(h['eye_upper_' + e], float)
            P = np.r_[U, np.array(h['eye_lower_' + e], float)]
            cen[e], wid[e] = P.mean(0), np.ptp(P[:, 0])
    wmax = max(wid.values())
    mid_e = np.mean(list(cen.values()), axis=0)
    for e in cen:
        odir[e] = np.sign(cen[e][0] - mid_e[0]) or 1.0          # the outer corner: away from the other eye
        cen[e] = mid_e + 0.88 * (cen[e] - mid_e)               # the reference's eyes sit closer: 0.30 heads apart
    cr_, sr_ = np.cos(tilt_r), np.sin(tilt_r)

    def frame(c, hx, hy, sx):
        """local (x across, + = outer / far side; y down) to the page, tilted with the head"""
        def f(pts):
            return [(c[0] + cr_ * (sx * x * hx) - sr_ * (y * hy), c[1] + sr_ * (sx * x * hx) + cr_ * (y * hy))
                    for x, y in pts]
        return f

    EYE_UP = [(-1.0, 0.12), (-0.75, -0.32), (-0.35, -0.56), (0.1, -0.62), (0.55, -0.52), (0.85, -0.28), (1.0, 0.02)]
    EYE_LO = [(1.0, 0.02), (0.8, 0.26), (0.4, 0.4), (0.0, 0.42), (-0.45, 0.36), (-0.8, 0.24), (-1.0, 0.12)]
    LASH = [(-1.06, 0.08), (-0.8, -0.46), (-0.38, -0.8), (0.12, -0.92), (0.6, -0.84), (0.98, -0.58), (1.22, -0.3),
            (1.3, -0.02), (1.12, -0.1), (1.0, 0.02)]
    with sh.part('eyes'):
        for e, c in cen.items():
            fs = wid[e] / wmax                               # the far eye foreshortened by the turn
            # round 11: the reference's eyes are a little larger (0.092 of the head) and happy: the iris big and
            # high, touching the lash, so no white shows above it; the brows thin, high and arched (round 10's
            # low, heavy brows tipped by the head's lean read as a glare)
            EK = 0.092 if R11 else 0.085
            L = frame(c, EK * HH * fs, EK * HH, odir[e])
            hx, hy = EK * HH * fs, EK * HH
            up_p = spline(L(EYE_UP), per=6)
            lo_p = spline(L(EYE_LO), per=6)
            opening = poly_mask(up_p + lo_p) & in_face
            openings[e] = opening
            eyes_m |= opening
            sh.fill(opening, mode='white')
            # (the lash may run past the face's edge into the hair beside it: cut at the edge it ends in a block)
            lash_m = poly_mask(spline(L(LASH), per=6) + up_p[::-1]) & nd.binary_dilation(face_m, iterations=int(0.2 * R))
            # a soft grey shadow on the white under the lash
            shade = opening & poly_mask(up_p + [tuple(q) for q in spline(L([(x, y + 0.2) for x, y in EYE_UP]),
                                                                           per=6)[::-1]])
            # iris, pupil and catch-lights
            ic = L([(0.0, -0.14 if R11 else -0.02)])[0]
            irx, iry = (0.66 * hx, 0.74 * hy) if R11 else (0.55 * hx, 0.55 * hy)
            iris_m = poly_mask(ell(ic, irx, iry, rot=HEAD['tilt'])) & opening
            irises[e] = iris_m
            pupil_m = poly_mask(ell((ic[0], ic[1] + 0.02 * iry), 0.34 * irx, 0.46 * iry, n=24, rot=HEAD['tilt']))
            lights = (poly_mask(ell((ic[0] - 0.36 * irx, ic[1] - 0.34 * iry), 0.27 * irx, 0.27 * irx, n=24)) |
                      poly_mask(ell((ic[0] + 0.3 * irx, ic[1] + 0.5 * iry), 0.1 * irx, 0.1 * irx, n=12))) & ~lash_m
            if iris_m.sum() > 20:
                face.manga_iris(sh, iris_m, pupil=pupil_m, lights=lights, solid=0.56 if R11 else 0.46, fade=1.7, peak=0.72,
                                pupil_r=0.14, sparkles=2, rim=0.75, seed=3,
                                lpi=float(os.environ.get('IRIS_LPI', 85)), kind=os.environ.get('IRIS_KIND', 'dot'))
                sh.fill(pupil_m & iris_m & ~lights)
            sh.fill(lash_m)
            eyes_m |= lash_m
            # a few lash hairs off the outer half of the lash, the crease above, a short lower lash outside
            for x0, y0, dx, dy in ((0.4, -0.88, 0.12, -0.2), (0.72, -0.78, 0.2, -0.18), (0.95, -0.6, 0.25, -0.1)):
                sh.stroke(L([(x0, y0), (x0 + dx, y0 + dy)]), pen='g_pen', pressure=0.6, taper=(0.2, 1.2))
            crease = inside(spline(L([(-0.45, -1.06), (0.1, -1.16), (0.6, -1.06), (0.95, -0.82)]), per=6))
            if len(crease) > 1:
                sh.stroke(crease, pen='maru', pressure=0.4, taper=(1.5, 1.0))
            lower = inside(spline(L([(0.9, 0.27), (0.7, 0.4), (0.45, 0.47)]), per=6))
            if len(lower) > 1:
                sh.stroke(lower, pen="maru", pressure=0.32, taper=(1.6, 1.6))
            # the brow: a thin arch high above (the fringe covers most of it, as on the reference)
            brows.append(spline(L([(-0.75, -2.3), (0.0, -2.42), (0.7, -2.25), (1.1, -1.95)] if R11 else
                                  [(-0.7, -1.9), (0.0, -2.12), (0.7, -2.0), (1.15, -1.7)]), per=6))
        for br in brows:
            br = inside(br)
            if len(br) > 1:
                sh.stroke(br, pen='g_pen', pressure=0.32 if R11 else 0.5, taper=(1.5, 2.5))

    # ------------------------------------------------------------------ nose, mouth, blush
    with sh.part('face'):
        # the nose: on the reference only a short tick under its tip, about a third of the way from the eyes
        # down to the chin, pushed toward the turn
        eyes_c = np.mean(list(cen.values()), axis=0) if cen else np.asarray(C)
        jw = np.array(jaw, float)
        chin_p = jw[np.argmax(jw @ -up)]
        sx_m = -1.0 if HEAD['turn'] < 0 else 1.0             # + local x = the far side
        nt = eyes_c + 0.36 * (chin_p - eyes_c)
        Ln = frame(nt, 0.09 * HH, 0.09 * HH, sx_m)
        sh.stroke(Ln([(0.12, -0.08), (0.2, 0.06)]), pen='maru', pressure=0.5, taper=(0.4, 0.8))
        # the open smile, read off the reference: a "D" turned on its side, 0.18 heads wide and 0.14 tall; the
        # upper edge nearly straight, sloping down to a pointed corner on the far side; the near corner round;
        # the lower edge one big curve, lowest a little toward the near side. A heavy black upper lip line that
        # thickens into a wedge at the far corner, a thin sliver of upper teeth in paper under it, the inside one
        # flat light grey (no tongue drawn), a thin line round the bottom.
        mc = eyes_c + 0.6 * (chin_p - eyes_c)
        Lm = frame(mc, 0.09 * HH, 0.09 * HH, sx_m)
        M_TOP = [(-0.99, -0.62), (-0.82, -0.8), (-0.5, -0.84), (-0.1, -0.74), (0.33, -0.56), (0.7, -0.4), (0.99, -0.2)]
        M_BOT = [(0.85, 0.0), (0.6, 0.34), (0.25, 0.66), (-0.13, 0.79), (-0.5, 0.68), (-0.8, 0.38), (-0.96, 0.0),
                 (-1.0, -0.4)]
        mouth_m = poly_mask(spline(Lm(M_TOP + M_BOT), per=6)) & in_face
        thick = lambda x: 0.14 + 0.42 * np.clip((x - 0.45) / 0.55, 0, 1) ** 1.5
        top_in = [(x, y + thick(x)) for x, y in M_TOP]
        band_m = mouth_m & (poly_mask(spline(Lm(M_TOP), per=6) + spline(Lm(top_in), per=6)[::-1]) |
                            ~nd.binary_erosion(mouth_m, iterations=3))
        teeth_m = mouth_m & ~band_m & poly_mask(spline(Lm([(x, y) for x, y in top_in if -0.6 < x < 0.6]), per=6) +
                                               spline(Lm([(x, y + 0.11) for x, y in top_in if -0.6 < x < 0.6]),
                                                      per=6)[::-1])
        inside_m = mouth_m & ~band_m & ~teeth_m
        sh.fill(mouth_m, mode='white')
        tone(sh, inside_m, level=0.26, lpi=85)
        sh.fill(band_m)
        sh.stroke(spline(Lm(M_BOT[1:-1]), per=6), pen='maru', pressure=0.45, taper=(1.5, 1.5))
        for s in (-1, 1):
            cheek = on_face([(s * 0.5, sk.HEAD['eye'] + 0.4)])
            if cheek:
                near = s == -1
                face.blush(sh, cheek[0], (0.17 if near else 0.11) * R, 0.06 * R, n=6 if near else 4, seed=1 + (s > 0))

    # ------------------------------------------------------------------ front hair: the kit's fringe and locks
    front_m = HK.mask(h, (sh.H, sh.W), layer='front', k=sh.k)
    fr_m = front_m
    with sh.part('hair'):
        if R11:
            # round 11: the eyes show through the front locks (a thin lock tip crossed the far eye)
            with sh.clip(~nd.binary_dilation(eyes_m, iterations=4)):
                HK.draw(sh, h, layer='front')
        else:
            HK.draw(sh, h, layer='front')
        # the back hair's outline over everything it borders (round 10: not with the hair kit, whose black locks
        # need none; the old mask outline ran across the body where the masks no longer match)
        for c in [] if LOW34 else geom.outlines(nd.gaussian_filter(back_m.astype(np.float32), 1.2), 0.5, min_len=30):
            effects.ink_visible(sh, [tuple(q) for q in c], ~(face_m | front_m | body_m | neck_m | sleeveL_m | armL_m),
                                pen='g_pen', pressure=0.8, min_len=8)

    # ------------------------------------------------------------------ shadows: chin on the neck, hair on neck
    with sh.part('body'):
        js = np.zeros_like(face_m)
        dd = int(0.14 * R)
        js[dd:, :] = face_m[:-dd, :]
        tone(sh, js & ~face_m & neck_m & ~front_m & ~back_m, level=0.36, lpi=60)
        fs = np.zeros_like(fr_m)
        dy, dx = int(0.08 * R), int(0.03 * R)
        fs[dy:, dx:] = fr_m[:-dy, :-dx]
        skin = face_m & ~front_m & ~eyes_m
        for e in openings:
            skin &= ~openings[e]
        mouth_zone = nd.binary_dilation(mouth_m, iterations=4)
        tone(sh, fs & skin & (yy < eye_y - 0.15 * R) & ~mouth_zone, level=0.14, lpi=60)

    # ------------------------------------------------------------------ the raised arm and the hand, in front
    with sh.part('body'):
        if R11 and LOW34:
            # round 11: the forearm stands up in front of the sleeve (round 10 hid its outline inside the
            # sleeve, so sleeve and forearm read as one pale slab): upper arm, then the sleeve over it, then the
            # forearm over both, and the forearm's shadow on the sleeve beside it
            foreR_m = poly_mask(foreR) | (poly_mask(elR) if elR else False)
            upR_m = armR_m & ~foreR_m
            sh.fill(upR_m | sleeveR_m, mode='white')
            ink_outline(upR_m, pen='g_pen', pressure=0.6, vis=~sleeveR_m & ~foreR_m)
            ink_outline(sleeveR_m, pen='saji', pressure=0.72, vis=~nd.binary_erosion(body_m, iterations=6) & ~foreR_m)
            if R12:
                cuff(sh, sleeveR, rs, re_, nd.binary_erosion(sleeveR_m, iterations=4) & ~foreR_m, BR)
            cast = np.zeros_like(foreR_m)
            dx_, dy_ = int(0.14 * BR), int(0.04 * BR)
            cast[dy_:, dx_:] = foreR_m[:-dy_, :-dx_]
            tone(sh, cast & sleeveR_m & ~foreR_m, level=0.22, lpi=60)
            # the sleeve's underside away from the light
            und = sleeveR_m & ~nd.binary_erosion(sleeveR_m, iterations=int(0.22 * BR)) & (xx < rs[0])
            tone(sh, und & ~foreR_m, level=0.14, lpi=60, soft_mm=1.0)
            sh.fill(foreR_m, mode='white')
            ink_outline(foreR_m, pen='g_pen', pressure=0.65)
        else:
            sh.fill(armR_m | sleeveR_m, mode='white')
            ink_outline(armR_m, pen='g_pen', pressure=0.6, vis=~sleeveR_m)
            # the sleeve: its outline except where it joins the shoulder (the blouse goes on round there)
            ink_outline(sleeveR_m, pen='saji', pressure=0.72,
                        vis=~nd.binary_erosion(body_m, iterations=6))
        n2 = np.array([-(re_ - rs)[1], (re_ - rs)[0]]) / np.linalg.norm(re_ - rs)
        sh.stroke(spline([tuple(lerp(rs, re_, 0.18) + n2 * 0.15 * BR), tuple(lerp(rs, re_, 0.35) + n2 * 0.05 * BR),
                          tuple(lerp(rs, re_, 0.48) - n2 * 0.12 * BR)], per=6), pen='maru', pressure=0.32,
                  taper=(2.0, 2.0))
        # the elbow: a small crease where the forearm bends up (round 11: the forearm's own outline turns there)
        if not (R11 and LOW34):
            sh.stroke([tuple(re_ + fa * 0.05 * BR + n2 * 0.05 * BR), tuple(re_ + fa * 0.12 * BR - n2 * 0.06 * BR)],
                      pen='maru', pressure=0.3, taper=(1.0, 1.0))
    with sh.part('hand'):
        # round 9: the hands' traced shapes (manga.handkit, from the hand library's photos) on the same joints;
        # HANDS=old for the capsule hands
        hk1 = None if os.environ.get('HANDS') == 'old' else handkit.place('wave', hp['points'], slim_k=0.45 if R12 else 0.0)
        hk2 = None if os.environ.get('HANDS') == 'old' else handkit.place('relaxed_back', hp2['points'], slim_k=0.45 if R12 else 0.0)
        if hk2 is not None:
            hsil2 = handkit.draw(sh, hk2, width=LINE * 1.0, light=LIGHT, seed=12)
        else:
            hms2, hsil2 = hand.masks(hb2, W, H)
            sh.fill(hsil2, mode='white')
            hand.ink(sh, hb2, pen='g_pen', pressure=0.55, inner=0.5, creases=0.2, seed=12)
        if hk1 is not None:
            hsil = handkit.draw(sh, hk1, width=LINE * 1.05, light=LIGHT, seed=11)
        else:
            hms, hsil = hand.masks(hb, W, H)
            sh.fill(hsil, mode='white')
            hand.ink(sh, hb, pen='g_pen', pressure=0.6, inner=0.6, creases=0.35, seed=11)

    figure_m = skirt_m | back_m | body_m | sleeveL_m | armL_m | neck_m | face_m | front_m | armR_m | sleeveR_m | hsil | hsil2
    # gaps left between the hair masks and the face (beside the eyes) are holes in the figure: the halo would
    # paint them paper. They lie in the hair, so they go black
    holes = nd.binary_fill_holes(figure_m) & ~figure_m
    with sh.part('hair'):
        sh.fill(nd.binary_dilation(holes, iterations=1) & ~face_m)
    figure_m |= holes
    with sh.part('background'):
        effects.halo(sh, figure_m, width_mm=1.4)
    # the halo cut the outer half of every line on the silhouette: ink the silhouette again as one continuous
    # outline, heavier than the inner lines (the house style's main weight)
    with sh.part('body'):
        ink_outline(smooth(figure_m, 1.0), pen='g_pen', pressure=0.85, vis=(yy < H - 45), sigma=1.0)

effects.border(sh, PANEL)
sh.png(os.path.join(OUT, 'page-r13.png'))
sh.png(os.path.join(OUT, 'sketch-under-ink-r13.png'), sketch=True)
sh.close()
np.savez_compressed(os.path.join(OUT, 'masks-r13.npz'), face=face_m, hair=back_m | front_m, eyes=eyes_m, iris=irises.get('l'), op=openings.get('l'))
