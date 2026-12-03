"""Round 4: round 3 with the three-quarter wave pose (pose library 'wave_three_quarter', read from a generated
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
from manga import Sheet, tone, face, effects, hand, pose, hair, geom   # noqa: E402
from manga import sketch as sk                                         # noqa: E402
from manga import proportions as pr, pens   # noqa: E402

_face = pr.anime_face(eye_w=1.15, eye_h=1.0)          # the anime face for every sketch.head / face-table use below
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
sh = Sheet(W, H, px_per_mm=PPM, journal=os.path.join(OUT, 'page-r4.jsonl'), seed=7)
b = pr.fit_body(pose.body_pose(POSE, at=PEL, torso=TORSO))
b['head'] = dict(HEAD)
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
sh.png(os.path.join(OUT, 'sketch-r4.png'), sketch='only')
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

    # ------------------------------------------------------------------ back hair: long, behind head and back
    # the shell over the cranium (projected with the head), then the curtain: it leaves the head at the sides
    # level with the jaw and falls straight down the page (gravity, not the head's tilt), flaring a little,
    # past the shoulders to the shoulder blades, its hem cut into pointed clumps
    th = np.linspace(0, 2 * np.pi, 60)
    ph = np.linspace(-np.pi / 2, np.pi / 2, 15)
    shell3 = [(HR * np.cos(p) * np.cos(t), HR * np.sin(p), HR * np.cos(p) * np.sin(t)) for t in th for p in ph]
    shell3 = [q for q in shell3 if q[1] < 0.5]
    top2 = np.asarray(Pj(shell3))
    sideL = np.asarray(Pj([(-1.3, 0.55, -0.2)]))[0]
    sideR = np.asarray(Pj([(1.26, 0.55, -0.2)]))[0]
    HEM = J['chest'][1] + 0.35 * R                         # where the long hair ends behind her back
    hem_l, hem_r = sideL[0] - 0.4 * R, sideR[0] + 0.42 * R
    hem = []
    xs = np.linspace(hem_l, hem_r, 13)
    for k, x in enumerate(xs):
        hem.append((x, HEM + (0.0 if k % 2 == 0 else -0.35 * R) + 0.12 * R * np.sin(k * 1.7)))
    curtain = [tuple(sideL), (sideL[0] - 0.32 * R, sideL[1] + 0.9 * R)] + hem + \
              [(sideR[0] + 0.34 * R, sideR[1] + 0.9 * R), tuple(sideR)]
    back_m = poly_mask(sk._hull(top2)) | poly_mask(spline(curtain, per=4))
    back_m = smooth(back_m, 2.0)
    # tone by construction: lighter over the crown, mid on the curtain, darkening toward the hem and behind
    # the neck (where the head shades it); eased into each other, never cut
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    hc = np.asarray(Pj([0.0, -0.1, 0.0]))
    d = np.hypot(xx - hc[0], (yy - hc[1]) * 1.05) / (HR * R)
    jaw_y = sideL[1]
    LV = (0.22, 0.34, 0.52)
    level = np.where(d < 0.95, LV[0], LV[1]).astype(np.float32)
    level = np.where(yy > jaw_y, LV[1] + (LV[2] - LV[1]) * np.clip((yy - jaw_y) / (2.2 * R), 0, 1), level)
    neckx = (sideL[0] + sideR[0]) / 2
    level = np.where((np.abs(xx - neckx) < 0.85 * R) & (yy > jaw_y - 0.2 * R), 0.62, level).astype(np.float32)
    # flow: away from the crown on the head, straight down the page below the jaw
    ang_r = hair.radial_flow(back_m, crown)
    tdown = np.clip((yy - (jaw_y - 0.3 * R)) / (0.8 * R), 0, 1)
    ang = np.arctan2(np.sin(ang_r) * (1 - tdown) + tdown, np.cos(ang_r) * (1 - tdown)).astype(np.float32)
    crown_disc = np.hypot(xx - crown[0], yy - crown[1]) < 0.5 * R
    with sh.part('hair'):
        hair_black(sh, back_m, level, ang, hide=crown_disc, seed=100)
        light_ring(sh, crown, 0.62 * R, back_m, a0=15, a1=165, n=40, R=R, seed=101)

    # ------------------------------------------------------------------ torso: the blouse
    sL, sR = J['r_shoulder'], J['l_shoulder']             # viewer's left is her right
    neck_c = np.asarray(Pj([0.0, 1.95, -0.1]))
    nb = 0.42 * BR
    waist_y = J['pelvis'][1] - 0.95 * BR                  # the blouse's hem, over the skirt's waistband
    # the blouse outline: from the neck along the trapezius to the shoulder caps, round them into the armpits,
    # down the sides (inside the arms: the hanging arm is drawn over its side), a little loose at the waist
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
    body_m = poly_mask(spline(blouse, per=6))
    # the hanging arm (her left, viewer's right): a short sleeve over the upper arm, the bare forearm below
    # (held a little away from her side, so a sliver of background between arm and waist keeps them apart)
    ls, le, lh = J['l_shoulder'], J['l_elbow'], J['l_hand']     # (round 4: this pose holds the arm off her side)
    sleeveL = sleeve(ls, le, 0.48, 1.12 * WID['upper_arm'], 1.2 * WID['upper_arm'])
    armL = capsule(lerp(ls, le, 0.5), le, WID['upper_arm'], 0.95 * WID['forearm'])
    fore_l = capsule(le, lh, 0.95 * WID['forearm'], WID['wrist'])
    armL_m = poly_mask(fore_l) | poly_mask(armL)
    sleeveL_m = poly_mask(sleeveL)

    def ink_outline(m, pen='g_pen', pressure=0.7, vis=None, sigma=1.5):
        for c in geom.outlines(nd.gaussian_filter(m.astype(np.float32), sigma), 0.5, min_len=30):
            c = [tuple(q) for q in c]
            if vis is None:
                sh.stroke(c + c[:1], pen=pen, pressure=pressure)
            else:
                effects.ink_visible(sh, c + c[:1], vis, pen=pen, pressure=pressure, min_len=6)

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
    upperR = capsule(lerp(rs, re_, 0.5), re_, WID['upper_arm'], 0.95 * WID['forearm'])
    foreR = capsule(re_, wr + fa * 0.2 * BR, 0.95 * WID['forearm'], WID['wrist'])
    armR_m = poly_mask(upperR) | poly_mask(foreR)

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

    # ------------------------------------------------------------------ eyes (primary): happy, open
    openings, irises = {}, {}
    eyes_m = np.zeros((H, W), bool)
    brows = []
    SMILE_LID = 0.06         # how far the smile pushes the lower lid up, as a share of the opening's height
    with sh.part('eyes'):
        for e, sx in (('l', -1), ('r', 1)):
            if not h['eye_vis_' + e] or h['eye_upper_' + e] is None:
                continue
            rx, ry = h['eye_size_' + e]
            U, Lo = np.array(h['eye_upper_' + e], float), np.array(h['eye_lower_' + e], float)
            n = len(U)
            # the smile: the cheek pushes the lower lid up into a gentle upward curve (highest in the middle)
            t = np.linspace(0, 1, len(Lo))
            gap = np.interp(Lo[:, 0], np.sort(U[:, 0]), U[np.argsort(U[:, 0]), 1])
            # (the smile: the lower lid rides up to a shallow curve just under the corners' chord)
            chord = Lo[0, 1] + (Lo[-1, 1] - Lo[0, 1]) * (Lo[:, 0] - Lo[0, 0]) / (Lo[-1, 0] - Lo[0, 0])
            Lo[:, 1] = chord + SMILE_LID * ry * np.sin(np.pi * t) ** 1.2
            dy_ = np.r_[0, np.diff(U[:, 1])]
            dx_ = np.abs(np.r_[0, np.diff(U[:, 0])])
            turn_dn = np.nonzero((dy_ > 1.2 * dx_) & (np.arange(n) > n // 2))[0]
            kc = int(turn_dn[0]) - 1 if len(turn_dn) else n - 1
            w = np.r_[np.linspace(0, 1, kc + 1), np.linspace(1, 0.1, n - kc)[1:]]
            out_dir = np.sign(U[-1, 0] - U[0, 0]) or 1.0
            opening = poly_mask([tuple(p) for p in U] + [tuple(p) for p in Lo[::-1]]) & in_face
            openings[e] = opening
            eyes_m |= opening
            band_o = [(x + out_dir * 0.06 * rx * wi, y - (0.1 + 0.18 * wi) * ry) for (x, y), wi in zip(U, w)]
            band_i = [(x, y + min((0.06 + 0.16 * wi) * ry, 0.45 * (ly - y))) for (x, y), (_, ly), wi in
                      zip(U, Lo, w)]
            band_m = poly_mask(band_o + band_i[::-1]) & in_face
            bc, rb = h['eye_ball_' + e]
            irx, iry = 0.86 * rx, 1.05 * ry
            ys_o, xs_o = np.nonzero(opening)
            icx = float(xs_o.mean()) if len(xs_o) else float(bc[0])
            srt = np.array(h['eye_lower_' + e], float)
            srt = srt[np.argsort(srt[:, 0])]
            # the iris keeps its place on the eyeball: the raised lid covers its bottom
            usrt = U[np.argsort(U[:, 0])]
            ic = (icx, float(np.interp(icx, usrt[:, 0], usrt[:, 1])) + 0.78 * iry)
            iris_m = poly_mask(ell(ic, irx, iry, rot=HEAD['tilt'])) & opening
            irises[e] = iris_m
            pupil_m = poly_mask(ell((ic[0], ic[1] + 0.02 * iry), 0.24 * irx, 0.3 * iry, n=24))
            lights = (poly_mask(ell((ic[0] - 0.42 * irx, ic[1] - 0.32 * iry), 0.2 * irx, 0.16 * iry, n=20)) |
                      poly_mask(ell((ic[0] + 0.36 * irx, ic[1] + 0.28 * iry), 0.1 * irx, 0.08 * iry, n=12))) \
                & ~band_m
            if iris_m.sum() > 20:
                face.manga_iris(sh, iris_m, pupil=pupil_m, lights=lights, solid=0.42, fade=0.95, peak=0.72,
                                pupil_r=0.12, sparkles=3, rim=0.7, seed=3)
                sh.fill(pupil_m & iris_m & ~lights)
            sh.fill(band_m)
            eyes_m |= band_m
            oc = band_o[kc]
            flick = [oc, (oc[0] + out_dir * 0.28 * rx, oc[1] - 0.04 * ry),
                     (oc[0] + out_dir * 0.46 * rx, oc[1] - 0.24 * ry)]
            if len(inside(flick)) == 3:
                sh.stroke(flick, pen='g_pen', pressure=0.85, taper=(0.3, 1.6))
            k0, k1 = int(0.3 * n), int(0.92 * n)
            crease = inside([(x, y - 0.34 * ry) for x, y in U[k0:k1]])
            if len(crease) > 1:
                sh.stroke(crease, pen='maru', pressure=0.42)
            # the raised lower lid: a line under the iris, plus a short smile crease under the eye (the cheek)
            under = inside([tuple(p) for p in Lo if abs(p[0] - ic[0]) < 1.1 * irx])
            if len(under) > 1:
                sh.stroke(under, pen='maru', pressure=0.55, taper=(1.0, 1.0))
            mid = Lo[len(Lo) // 2]
            cr = inside([(mid[0] - 0.45 * rx, mid[1] + 0.32 * ry), (mid[0], mid[1] + 0.4 * ry),
                         (mid[0] + 0.4 * rx, mid[1] + 0.3 * ry)])

            # brow: raised and arched (happy), thick at its head, thin toward the temple
            brows.append(on_face([(sx * x, sk.HEAD['brow'] - 0.17 - 0.1 * np.sin(np.pi * (x - 0.12) / 0.58))
                                  for x in np.linspace(0.16, 0.6, 12)]))

    # ------------------------------------------------------------------ nose, mouth, blush
    with sh.part('face'):
        ny = sk.HEAD['nose']
        nose = on_face([(0.04, ny - 0.06), (0.08, ny + 0.02), (0.02, ny + 0.04)])
        if len(nose) > 1:
            sh.stroke(nose, pen='maru', pressure=0.55, taper=(0.6, 0.4))
        # open smile: the upper lip line turns up at the corners, the lower edge a deep curve; the corners are
        # shifted toward the turn (the near half of the mouth is wider)
        my = sk.HEAD['mouth'] - 0.02
        xl, xr = -0.3, 0.26
        upper = [(x, my + 0.03 - 0.07 * ((x - (xl + xr) / 2) / ((xr - xl) / 2)) ** 2) for x in np.linspace(xl, xr, 11)]
        lower = [(x, my + 0.02 + 0.27 * np.sin(np.pi * (x - xl) / (xr - xl)) ** 0.9 - 0.04)
                 for x in np.linspace(xr, xl, 11)]
        up2, lo2 = on_face(upper), on_face(lower)
        mouth_m = poly_mask(spline(up2 + lo2, per=4)) & in_face
        # inside: tongue at the bottom (light tone), teeth under the upper lip (paper), black between
        tongue_m = mouth_m & poly_mask(ell(on_face([((xl + xr) / 2 + 0.02, my + 0.24)])[0], 0.13 * R * 1.0,
                                            0.1 * R, rot=HEAD['tilt']))
        teeth_m = mouth_m & poly_mask(spline(on_face([(x, my + 0.03 - 0.07 * ((x - (xl + xr) / 2) /
                                                            ((xr - xl) / 2)) ** 2 + 0.075) for x in
                                                       np.linspace(xl + 0.06, xr - 0.06, 9)])
                                              + on_face(upper[::-1]), per=4))
        inside_m = mouth_m & ~tongue_m & ~teeth_m
        face.open_mouth(sh, inside_m, tongue=tongue_m, teeth=teeth_m, tongue_level=0.3, lip=(0.45, 0.72))
        # a short line under the lower lip
        lip = on_face([(-0.05, my + 0.29), (0.04, my + 0.29)])
        if len(lip) > 1:
            sh.stroke(lip, pen='maru', pressure=0.3)
        for s in (-1, 1):
            cheek = on_face([(s * 0.5, sk.HEAD['eye'] + 0.4)])
            if cheek:
                near = s == -1
                face.blush(sh, cheek[0], (0.17 if near else 0.11) * R, 0.06 * R, n=6 if near else 4, seed=1 + (s > 0))

    # ------------------------------------------------------------------ front hair: fringe and front locks
    PART = (-0.3, -0.98)
    CLUMPS = [(-0.82, 0.3), (-0.62, 0.12), (-0.42, 0.26), (-0.18, 0.18), (0.04, 0.28), (0.26, 0.14),
              (0.48, 0.3), (0.74, 0.42)]
    NOTCH = [0.42, 0.3, 0.46, 0.3, 0.42, 0.3, 0.5]
    part3 = shell(*PART)
    tips3 = [shell(u * 0.98, sk.HEAD['brow'] + dr - 0.14, 1.04) for u, dr in CLUMPS]
    edge3 = [tips3[0]]
    for (a, b_), f in zip(zip(tips3, tips3[1:]), NOTCH):
        v = lerp(lerp(a, b_, 0.5), part3, f)
        edge3 += [shell(v[0], v[1], 1.05), b_]
    top3 = [shell(x, -0.6, 1.1) for x in np.linspace(0.9, -0.9, 9)]
    fr_m = poly_mask(spline(list(Pj(edge3)), per=3) + list(map(tuple, Pj(top3))))
    fr_m &= back_m | face_m
    fr_m &= ~nd.binary_dilation(eyes_m, iterations=3)
    # the front locks: one on each side falling in front of the shoulder, down over the chest
    locks_m = np.zeros((H, W), bool)
    lock_pts = {}
    for s in (-1, 1):
        a = np.asarray(Pj([(s * 0.86, -0.2, 0.35)]))[0]
        b0 = np.asarray(Pj([(s * 0.88, 1.0, 0.3)]))[0]
        tip = np.array([b0[0] + s * 0.12 * R, J['chest'][1] - 0.35 * R + (0.2 * R if s > 0 else 0)])
        outer = np.asarray(Pj([(s * 1.15, 0.2, 0.0)]))[0]
        pts = [tuple(a), tuple(b0 - np.array([s * 0.02 * R, 0])), tuple(lerp(b0, tip, 0.5) - np.array([s * 0.0 * R, 0])),
               tuple(tip), tuple(tip + np.array([s * 0.1 * R, -0.42 * R])),
               tuple(tip + np.array([s * 0.2 * R, -0.18 * R])),
               tuple(lerp(b0, tip, 0.5) + np.array([s * 0.26 * R, 0])),
               tuple(b0 + np.array([s * 0.3 * R, 0.1 * R])), tuple(outer)]
        lock_pts[s] = pts
        locks_m |= poly_mask(spline(pts + pts[:1], per=6))
    locks_m &= ~face_m | (yy > np.asarray(Pj([(0, sk.HEAD['eye'] + 0.1, 0.4)]))[0][1])
    front_m = smooth(fr_m | locks_m, 1.0)
    levelF = np.where(np.hypot(xx - hc[0], (yy - hc[1]) * 1.05) / (HR * R) < 0.95, LV[0], LV[1])
    levelF = np.where(yy > jaw_y, LV[1] + (LV[2] - LV[1]) * 0.6 * np.clip((yy - jaw_y) / (2.2 * R), 0, 1),
                      levelF).astype(np.float32)
    part2 = np.asarray(Pj(part3))
    angF = hair.radial_flow(front_m, part2)
    angF = np.arctan2(np.sin(angF) * (1 - tdown) + tdown, np.cos(angF) * (1 - tdown)).astype(np.float32)
    with sh.part('hair'):
        hair_black(sh, front_m, levelF, angF, spacing=26.0, hide=np.hypot(xx - part2[0], yy - part2[1]) < 0.3 * R,
                  seed=200)
        light_ring(sh, crown, 0.62 * R, front_m & (yy < eye_y - 0.25 * R), a0=15, a1=165, R=R, n=34, seed=201)
        # the fringe clumps: lines from the parting to each tip, the outline of the front hair
        tips2 = np.asarray(Pj(tips3))
        head_in = nd.binary_erosion(back_m | face_m, iterations=int(0.08 * R))
        for k, t in enumerate(tips2):
            if not at(head_in, t):
                continue
            m_ = lerp(lerp(part2, t, 0.6), t, 0.0) + np.array([0.04 * R * (1 if CLUMPS[k][0] > PART[0] else -1), 0])
            effects.ink_visible(sh, spline([tuple(lerp(part2, t, 0.35)), tuple(m_), tuple(t)], per=6), front_m,
                                pen='g_pen', pressure=0.45, min_len=10, taper=(3.0, 1.5))
        for c in geom.outlines(nd.gaussian_filter(front_m.astype(np.float32), 1.2), 0.5, min_len=30):
            # (round 3: not across the crown, where front and back hair are one black mass)
            effects.ink_visible(sh, [tuple(q) for q in c], nd.binary_dilation(face_m, iterations=6)
                                | ~nd.binary_erosion(back_m | front_m, iterations=8), pen='g_pen', pressure=0.65,
                                min_len=8)
        # the back hair's outline over everything it borders
        for c in geom.outlines(nd.gaussian_filter(back_m.astype(np.float32), 1.2), 0.5, min_len=30):
            effects.ink_visible(sh, [tuple(q) for q in c], ~(face_m | front_m | body_m | neck_m | sleeveL_m | armL_m),
                                pen='g_pen', pressure=0.8, min_len=8)

    # ------------------------------------------------------------------ brows over the fringe (the manga habit:
    # raised brows carry the smile, so they show through the bangs), each in a thin paper ring
    with sh.part('eyes'):
        for br in brows:
            if len(br) > 1:
                sh.stroke(br, pen='g_pen', mode='white', pressure=1.0, taper=(1.0, 2.0))
        for br in brows:
            if len(br) > 1:
                sh.stroke(br, pen='g_pen', pressure=0.85, taper=(1.2, 3.0))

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
        sh.fill(armR_m | sleeveR_m, mode='white')
        ink_outline(armR_m, pen='g_pen', pressure=0.6, vis=~sleeveR_m)
        # the sleeve: its outline except where it joins the shoulder (the blouse goes on round there)
        ink_outline(sleeveR_m, pen='saji', pressure=0.72,
                    vis=~nd.binary_erosion(body_m, iterations=6))
        n2 = np.array([-(re_ - rs)[1], (re_ - rs)[0]]) / np.linalg.norm(re_ - rs)
        sh.stroke(spline([tuple(lerp(rs, re_, 0.18) + n2 * 0.15 * BR), tuple(lerp(rs, re_, 0.35) + n2 * 0.05 * BR),
                          tuple(lerp(rs, re_, 0.48) - n2 * 0.12 * BR)], per=6), pen='maru', pressure=0.32,
                  taper=(2.0, 2.0))
        # the elbow: a small crease where the forearm bends up
        sh.stroke([tuple(re_ + fa * 0.05 * BR + n2 * 0.05 * BR), tuple(re_ + fa * 0.12 * BR - n2 * 0.06 * BR)],
                  pen='maru', pressure=0.3, taper=(1.0, 1.0))
    with sh.part('hand'):
        hms2, hsil2 = hand.masks(hb2, W, H)
        sh.fill(hsil2, mode='white')
        hand.ink(sh, hb2, pen='g_pen', pressure=0.55, inner=0.5, creases=0.2, seed=12)
        hms, hsil = hand.masks(hb, W, H)
        sh.fill(hsil, mode='white')
        hand.ink(sh, hb, pen='g_pen', pressure=0.6, inner=0.6, creases=0.35, seed=11)

    figure_m = skirt_m | back_m | body_m | sleeveL_m | armL_m | neck_m | face_m | front_m | armR_m | sleeveR_m | hsil | hsil2
    with sh.part('background'):
        effects.halo(sh, figure_m, width_mm=1.4)
    # the halo cut the outer half of every line on the silhouette: ink the silhouette again as one continuous
    # outline, heavier than the inner lines (the house style's main weight)
    with sh.part('body'):
        ink_outline(smooth(figure_m, 1.0), pen='g_pen', pressure=0.85, vis=(yy < H - 45), sigma=1.0)

effects.border(sh, PANEL)
sh.png(os.path.join(OUT, 'page-r4.png'))
sh.png(os.path.join(OUT, 'sketch-under-ink-r4.png'), sketch=True)
sh.close()
np.savez_compressed(os.path.join(OUT, 'masks-r4.npz'), face=face_m, hair=back_m | front_m, eyes=eyes_m, iris=irises.get('l'), op=openings.get('l'))
