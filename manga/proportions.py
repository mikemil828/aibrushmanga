"""Anime proportions, measured, for drawing a figure without a reference.

The body pose library (manga.pose.body_pose) was read from photos of real people, and sketch.head is a Loomis
head: both are right for a person and wrong for an anime character, whose head is bigger against the body,
whose eyes sit lower in the head (more forehead and hair above them, a short lower face), whose legs are longer
and whose lines are thin. ANIME holds the medians measured on 20 generated anime figures (examples/proportions:
measure.py and its README), every length in head heights, a head height being crown (top of the hair) to chin,
the way an artist counts "heads tall".

    from manga import pose, proportions as pr, sketch
    b = pr.fit_body(pose.body_pose('wave', at=(700, 1450), torso=700))   # bones, head and widths re-proportioned
    with pr.anime_face():                                                # lower face shortened for sketch.head
        sketch.body(sh, b)
    b['widths']['forearm'], b['H'], pr.line_px(b['H'])                   # limb radii, head height, pen width

Lengths are bone to bone (DWPose joints), so they fit pose.body_pose's joints directly.
"""
from contextlib import contextmanager

import numpy as np

# medians over the generated figures (girls; widths from the front views), head heights unless noted
ANIME = {
    'heads_tall': 6.3,          # crown to sole (5.8 .. 7.0)
    'torso': 1.64,              # neck joint to the hip joints' midpoint (1.47 .. 1.85)
    'neck_to_chin': 0.33,       # chin to the neck joint (0.27 .. 0.45)
    'shoulders': 0.90,          # shoulder joint to shoulder joint, front view (0.78 .. 1.07)
    'hips': 0.62,               # hip joint to hip joint, front view (0.52 .. 0.68)
    'shoulder_silhouette': 1.41,  # the figure's width just below the shoulders, sleeves and hair included
    'upper_arm': 0.83, 'forearm': 0.68, 'thigh': 1.46, 'shin': 1.39,
    'forearm_w': 0.235,         # bare forearm's width at its middle (0.19 .. 0.28)
    'shin_w': 0.33,
    'eye_line': 0.61,           # crown to the eyes' centre line (0.56 .. 0.64)
    'chin_below_eye': 0.39,     # eye line to chin (0.36 .. 0.44)
    'eye_gap_over_face': 0.45,  # eye centre to eye centre, in face widths (DWPose jaw points 0..16)
    'eye_w_over_face': 0.20,    # one eye's corner-to-corner width, in face widths
    'eye_open_over_w': 0.75,    # lashes-and-iris height over the eye's width (0.38 .. 0.94, noisy)
    'mouth_w_over_face': 0.35,
    'hair_w_over_face': 2.4,    # widest hair between crown and chin, in face widths (long hair 2.3 .. 3.3)
    'line_w': 0.008,            # the silhouette's ink line, read by hand on the wave reference (3 px on a 428 px
                                # head); measure.py's automatic line width is spoiled by screentone dots
}

# what the library and sketch.head give, measured the same way, for comparison (the wave round 1 drawing)
LIBRARY = {'torso': 1.72, 'shoulders': 1.06, 'shoulder_silhouette': 1.57, 'forearm_w': 0.11, 'eye_line': 0.54,
           'chin_below_eye': 0.46, 'hair_w_over_face': 1.9, 'line_w': 0.016, 'thigh_over_torso': 0.76}

HAIR_TOP = 1.25        # the hair's top above the cranium centre, cranium radii (the skull is 1; anime hair has volume)
LOWER_FACE = 0.89      # sketch.head's face below the eye line, scaled so the chin lands 0.39 heads below the eyes
# the anime jaw: a V to a near point, read by hand off the front-view close-up (examples/proportions head_front:
# face width 0.59 heads at the eye line, 0.49 halfway to the chin, 0.34 at three quarters, 0.17 at nine tenths).
# sketch.head's jaw (a person's) is 0.61, 0.54, 0.45, 0.26 there, so its half-widths are scaled by this table,
# indexed by the share of the way from the eye line down to the chin
V_JAW = ([0.0, 0.5, 0.75, 0.9, 1.0], [0.96, 0.9, 0.77, 0.65, 0.6])


def head_units(hair_top=HAIR_TOP, lower_face=LOWER_FACE):
    """Head height (crown of the hair to chin) in cranium radii, with the anime face."""
    from . import sketch
    chin = sketch.HEAD['eye'] + (1.52 - sketch.HEAD['eye']) * lower_face if sketch.HEAD['chin'] == 1.52 \
        else sketch.HEAD['chin']
    return hair_top + chin


def fit_body(b, p=ANIME, hair_top=HAIR_TOP, lower_face=LOWER_FACE):
    """Re-proportion a pose.body_pose() result: every bone keeps its direction in 3D (so the pose and its
    foreshortening stay) and takes the preset's length; the torso keeps its size and sets the head height H.
    Returns a new dict like body_pose's with 'joints', 'joint_z', 'head_c', 'head_r', 'feet' moved, plus
    'H' (head height, px), 'head_units' (H in cranium radii) and 'widths' (limb radii in px: 'upper_arm',
    'forearm', 'wrist', 'thigh', 'shin', 'neck'). 'points' and 'depth' (the raw photo points) are left as they
    were."""
    J = {k: np.asarray(v, float) for k, v in b['joints'].items()}
    Z = {k: float(v) for k, v in b['joint_z'].items()}
    X = {k: np.r_[J[k], Z.get(k, 0.0)] for k in J}
    torso3 = np.linalg.norm(X['neck'] - X['pelvis'])
    H = torso3 / p['torso']
    hu = head_units(hair_top, lower_face)
    out = dict(b)
    if b.get('anime'):
        # a pose read off an anime figure (the library's 'anime' entries): its bones and head already have the
        # anime proportions (and its foreshortening is drawn, not measured), so the joints and the head stay
        # where they are; the head sets H, and the body's scale and limb widths follow from H as below
        H = float(b['head_r']) * hu
        out['joints'] = {k: v.copy() for k, v in J.items()}
        out['joint_z'] = dict(Z)
        return _finish(out, H, hu, p['torso'] * H, p)
    N = {'pelvis': X['pelvis']}

    def put(child, parent_new, parent_old, length):
        d = X[child] - X[parent_old]
        n = np.linalg.norm(d)
        N[child] = parent_new + (d / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])) * length * H

    put('neck', N['pelvis'], 'pelvis', p['torso'])
    for sd in 'lr':
        if f'{sd}_shoulder' in X:
            put(f'{sd}_shoulder', N['neck'], 'neck', p['shoulders'] / 2)
            if f'{sd}_elbow' in X:
                put(f'{sd}_elbow', N[f'{sd}_shoulder'], f'{sd}_shoulder', p['upper_arm'])
                if f'{sd}_hand' in X:
                    put(f'{sd}_hand', N[f'{sd}_elbow'], f'{sd}_elbow', p['forearm'])
        if f'{sd}_hip' in X:
            put(f'{sd}_hip', N['pelvis'], 'pelvis', p['hips'] / 2)
            if f'{sd}_knee' in X:
                put(f'{sd}_knee', N[f'{sd}_hip'], f'{sd}_hip', p['thigh'])
                if f'{sd}_foot' in X:
                    put(f'{sd}_foot', N[f'{sd}_knee'], f'{sd}_knee', p['shin'])
    if 'chest' in X:
        N['chest'] = N['neck'] + 0.42 * (N['pelvis'] - N['neck'])
    out['joints'] = {k: v[:2] for k, v in N.items()}
    jz = dict(Z)
    jz.update({k: float(v[2]) for k, v in N.items()})
    # the head: its centre along the old neck-to-head direction, the chin neck_to_chin above the neck joint
    r = H / hu
    # (on the page: the head's depth reading is rough, and a neck pointing at us would hide the neck)
    hc_old = np.r_[np.asarray(b['head_c'], float), Z.get('head', Z.get('neck', 0.0))]
    u = hc_old[:2] - X['neck'][:2]
    u = u / max(np.linalg.norm(u), 1e-6)
    chin = hu - hair_top
    hc = np.r_[N['neck'][:2] + u * (p['neck_to_chin'] * H + chin * r), N['neck'][2] + hc_old[2] - X['neck'][2]]
    out['head_c'] = hc[:2]
    out['head_r'] = r
    if 'head' in Z:
        jz['head'] = float(hc[2])
    out['joint_z'] = jz
    if b.get('feet'):
        out['feet'] = {}
        for n, v in b['feet'].items():
            a = n[:2] + 'foot'
            sh = (N[a] - X[a]) if a in N else np.zeros(3)
            out['feet'][n] = np.asarray(v, float) + sh
    return _finish(out, H, hu, torso3, p)


def _finish(out, H, hu, torso3, p):
    # the body's volumes (ribcage, pelvis) keep the library's size against the torso; the limbs are thickened
    # to the measured forearm width (sketch.LIMB_R's forearm is 0.185 of the body radius at its middle)
    out['body_r'] = 0.2 * torso3
    ka = (p['forearm_w'] * H / 2) / (0.185 * out['body_r'])
    out['limb_k'] = {'upper_arm': 0.85 * ka, 'forearm': ka, 'thigh': 1.0, 'shin': 1.1}   # legs: shin_w is unreliable
    #                (the two legs often touch), so they keep about the library's thickness
    out['H'] = H
    out['head_units'] = hu
    fw = p['forearm_w'] * H / 2
    out['widths'] = {'upper_arm': 1.15 * fw, 'forearm': fw, 'wrist': 0.72 * fw, 'thigh': 1.6 * p['shin_w'] * H / 2,
                     'shin': p['shin_w'] * H / 2, 'neck': 0.17 * H}
    return out


def line_px(H, p=ANIME):
    """The preset's ink line width (px) for a head H px tall."""
    return p['line_w'] * H


@contextmanager
def anime_face(lower_face=LOWER_FACE, eye_w=1.07, eye_h=0.76, jaw=V_JAW):
    """sketch.head with the anime face while inside: the face below the eye line (nose, mouth, cheek, jaw and
    chin) scaled by `lower_face` toward the eyes, so the eyes sit lower in the head and the chin is short; the
    eye opening `eye_w` times wider and `eye_h` times lower (a wide almond, not the Loomis eye's near-circle);
    the cheeks and jaw narrowed by `jaw` (share of the way from the eyes to the chin, width factor) into the
    anime V chin. jaw=None keeps the person's jaw."""
    from . import sketch
    keep = {k: getattr(sketch, k) for k in ('HEAD', 'PROFILE', 'CHEEK', 'JAW', 'RAMUS', 'EYE_W', 'EYE_H')}
    e = sketch.HEAD['eye']
    f = lambda y: e + (y - e) * lower_face if y > e else y
    try:
        sketch.HEAD = {k: f(v) for k, v in keep['HEAD'].items()}
        ys, zs = keep['PROFILE']
        sketch.PROFILE = ([f(y) for y in ys], list(zs))
        c = sketch.HEAD['chin']
        k = (lambda y: float(np.interp((y - e) / (c - e), *jaw)) if y > e else jaw[1][0]) if jaw else (lambda y: 1.0)
        sketch.CHEEK = [(x * k(f(y)), f(y), z) for x, y, z in keep['CHEEK']]
        sketch.JAW = [(x * k(f(y)), f(y), z) for x, y, z in keep['JAW']]
        x, y, z = keep['RAMUS']
        sketch.RAMUS = (x * k(f(y)), f(y), z)
        # the eye: a wide almond (lashes and iris 0.75 of its width in the references; the Loomis eye is 0.87)
        sketch.EYE_W, sketch.EYE_H = keep['EYE_W'] * eye_w, keep['EYE_H'] * eye_h
        yield
    finally:
        for k, v in keep.items():
            setattr(sketch, k, v)
