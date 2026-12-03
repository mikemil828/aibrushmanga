"""Build the body pose library (manga/pose_library/bodies.json) from reference photos.

    python3 manga/examples/pose_library/build_bodies.py PHOTO_DIR

PHOTO_DIR holds BNN-photo.png and BNN-photo.json (DWPose) for the poses in BODIES below (prompts: project files
manga/pose-construction/krea-body-prompts.md), and BNN-marked.json where joints were fixed by hand. Needs
mediapipe.

Each body is read twice: DWPose's 18 joints from the JSON (or the hand-marked ones) and MediaPipe Pose from the
photo. The 2D joints are DWPose's: on the poses where the two disagree most (lying, legs folded, hands on a box)
DWPose had left and right the right way round. A limb joint DWPose missed (hidden behind the body) is taken
from MediaPipe ('from_mediapipe'). MediaPipe gives the depth, which DWPose has none of; where it
reads an arm or a leg with left and right swapped, its depths are swapped back first. 'agree' is the median
distance between the two readers in torso lengths; every photo agrees within 0.06 except the hand-built B50.
'by_hand' says which joints were marked by hand. 'feet' holds MediaPipe's heels and toes ([x, y, depth]), except
for B50, whose joints were re-projected. Each foot is read against MediaPipe's own ankle and hung from DWPose's
(the two ankles can sit apart, most in the lying poses), and kept no longer than a foot. '_lengths' holds the front view's segment lengths, which body_pose uses
to lift each pose into 3D.

Units: the pelvis (hip midpoint) is at (0, 0), y points down the page, and 100 units is the true
neck-to-pelvis length. Each photo's scale comes from the four bones MediaPipe sees flattest, against bone lengths
settled over all 52 photos, so a bent or foreshortened pose keeps the same body size. Poses are stored as photographed: side views face the left of the
frame and turns go toward the viewer's right; body_pose(mirror=True) flips them.

Head: the head ball (centre and radius, as sketch.head takes them) and its angles come from DWPose's face
points through head_params(), with B01 as the level face. Back views have no head angles. Where head_params stops at
turn 0.9 (a profile, not lying down) the turn is made 1 and the lean it read is turned back into a nod (in a
profile a nod shows on the page as a lean). Four heads are set by eye ('head_by_eye'): three profiles head_params
did not reach and the two hand-built heads (B47, B50). Where the head ball's size reads more than 15-25% off the
median (profiles, foreshortening) the median radius is used; the hand-built B50 head takes its size from the
ears.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import pose  # noqa: E402

OUT = os.path.join(HERE, '..', '..', 'pose_library', 'bodies.json')

# number: (name, what the photo shows, head angles set by eye or None for a back view, 'auto' to read them)
BODIES = {
    1: ('stand_front', 'standing relaxed, facing us, arms at the sides', 'auto'),
    2: ('stand_three_quarter', 'standing relaxed, body turned halfway (three-quarter view)', 'auto'),
    3: ('stand_side', 'standing relaxed, full profile facing left', {'turn': -1.0, 'nod': 0.0, 'tilt': 0.0}),
    4: ('back_three_quarter', 'standing relaxed, seen from behind in a back three-quarter view', None),
    5: ('stand_back', 'standing relaxed, back to us', None),
    6: ('stand_contrapposto', 'weight on one leg, other knee bent, hips tilted, facing us', 'auto'),
    7: ('arms_crossed', 'arms crossed over the chest, facing us', 'auto'),
    8: ('hands_on_hips', 'both hands on the hips, elbows out, facing us', 'auto'),
    9: ('hands_in_pockets', 'hands in the pockets of an open jacket, slouching a little', 'auto'),
    10: ('stretch_up', 'stretching, both arms straight up, fingers interlaced', 'auto'),
    11: ('wave', 'waving with the right hand beside the head, facing us', 'auto'),
    12: ('point', 'pointing ahead and up with the right arm, facing us', 'auto'),
    13: ('lean_wall', 'leaning back against a wall, ankles crossed, facing us', 'auto'),
    14: ('walk_front', 'walking toward us, mid-step', 'auto'),
    15: ('walk_side', 'walking, side view facing left, mid-stride', {'turn': -1.0, 'nod': 0.0, 'tilt': 0.0}),
    16: ('run_side', 'running, side view facing left, both feet off the ground', 'auto'),
    17: ('run_front', 'running toward us, one knee raised', 'auto'),
    18: ('jump', 'jumping straight up, knees bent, arms thrown up', 'auto'),
    19: ('land_crouch', 'landing in a deep crouch, one hand on the floor', 'auto'),
    20: ('sit_chair_front', 'sitting upright on a chair, hands on the knees, facing us', 'auto'),
    21: ('sit_chair_lean', 'sitting on a chair, side view facing left, leaning forward, elbows on the knees',
         {'turn': -1.0, 'nod': 0.3, 'tilt': 0.0}),
    22: ('sit_cross_legged', 'sitting cross-legged on the floor, facing us', 'auto'),
    23: ('sit_hug_knees', 'sitting on the floor hugging the knees, side view facing left',
         {'turn': -1.0, 'nod': 0.0, 'tilt': 0.0}),
    24: ('seiza', 'kneeling and sitting back on the heels, three-quarter view', 'auto'),
    25: ('sit_lean_back', 'sitting on the floor leaning back on both hands, legs out in front', 'auto'),
    26: ('sit_side_legs', 'sitting with both legs folded to one side, propped on one hand', 'auto'),
    27: ('kneel_one_knee', 'kneeling on one knee, hand on the raised knee, three-quarter view', 'auto'),
    28: ('squat', 'squatting low on the heels, arms on the knees, facing us', 'auto'),
    29: ('peek_wall', 'crouching and peeking around a wall, side view', 'auto'),
    30: ('lie_back', 'lying on her back, one knee up, side view', 'auto'),
    31: ('lie_side', 'lying on her side, head propped on one hand, facing us', 'auto'),
    32: ('lie_front_reading', 'lying on her front reading, propped on the elbows, feet up', 'auto'),
    33: ('fight_stance', 'fighting stance, fists up, one foot forward, three-quarter view', 'auto'),
    34: ('punch', 'straight punch with the right fist toward the left, side view', 'auto'),
    35: ('high_kick', 'high side kick toward the left at head height, side view', 'auto'),
    36: ('sword_ready', 'wooden sword held in both hands in a ready stance, three-quarter view', 'auto'),
    37: ('sword_overhead', 'wooden sword raised high in both hands, about to strike, side view', 'auto'),
    38: ('throw', 'throwing a ball overhand, throwing arm back, side view', 'auto'),
    39: ('reach_up', 'reaching up on tiptoe with one arm, side view', 'auto'),
    40: ('pick_up', 'bending down to pick something up, one hand reaching down', 'auto'),
    41: ('carry_box', 'carrying a box in both arms, walking, three-quarter view', 'auto'),
    42: ('push_wall', 'pushing hard against a wall with both hands, side view', 'auto'),
    43: ('dejected', 'slumped shoulders, head down, arms hanging, facing us', 'auto'),
    44: ('shy', 'hands clasped in front, knees in, head tilted, facing us', 'auto'),
    45: ('surprised', 'stepping back in surprise, hands up in front of the chest', 'auto'),
    46: ('cheer', 'cheering with a fist raised high and one knee lifted, facing us', 'auto'),
    47: ('look_back', 'back to us, looking back over her right shoulder (head marked by hand)',
         {'turn': 0.7, 'nod': 0.0, 'tilt': 0.0}),
    48: ('cold', 'arms wrapped around herself, shoulders raised, facing us', 'auto'),
    49: ('from_above', 'seen from high above, looking up at us', 'auto'),
    50: ('from_below', 'fists on the hips, seen from a camera near the floor (joints re-projected by hand)',
         {'turn': 0.0, 'nod': -1.3, 'tilt': 0.0}),
    51: ('reach_to_viewer', 'reaching one hand toward us, arm foreshortened, leaning forward', 'auto'),
    52: ('sit_from_above', 'sitting on the floor, seen from directly above', 'auto'),
    53: ('wave_three_quarter', 'three-quarter view waving: right hand raised beside her face, elbow out to the side '
         'at shoulder height, the other arm out a little (a generated anime figure, examples/proportions)', 'auto'),
}
I = {k: i for i, k in enumerate(pose.BODY)}
MAIN = list(range(14))
LYING = (30, 31, 32)
CALIBRATE = (1, 2, 3, 4, 5, 43)       # relaxed standing, arms hanging: every bone side-on
FOOT = {'heel': 14.0, 'toe': 38.0}     # the most a heel and a toe reach from the ankle, library units
ARM = {'l': [I['l_shoulder'], I['l_elbow'], I['l_wrist']], 'r': [I['r_shoulder'], I['r_elbow'], I['r_wrist']]}
LEG = {'l': [I['l_hip'], I['l_knee'], I['l_ankle']], 'r': [I['r_hip'], I['r_knee'], I['r_ankle']]}
SEGMENTS = [('neck', 'pelvis')] + [(f'{s}_{a}', f'{s}_{b}') for s in 'lr' for a, b in
                                   (('shoulder', 'elbow'), ('elbow', 'wrist'), ('hip', 'knee'), ('knee', 'ankle'))]


def seg_len(P, a, b):
    get = lambda k: (P[I['l_hip']] + P[I['r_hip']]) / 2 if k == 'pelvis' else P[I[k]]
    return float(np.linalg.norm(get(a) - get(b)))


def mp_matched(dw, mp):
    """MediaPipe's points and depth in DWPose's left/right: an arm or leg pair MediaPipe read the other way round
    is swapped back."""
    W, Q = mp['world'].copy(), mp['points'].copy()
    for grp in (ARM, LEG):
        a, b = grp['l'], grp['r']
        d = lambda x, y: np.nanmean(np.linalg.norm(dw[x] - mp['points'][y], axis=1))
        if d(a, b) + d(b, a) < d(a, a) + d(b, b):
            W[a], W[b] = mp['world'][b], mp['world'][a]
            Q[a], Q[b] = mp['points'][b], mp['points'][a]
    return Q, W


def world_len(W, a, b):
    get = lambda k: (W[I['l_hip']] + W[I['r_hip']]) / 2 if k == 'pelvis' else W[I[k]]
    v = get(b) - get(a)
    return float(np.linalg.norm(v)), abs(float(v[2])) / max(float(np.linalg.norm(v)), 1e-6)


def main(src):
    reads = {}
    for k in sorted(BODIES):
        marked = os.path.join(src, f'B{k:02d}-marked.json')
        js = marked if os.path.exists(marked) else os.path.join(src, f'B{k:02d}-photo.json')
        J = json.load(open(js))
        J = J[0] if isinstance(J, list) else J
        op = pose.from_openpose(J)
        mp = pose.detect_body(os.path.join(src, f'B{k:02d}-photo.png'))
        reads[k] = (op, mp, J.get('hand_marked'))
    P1 = reads[1][0]['body']
    # DWPose joints, with hidden limb joints filled from MediaPipe, and MediaPipe's 3D in DWPose's left/right
    fill = {}
    for k, (op, mp, marked) in reads.items():
        P, from_mp, Wm = op['body'].copy(), [], None
        if mp:
            Qm, Wm = mp_matched(P, mp)
            for i in MAIN:                       # a limb joint DWPose missed (hidden): take MediaPipe's guess
                if np.isnan(P[i]).any():
                    P[i] = Qm[i]
                    from_mp.append(pose.BODY[i])
        fill[k] = (P, from_mp, Wm)
    # Bone lengths and each photo's scale, together. Start from MediaPipe's 3D lengths; a photo's scale is the
    # median of its four flattest bones (by MediaPipe's 3D) against those lengths; a bone's length is then its
    # median over the relaxed standing photos (CALIBRATE), where the arms hang and the legs stand straight, side-on
    # to the camera from every side. Three rounds settle it, in DWPose's own idea of where a joint is (its ankle
    # sits lower than MediaPipe's, for one).
    std = {sg: float(np.median([world_len(W, *sg)[0] for P, _, W in fill.values() if W is not None]))
           for sg in SEGMENTS}
    flats = {k: [sg for _, sg in sorted((world_len(W, *sg)[1], sg) for sg in SEGMENTS
                                        if not np.isnan(seg_len(P, *sg)))][:4] for k, (P, _, W) in fill.items()}
    for _ in range(3):
        scale = {k: float(np.median([seg_len(P, *sg) / std[sg] for sg in flats[k]])) for k, (P, _, W) in fill.items()}
        std = {sg: float(np.nanmedian([seg_len(fill[k][0], *sg) / scale[k] for k in CALIBRATE])) for sg in SEGMENTS}
    h1 = pose.head_params(reads[1][0]['face'])
    level = h1['ratio']
    ears = np.linalg.norm(P1[I['l_ear']] - P1[I['r_ear']]) / h1['r']     # ear-to-ear span in head radii
    lib, head_rs = {}, []
    for k, (name, what, head_eye) in BODIES.items():
        op, mp, marked = reads[k]
        P, from_mp, Wm = fill[k]
        if mp:
            Qm = mp_matched(P, mp)[0]
        torso = seg_len(P, 'neck', 'pelvis')
        u = 100.0 / (scale[k] * std[('neck', 'pelvis')])     # library units per px (100 = the true torso)
        # MediaPipe's metres -> px, from the same flattest bones
        px_m = float(np.median([seg_len(P, *sg) / world_len(Wm, *sg)[0] for sg in flats[k]])) if mp else 0.0
        pelvis = (P[I['l_hip']] + P[I['r_hip']]) / 2
        Q = (P - pelvis) * u
        z = Wm[:, 2] * px_m * u if mp else np.zeros(18)
        agree = float(np.nanmedian(np.linalg.norm(op['body'][MAIN] - mp['points'][MAIN], axis=1)) / torso) if mp else None
        # head ball and angles
        head, by_eye = None, False
        hp = pose.head_params(op['face'], level=level) if op['face'] else None
        if hp:
            hc, hr = (np.asarray(hp['c']) - pelvis) * u, hp['r'] * u
            head = {key: float(hp[key]) for key in ('turn', 'nod', 'tilt')}
            if hp['past_limit'] and abs(head['turn']) > 0.89 and k not in LYING:
                # a profile: head_params stops at turn 0.9 and reads the nod as a lean; turn the lean back into nod
                sg = float(np.sign(head['turn']))
                head = {'turn': sg, 'nod': float(np.clip(sg * head['tilt'] / 30, -2, 2)), 'tilt': 0.0}
            head = {key: round(v, 2 if key != 'tilt' else 1) for key, v in head.items()}
        else:
            pts = P[[I['nose'], I['l_ear'], I['r_ear'], I['l_eye'], I['r_eye']]]
            hc, hr = (np.nanmean(pts, 0) - pelvis) * u, None
            if marked and not np.isnan(P[[I['l_ear'], I['r_ear']]]).any():     # a hand-built head: size from the ears
                hr = float(np.linalg.norm(P[I['l_ear']] - P[I['r_ear']]) / ears * u)
        if isinstance(head_eye, dict):
            head, by_eye = dict(head_eye), True
        elif head_eye is None:
            head = None
        lib[name] = {'n': k, 'what': what, 'agree': None if agree is None else round(agree, 3),
                     'by_hand': marked, 'from_mediapipe': from_mp, 'points': np.round(Q, 1).tolist(), 'depth': np.round(z, 1).tolist(),
                     'head_c': np.round(hc, 1).tolist(), 'head_r': None if hr is None else round(float(hr), 1),
                     'head': head, 'head_by_eye': by_eye}
        feet = None
        if mp and not (marked and 'projected' in marked):
            legs_swapped = not np.allclose(Qm[LEG['l']], mp['points'][LEG['l']])
            feet = {}
            for nm in ('l_heel', 'r_heel', 'l_toe', 'r_toe'):
                src = ('r' if nm[0] == 'l' else 'l') + nm[1:] if legs_swapped else nm
                # the foot hangs from MediaPipe's own ankle; move it onto DWPose's ankle, and keep it no longer
                # than a foot (FOOT, in library units, from the ankle)
                ma = I[src[:2] + 'ankle']
                off = np.r_[(mp['feet'][src] - mp['points'][ma]) * u,
                            (mp['world_feet'][src][2] - mp['world'][ma][2]) * px_m * u]
                cap = FOOT[nm[2:]]
                off *= min(1.0, cap / max(np.linalg.norm(off), 1e-6))
                ank = I[nm[:2] + 'ankle']
                feet[nm] = np.round(np.r_[Q[ank] + off[:2], z[ank] + off[2]], 1).tolist()
        lib[name]['feet'] = feet
        if hr is not None and hp and not hp['past_limit']:
            head_rs.append(hr)
    r_med = float(np.median(head_rs))
    for e in lib.values():
        if e['by_hand'] and e['head_r']:
            continue
        if e['head_r'] is None or not (0.85 * r_med < e['head_r'] < 1.25 * r_med):
            e['head_r'] = round(r_med, 1)
    for name, e in lib.items():
        h = e['head']
        print(f"B{e['n']:02d} {name:24s} agree {e['agree']:.3f} head_r {e['head_r']:5.1f} "
              + ('no head angles' if h is None else f"turn {h['turn']:5.2f} nod {h['nod']:5.2f} tilt {h['tilt']:6.1f}")
              + (' (by eye)' if e['head_by_eye'] else '') + (' by hand' if e['by_hand'] else ''))
    # true bone lengths in library units, for lifting every pose to 3D
    tl = 100.0 / std[('neck', 'pelvis')]
    pair = lambda a, b: float(np.nanmedian([np.linalg.norm(fill[k][0][I[a]] - fill[k][0][I[b]]) / 2 / scale[k]
                                            for k in (1, 6, 43)]) * tl)     # front views: the full width
    mean = lambda *sg: float(np.mean([std[g] for g in sg]) * tl)
    lengths = {'torso': 100.0, 'shoulders': pair('l_shoulder', 'r_shoulder'), 'hips': pair('l_hip', 'r_hip'),
               'upper_arm': mean(('l_shoulder', 'l_elbow'), ('r_shoulder', 'r_elbow')),
               'forearm': mean(('l_elbow', 'l_wrist'), ('r_elbow', 'r_wrist')),
               'thigh': mean(('l_hip', 'l_knee'), ('r_hip', 'r_knee')),
               'shin': mean(('l_knee', 'l_ankle'), ('r_knee', 'r_ankle'))}
    out = {'_note': __doc__.strip().split('\n\n')[2].replace('\n', ' ') + ' Read with manga.pose.body_pose(name); '
           'draw with sketch.figure(sh, b["joints"], b["head_r"]) and sketch.head(sh, b["head_c"], b["head_r"], '
           '**b["head"]).', '_head_r': round(r_med, 1),
           '_lengths': {key: round(v, 1) for key, v in lengths.items()}}
    out.update(lib)
    pose.close()
    with open(OUT, 'w') as fh:
        fh.write('{\n' + ',\n'.join(f' {json.dumps(k)}: {json.dumps(v)}' for k, v in out.items()) + '\n}\n')
    print('wrote', os.path.normpath(OUT))


if __name__ == '__main__':
    main(sys.argv[1])
