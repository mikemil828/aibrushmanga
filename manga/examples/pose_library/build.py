"""Build the hand pose library (manga/pose_library/hands.json) from reference photos.

    python3 manga/examples/pose_library/build.py PHOTO_DIR

PHOTO_DIR holds NN-photo_00001_.png (and, when DWPose ran, NN-photo_00002.json) for the poses in POSES below,
as the Krea2_Pose_DWPose ComfyUI workflow writes them (prompts: project files
manga/pose-construction/krea-hand-prompts.md). Needs mediapipe.

Each pose keeps MediaPipe's joints and depth (DWPose gives no depth, and depth decides which finger covers which).
DWPose, read from the same photo, is the check: 'agree' is the mean distance between the two in palm lengths,
and a pose where they disagree (over 0.3) or DWPose found too few points (under 15) is left out: its joints need
marking by hand. That drops 12 (index_bent, a close-up DWPose cannot read) and 13 (point_at_viewer, where the
foreshortened fingers fool both). Every hand is made a
right hand (left hands are mirrored), the wrist is put at (0, 0) and the palm (wrist to middle knuckle) is
scaled to 100 units; the picture's orientation is kept, so a hanging hand still points down.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import pose  # noqa: E402

OUT = os.path.join(HERE, '..', '..', 'pose_library', 'hands.json')

# number in the prompt list: (name, what the photo shows)
POSES = {
    1: ('relaxed_palm', 'relaxed, palm facing the viewer, fingers slightly curved and apart'),
    2: ('relaxed_back', 'relaxed, back of the hand facing the viewer, fingers slightly curved'),
    3: ('relaxed_thumb_side', 'relaxed, seen from the thumb side, fingers gently curled'),
    4: ('relaxed_little_side', 'relaxed, seen from the little-finger side, fingers gently curled'),
    5: ('relaxed_from_below', 'relaxed, seen from below, palm and fingertips toward the viewer'),
    6: ('hanging', 'hanging down at rest, seen from the front, fingers loose'),
    7: ('fist_knuckles', 'tight fist, knuckles toward the viewer'),
    8: ('fist_palm', 'fist, palm side toward the viewer, thumb across the fingers'),
    9: ('fist_thumb_side', 'fist seen from the thumb side'),
    10: ('half_closed', 'loosely closed, fingers half curled, palm toward the viewer'),
    11: ('grip_cylinder', 'gripping a cylinder (a cup handle), seen from the side'),
    12: ('index_bent', 'index finger bent at both joints, seen from the side (close-up)'),
    13: ('point_at_viewer', 'pointing straight at the viewer, strong foreshortening'),
    14: ('point_side', 'pointing to the side, other fingers curled, seen from the side'),
    15: ('peace', 'peace sign, back of the hand toward the viewer'),
    16: ('thumbs_up', 'thumbs up, seen from the side'),
    17: ('ok', 'OK sign, thumb and index finger touching in a circle'),
    18: ('wave', 'waving, palm toward the viewer, fingers spread'),
    19: ('reach', 'reaching toward the viewer, fingers spread and slightly curled, foreshortened'),
    20: ('pencil', 'holding a pencil while writing, seen from above'),
    21: ('phone', 'holding a smartphone, thumb on the screen'),
    22: ('cup', 'holding a cup by its handle'),
    23: ('flat_on_table', 'resting flat on a table, back of the hand up, seen from above at an angle'),
    24: ('chin_rest', 'chin resting on the back of the fingers, seen from the side'),
    25: ('sword_grip', 'holding a sword hilt in a firm grip, seen from the side'),
    26: ('coin_pinch', 'pinching a small coin between thumb and index finger'),
}


def main(src):
    lib = {'_note': __doc__.strip().split('\n\n')[0] + ' Joint order: 0 wrist; thumb 1-4; index 5-8; middle '
           '9-12; ring 13-16; little 17-20. Units: palm length (wrist to middle knuckle) = 100; depth smaller '
           '= nearer. Read with manga.pose.hand_pose(name).'}
    for k, (name, what) in POSES.items():
        img = os.path.join(src, f'{k:02d}-photo_00001_.png')
        im = Image.open(img).convert('RGB')
        mp = pose.detect_hand(im)
        if mp is None:
            print(f'{k:02d} {name}: no hand found, skipped')
            continue
        P, z = mp['points'], mp['depth']
        agree, n_dw = None, 0
        js = os.path.join(src, f'{k:02d}-photo_00002.json')
        if os.path.exists(js):
            op = pose.from_openpose(js)
            cands = [op[n] for n in ('hand_r', 'hand_l') if op[n] is not None]
            if cands:
                dw = max(cands, key=lambda c: (~np.isnan(c).any(1)).sum())
                ok = ~np.isnan(dw).any(1)
                n_dw = int(ok.sum())
                agree = float(np.linalg.norm(dw[ok] - P[ok], axis=1).mean() / np.hypot(*(P[9] - P[0])))
        # the Tasks hand landmarker labels the person's own hand (checked on 01, a left palm, and 02, a right back)
        right = mp['side'] == 'Right'
        Q = P - P[0]
        if not right:
            Q[:, 0] = -Q[:, 0]
        s = 100.0 / np.hypot(*Q[9])
        if agree is None or agree > 0.3 or n_dw < 15:
            print(f'{k:02d} {name}: detectors disagree (agree {agree}, DWPose points {n_dw}), left out')
            continue
        lib[name] = {'n': k, 'what': what, 'points': np.round(Q * s, 1).tolist(),
                     'depth': np.round((z - z[0]) * s, 1).tolist(), 'mirrored': not right,
                     'score': round(mp['score'], 2), 'agree': round(agree, 2)}
        print(f"{k:02d} {name:20s} {'left->right' if not right else 'right      '} score {mp['score']:.2f} "
              f"dwpose pts {n_dw:2d} agree {agree if agree is None else round(agree, 2)}"
              )
    pose.close()
    with open(OUT, 'w') as fh:
        fh.write('{\n' + ',\n'.join(f' {json.dumps(k)}: {json.dumps(v)}' for k, v in lib.items()) + '\n}\n')
    print('wrote', os.path.normpath(OUT))


if __name__ == '__main__':
    main(sys.argv[1])
