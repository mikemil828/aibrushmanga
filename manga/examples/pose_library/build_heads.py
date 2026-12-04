"""Build the head pose library (manga/pose_library/heads.json) from reference photos.

    python3 manga/examples/pose_library/build_heads.py PHOTO_DIR

PHOTO_DIR holds HNN-photo.png and, where DWPose ran, HNN-photo.json for the angles in HEADS below (prompts:
project files manga/pose-construction/krea-head-prompts.md). Needs mediapipe.

Each head is read by both readers: DWPose's face points from the JSON and MediaPipe's from the photo, each
through head_params() with its own level taken from H01 (the front face). Where both read the angle, the value is
their mean. The reader can't measure every angle, so some values are set by eye from the photo and
'by_eye' names those. That covers a profile, where turn stops at 0.9 and a strong nod shows up as tilt. Nod is in
units of 30 degrees, up to 2 (60 degrees), as sketch.head takes it. Every head turns toward the viewer's right, as sketch.head's turn does.
A photo turned the other way is mirrored, which flips the sign of its tilt too. 'points' keeps the four points
the angle was read from (eye centres as seen, nose tip, chin), with the eye midpoint at (0, 0) and the eye-to-chin
length 100.

Three photos are left out. H06 came out as a full profile, the same as H07. H23 (back three-quarter) and H24 (back
of the head) are turned past profile, and sketch.head can't turn that far.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import pose  # noqa: E402

OUT = os.path.join(HERE, '..', '..', 'pose_library', 'heads.json')

# number: (name, what the photo shows, values set by eye {'turn'|'nod'|'tilt': value} before any mirroring)
HEADS = {
    1: ('front', 'facing us, head level', {}),
    2: ('turn_slight', 'turned a little (about 20 degrees), head level', {}),
    3: ('turn_third', 'turned about 35 degrees, head level', {}),
    4: ('three_quarter', 'three-quarter view (about 45 degrees), head level', {}),
    5: ('turn_far', 'turned about 50 degrees, far eye partly hidden', {}),
    7: ('profile', 'full profile, head level', {'turn': -1.0, 'nod': 0.0, 'tilt': 0.0}),
    8: ('down_slight', 'facing us, chin lowered a little', {}),
    9: ('down', 'facing us, looking down', {}),
    10: ('down_more', 'facing us, looking down further, top of the head showing', {}),
    11: ('three_quarter_down', 'turned about 25 degrees and looking down', {}),
    12: ('three_quarter_bowed', 'turned almost to profile, head bowed steeply', {'turn': 0.85, 'nod': 1.5, 'tilt': 0.0}),
    13: ('up_slight', 'facing us, chin raised a little', {}),
    14: ('up', 'facing us, looking up', {}),
    15: ('up_steep', 'facing us, head tipped far back, underside of the jaw showing', {}),
    16: ('three_quarter_up', 'turned about 55 degrees and looking up', {}),
    17: ('profile_up', 'full profile, head tipped back', {'turn': -1.0, 'nod': -1.5, 'tilt': 0.0}),
    18: ('tilt', 'facing us, head leaning (clockwise on the page)', {}),
    19: ('turn_tilt', 'turned about 35 degrees, head leaning toward the turn', {}),
    20: ('three_quarter_tilt', 'turned about 40 degrees, head leaning away from the turn', {}),
    21: ('from_above', 'seen from high above: reads as looking down, the parting showing', {}),
    22: ('from_below', 'seen from below: reads as looking up, underside of the jaw showing', {}),
}
KEYS = ('turn', 'nod', 'tilt')


def four(face):
    idx = pose.FACE_IDX[face['scheme']]
    P = np.asarray(face['points'], float)
    return [P[idx[k]].mean(0) for k in ('eye_l', 'eye_r', 'nose', 'chin')]


def main(src):
    lib = {'_note': __doc__.strip().split('\n\n')[1].replace('\n', ' ') + ' Read with manga.pose.head_pose(name); '
           'draw with sketch.head(sh, c, r, **head_pose(name)["head"]).'}
    levels, reads = {}, {}
    for k in sorted(HEADS):
        js, img = os.path.join(src, f'H{k:02d}-photo.json'), os.path.join(src, f'H{k:02d}-photo.png')
        faces = {'dw': pose.from_openpose(js)['face'] if os.path.exists(js) else None, 'mp': pose.detect_head(img)}
        r = {}
        for nm, f in faces.items():
            if not f:
                continue
            if k == 1:
                levels[nm] = pose.head_params(f)['ratio']
            r[nm] = (pose.head_params(f, level=levels[nm]), four(f))
        reads[k] = r
    for k, (name, what, eye) in HEADS.items():
        r = reads[k]
        ok = {nm: v for nm, v in r.items() if not v[0]['past_limit']} or r
        val = {key: float(np.mean([v[0][key] for v in ok.values()])) for key in KEYS}
        val.update(eye)
        mirror = val['turn'] < -0.1
        if mirror:
            val['turn'], val['tilt'] = -val['turn'], -val['tilt']
        nm = 'dw' if 'dw' in r else 'mp'
        el, er, no, ch = r[nm][1]
        mid = (el + er) / 2
        s = 100.0 / np.linalg.norm(ch - mid)
        pts = {'eye_l': el, 'eye_r': er, 'nose': no, 'chin': ch}
        pts = {key: (p - mid) * s for key, p in pts.items()}
        if mirror:
            pts = {'eye_l': pts['eye_r'], 'eye_r': pts['eye_l'], 'nose': pts['nose'], 'chin': pts['chin']}
            pts = {key: p * [-1, 1] for key, p in pts.items()}
        lib[name] = {'n': k, 'what': what, 'turn': round(val['turn'], 2), 'nod': round(val['nod'], 2),
                     'tilt': round(val['tilt'], 1), 'by_eye': sorted(eye), 'mirrored': bool(mirror),
                     'readers': {n: [round(v[0][key], 2) for key in KEYS] for n, v in r.items()},
                     'points': {key: np.round(p, 1).tolist() for key, p in pts.items()}}
        print(f"H{k:02d} {name:20s} turn {val['turn']:5.2f} nod {val['nod']:5.2f} tilt {val['tilt']:6.1f}"
              f"{' mirrored' if mirror else ''}{' by eye: ' + ','.join(sorted(eye)) if eye else ''}")
    lib['_levels'] = {n: round(v, 4) for n, v in levels.items()}
    pose.close()
    with open(OUT, 'w') as fh:
        fh.write('{\n' + ',\n'.join(f' {json.dumps(k)}: {json.dumps(v)}' for k, v in lib.items()) + '\n}\n')
    print('wrote', os.path.normpath(OUT))


if __name__ == '__main__':
    main(sys.argv[1])
