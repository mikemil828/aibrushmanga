"""Pose to construction: hands and heads drawn from joints and angles instead of traced.

    python3 manga/examples/pose_construction/demo.py          # about 20 s with mediapipe, 5 s without

Writes three pictures here:
  hands.png      -- one open hand (joints marked on Michael's sheet, poses.json) bent into five new poses with
                    pose.curl, each built by sketch.hand (pencil, blue) and inked by hand.ink;
  heads.png      -- the head-angle sheet with the engine head (sketch.head) rebuilt at the angles pose.head_params
                    reads from four marked points per face (blue) and, if mediapipe is installed, from the
                    detector (green), and the same heads drawn alone in pencil;
  detected.png   -- what the hand detector finds on the six reference hands, to judge how far to trust it.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import effects, hand, pose, sketch  # noqa: E402
from manga.sheet import Sheet  # noqa: E402

REFS = os.path.join(HERE, '..', '..', 'references')
POSES = json.load(open(os.path.join(HERE, 'poses.json')))

# new hand poses from the one open palm: degrees each finger bends at (knuckle, middle joint, end joint), and pack 0..1
CURLS = [
    ('open palm', {}, 0.0),
    ('relaxed', {'index': (10, 15, 5), 'middle': (15, 20, 10), 'ring': (20, 25, 10), 'little': (25, 30, 15),
                 'thumb': (0, 10, 10)}, 0.0),
    ('pointing', {'middle': (85, 95, 50), 'ring': (85, 95, 50), 'little': (85, 95, 50), 'thumb': (20, 40, 30)}, 0.5),
    ('peace', {'ring': (85, 95, 50), 'little': (85, 95, 50), 'thumb': (25, 45, 30)}, 0.5),
    ('fist', {'index': (80, 100, 60), 'middle': (85, 100, 60), 'ring': (85, 100, 60), 'little': (85, 100, 60),
              'thumb': (30, 50, 40)}, 0.8),
]
HAND_W = 0.95      # a slim manga hand, fingers that touch when they close


def hands():
    base = np.array(POSES['open_palm']['points'], float)
    lo, hi = base.min(0), base.max(0)
    size = 340
    s = size / (hi - lo).max()
    sh = Sheet(1900, 520)
    for i, (name, c, pk) in enumerate(CURLS):
        P, z = pose.curl(base, None, c, pack=pk)
        centre = np.array([190 + 380 * i, 270])
        P = (P - (lo + hi) / 2) * s + centre
        h = sketch.hand(sh, P, depth=z * s, width=HAND_W, seed=i)
        hand.ink(sh, h, seed=i)
        effects.caption(sh, (centre[0] - 50, 470), name, box=False, bold=False)
    sh.png(os.path.join(HERE, 'hands.png'), sketch=True)


def heads():
    ref = Image.open(os.path.join(REFS, 'head-angles.png')).convert('RGB').resize((1920, 1088))
    pts = lambda n: {k: POSES[n][k] for k in ('eye_l', 'eye_r', 'nose', 'chin')}
    # this artist sets the nose higher than the engine head: read nods relative to her level front face
    level = pose.head_params(**pts('head_front'))['ratio']
    marked = [pose.head_params(**pts(n), level=level) for n in ('head_front', 'head_three_quarter', 'head_looking_up')]
    for n, p in zip(('front', 'three-quarter', 'looking up'), marked):
        print(f"marked {n:14s} turn {p['turn']:+.2f}  nod {p['nod']:+.2f}  tilt {p['tilt']:+.1f}  fit {p['fit']:.2f}")
    im = pose.overlay(ref, head=marked)
    try:
        found = []
        for b in [(34, 16, 644, 541), (656, 16, 1264, 541), (1276, 555, 1884, 1078)]:
            f = pose.detect_head(ref, b)
            if f:
                p = pose.head_params(f, level=level)
                found.append(p)
                print(f"detected       turn {p['turn']:+.2f}  nod {p['nod']:+.2f}  tilt {p['tilt']:+.1f}")
        pose.close()
        im = pose.overlay(im, head=found, colour=(0, 170, 90))
    except ImportError:
        print('mediapipe not installed: marked points only')
    im.save(os.path.join(HERE, 'heads.png'))
    # the same angles drawn alone, as the start of a new drawing
    sh = Sheet(1500, 560)
    for i, p in enumerate(marked):
        sketch.head(sh, (250 + 500 * i, 210), 130, turn=p['turn'], tilt=p['tilt'], nod=p['nod'], seed=i)
    sh.png(os.path.join(HERE, 'heads_pencil.png'), sketch=True)


def detected():
    try:
        ref = Image.open(os.path.join(REFS, 'hand-poses-colour.png')).convert('RGB').resize((1920, 1088))
        boxes = [(75, 65, 645, 514), (674, 65, 1247, 514), (1276, 65, 1845, 514), (75, 577, 645, 1024),
                 (674, 577, 1247, 1024), (1276, 577, 1845, 1024)]
        found = [pose.detect_hand(ref, b) for b in boxes]
    except ImportError:
        print('mediapipe not installed: skipping detected.png')
        return
    pose.close()
    pose.overlay(ref, hand=[f for f in found if f]).save(os.path.join(HERE, 'detected.png'))


if __name__ == '__main__':
    hands()
    heads()
    detected()
