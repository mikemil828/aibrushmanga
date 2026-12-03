"""Pose thumbnails for the smiling girl: three readings of the wave pose, pencil only."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import pose, sketch, hand, effects   # noqa
from manga.sheet import Sheet                   # noqa

VARIANTS = [('A facing, level', dict(turn=0.0, nod=0.1, tilt=0.0), False),
            ('B turned right, leaning to the hand', dict(turn=0.3, nod=0.1, tilt=-10.0), False),
            ('C mirrored, turned left, leaning to the hand', dict(turn=-0.3, nod=0.1, tilt=10.0), True)]
sh = Sheet(1500, 900)
for i, (lab, hd, mir) in enumerate(VARIANTS):
    cx = 250 + 500 * i
    b = pose.body_pose('wave', at=(cx, 560), torso=110, mirror=mir)
    b['head'] = hd
    b['head_r'] *= 1.12
    sketch.body(sh, b, seed=i)
    # the waving hand on the raised wrist
    side = 'l' if mir else 'r'
    w, e = np.array(b['joints'][f'{side}_hand']), np.array(b['joints'][f'{side}_elbow'])
    ang = np.degrees(np.arctan2(*(w - e)[::-1])) + 90
    hp = pose.hand_pose('wave', centre=w + (w - e) / np.linalg.norm(w - e) * 22, size=55, angle=ang, mirror=mir)
    sketch.hand(sh, hp['points'], depth=hp['depth'], width=0.85, seed=i)
    effects.caption(sh, (cx - 220, 860), lab, size_mm=2.6, box=False, bold=False)
sh.png(os.path.join(HERE, 'thumbnails.png'), sketch=True)
