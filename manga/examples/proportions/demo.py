"""Library proportions vs the measured anime preset, same pose and torso, pencil construction side by side.

    python3 demo.py   -> proportions.png
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from manga import pose, proportions as pr, sketch   # noqa: E402
from manga.sheet import Sheet   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1500, 1300
sh = Sheet(W, H, px_per_mm=8.0, seed=3)
for k, (name, x) in enumerate((('stand_front', 220), ('stand_front', 560), ('wave', 950), ('wave', 1290))):
    b = pose.body_pose(name, at=(x, 600), torso=260)
    anime = k % 2 == 1
    if anime:
        b = pr.fit_body(b)
        with pr.anime_face():
            sketch.body(sh, b, seed=k)
        hh = b['H']
    else:
        sketch.body(sh, b, seed=k)
        hh = b['head_r'] * (1.12 + 1.52)
    top = b['head_c'][1] - (pr.HAIR_TOP if anime else 1.12) * b['head_r']
    for i in range(9):                       # head-height ticks from the crown
        y = top + i * hh
        sh.stroke([(x - 160, y), (x - 130, y)], pen='maru', pressure=0.5)
    sh.caption(f"{name} - {'anime preset' if anime else 'library'}", (x - 150, 40), size_mm=4) \
        if hasattr(sh, 'caption') else None
sh.png(os.path.join(HERE, 'proportions.png'), sketch='with')
print('ok')
