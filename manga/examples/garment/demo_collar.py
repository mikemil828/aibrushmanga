"""The sailor collar template (manga.garment.sailor_collar) at five turns, on a plain bust.

    python3 manga/examples/garment/demo_collar.py [out.png]
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from manga import Sheet, garment, effects, contour  # noqa: E402

CELL, BR = 340, 80.0


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'collar-turns.png'
    turns = (-0.45, -0.2, 0.0, 0.2, 0.45)
    W, H = CELL * len(turns), int(CELL * 1.3)
    sh = Sheet(W, H, px_per_mm=8.0, seed=3)

    def mask(poly):
        im = Image.new('L', (W, H), 0)
        ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in poly], fill=255)
        return np.asarray(im) > 127

    for k, t in enumerate(turns):
        cx = (k + 0.5) * CELL
        neck = np.array([cx + 0.25 * BR * t, 0.4 * CELL])
        # the shoulders: the near one further out, the far one in, as the body turns
        sL = neck + np.array([-(1.2 + 0.4 * t) * BR, 0.55 * BR])
        sR = neck + np.array([(1.2 - 0.4 * t) * BR, 0.55 * BR])
        torso = [tuple(sL + [-0.2 * BR, -0.1 * BR]), tuple(sR + [0.2 * BR, -0.1 * BR]),
                 tuple(sR + [0.05 * BR, 3.2 * BR]), tuple(sL + [-0.05 * BR, 3.2 * BR])]
        tm = mask(torso)
        sh.fill(tm, mode='white')
        contour.ink(sh, tm, width=2.2, seed=k)
        neck_m = mask([tuple(neck + [-0.3 * BR, -1.2 * BR]), tuple(neck + [0.3 * BR, -1.2 * BR]),
                       tuple(neck + [0.3 * BR + 0.25 * BR * t, 0.25 * BR]), tuple(neck + [-0.3 * BR + 0.25 * BR * t, 0.25 * BR])])
        SC = garment.sailor_collar(sL, sR, neck, BR, turn=t)
        col = np.zeros((H, W), bool)
        for poly in SC['collar']:
            col |= mask(poly)
        col &= ~neck_m | (np.mgrid[0:H, 0:W][0] > neck[1] + 0.3 * BR)
        sh.fill(col)
        for ln in SC['stripes']:
            effects.ink_visible(sh, ln, col, pen='g_pen', mode='white', pressure=0.15, min_len=4, taper=(0.4, 0.4))
        sc = mask(SC['knot'])
        for poly in SC['tails']:
            sc |= mask(poly)
        sh.fill(sc)
        for ln in SC['folds']:
            effects.ink_visible(sh, ln, sc, pen='g_pen', mode='white', pressure=0.2, min_len=4, taper=(1.0, 1.0))
        sh.fill(neck_m & (np.mgrid[0:H, 0:W][0] > neck[1] - 0.9 * BR), mode='white')
        effects.caption(sh, (cx - 0.4 * CELL, H - 30), f'turn {t:+.2f}', size_mm=2.2, box=False)
    sh.png(out)
    print(out)


if __name__ == '__main__':
    main()
