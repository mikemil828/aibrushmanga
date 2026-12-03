"""Hair kit demo: the hairstyle presets on heads at several angles, drawn without a reference.

    python3 manga/examples/hairkit/demo.py [out.png]

Each cell: back hair, the face (paper, a thin jaw line, simple eyes), then the fringe and front locks.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from manga import Sheet, sketch, hairkit, proportions as pr
from manga.sheet import _poly_mask  # noqa: E402

CELL = 520
CELLS = [('long', 0.0, 0.0), ('long', 0.45, 0.0), ('long', -0.75, 0.3), ('bob', 0.0, 0.0), ('bob', 0.5, 0.2),
         ('short', 0.0, 0.0), ('short', -0.45, -0.3), ('short', 0.85, 0.0)]


def disc(c, r, n=64):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(c[0] + r * np.cos(t), c[1] + r * np.sin(t)) for t in a]


def face_and_features(sh, h):
    W, H, k = sh.W, sh.H, sh.k
    # the face: the jaw outline closed over the forehead to the hairline (the back of the cranium is hair)
    from scipy.spatial import ConvexHull
    pts = np.array(list(h['jaw']) + list(h['hairline']), float)
    hull = pts[ConvexHull(pts).vertices]
    skin = _poly_mask(hull, W, H, k) > 0.5
    c, r = h['cranium']
    # neck
    nx = 0.32 * r
    neck = [(c[0] - nx, c[1] + 0.9 * r), (c[0] + nx, c[1] + 0.9 * r), (c[0] + nx * 1.1, c[1] + 2.4 * r),
            (c[0] - nx * 1.1, c[1] + 2.4 * r)]
    nm = _poly_mask(neck, W, H, k) > 0.5
    sh.fill(nm | skin, mode='white')
    for s in (-1, 1):
        sh.stroke([(c[0] + s * nx, c[1] + 1.1 * r), (c[0] + s * nx * 1.1, c[1] + 2.3 * r)], pen='g_pen', pressure=0.3)
    sh.stroke(h['jaw'], pen='g_pen', pressure=0.35, taper=(1.0, 1.0))
    sh.fill(skin, mode='white')
    sh.stroke(h['jaw'][len(h['jaw']) // 6: -len(h['jaw']) // 6], pen='g_pen', pressure=0.35, taper=(1.0, 1.0))
    for e in 'lr':
        if not h['eye_vis_' + e] or h['eye_shape_' + e] is None:
            continue
        shape = h['eye_shape_' + e]
        sh.fill(_poly_mask(shape, W, H, k) > 0.5, mode='white')
        ex, ey = h['eye_' + e]
        rx, ry = h['eye_size_' + e]
        iris = _poly_mask([(ex + 0.62 * rx * np.cos(t), ey + 0.1 * ry + 0.95 * ry * np.sin(t))
                           for t in np.linspace(0, 2 * np.pi, 40)], W, H, k) > 0.5
        sh.fill(iris & (_poly_mask(shape, W, H, k) > 0.5))
        sh.fill(_poly_mask(disc((ex - 0.25 * rx, ey - 0.2 * ry), 0.2 * ry, 20), W, H, k) > 0.5, mode='white')
        up = h['eye_upper_' + e]
        if up:
            sh.stroke(up, pen='g_pen', pressure=0.95, taper=(0.4, 0.8))
    if h['mouth']:
        mx, my = h['mouth']
        sh.stroke([(mx - 0.12 * r, my), (mx, my + 0.03 * r), (mx + 0.1 * r, my - 0.01 * r)], pen='maru', pressure=0.5)
    if h['nose']:
        nx_, ny_ = h['nose']
        sh.stroke([(nx_, ny_ - 0.04 * r), (nx_ + 0.02 * r, ny_ + 0.03 * r)], pen='maru', pressure=0.45)


def shoulders(sh, c, r):
    """A plain bust under the head, so the front locks have shoulders to lie on."""
    x, y = c
    top = y + 2.05 * r
    pts = [(x - 0.36 * r, top - 0.1 * r), (x - 1.0 * r, top + 0.15 * r), (x - 1.45 * r, top + 0.5 * r),
           (x - 1.6 * r, top + 3.2 * r), (x + 1.6 * r, top + 3.2 * r), (x + 1.45 * r, top + 0.5 * r),
           (x + 1.0 * r, top + 0.15 * r), (x + 0.36 * r, top - 0.1 * r)]
    sh.fill(_poly_mask(pts, sh.W, sh.H, sh.k) > 0.5, mode='white')
    sh.stroke(pts[:4], pen='g_pen', pressure=0.35)
    sh.stroke(pts[4:], pen='g_pen', pressure=0.35)


def draw_head(sh, c, r, style, turn, nod, seed=3, fill='black'):
    with pr.anime_face():
        h = sketch.head(sh, c, r, turn=turn, nod=nod, draw=False)
    hk = hairkit.Hair(style, seed=seed, fill=fill)
    hk.draw(sh, h, layer='back')
    shoulders(sh, c, r)
    face_and_features(sh, h)
    hk.draw(sh, h, layer='front')
    return h, hk


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'hairkit-demo.png'
    cols = 4
    rows = (len(CELLS) + cols - 1) // cols
    sh = Sheet(CELL * cols, int(CELL * 1.25) * rows, px_per_mm=8.0, seed=1)
    for i, (style, turn, nod) in enumerate(CELLS):
        cx = (i % cols + 0.5) * CELL
        cy = (i // cols) * CELL * 1.25 + 0.38 * CELL
        draw_head(sh, (cx, cy), 0.2 * CELL, style, turn, nod, seed=3 + i)
    sh.png(out)
    print(out)


if __name__ == '__main__':
    main()
