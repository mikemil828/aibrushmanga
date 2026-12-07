"""A small regression gallery: fixed fragments drawn on every change, compared with the last accepted render.

    python -m manga.gallery check            # render, compare with manga/tests/gallery/*.png, say what moved
    python -m manga.gallery accept [name]    # make the current render the new baseline (after looking at it)
    python -m manga.gallery sheet out.png    # all fragments in one sheet, to look at

Each fragment is a few calls with a fixed seed: a brow, a closed eye, an ear outline, an ink-vs-tone edge, a moss
patch, a block of lit windows, and hatching. A fix to one instance of a class (an ear, a brow) can silently break
another; this catches that in seconds. A fragment passes when its mean difference from the baseline is under
`tol` (0.002 of full scale); `check` writes before | now | difference strips for the ones that moved into
`gallery-diff/`, and exits 1. Baselines are committed; accept a change only after looking at the strip.
"""
import os
import sys

import numpy as np
from PIL import Image

from . import face, nature
from .tone import tone as _tonefn
from .hatch import hatch as _hatchfn
from .sheet import Sheet

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'tests', 'gallery')
SIZE = (260, 180)


def _brow(sh):
    face.brow(sh, [(40, 100), (100, 70), (190, 80), (230, 110)], [1, 7, 6, 1])


def _closed_eye(sh):
    face.closed_eye(sh, (50, 80), (210, 90), lambda x, y: (x, y), sag=14, thick=(2, 9), lashes=3, lash_len=18,
                    crease=12)


def _ear(sh):
    t = np.linspace(0, 1, 40)
    P = np.column_stack([80 + 70 * np.sin(t * np.pi * 0.9), 20 + 140 * t])
    sh.stroke(P, pen='g_pen', pressure=0.75, taper=(1, 2))
    inner = np.column_stack([85 + 40 * np.sin(t * np.pi * 0.85), 45 + 90 * t])
    sh.stroke(inner, pen='saji', pressure=0.5)


def _edge(sh):
    poly = [(20, 20), (130, 20), (130, 160), (20, 160)]
    _tonefn(sh, poly, 0.4, 60)
    sh.stroke([(130, 20), (130, 90), (131, 160)], pen='maru', pressure=0.6)
    _tonefn(sh, [(135, 20), (240, 20), (240, 160), (135, 160)], 0.15, 60, angle=15)


def _moss(sh):
    m = np.zeros((SIZE[1], SIZE[0]), bool); m[30:150, 30:230] = True
    nature.moss(sh, m, rng=np.random.default_rng(3))


def _windows(sh):
    for r in range(3):
        for c in range(5):
            x, y = 24 + c * 46, 24 + r * 48
            sh.fill([(x, y), (x + 30, y), (x + 30, y + 34), (x, y + 34)])
            if (r + c) % 2:
                sh.fill([(x + 4, y + 4), (x + 26, y + 4), (x + 26, y + 30), (x + 4, y + 30)], mode='white')


def _hatching(sh):
    dark = np.zeros((SIZE[1], SIZE[0]), np.float32)
    dark[:, :] = np.linspace(0.1, 0.8, SIZE[0])[None, :]
    m = np.zeros(dark.shape, bool); m[20:160, 20:240] = True
    _hatchfn(sh, dark, m, seed=5)


FRAGMENTS = {'brow': _brow, 'closed-eye': _closed_eye, 'ear': _ear, 'ink-vs-tone-edge': _edge, 'moss': _moss,
             'windows': _windows, 'hatching': _hatching}


def render(name):
    sh = Sheet(SIZE[0], SIZE[1], px_per_mm=8, seed=7)
    FRAGMENTS[name](sh)
    return sh.image().convert('L')


def diff(name):
    """(mean abs difference 0..1, baseline or None, now)."""
    now = render(name)
    p = os.path.join(BASE, name + '.png')
    if not os.path.exists(p):
        return None, None, now
    old = Image.open(p).convert('L')
    a, b = np.asarray(old, np.float32) / 255, np.asarray(now, np.float32) / 255
    if a.shape != b.shape:
        return 1.0, old, now
    return float(np.abs(a - b).mean()), old, now


def check(tol=0.002, out='gallery-diff'):
    bad = []
    for name in FRAGMENTS:
        d, old, now = diff(name)
        if d is None:
            print(f'{name}: no baseline (run accept)'); bad.append(name); continue
        ok = d <= tol
        print(f'{name}: {"ok" if ok else "MOVED"} (mean difference {d:.4f})')
        if not ok:
            bad.append(name)
            os.makedirs(out, exist_ok=True)
            if old.size != now.size:
                old = old.resize(now.size)      # a baseline of another size: compare on the new size
            a = np.asarray(old, np.float32); b = np.asarray(now, np.float32)
            dd = (255 - np.abs(a - b)).astype(np.uint8)
            s = Image.new('L', (3 * SIZE[0] + 20, SIZE[1]), 255)
            s.paste(old, (0, 0)); s.paste(now, (SIZE[0] + 10, 0)); s.paste(Image.fromarray(dd), (2 * SIZE[0] + 20, 0))
            s.save(os.path.join(out, name + '.png'))
    return bad


def accept(names=None):
    os.makedirs(BASE, exist_ok=True)
    for name in names or FRAGMENTS:
        render(name).save(os.path.join(BASE, name + '.png'), optimize=True)
        print('accepted', name)


def sheet(out, cols=4):
    names = list(FRAGMENTS)
    rows = -(-len(names) // cols)
    s = Image.new('L', (cols * (SIZE[0] + 10), rows * (SIZE[1] + 10)), 255)
    for i, n in enumerate(names):
        s.paste(render(n), ((i % cols) * (SIZE[0] + 10), (i // cols) * (SIZE[1] + 10)))
    s.save(out)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if cmd == 'check':
        sys.exit(1 if check() else 0)
    elif cmd == 'accept':
        accept(sys.argv[2:] or None)
    elif cmd == 'sheet':
        sheet(sys.argv[2] if len(sys.argv) > 2 else 'gallery.png')
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
