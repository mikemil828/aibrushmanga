"""Read the marks someone drew on a page or reference: their coloured lines and boxes, as coordinates.

    python -m manga.marks marked.png                          # page px
    python -m manga.marks marked.png --script panel.py        # also reference px, through the script's FR
    python -m manga.marks marked.png --base panel.png         # marks on a colour image: only what changed

When Michael marks where a line goes (the cherry-blossom path) or boxes what to fix, the marks are the
instruction: drawing his line beats guessing it. Marks are found as coloured pixels (a manga page is grey; with
--base, pixels that differ from the unmarked image), split into pieces, and each piece becomes:

  * a box: a closed mark (a rectangle or ring round something): its bounding box, the area to look at;
  * a line: an open stroke: its centre line in drawing order, simplified, ready for geom.catmull.
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from . import geom
from .trace import thin, trace


def find(marked, base=None, size=None, min_sat=0.22, min_diff=0.2, min_px=30, tol=2.0):
    """Marks on an image (path or PIL image). base: the unmarked image, for marks on colour art. size: (W, H)
    to scale coordinates to (the page size, when the marked copy was exported a little bigger or smaller).
    Returns a list of dicts: {'kind': 'line', 'points': [(x, y), ...]} or {'kind': 'box', 'box': (x0, y0, x1,
    y1), 'outline': [(x, y), ...]}, in the image's px (or size's)."""
    im = marked if isinstance(marked, Image.Image) else Image.open(marked)
    a = np.asarray(im.convert('RGB'), np.float32) / 255.0
    h, w = a.shape[:2]
    sat = a.max(2) - a.min(2)
    m = sat > min_sat
    if base is not None:
        b = base if isinstance(base, Image.Image) else Image.open(base)
        b = np.asarray(b.convert('RGB').resize((w, h), Image.BICUBIC), np.float32) / 255.0
        m &= np.abs(a - b).max(2) > min_diff
    m = nd.binary_closing(nd.binary_opening(m, iterations=1), iterations=2)
    kx, ky = (size[0] / w, size[1] / h) if size else (1.0, 1.0)
    lab, n = nd.label(m, np.ones((3, 3)))
    out = []
    for k, sl in enumerate(nd.find_objects(lab), 1):
        piece = lab[sl] == k
        if piece.sum() < min_px:
            continue
        oy, ox = sl[0].start, sl[1].start
        paths = [P for P, _, _ in trace(thin(np.pad(piece, 2)))]
        if not paths:
            continue
        P = max(paths, key=lambda q: geom.arclen(q)[-1] if len(q) > 1 else 0)   # the stroke, not its spurs
        holes = nd.binary_fill_holes(nd.binary_closing(np.pad(piece, 3), iterations=3))[3:-3, 3:-3] & ~piece
        loop = len(P) > 8 and np.hypot(*(np.asarray(P[0], float) - P[-1])) < 0.1 * geom.arclen(P)[-1]
        if loop or holes.sum() > 2 * piece.sum():             # closed: a box round something
            ys, xs = np.nonzero(piece)
            box = tuple(float(v) for v in ((ox + xs.min()) * kx, (oy + ys.min()) * ky, (ox + xs.max() + 1) * kx,
                                             (oy + ys.max() + 1) * ky))
            out.append({'kind': 'box', 'box': tuple(round(v, 1) for v in box),
                        'outline': [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]})
            continue
        P = geom.simplify(np.asarray(P, float), tol)
        pts = [(float((ox + x - 2) * kx), float((oy + y - 2) * ky)) for x, y in P]
        if pts[0][1] > pts[-1][1] or (pts[0][1] == pts[-1][1] and pts[0][0] > pts[-1][0]):
            pts = pts[::-1]                                   # top end first, so reruns give the same order
        out.append({'kind': 'line', 'points': [(round(x, 1), round(y, 1)) for x, y in pts]})
    out.sort(key=lambda d: (d['kind'], (d.get('box') or d['points'][0])[0]))
    return out


def to_ref(marks, frame):
    """The same marks in reference px, through a Frame (page px -> reference px)."""
    res = []
    for d in marks:
        d = dict(d)
        if d['kind'] == 'line':
            d['points'] = [tuple(round(float(v), 1) for v in frame.to_ref(x, y)) for x, y in d['points']]
        else:
            x0, y0 = frame.to_ref(*d['box'][:2]); x1, y1 = frame.to_ref(*d['box'][2:])
            d['box'] = tuple(round(float(v), 1) for v in (x0, y0, x1, y1))
            d['outline'] = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        res.append(d)
    return res


def _load_script(script):
    import importlib.util, sys
    script = os.path.abspath(script)
    here, cwd = os.path.dirname(script), os.getcwd()
    sys.path.insert(0, here); os.chdir(here)
    try:
        spec = importlib.util.spec_from_file_location('_marks_script', script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd); sys.path.remove(here)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('marked')
    ap.add_argument('--base', help='the unmarked image (for marks on colour art)')
    ap.add_argument('--script', help='a drawing script with FR (its Frame) and W, H: print reference px too')
    ap.add_argument('--tol', type=float, default=2.0, help='simplify lines to this many px')
    a = ap.parse_args()
    mod = _load_script(a.script) if a.script else None
    marks = find(a.marked, a.base, size=(mod.W, mod.H) if mod else None, tol=a.tol)
    ref = to_ref(marks, mod.FR) if mod else None
    for i, d in enumerate(marks):
        if d['kind'] == 'line':
            print(f'line {i}: page {d["points"]}')
            if ref:
                print(f'        ref  {ref[i]["points"]}')
        else:
            print(f'box  {i}: page {d["box"]}')
            if ref:
                print(f'        ref  {ref[i]["box"]}')


if __name__ == '__main__':
    main()
