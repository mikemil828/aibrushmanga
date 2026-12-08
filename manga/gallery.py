"""A small regression gallery: fixed fragments drawn on every change, compared with the last accepted render.

    python -m manga.gallery check [name ...]   # render, compare with manga/tests/gallery/*.png, say what moved
    python -m manga.gallery accept [name ...]  # make the current render the new baseline (after looking at it)
    python -m manga.gallery sheet out.png      # all fragments in one labeled contact sheet, to look at

Each fragment is a few calls with a fixed seed across the engine's drawing and effect helpers (faces, hatching,
stipple, hair flow, hands, balloons & tategaki, focus lines & halo, cherry blossoms, rocks & water, architecture).
A fix to one instance of a class can silently break another; this catches that in seconds. A fragment passes when
its mean difference from the baseline is under `tol` (0.002 of full scale); `check` writes before | now | difference
strips for the ones that moved into `gallery-diff/`, and exits 1. Baselines are committed; accept a change only
after looking at the strip.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from . import blossom, effects, face, hair, hand, nature, pose, sketch, water
from .frame import Frame
from .hatch import hatch as _hatchfn
from .sheet import Sheet
from .tone import tone as _tonefn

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


def _curved_hatching(sh):
    H, W = sh.H0, sh.W0
    yy, xx = np.mgrid[:H, :W]
    m = np.hypot((xx - 130.0) / 100.0, (yy - 90.0) / 68.0) < 1.0
    tone = np.clip(0.88 - 0.65 * (xx - 30.0) / 200.0 + 0.12 * np.sin((yy - 90.0) / 22.0), 0.0, 1.0)
    field = 25.0 * np.sin((xx - 130.0) / 38.0) * np.cos((yy - 90.0) / 55.0) - 18.0
    _hatchfn(sh, tone, m, spacing_mm=0.65, layers=((0.18, 0.0), (0.52, 85.0)), field=field, seed=7)


def _stipple(sh):
    H, W = sh.H0, sh.W0
    yy, xx = np.mgrid[:H, :W]
    band = (xx >= 18) & (xx < 242) & (yy >= 16) & (yy < 164)
    r = np.hypot((xx - 130.0) / 68.0, (yy - 90.0) / 54.0)
    lv = np.where(xx < 110, 0.90, np.clip(0.90 - 0.50 * (xx - 110.0) / 132.0, 0.35, 0.90))
    lv = np.where(r < 0.72, np.clip(0.95 - 0.45 * (0.72 - r), 0.55, 0.95), lv)
    _tonefn(sh, band, level=lv.astype(np.float32), kind='stipple', seed=7)
    for a, b in [((18, 16), (242, 16)), ((242, 16), (242, 164)),
                 ((242, 164), (18, 164)), ((18, 164), (18, 16))]:
        sh.stroke([a, b], pen='maru', pressure=0.4)


def _manga_iris(sh):
    H, W = sh.H0, sh.W0
    yy, xx = np.mgrid[:H, :W]
    dx = (xx - 130.0) / 74.0
    t_curve = np.maximum(0.0, 1.0 - dx * dx)
    y_top = 98.0 - 40.0 * t_curve
    y_bot = 98.0 + 30.0 * t_curve
    white = (np.abs(dx) < 0.96) & (yy >= y_top) & (yy <= y_bot)
    lash_m = (np.abs(dx) < 1.0) & (yy >= y_top - 4.0) & (yy <= y_top + 6.0)
    face.eye_white(sh, white, lash_m, depth=7.0, level=0.26, lpi=70)
    iris_m = white & (((xx - 130.0) ** 2 + (yy - 92.0) ** 2) <= 32.0 ** 2)
    face.manga_iris(sh, iris_m, seed=7)
    xs = np.linspace(54.0, 206.0, 41)
    top_pts = [(float(x), float(98.0 - 40.0 * max(0.0, 1.0 - ((x - 130.0) / 74.0) ** 2))) for x in xs]
    sh.stroke(top_pts, pen='g_pen', pressure=0.95, taper=(0.5, 0.8))
    top_hi = [(x, y - 2.0 * (1.0 - ((x - 130.0) / 76.0) ** 2)) for x, y in top_pts[3:-2]]
    sh.stroke(top_hi, pen='g_pen', pressure=0.85, taper=(0.4, 0.6))
    crease_pts = [(x, y - 10.0) for x, y in top_pts[4:-4]]
    sh.stroke(crease_pts, pen='maru', pressure=0.32, taper=(0.4, 0.4))
    lower_m = (np.abs(dx) < 0.84) & (np.abs(yy - y_bot) <= 1.2)
    sh.fill(face.lid_dashes(lower_m, dash=10, gap=6))


def _hair_flow(sh):
    H, W = sh.H0, sh.W0
    yy, xx = np.mgrid[:H, :W]
    dx = xx - 130.0
    u = dx / 96.0
    y_top = 18.0 + 86.0 * (u ** 2)
    y_bot = 104.0 + (1.0 - u ** 2) * (36.0 + 22.0 * np.cos(dx / 14.0))
    m = (np.abs(u) <= 1.0) & (yy >= y_top) & (yy <= y_bot)
    ang = hair.radial_flow(m, (130.0, -32.0))
    _tonefn(sh, m, level=0.88, kind='stipple', seed=7)
    _tonefn(sh, m & (yy < 46), level=0.95, kind='stipple', seed=8)
    arch = 72.0 + 18.0 * (u ** 2)
    blobs = (np.cos(dx / 10.0) > 0.35).astype(np.float32)
    lum = 0.25 + 0.65 * blobs * np.exp(-((yy - arch) / 7.0) ** 2)
    hair.highlights(sh, lum, m, ang, seed=7)
    hair.strands(sh, m, ang, spacing=8.0, length=(26.0, 90.0), pressure=0.35, seed=7)
    hair.strands(sh, m, ang, spacing=13.0, length=(22.0, 75.0), pressure=0.25, mode='white', seed=8)
    xs = np.linspace(34.0, 226.0, 65)
    ux = (xs - 130.0) / 96.0
    sh.stroke([(float(x), float(18.0 + 86.0 * uu ** 2)) for x, uu in zip(xs, ux)], pen='g_pen', pressure=0.75)
    sh.stroke([(float(x), float(104.0 + (1.0 - uu ** 2) * (36.0 + 22.0 * np.cos((x - 130.0) / 14.0))))
               for x, uu in zip(xs, ux)], pen='g_pen', pressure=0.8)


def _hand(sh):
    hp = pose.hand_pose('peace', centre=(130, 96), size=148, angle=-8.0)
    h = sketch.hand(sh, hp['points'], depth=hp['depth'], width=0.95, seed=7)
    hand.ink(sh, h, seed=7)


def _balloon_tategaki(sh):
    yy, xx = np.mgrid[:sh.H0, :sh.W0]
    bg = (xx >= 10) & (xx < 250) & (yy >= 10) & (yy < 170)
    _tonefn(sh, bg, level=0.18, lpi=60, seed=7)
    effects.balloon(sh, (70, 82), '本当か！？', vertical=True, kind='oval', size_mm=3.1, pad_mm=1.8,
                    tail=(112, 152), seed=7)
    effects.balloon(sh, (178, 88), 'WAIT!', kind='shout', size_mm=2.9, pad_mm=1.7, tail=(138, 146), seed=7)


def _focus_halo(sh):
    H, W = sh.H0, sh.W0
    yy, xx = np.mgrid[:H, :W]
    head = ((xx - 130.0) ** 2 + (yy - 68.0) ** 2) <= 24.0 ** 2
    neck = (np.abs(xx - 130.0) <= 9.0) & (yy >= 88) & (yy <= 102)
    shoulders = (((xx - 130.0) / 48.0) ** 2 + ((yy - 138.0) / 44.0) ** 2 <= 1.0) & (yy >= 96)
    fig = head | neck | shoulders
    effects.focus_lines(sh, center=(130, 74), inner=(42, 40), outer_box=(8, 8, 252, 172), count=150,
                        pressure=(0.25, 0.62), reach=0.45, seed=7)
    effects.halo(sh, fig, width_mm=1.1)
    _tonefn(sh, fig, level=0.88, kind='stipple', seed=7)
    th = np.linspace(0, 2 * np.pi, 49)
    sh.stroke([(130.0 + 24.0 * np.cos(a), 68.0 + 24.0 * np.sin(a)) for a in th], pen='g_pen', pressure=0.85)
    sx = np.linspace(82.0, 178.0, 33)
    sh.stroke([(float(x), float(138.0 - 44.0 * np.sqrt(max(0.0, 1.0 - ((x - 130.0) / 48.0) ** 2)))) for x in sx],
              pen='g_pen', pressure=0.85)


def _blossom(sh):
    yy, _ = np.mgrid[:sh.H0, :sh.W0]
    sky = np.clip(0.38 - 0.24 * (yy / float(sh.H0)), 0.12, 0.38).astype(np.float32)
    _tonefn(sh, np.ones((sh.H0, sh.W0), bool), level=sky, lpi=60, seed=7)
    fr = Frame((sh.W0, sh.H0), (sh.W0, sh.H0), (0, 0), 1.0)
    flowers = [
        (84, 128, 32, 0.2),
        (146, 108, 34, 0.8),
        (198, 124, 28, 1.3),
        (104, 62, 26, 0.4),
        (174, 52, 24, 1.0),
    ]
    blossom.draw(sh, flowers, fr, heart_tone=lambda m: _tonefn(sh, m, level=0.22, lpi=60, seed=7),
                 far=lambda x, y: y < 70)


def _rock_water(sh):
    yy, _ = np.mgrid[:sh.H0, :sh.W0]
    wat = yy >= 96
    _tonefn(sh, wat, level=0.22, lpi=55, angle=water.HORIZONTAL, kind='line', seed=7)
    water.ripples(sh, wat, rows=(100, 174), spacing=(7.5, 11.0), dash=(8.0, 22.0), gap=(8.0, 20.0),
                  pressure=0.14, seed=7)
    pts = [(66, 122), (74, 68), (110, 36), (156, 42), (186, 80), (194, 122), (144, 134), (92, 134)]
    rm = nature.poly_mask(pts, (sh.H0, sh.W0))
    sh.fill(rm, mode='white')
    nature.rock(sh, rm, seed=7)


FRAGMENTS = {
    'brow': _brow,
    'closed-eye': _closed_eye,
    'ear': _ear,
    'ink-vs-tone-edge': _edge,
    'moss': _moss,
    'windows': _windows,
    'hatching': _hatching,
    'curved-hatching': _curved_hatching,
    'stipple': _stipple,
    'manga-iris': _manga_iris,
    'hair-flow': _hair_flow,
    'hand': _hand,
    'balloon-tategaki': _balloon_tategaki,
    'focus-halo': _focus_halo,
    'blossom': _blossom,
    'rock-water': _rock_water,
}


def _resolve(names=None):
    if names is None:
        return list(FRAGMENTS)
    bad = [n for n in names if n not in FRAGMENTS]
    if bad:
        raise KeyError(f'unknown fragment(s): {", ".join(bad)}')
    return list(names)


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


def check(tol=0.002, out='gallery-diff', names=None):
    bad = []
    for name in _resolve(names):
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
    for name in _resolve(names):
        render(name).save(os.path.join(BASE, name + '.png'), optimize=True)
        print('accepted', name)


def sheet(out, cols=4, labels=True):
    names = list(FRAGMENTS)
    rows = -(-len(names) // cols)
    bar = 18 if labels else 0
    step_x, step_y = SIZE[0] + 10, SIZE[1] + bar + 10
    s = Image.new('L', (cols * step_x + 2, rows * step_y + 2), 255)
    d = ImageDraw.Draw(s) if labels else None
    for i, n in enumerate(names):
        x, y = 6 + (i % cols) * step_x, 6 + (i // cols) * step_y
        s.paste(render(n), (x, y))
        if labels:
            d.rectangle((x - 1, y - 1, x + SIZE[0], y + SIZE[1]), outline=220)
            d.text((x + 4, y + SIZE[1] + 3), n, fill=40)
    s.save(out)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    args = sys.argv[2:] or None
    try:
        if cmd == 'check':
            sys.exit(1 if check(names=args) else 0)
        elif cmd == 'accept':
            accept(args)
        elif cmd == 'sheet':
            sheet(sys.argv[2] if len(sys.argv) > 2 else 'gallery.png')
        else:
            print(__doc__)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
