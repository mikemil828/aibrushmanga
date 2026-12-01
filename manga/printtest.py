"""Pen/tone print test: a Letter page of the engine's line weights and screentones to print, scan and measure.

    python -m manga.printtest make --out printtest.png            # 600 dpi, 1-bit, Letter, ready to print
    python -m manga.printtest analyze scan.png --out scan-report  # after printing and scanning it

Print the PNG at 100 % / "Actual size" (never "Fit"), then scan the page at 600 dpi in grayscale with every auto
correction off (no descreen, no sharpen, no auto levels) and save it as PNG or TIFF. `analyze` finds the four
corner marks, maps the scan back onto the page, measures every patch, and writes:

    report.txt        what survived: tone transfer per screen, line widths, white lines in black, pens, scale
    measurements.csv  every measured patch: file value (what the PNG holds) against the scanned value
    curves.png        tone transfer and line width charts
    compare-*.png     the file and the scan of each section, side by side, at the same scale

Every patch is drawn with the engine's own calls (Sheet.stroke, tone, hatch), on a sheet at the printer's
resolution with whole-pixel screens (the same path as `replay --dpi 600 --bw`), so what is measured is what a
drawing prints. The page layout is one list (`layout`); `make` draws it and `analyze` measures it.
"""
import argparse
import csv
import datetime
import os

import numpy as np
from PIL import Image, ImageDraw

from . import pens as _pens
from .effects import _font
from .hatch import hatch
from .sheet import Sheet
from .tone import snap_screen, tone

VERSION = 1
PAGE_MM = (215.9, 279.4)                      # US Letter
FID_MM = 8.0                                   # corner mark: black square ...
FID_HOLE_MM = 3.5                              # ... with a white centre
FID_AT = 11.0                                  # mark centres this far in from each edge (printer margin ~4.2 mm)
X0, X1 = 14.0, 202.0                           # content column

LINE_WIDTHS = [0.03, 0.05, 0.07, 0.1, 0.14, 0.2, 0.3, 0.45, 0.6, 0.85, 1.2]
TONE_LEVELS = [0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
TONE_ROWS = [                                  # (name, kind, lpi, angle)
    ('dot 42 lpi', 'dot', 42.0, 45.0),
    ('dot 50 lpi', 'dot', 50.0, 45.0),
    ('dot 60 lpi', 'dot', 60.0, 45.0),
    ('dot 70 lpi', 'dot', 70.0, 45.0),
    ('line 60 horiz', 'line', 60.0, 90.0),
    ('line 60 diag', 'line', 60.0, 45.0),
    ('noise 0.12', 'noise', 0.0, 0.0),
]
PEN_NAMES = ['g_pen', 'saji', 'maru', 'brush', 'fineliner', 'border', 'marker']
PEN_PRESSURES = [0.1, 0.35, 0.6, 0.85, 1.0]


def fiducials():
    W, H = PAGE_MM
    return {'TL': (FID_AT, FID_AT), 'TR': (W - FID_AT, FID_AT), 'BL': (FID_AT, H - FID_AT),
            'BR': (W - FID_AT, H - FID_AT)}


def layout():
    """Every element of the page, in mm from the top-left corner. Elements with a 'meas' entry get measured:
    meas = ('box', x0, y0, x1, y1)                       mean ink coverage over the box
           ('line', cx, cy, angle_deg, length, across)   line width in mm = ink summed across the line
           ('gap', ...same...)                           width of a white line = paper summed across it
           ('profile', x0, y0, x1, y1, bins)              coverage in `bins` steps from left to right
    """
    E = []
    W, H = PAGE_MM

    def text(x, y, s, size=2.2, bold=False):
        E.append({'type': 'text', 'xy': (x, y), 'text': s, 'size': size, 'bold': bold})

    def title(y, s):
        text(X0, y, s, 2.7, True)

    # header between the top corner marks
    text(20, 6.4, f'AI Brush manga · pen/tone print test v{VERSION} · US Letter · 600 dpi 1-bit', 2.6, True)
    text(20, 10.3, 'PRINT: 100% / Actual size (never Fit or Shrink), plain paper, toner density at default.')
    text(20, 13.6, 'SCAN: 600 dpi, grayscale 8-bit, no descreen/sharpen/auto levels, PNG or TIFF, page square on glass.')
    text(20, 16.9, 'MEASURE: python -m manga.printtest analyze scan.png --out report-folder')

    # 1. fixed line widths: horizontal, vertical, diagonal, white-out line in solid black
    y = 21.5
    title(y, '1  Line widths (blunt constant-width pen; nominal mm / printer px)')
    y += 4.2
    cw = (X1 - X0 - 12) / len(LINE_WIDTHS)
    rows = [('H', 0.0), ('V', 90.0), ('D', 45.0), ('white', 0.0)]
    for i, w in enumerate(LINE_WIDTHS):
        text(X0 + 12 + i * cw + 1, y, f'{w:g} / {w * 600 / 25.4:.1f}', 1.8)
    y += 3.0
    for name, ang in rows:
        text(X0, y + 2.2, name, 2.0, True)
        for i, w in enumerate(LINE_WIDTHS):
            cx, cy = X0 + 12 + (i + 0.5) * cw, y + 3.5
            if name == 'white':
                E.append({'type': 'fill', 'box': (cx - cw / 2 + 0.6, y + 0.4, cx + cw / 2 - 0.6, y + 6.6)})
                E.append({'type': 'line', 'pts': [(cx - 6, cy), (cx + 6, cy)], 'width': w, 'mode': 'white',
                          'meas': ('gap', cx, cy, 0.0, 8.0, 5.6), 'row': 'white in black', 'nominal': w})
            else:
                half = 6.0 if ang == 0 else 2.9
                d = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
                if ang == 45:
                    half = 3.0 * np.sqrt(2)
                a, b = np.array([cx, cy]) - half * d, np.array([cx, cy]) + half * d
                E.append({'type': 'line', 'pts': [tuple(a), tuple(b)], 'width': w, 'mode': 'ink',
                          'meas': ('line', cx, cy, ang, 2 * half - 2.5, min(cw - 2.5, 5.4)),
                          'row': {'H': 'horizontal', 'V': 'vertical', 'D': 'diagonal'}[name], 'nominal': w})
        y += 7.6

    # 2. the engine's pens at five pressures
    y += 1.0
    title(y, '2  Engine pens at pressure 0.1 / 0.35 / 0.6 / 0.85 / 1.0 (with their own tapers)')
    y += 4.4
    sw = (X1 - X0 - 22) / len(PEN_PRESSURES)
    for name in PEN_NAMES:
        p = _pens.get(name)
        rh = max(5.2, p.max_mm + 2.2)
        text(X0, y + rh / 2 - 1.2, name, 2.0, True)
        text(X0, y + rh / 2 + 1.0, f'{p.min_mm:g}-{p.max_mm:g}', 1.6)
        for j, pr in enumerate(PEN_PRESSURES):
            xa = X0 + 22 + j * sw + 1.5
            cy = y + rh / 2
            E.append({'type': 'pen', 'pen': name, 'pressure': pr, 'pts': [(xa, cy), (xa + sw - 3.0, cy)],
                      'meas': ('line', xa + (sw - 3.0) / 2, cy, 0.0, 10.0, rh - 0.4), 'row': name,
                      'nominal': float(p.width_mm(pr))})
        y += rh + 0.6

    # 3. tone steps
    y += 1.0
    title(y, '3  Screentone steps (lpi after snapping to whole printer pixels; level = ink fraction)')
    y += 4.2
    pw = (X1 - X0 - 20) / len(TONE_LEVELS)
    for i, lv in enumerate(TONE_LEVELS):
        text(X0 + 20 + i * pw + pw / 2 - 2.2, y, f'{lv * 100:g}%', 1.9)
    y += 3.0
    for name, kind, lpi, ang in TONE_ROWS:
        label = name
        if kind != 'noise':
            slpi, sang = snap_screen(lpi, ang, 600 / 25.4)
            label = f'{kind} {slpi:.1f}@{sang:.0f}°'
        text(X0, y + 2.6, label, 1.8, True)
        for i, lv in enumerate(TONE_LEVELS):
            bx = (X0 + 20 + i * pw + 0.5, y, X0 + 20 + (i + 1) * pw - 0.5, y + 7.6)
            E.append({'type': 'tone', 'box': bx, 'level': lv, 'kind': kind, 'lpi': lpi, 'angle': ang,
                      'meas': ('box', bx[0] + 1.5, bx[1] + 1.5, bx[2] - 1.5, bx[3] - 1.5), 'row': name,
                      'nominal': lv})
        y += 8.8

    # 4. gradients and hatching
    y += 1.0
    title(y, '4  Gradients 0 -> 100% and hatching over a gradient')
    y += 4.0
    for name, kind, lpi, ang in [('dot 60', 'dot', 60.0, 45.0), ('line 60', 'line', 60.0, 90.0),
                                 ('noise', 'noise', 0.0, 0.0)]:
        bx = (X0 + 20, y, X1, y + 6.4)
        text(X0, y + 2.0, 'grad ' + name, 1.8, True)
        E.append({'type': 'gradient', 'box': bx, 'kind': kind, 'lpi': lpi, 'angle': ang,
                  'meas': ('profile', bx[0], bx[1] + 1.2, bx[2], bx[3] - 1.2, 24), 'row': 'gradient ' + name})
        y += 7.6
    bx = (X0 + 20, y, X1, y + 10.0)
    text(X0, y + 3.6, 'hatch maru', 1.8, True)
    E.append({'type': 'hatch', 'box': bx, 'meas': ('profile', bx[0], bx[1] + 1.0, bx[2], bx[3] - 1.0, 24),
              'row': 'hatch maru'})
    y += 11.8

    # 5. solid black, paper white, soft-edged tone, two moire checks
    title(y, '5  References: solid black, paper white, soft-edge tone, overlapping tones (moire check)')
    y += 4.0
    bw = (X1 - X0 - 4 * 3.0) / 5
    h = 15.0
    xs = [X0 + i * (bw + 3.0) for i in range(5)]
    E.append({'type': 'fill', 'box': (xs[0], y, xs[0] + bw, y + h),
              'meas': ('box', xs[0] + 2, y + 2, xs[0] + bw - 2, y + h - 2), 'row': 'ref', 'name': 'black'})
    E.append({'type': 'frame', 'box': (xs[1], y, xs[1] + bw, y + h),
              'meas': ('box', xs[1] + 2, y + 2, xs[1] + bw - 2, y + h - 2), 'row': 'ref', 'name': 'white'})
    E.append({'type': 'soft', 'box': (xs[2], y, xs[2] + bw, y + h), 'row': 'ref', 'name': 'soft edge 50% 3mm'})
    E.append({'type': 'moire', 'box': (xs[3], y, xs[3] + bw, y + h), 'angles': (45.0, 0.0), 'lpis': (60.0, 60.0),
              'meas': ('box', xs[3] + 2, y + 2, xs[3] + bw - 2, y + h - 2), 'row': 'moire', 'name': '60@45 + 60@0'})
    E.append({'type': 'moire', 'box': (xs[4], y, xs[4] + bw, y + h), 'angles': (45.0, 45.0), 'lpis': (60.0, 50.0),
              'meas': ('box', xs[4] + 2, y + 2, xs[4] + bw - 2, y + h - 2), 'row': 'moire', 'name': '60@45 + 50@45'})
    for x, s in zip(xs, ['solid black', 'paper white', 'soft edge 50%', '60@45 + 60@0', '60@45 + 50@45']):
        text(x, y + h + 0.6, s, 1.8)
    y += h + 4.4

    # 6. resolution: gratings of whole printer pixels, then lettering sizes
    title(y, '6  Fine detail: line gratings in printer px (line/pitch), lettering sizes (mm cap height ~0.7x)')
    y += 4.2
    gr = [(1, 2), (1, 3), (1, 4), (2, 4), (2, 6), (3, 6)]
    gw = (X1 - X0 - 2.0 * 11) / 12
    for j, (orient, oname) in enumerate([('h', 'horiz'), ('v', 'vert')]):
        for i, (lw, pitch) in enumerate(gr):
            x = X0 + (j * 6 + i) * (gw + 2.0)
            bx = (x, y + 2.6, x + gw, y + 10.6)
            text(x, y, f'{oname} {lw}/{pitch}', 1.6)
            E.append({'type': 'grating', 'box': bx, 'w_px': lw, 'pitch_px': pitch, 'orient': orient,
                      'meas': ('box', bx[0] + 1.5, bx[1] + 1.5, bx[2] - 1.5, bx[3] - 1.5), 'row': 'grating',
                      'name': f'{oname} {lw}/{pitch} px', 'nominal': lw / pitch})
    y += 12.6
    x = X0
    for sz in [1.2, 1.6, 2.0, 2.5, 3.0, 3.6, 4.5]:
        E.append({'type': 'text', 'xy': (x, y + 4.6 - sz), 'text': f'{sz:g} Hello!', 'size': sz, 'bold': True,
                  'face': 'dialogue'})
        x += sz * 5.2 + 2.5

    # ruler between the bottom corner marks, for checking the scale by hand
    ry = H - 13.5
    E.append({'type': 'ruler', 'x': 30.0, 'y': ry, 'length': 100.0})
    text(133, ry + 0.6, '100 mm: should measure exactly 100 mm on paper', 1.8)
    text(133, ry + 3.2, datetime.date.today().isoformat(), 1.6)
    for k, (fx, fy) in fiducials().items():
        E.append({'type': 'fiducial', 'name': k, 'xy': (fx, fy)})
    E.append({'type': 'text', 'xy': (FID_AT - 2.2, FID_AT + FID_MM / 2 + 0.8), 'text': 'TOP', 'size': 1.6,
              'bold': True})
    return E


# ---------------------------------------------------------------------------------------------- drawing
def make(dpi=600, out=None):
    """Draw the test page; returns the Sheet (ink at printer resolution, 1 px = 1 printer dot at `dpi`)."""
    ppm = dpi / 25.4
    W, H = PAGE_MM
    sh = Sheet(int(round(W * ppm)), int(round(H * ppm)), px_per_mm=ppm, seed=7)
    sh._hum = None                             # a calibration page: no hand wobble on top of the pens
    sh.snap_screens = True                     # whole-pixel screens, exactly as replay --dpi / --bw prints
    P = lambda p: (p[0] * ppm, p[1] * ppm)    # noqa: E731

    def poly(b):
        x0, y0, x1, y1 = b
        return [P((x0, y0)), P((x1, y0)), P((x1, y1)), P((x0, y1))]

    for e in layout():
        t = e['type']
        if t == 'text':
            _text(sh, e['xy'], e['text'], e['size'], e['bold'], e.get('face'))
        elif t == 'line':
            w = e['width']
            pen = _pens.Pen('test', w, w, taper_in_mm=0.0, taper_out_mm=0.0, wobble_mm=0.0)
            sh.stroke([P(p) for p in e['pts']], pen=pen, pressure=1.0, mode=e['mode'], taper=(0, 0))
        elif t == 'pen':
            sh.stroke([P(p) for p in e['pts']], pen=e['pen'], pressure=e['pressure'], seed=11)
        elif t == 'fill':
            sh.fill(poly(e['box']))
        elif t == 'frame':
            x0, y0, x1, y1 = e['box']
            fr = _pens.Pen('frame', 0.2, 0.2, taper_in_mm=0.0, taper_out_mm=0.0, wobble_mm=0.0)
            for a, b in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
                sh.stroke([P(a), P(b)], pen=fr, taper=(0, 0))
        elif t == 'tone':
            tone(sh, poly(e['box']), level=e['level'], lpi=e['lpi'] or 42.0, angle=e['angle'], kind=e['kind'],
                 seed=3, grain_mm=0.12, soft_mm=0.0)
        elif t == 'gradient':
            x0, y0, x1, y1 = e['box']
            tone(sh, poly(e['box']), level=(0.0, 1.0, P((x0, y0)), P((x1, y0))), lpi=e['lpi'] or 42.0,
                 angle=e['angle'], kind=e['kind'], seed=4, grain_mm=0.12, soft_mm=0.0)
        elif t == 'hatch':
            x0, y0, x1, y1 = e['box']
            g = np.zeros((sh.H0, sh.W0), np.float32)
            m = np.zeros((sh.H0, sh.W0), bool)
            a, b = int(x0 * ppm), int(x1 * ppm)
            g[:, a:b] = np.linspace(0, 1, b - a)[None, :]
            m[int(y0 * ppm):int(y1 * ppm), a:b] = True
            hatch(sh, g, m, pen='maru', angle=60, spacing_mm=0.7, seed=3)
        elif t == 'soft':
            tone(sh, poly(e['box']), level=0.5, lpi=60.0, angle=45.0, kind='dot', soft_mm=3.0)
        elif t == 'moire':
            for lpi, ang in zip(e['lpis'], e['angles']):
                tone(sh, poly(e['box']), level=0.3, lpi=lpi, angle=ang, kind='dot', soft_mm=0.0)
        elif t == 'grating':
            x0, y0, x1, y1 = [int(round(v * ppm)) for v in e['box']]
            g = np.zeros((y1 - y0, x1 - x0), np.float32)
            idx = np.arange(y1 - y0 if e['orient'] == 'h' else x1 - x0)
            on = (idx % e['pitch_px']) < e['w_px']
            if e['orient'] == 'h':
                g[on, :] = 1
            else:
                g[:, on] = 1
            sh._put(g, x0, y0, 'ink')
        elif t == 'ruler':
            x, yy, L = e['x'], e['y'], e['length']
            rp = _pens.Pen('ruler', 0.12, 0.12, taper_in_mm=0.0, taper_out_mm=0.0, wobble_mm=0.0)
            sh.stroke([P((x, yy)), P((x + L, yy))], pen=rp, taper=(0, 0))
            for i in range(int(L) + 1):
                tl = 3.0 if i % 10 == 0 else 2.0 if i % 5 == 0 else 1.2
                sh.stroke([P((x + i, yy)), P((x + i, yy + tl))], pen=rp, taper=(0, 0))
        elif t == 'fiducial':
            fx, fy = e['xy']
            r, rh = FID_MM / 2, FID_HOLE_MM / 2
            sh.fill(poly((fx - r, fy - r, fx + r, fy + r)))
            sh.fill(poly((fx - rh, fy - rh, fx + rh, fy + rh)), mode='white')
    if out:
        sh.png(out, bw=True, dpi=dpi)
    return sh


def _text(sh, xy, s, size_mm, bold, face=None):
    f = _font(size_mm * sh.ppm, bold, face)
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new('L', (1, 1))).textbbox((0, 0), s, font=f)
    im = Image.new('L', (x1 + 4, y1 + 4), 0)
    ImageDraw.Draw(im).text((0, 0), s, fill=255, font=f)
    sh._put(np.asarray(im, np.float32) / 255.0, int(round(xy[0] * sh.ppm)), int(round(xy[1] * sh.ppm)), 'ink')


# ---------------------------------------------------------------------------------------------- measuring
def _grid(meas, step):
    """Sample points (in page mm) for a measurement, shaped (rows, cols, 2), plus the cell size in mm."""
    kind = meas[0]
    if kind in ('box', 'profile'):
        x0, y0, x1, y1 = meas[1:5]
        xs = np.arange(x0 + step / 2, x1, step)
        ys = np.arange(y0 + step / 2, y1, step)
        X, Y = np.meshgrid(xs, ys)
        return np.stack([X, Y], -1)
    cx, cy, ang, L, A = meas[1:6]
    d = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
    n = np.array([-d[1], d[0]])
    us = np.arange(-L / 2 + step / 2, L / 2, step)
    vs = np.arange(-A / 2 + step / 2, A / 2, step)
    U, V = np.meshgrid(us, vs, indexing='ij')         # rows run along the line, columns across it
    return np.stack([cx + U * d[0] + V * n[0], cy + U * d[1] + V * n[1]], -1)


def _value(meas, dark, step):
    """Reduce sampled darkness (0 paper .. 1 ink) to the measurement's value."""
    kind = meas[0]
    if kind == 'box':
        return float(dark.mean())
    if kind == 'profile':
        bins = meas[5]
        cols = np.array_split(np.arange(dark.shape[1]), bins)
        return [float(dark[:, c].mean()) for c in cols]
    if kind == 'line':
        return float(np.median(dark.sum(1)) * step)
    if kind == 'gap':
        return float(np.median((1 - dark).sum(1)) * step)
    raise ValueError(kind)


def _bilinear(img, x, y):
    H, W = img.shape
    x = np.clip(x, 0, W - 1.001)
    y = np.clip(y, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    a = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    b = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def _homography(src, dst):
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, Vt = np.linalg.svd(np.asarray(A, float))
    Hm = Vt[-1].reshape(3, 3)
    return Hm / Hm[2, 2]


def _apply_h(Hm, pts):
    pts = np.asarray(pts, float)
    sh = pts.shape
    p = pts.reshape(-1, 2)
    q = p @ Hm[:2, :2].T + Hm[:2, 2]
    w = p @ Hm[2, :2] + Hm[2, 2]
    return (q / w[:, None]).reshape(sh)


def _to_linear(g):
    """sRGB-encoded grey (0-255) to linear reflectance, so averaging a dot pattern averages light."""
    c = g.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def find_fiducials(gray):
    """Centres (x, y) in scan px of the four corner marks, in image order TL, TR, BL, BR."""
    from scipy import ndimage as nd
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, 1), np.percentile(g, 99)
    dark = g < (lo + hi) / 2
    lab, n = nd.label(dark)
    objs = nd.find_objects(lab)
    H, W = g.shape
    cands = []
    for i, sl in enumerate(objs, 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (0.012 * max(H, W) < max(h, w) < 0.08 * max(H, W)) or not 0.75 < h / w < 1.33:
            continue
        m = lab[sl] == i
        filled = nd.binary_fill_holes(m)
        area, farea = m.sum(), filled.sum()
        hole = 1 - area / farea
        if not (0.08 < hole < 0.35 and farea > 0.7 * h * w):
            continue
        ys, xs = np.nonzero(m)
        cands.append((sl[1].start + xs.mean(), sl[0].start + ys.mean(), farea))
    if len(cands) < 4:
        raise SystemExit(f'found {len(cands)} corner marks, need 4: is the whole page on the scan, '
                         'square on the glass, and not scaled to fit?')
    cands.sort(key=lambda c: -c[2])
    med = np.median([c[2] for c in cands[:4]])
    cands = [c for c in cands if 0.6 * med < c[2] < 1.6 * med]
    pts = np.array([(c[0], c[1]) for c in cands])
    corners = [(0, 0), (W, 0), (0, H), (W, H)]
    out = []
    for cx, cy in corners:                     # the mark nearest each image corner
        out.append(tuple(pts[np.argmin(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))]))
    if len(set(out)) < 4:
        raise SystemExit('could not tell the four corner marks apart')
    return out


def _file_dark(sh):
    return (sh.ink > 0.5).astype(np.float32)


def _measure_all(E, sample, step):
    res = []
    for e in E:
        if 'meas' not in e:
            continue
        pts = _grid(e['meas'], step)
        dark = sample(pts[..., 0], pts[..., 1])
        res.append(_value(e['meas'], dark, step))
    return res


def analyze(scan_path, out_dir, dpi=None, page_dpi=600):
    from scipy import ndimage as nd
    os.makedirs(out_dir, exist_ok=True)
    im = Image.open(scan_path)
    sdpi = dpi or (im.info.get('dpi') or (None,))[0]
    gray = np.asarray(im.convert('L'), np.float32)
    fid_img = find_fiducials(gray)
    lin = _to_linear(gray)
    E = layout()
    F = fiducials()
    page_pts = [F[k] for k in ('TL', 'TR', 'BL', 'BR')]

    # the page may lie on the glass any way round: try the four turns and keep the one whose patches match
    sh = make(page_dpi)
    fdark = _file_dark(sh)
    ppm = page_dpi / 25.4
    small = nd.zoom(fdark, 0.5 / ppm, order=1)          # 2 mm cells
    gy, gx = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    cells = np.stack([(gx + 0.5) * 2.0, (gy + 0.5) * 2.0], -1)
    order = [0, 1, 3, 2]                                 # TL TR BR BL around the page
    px_mm = np.hypot(*(np.array(fid_img[1]) - fid_img[0])) / (page_pts[1][0] - page_pts[0][0])
    lin_soft = nd.gaussian_filter(lin, 0.8 * px_mm)      # average the screens out before comparing
    best = None
    for r in range(4):
        img_pts = [fid_img[order[(order.index(i) + r) % 4]] for i in range(4)]
        Hm = _homography(page_pts, img_pts)
        q = _apply_h(Hm, cells)
        v = _bilinear(lin_soft, q[..., 0], q[..., 1])
        c = np.corrcoef(-v.ravel(), small.ravel())[0, 1]
        if best is None or c > best[0]:
            best = (c, r, Hm, img_pts)
    corr, turn, Hm, img_pts = best

    def scan_sample(x, y, Hm=Hm):
        q = _apply_h(Hm, np.stack([x, y], -1))
        return _bilinear(lin, q[..., 0], q[..., 1])

    # paper white and solid black references (linear reflectance)
    ref = {e['name']: e['meas'] for e in E if e.get('row') == 'ref' and 'meas' in e}
    scan_px_mm = np.hypot(*(np.array(img_pts[1]) - img_pts[0])) / (page_pts[1][0] - page_pts[0][0])
    step = min(0.5 / scan_px_mm, 0.05)                   # half a scan pixel, at most 0.05 mm
    Lw = float(np.median(scan_sample(*np.moveaxis(_grid(ref['white'], step), -1, 0))))
    Lb = float(np.median(scan_sample(*np.moveaxis(_grid(ref['black'], step), -1, 0))))

    def scan_dark(x, y):
        return np.clip((Lw - scan_sample(x, y)) / max(Lw - Lb, 1e-6), -0.2, 1.2)

    def file_dark(x, y):
        return _bilinear(fdark, x * ppm - 0.5, y * ppm - 0.5)

    fstep = 0.5 / ppm
    fv = _measure_all(E, file_dark, fstep)
    sv = _measure_all(E, scan_dark, step)
    meas_E = [e for e in E if 'meas' in e]

    # scale: the marks' distances on the scan against the page, when the scan says its dpi
    lines = []
    dist = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1]))   # noqa: E731
    o = [img_pts[i] for i in range(4)]
    wpx, hpx = (dist(o[0], o[1]) + dist(o[2], o[3])) / 2, (dist(o[0], o[2]) + dist(o[1], o[3])) / 2
    wmm, hmm = page_pts[1][0] - page_pts[0][0], page_pts[2][1] - page_pts[0][1]
    lines.append(f'AI Brush pen/tone print test v{VERSION}: scan report for {os.path.basename(scan_path)}')
    lines.append(f'scan {gray.shape[1]}x{gray.shape[0]} px, page turned {turn * 90} deg, layout match r={corr:.2f}'
                 + ('  (LOW: is this the right page?)' if corr < 0.6 else ''))
    if sdpi:
        sx, sy = wpx / sdpi * 25.4 / wmm, hpx / sdpi * 25.4 / hmm
        lines.append(f'scale at {sdpi:g} dpi: across {sx * 100:.2f}%, down {sy * 100:.2f}% of true size'
                     + ('  (printed scaled: print at 100%/Actual size)' if abs(sx - 1) > 0.01 or abs(sy - 1) > 0.01
                        else '  (prints at true size)'))
    else:
        lines.append('scan has no dpi tag: scale not checked (pass --dpi)')
    sk = np.degrees(np.arctan2(o[1][1] - o[0][1], o[1][0] - o[0][0]))
    sk = (sk + 45) % 90 - 45
    lines.append(f'skew {sk:.2f} deg; paper white {Lw * 100:.1f}% reflectance, solid black {Lb * 100:.1f}%'
                 f' (contrast {Lw / max(Lb, 1e-4):.0f}:1)')
    lines.append('')
    lines.append('Values: "file" is the ink the PNG holds; "print" is what came back from paper, on a 0 (paper) to '
                 '100 (solid black) scale.')

    rows = {}
    for e, a, b in zip(meas_E, fv, sv):
        rows.setdefault(e['row'], []).append((e, a, b))

    lines.append('\n== Tone steps: nominal level -> file% -> print% ==')
    tone_curves = {}
    for name, *_ in TONE_ROWS:
        r = rows[name]
        cells = '  '.join(f'{e["nominal"] * 100:g}:{a * 100:.0f}:{max(b, 0) * 100:.0f}' for e, a, b in r)
        tone_curves[name] = [(a, b) for e, a, b in r]
        gain = [b - a for e, a, b in r if 0.4 <= e['nominal'] <= 0.6]
        lost = [e['nominal'] for e, a, b in r if a > 0.01 and b < 0.35 * a]
        empty = [e['nominal'] for e, a, b in r if a <= 0.01]
        full = [e['nominal'] for e, a, b in r if b > 0.95 and e['nominal'] < 0.95]
        note = f'gain at 50%: {np.mean(gain) * 100:+.0f}' if gain else ''
        if lost:
            note += f'; drops out at {max(lost) * 100:g}% and below'
        if empty:
            note += f'; the file itself has no ink at {max(empty) * 100:g}% (screen too coarse for it)'
        if full:
            note += f'; reads as solid black (over 95) from {min(full) * 100:g}%'
        lines.append(f'{name:14s} {cells}')
        lines.append(f'{"":14s} {note}')

    lines.append('\n== Line widths (mm): nominal / file / print ==')
    width_curves = {}
    for name in ['horizontal', 'vertical', 'diagonal', 'white in black']:
        r = rows[name]
        width_curves[name] = [(e['nominal'], a, b) for e, a, b in r]
        lines.append(f'{name:15s} ' + '  '.join(f'{e["nominal"]:g}/{a:.2f}/{max(b, 0):.2f}' for e, a, b in r))
        empty = [e['nominal'] for e, a, b in r if a < 0.01]
        gone = [e['nominal'] for e, a, b in r if a >= 0.01 and b < 0.3 * a]
        what = 'white lines' if name == 'white in black' else 'lines'
        if empty:
            lines.append(f'{"":15s} the file itself has no {name} line at {max(empty):g} mm (under half a printer dot)')
        if gone:
            lines.append(f'{"":15s} {what} {max(gone):g} mm and thinner '
                         + ('fill in' if name == 'white in black' else 'vanish') + ' on paper')

    lines.append('\n== Engine pens: pressure -> nominal / print width (mm), middle of the stroke ==')
    for name in PEN_NAMES:
        r = rows[name]
        lines.append(f'{name:10s} ' + '  '.join(f'{e["pressure"]:g}: {e["nominal"]:.2f}/{b:.2f}' for e, a, b in r))

    lines.append('\n== Gradients and hatching: file -> print, left to right (24 steps) ==')
    for name in [n for n in rows if n.startswith('gradient') or n.startswith('hatch')]:
        (e, a, b), = rows[name]
        lines.append(f'{name:15s} file ' + ' '.join(f'{v * 100:3.0f}' for v in a))
        lines.append(f'{"":15s} print' + ' '.join(f'{max(v, 0) * 100:3.0f}' for v in b))

    lines.append('\n== Overlapping tones (moire check): file% / print% ==')
    for e, a, b in rows['moire']:
        lines.append(f'{e["name"]:15s} {a * 100:.0f} / {b * 100:.0f}   (look at compare-refs.png for a beat pattern)')

    lines.append('\n== Gratings (resolution): file% / print% (a grating that prints near 0 or 100 has merged) ==')
    for e, a, b in rows['grating']:
        lines.append(f'{e["name"]:15s} {a * 100:.0f} / {b * 100:.0f}')
    lines.append('Lettering sizes: judge by eye in compare-detail.png and on paper.')

    with open(os.path.join(out_dir, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(out_dir, 'measurements.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['row', 'item', 'nominal', 'file', 'print'])
        for e, a, b in zip(meas_E, fv, sv):
            item = e.get('name') or e.get('pen') or ''
            if isinstance(a, list):
                for i, (x, y) in enumerate(zip(a, b)):
                    w.writerow([e['row'], f'step {i + 1}/{len(a)}', f'{(i + 0.5) / len(a):.3f}', f'{x:.4f}', f'{y:.4f}'])
            else:
                w.writerow([e['row'], item, f'{e.get("nominal", "")}', f'{a:.4f}', f'{b:.4f}'])

    _charts(tone_curves, width_curves, os.path.join(out_dir, 'curves.png'))
    _compare(sh, scan_sample, Lw, Lb, page_dpi, out_dir)
    print('\n'.join(lines))
    print(f'\nwrote {out_dir}/report.txt, measurements.csv, curves.png, compare-*.png')
    return lines


def _compare(sh, scan_sample, Lw, Lb, page_dpi, out_dir):
    """File and scan of each section side by side, the scan mapped onto the page grid at the file's dpi."""
    ppm = page_dpi / 25.4
    E = layout()
    ys = [e['xy'][1] for e in E if e['type'] == 'text' and e.get('size') == 2.7]
    bands = {'lines': (ys[0] - 1, ys[1] - 1), 'pens': (ys[1] - 1, ys[2] - 1), 'tones': (ys[2] - 1, ys[3] - 1),
             'gradients': (ys[3] - 1, ys[4] - 1), 'refs': (ys[4] - 1, ys[5] - 1), 'detail': (ys[5] - 1, ys[5] + 22)}
    fimg = sh.image(bw=True).convert('L')
    for name, (y0, y1) in bands.items():
        x0, x1 = 4.0, PAGE_MM[0] - 4.0
        a = fimg.crop((int(x0 * ppm), int(y0 * ppm), int(x1 * ppm), int(y1 * ppm)))
        Y, X = np.mgrid[0:a.height, 0:a.width].astype(np.float32)
        v = scan_sample(x0 + (X + 0.5) / ppm, y0 + (Y + 0.5) / ppm)
        v = np.clip((v - Lb) / max(Lw - Lb, 1e-6), 0, 1)
        g = np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055) * 255
        b = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))
        out = Image.new('L', (a.width, 2 * a.height + 40), 255)
        out.paste(a, (0, 0))
        out.paste(b, (0, a.height + 40))
        d = ImageDraw.Draw(out)
        f = _font(28, True)
        d.text((10, a.height + 6), 'above: file   below: scan (levels stretched paper..black)', fill=0, font=f)
        out.save(os.path.join(out_dir, f'compare-{name}.png'), dpi=(page_dpi, page_dpi))


SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600']
INKC, MUTED, GRID = (26, 26, 26), (110, 110, 110), (225, 225, 225)


def _charts(tone_curves, width_curves, path):
    """Three small multiples: dot tones, line/noise tones (file -> print coverage), line widths (file -> print)."""
    S, pad = 520, 70
    im = Image.new('RGB', (3 * (S + pad) + pad, S + 2 * pad + 60), 'white')
    d = ImageDraw.Draw(im)
    f, fb = _font(17, False), _font(20, True)
    dots = {k: v for k, v in tone_curves.items() if k.startswith('dot')}
    rest = {k: v for k, v in tone_curves.items() if not k.startswith('dot')}
    wmax = max(max(a, b) for v in width_curves.values() for _, a, b in v) * 1.05
    panels = [('Dot tones: file -> print (%)', dots, 1.0, 100), ('Line and noise tones (%)', rest, 1.0, 100),
              ('Line widths: file -> print (mm)', {k: [(a, b) for _, a, b in v] for k, v in width_curves.items()},
               wmax, 1)]
    for p, (title, series, vmax, mul) in enumerate(panels):
        ox, oy = pad + p * (S + pad), pad + 20
        d.text((ox, oy - 50), title, fill=INKC, font=fb)
        for t in np.linspace(0, vmax, 5):
            q = t / vmax * S
            d.line([(ox, oy + S - q), (ox + S, oy + S - q)], fill=GRID)
            d.line([(ox + q, oy), (ox + q, oy + S)], fill=GRID)
            lab = f'{t * mul:.0f}' if mul == 100 else f'{t:.2f}'
            d.text((ox - 8 - d.textlength(lab, font=f), oy + S - q - 9), lab, fill=MUTED, font=f)
            d.text((ox + q - d.textlength(lab, font=f) / 2, oy + S + 6), lab, fill=MUTED, font=f)
        d.line([(ox, oy + S), (ox + S, oy)], fill=(160, 160, 160), width=1)
        d.text((ox + S * 0.6, oy + S * 0.46), 'no change', fill=MUTED, font=f)
        d.text((ox - 50, oy - 24), 'print', fill=MUTED, font=f)
        d.text((ox + S / 2 - 40, oy + S + 30), 'file', fill=MUTED, font=f)
        for i, (name, pts) in enumerate(series.items()):
            col = SERIES[i % len(SERIES)]
            xy = [(ox + a / vmax * S, oy + S - min(max(b, 0), vmax) / vmax * S) for a, b in pts]
            d.line(xy, fill=col, width=2)
            for x, y in xy:
                d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col, outline='white', width=2)
            ly = oy + 34 + i * 24
            d.rectangle([ox + 12, ly + 4, ox + 26, ly + 18], fill=col)
            d.text((ox + 32, ly), name, fill=INKC, font=f)
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make', help='draw the test page as a 1-bit PNG for printing at 100%')
    m.add_argument('--out', default='printtest.png')
    m.add_argument('--dpi', type=float, default=600)
    a2 = sub.add_parser('analyze', help='measure a scan of the printed page')
    a2.add_argument('scan')
    a2.add_argument('--out', default='printtest-report')
    a2.add_argument('--dpi', type=float, default=None, help="the scan's dpi, when the file does not say")
    a2.add_argument('--page-dpi', type=float, default=600, help='the dpi the printed page was made at (make --dpi)')
    a = ap.parse_args()
    if a.cmd == 'make':
        sh = make(a.dpi, a.out)
        print(f'{a.out}: {sh.W}x{sh.H} px at {a.dpi:g} dpi ({PAGE_MM[0]} x {PAGE_MM[1]} mm). '
              'Print at 100% / Actual size.')
    else:
        analyze(a.scan, a.out, a.dpi, a.page_dpi)


if __name__ == '__main__':
    main()
