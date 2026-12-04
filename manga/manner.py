"""Measure a manner from a sample, instead of guessing it.

    python -m manga.manner sample.png [--dark 0.35]

`measure(img)` looks at a sample drawing (your own, or one you hold rights to; a scan or a render, dark ink on
light paper) and returns what a hand did in it:

  width_mm / length_mm  -- median and 10th..90th percentile of line width and of stroke length (see `px_per_mm`)
  direction             -- dominant stroke angle in degrees (0 = horizontal, 90 = vertical, counter-clockwise on
                           screen up) and how strongly the strokes line up (0 random .. 1 all parallel)
  angle_hist            -- share of line length in 12 bins of 15 degrees
  palette               -- grey levels the picture really uses (up to `levels`), each with its share of area;
                           flat tones show as a few peaks, soft shading as a smear
  ink, paper            -- share of solid ink and of plain paper
  suggest               -- a dict to set from it: pens (nearest engine pen for the median width), taper, tone
                           levels, hatch angle, and a plain-language line per measurement

`tools.manner` is this function. Use it before the first stroke on any sample of the target manner, and again on
the drawing to see how far it is from the sample (`compare(sample, drawn)`).
"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from .pens import PENS


def _grey(img):
    if isinstance(img, (str, bytes)) or hasattr(img, '__fspath__'):
        img = Image.open(img)
    if isinstance(img, Image.Image):
        return np.asarray(img.convert('L'), np.float32) / 255
    a = np.asarray(img, np.float32)
    if a.ndim == 3:
        a = a.mean(2)
    return a / 255 if a.max() > 1.5 else a


def _thin(mask):
    """One-pixel centre line of a binary mask (Zhang-Suen free: ridge of the distance transform)."""
    dt = nd.distance_transform_edt(mask)
    ridge = (dt >= nd.maximum_filter(dt, 3) - 1e-6) & (dt > 0.5) & mask
    return ridge, dt


def measure(img, px_per_mm=8.0, dark=0.35, min_len_px=6, levels=6):
    g = _grey(img)
    ink = g < dark
    ridge, dt = _thin(ink)
    # solid black masses are not strokes: keep the parts whose half-width is small next to their length
    lab, n = nd.label(ridge, structure=np.ones((3, 3)))
    sizes = nd.sum(ridge, lab, np.arange(1, n + 1)) if n else np.array([])
    widths, lengths = [], []
    for i in range(n):
        L = sizes[i]
        if L < min_len_px:
            continue
        w = 2 * np.median(dt[lab == i + 1])
        if w > L:                                       # a blob, not a stroke
            continue
        widths.append(w); lengths.append(L)
    widths, lengths = np.asarray(widths) / px_per_mm, np.asarray(lengths) / px_per_mm
    # direction: structure tensor of the ink lines
    gs = nd.gaussian_filter(g, 1.2)
    gy, gx = np.gradient(gs)
    m = ink & (nd.binary_erosion(ink, iterations=1) == False) | ridge
    w8 = nd.gaussian_filter(m.astype(np.float32), 1.5)
    Jxx, Jyy, Jxy = (nd.gaussian_filter(a, 6) for a in (gx * gx * w8, gy * gy * w8, gx * gy * w8))
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)              # gradient direction
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-9)
    sel = ridge & (Jxx + Jyy > 1e-8)
    ang = (np.degrees(th[sel]) + 90.0) % 180.0              # stroke runs across the gradient
    ang = (180 - ang) % 180                                  # screen y points down: flip to counter-clockwise
    hist = np.histogram(ang, bins=12, range=(0, 180))[0].astype(float)
    hist = hist / max(hist.sum(), 1)
    if len(ang):
        z = np.exp(2j * np.radians(ang)).mean()
        dom, align = (np.degrees(np.angle(z)) / 2) % 180, float(abs(z))
    else:
        dom, align = 0.0, 0.0
    # palette: peaks of the grey histogram weighted by area
    h, edges = np.histogram(g, bins=64, range=(0, 1))
    hs = nd.gaussian_filter1d(h.astype(float), 1.0)
    peaks = [i for i in range(1, 63) if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hs[i] > hs.sum() * 0.01]
    peaks = sorted(peaks, key=lambda i: -hs[i])[:levels]
    pal = sorted(((float((edges[i] + edges[i + 1]) / 2), float(hs[max(i - 2, 0):i + 3].sum() / hs.sum()))
                  for i in peaks))
    out = dict(width_mm=_pct(widths), length_mm=_pct(lengths), direction=float(dom), alignment=align,
               angle_hist=hist.tolist(), palette=pal, ink=float((g < 0.1).mean()), paper=float((g > 0.95).mean()),
               strokes=int(len(widths)), px_per_mm=px_per_mm)
    out['suggest'] = suggest(out)
    return out


def _pct(a):
    if len(a) == 0:
        return dict(median=0.0, p10=0.0, p90=0.0)
    return dict(median=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)))


def suggest(m):
    """Engine settings and plain sentences from a measurement."""
    w = m['width_mm']['median']
    pens = sorted(PENS.values(), key=lambda p: abs((p.min_mm + p.max_mm) / 2 - w))
    pen = pens[0].name if pens else 'g_pen'
    L = m['length_mm']
    notes = [f"line width about {w:.2f} mm (10-90%: {m['width_mm']['p10']:.2f} to {m['width_mm']['p90']:.2f}): "
             f"nearest engine pen {pen}",
             f"strokes about {L['median']:.1f} mm long (10-90%: {L['p10']:.1f} to {L['p90']:.1f})"]
    if m['alignment'] > 0.5:
        notes.append(f"strokes run mostly at {m['direction']:.0f} degrees (alignment {m['alignment']:.2f}): "
                     f"hatch at that angle")
    else:
        notes.append(f"no dominant direction (alignment {m['alignment']:.2f}): strokes follow the forms")
    flat = [p for p in m['palette'] if p[1] > 0.04]
    notes.append(f"{len(flat)} grey levels carry the area: " + ', '.join(f'{v:.2f} ({s:.0%})' for v, s in flat))
    return dict(pen=pen, hatch_angle=m['direction'], stroke_len_mm=L['median'], width_mm=w,
                tone_levels=[1 - v for v, s in flat], notes=notes)


def compare(sample, drawn, px_per_mm=8.0, **kw):
    """Measure both and say where the drawing departs from the sample (width, stroke length, direction, levels)."""
    a, b = measure(sample, px_per_mm, **kw), measure(drawn, px_per_mm, **kw)
    notes = []
    for key, name in (('width_mm', 'line width'), ('length_mm', 'stroke length')):
        ra = b[key]['median'] / max(a[key]['median'], 1e-6)
        if ra < 0.7 or ra > 1.4:
            notes.append(f"{name}: drawing {b[key]['median']:.2f} mm vs sample {a[key]['median']:.2f} mm "
                         f"({ra:.1f}x): {'too heavy' if ra > 1 else 'too fine'}"
                         if key == 'width_mm' else
                         f"{name}: drawing {b[key]['median']:.1f} mm vs sample {a[key]['median']:.1f} mm "
                         f"({ra:.1f}x): {'too long' if ra > 1 else 'too short, painting pixels?'}")
    da = abs((a['direction'] - b['direction'] + 90) % 180 - 90)
    if a['alignment'] > 0.5 and da > 25:
        notes.append(f"direction: drawing {b['direction']:.0f} vs sample {a['direction']:.0f} degrees")
    if abs(a['ink'] - b['ink']) > 0.05:
        notes.append(f"solid ink share: drawing {b['ink']:.0%} vs sample {a['ink']:.0%}")
    if abs(a['paper'] - b['paper']) > 0.1:
        notes.append(f"plain paper share: drawing {b['paper']:.0%} vs sample {a['paper']:.0%}")
    return dict(sample=a, drawn=b, notes=notes or ['the drawing sits within the sample\'s manner'])


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    dk = float(sys.argv[sys.argv.index('--dark') + 1]) if '--dark' in sys.argv else 0.35
    r = measure(sys.argv[1], dark=dk)
    for n in r['suggest']['notes']:
        print('-', n)
