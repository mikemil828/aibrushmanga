"""A few flat tone values: the published-manga way to shade.

A published page does not step through twenty greys. It picks three or four tone values (paper, a light tone, a
dark tone, black) and holds each flat over a shape. `flat_levels` reads those shapes from a reference:

    lv = flat.flat_levels(ref_grey, n=3)            # lv.index: int map 0..n; lv.tones: tone level per index
    flat.lay(sh, lv, mask=fig, lpi=60)              # each index laid as one even tone

`n` counts the tones between paper and black (n=3: paper, 3 tones, black). The cuts are placed where the
reference's lightness histogram has its gaps (quantile start, then a few k-means steps), the map is smoothed
by a majority filter so no speckle survives, and specks smaller than `min_area` px join their neighbour. Where
the reference is below `black` it is solid black (the black rule); above `paper` it is paper (the white rule).

Where two flat values meet there is still a bare cut: draw a line on it, or give `lay(..., blend_px=)` a width to
fade the lighter value into the darker over that many px (the blend rule).
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd


@dataclass
class Levels:
    index: np.ndarray        # int map: 0 paper, 1..n tones, n+1 black
    tones: list              # tone level per index (0 paper .. 1 black ink), index-aligned
    cuts: list               # lightness cuts used (descending)

    def level_map(self):
        return np.asarray(self.tones, np.float32)[self.index]


def _smooth_index(idx, size, n):
    """Majority filter: each pixel takes the most common index in its neighbourhood."""
    votes = np.stack([nd.uniform_filter((idx == k).astype(np.float32), size) for k in range(n)], 0)
    return votes.argmax(0)


def _drop_specks(idx, min_area, n):
    out = idx.copy()
    for k in range(n):
        lab, m = nd.label(out == k)
        if m == 0:
            continue
        sizes = nd.sum(np.ones_like(lab), lab, np.arange(1, m + 1))
        for i in np.nonzero(sizes < min_area)[0]:
            reg = lab == i + 1
            ring = nd.binary_dilation(reg, iterations=2) & ~reg
            if ring.any():
                out[reg] = np.bincount(out[ring], minlength=n).argmax()
    return out


def flat_levels(ref, n=3, black=0.08, paper=0.85, mask=None, sigma=2.0, size=9, min_area=60, tones=None):
    """Quantise a reference (grey, 1 = white) into paper + `n` flat tones + black. `mask` limits the area read
    (others become paper). `tones`: the n tone levels to lay (default evenly spread between 0.15 and 0.6)."""
    g = np.asarray(ref, np.float32)
    if g.ndim == 3:
        g = g.mean(2)
    if g.max() > 1.5:
        g = g / 255
    gb = nd.gaussian_filter(g, sigma) if sigma > 0 else g
    sel = (gb < paper) & (gb >= black)
    if mask is not None:
        sel &= np.asarray(mask, bool)
    vals = gb[sel]
    cuts = []
    if vals.size and n > 0:
        centres = np.quantile(vals, (np.arange(n) + 0.5) / n)
        for _ in range(8):                             # a few k-means steps on the lightness
            lab = np.abs(vals[:, None] - centres[None]).argmin(1)
            new = np.array([vals[lab == k].mean() if (lab == k).any() else centres[k] for k in range(n)])
            if np.allclose(new, centres, atol=1e-4):
                break
            centres = new
        centres = np.sort(centres)[::-1]               # light to dark
        cuts = [(centres[k] + centres[k + 1]) / 2 for k in range(n - 1)]
    idx = np.zeros(g.shape, int)
    idx[sel] = 1
    for c in cuts:                                      # step 1..n: lighter tone first
        idx[sel & (gb < c)] += 1
    dark = (gb < black) if mask is None else ((gb < black) & np.asarray(mask, bool))
    idx[dark] = n + 1
    nn = n + 2
    if size > 1:
        idx = _smooth_index(idx, size, nn)
        idx[dark & (idx == 0)] = n + 1
    idx = _drop_specks(idx, min_area, nn)
    tones = list(tones) if tones is not None else list(np.linspace(0.15, 0.6, n))
    return Levels(idx, [0.0] + tones + [1.0], [float(c) for c in cuts])


def lay(sh, lv, mask=None, lpi=60, angle=45.0, kind='dot', blend_px=0, seed=0):
    """Lay each tone index of `lv` as one flat tone (index 0 = paper is left; the last = solid black, filled).
    `mask`: only inside this. blend_px > 0 fades each darker tone in over that many px (a gradual blend)."""
    from .tone import tone as _tonefn
    n = len(lv.tones) - 1
    base = np.asarray(mask, bool) if mask is not None else np.ones(lv.index.shape, bool)
    for k in range(1, n):
        m = (lv.index == k) & base
        if m.any():
            if blend_px > 0:
                _tonefn(sh, m, lv.tones[k], lpi, angle, kind, seed=seed + k, soft_mm=blend_px / sh.ppm)
            else:
                _tonefn(sh, m, lv.tones[k], lpi, angle, kind, seed=seed + k)
    black = (lv.index == n) & base
    if black.any():
        sh.fill(black)
    return lv


def report(lv):
    """Share of the area at each value, as plain text."""
    names = ['paper'] + [f'tone {k}' for k in range(1, len(lv.tones) - 1)] + ['black']
    return ', '.join(f'{nm} {np.mean(lv.index == i):.0%}' for i, nm in enumerate(names))
