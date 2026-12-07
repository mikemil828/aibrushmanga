"""Screentone: dot, line, noise and stipple screens laid over a mask, as if cut from a tone sheet with a knife.

A tone sheet has a fixed grid. Two calls with the same lpi/angle/phase line up exactly, like one sheet of
tone cut into pieces. `level` (0-1) is the printed ink fraction: 0.1 = light 10 % dots, 0.5 = checkerboard,
0.8 = white holes in black. `lpi` is lines per inch, a physical size, so the dots keep their size in mm at any
scale. Classic tones: 50-65 lpi. On a screen-size draft (8 px/mm) 27-42 lpi reads better.
"""
import numpy as np

from . import cache
from .settings import configurable

_LUT = {}


def _spot_lut(kind):
    if kind in _LUT:
        return _LUT[kind]
    g = (np.arange(256) + 0.5) / 256
    u, v = np.meshgrid(g, g)
    f = _spot(kind, u, v).ravel()
    f.sort()
    _LUT[kind] = f
    return f


def _spot(kind, u, v):
    if kind == 'dot':
        return 0.5 * (np.cos(2 * np.pi * u) + np.cos(2 * np.pi * v))
    if kind == 'line':
        return np.cos(2 * np.pi * u)
    raise ValueError(kind)


def _threshold(kind, level):
    f = _spot_lut(kind)
    q = np.clip(1.0 - np.asarray(level, np.float32), 0, 1)
    return np.interp(q, np.linspace(0, 1, len(f)), f).astype(np.float32)


def screen(level, shape, px_per_mm, lpi=42.0, angle=45.0, kind='dot', phase=(0.0, 0.0), origin=(0, 0), k=1.0,
           snap=False):
    """Ink coverage of a screen for a level map (scalar or array the size of `shape`).

    snap -- for 1-bit print: the screen is first nudged to a whole-pixel cell (snap_screen), and each
            pixel of the cell gets its own rank, so a level inks the same pixels in every cell (a
            threshold matrix). Coverage is then 0 or 1 and steps by one pixel per cell.
    """
    if snap:
        lpi, angle = snap_screen(lpi, angle, px_per_mm)
    H, W = shape
    period = 25.4 / lpi * px_per_mm
    a = np.deg2rad(angle)
    ca, sa = np.cos(a), np.sin(a)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    X += 0.5 + origin[0] * k
    Y += 0.5 + origin[1] * k
    u = (X * ca + Y * sa) / period + phase[0]
    v = (-X * sa + Y * ca) / period + phase[1]
    if snap:
        return _ranked(kind, u, v, level)
    f = _spot(kind, u, v).astype(np.float32)
    if kind == 'dot':
        g = (np.pi / period) * np.sqrt(np.sin(2 * np.pi * u) ** 2 + np.sin(2 * np.pi * v) ** 2)
    else:
        g = (2 * np.pi / period) * np.abs(np.sin(2 * np.pi * u))
    g = np.maximum(g, 0.35 * np.pi / period).astype(np.float32)   # flat spots of the spot function
    lv = np.asarray(level, np.float32)
    T = _threshold(kind, lv)
    cov = np.clip((f - T) / g + 0.5, 0, 1)
    cov = np.where(lv <= 0.003, 0.0, np.where(lv >= 0.997, 1.0, cov))
    return cov.astype(np.float32)


def _ranked(kind, u, v, level):
    # cell position of each pixel, rounded so that every cell repeats exactly
    ku = np.round(np.mod(u, 1.0) * 4096).astype(np.int64) % 4096
    kv = np.round(np.mod(v, 1.0) * 4096).astype(np.int64) % 4096
    if kind == 'line':
        kv[:] = 0                                   # a line inks whole rows at once
    key = ku * 4096 + kv
    uk, inv = np.unique(key, return_inverse=True)
    fu, fv = (uk // 4096) / 4096.0, (uk % 4096) / 4096.0
    f = _spot(kind, fu, fv)
    tie = ((uk * 2654435761) % 1000003) / 1000003.0   # fixed order among equal spot values
    order = np.lexsort((tie, -f))                     # highest spot value inks first
    rank = np.empty(len(uk), np.float64)
    rank[order] = (np.arange(len(uk)) + 0.5) / len(uk)
    thr = rank[inv.reshape(u.shape)]
    lv = np.asarray(level, np.float32)
    return (thr < lv).astype(np.float32)


def snap_screen(lpi, angle, px_per_mm):
    """Nudge a screen so its cell steps a whole number of pixels: (lpi, angle) closest to the asked ones.

    For 1-bit print output. A cell that steps a fractional number of pixels thresholds into dots of
    slowly varying shape, which a laser printer shows as a woven pattern; a whole-pixel cell repeats
    exactly. At 600 dpi a 60 lpi 45-degree screen becomes 60.6 lpi, a change no one can see.
    """
    period = 25.4 / lpi * px_per_mm
    a = np.deg2rad(angle)
    p, q = int(round(period * np.cos(a))), int(round(period * np.sin(a)))
    if p == 0 and q == 0:
        return lpi, angle
    return 25.4 * px_per_mm / float(np.hypot(p, q)), float(np.degrees(np.arctan2(q, p)))


def noise_screen(level, shape, px_per_mm, grain_mm=0.12, seed=0):
    """Sand / stipple tone: random grains, density = level."""
    H, W = shape
    rng = np.random.default_rng(seed)
    gpx = max(grain_mm * px_per_mm, 1.0)
    h, w = int(np.ceil(H / gpx)) + 1, int(np.ceil(W / gpx)) + 1
    r = rng.random((h, w)).astype(np.float32)
    yy = (np.arange(H) / gpx).astype(int)
    xx = (np.arange(W) / gpx).astype(int)
    r = r[yy][:, xx]
    return (r < np.asarray(level, np.float32)).astype(np.float32)


@configurable('tone')
def tone(sheet, mask=None, level=0.3, lpi=42.0, angle=45.0, kind='dot', phase=(0.0, 0.0), mode='ink', seed=0,
         grain_mm=0.12, soft_mm=0.0, stipple_mm=0.3):
    """Lay screentone over `mask` on the sheet.

    level -- a number, or an array at base resolution (a gradient or a tone map); a tuple (lo, hi, (x0, y0),
             (x1, y1)) makes a linear gradient from lo at the first point to hi at the second.
    kind  -- 'dot', 'line', 'noise' or 'stipple'. For 'line', angle is the direction the lines step across:
             angle=90 gives horizontal lines (still water), angle=0 vertical ones. 'stipple' is pen stipple:
             round dots spread evenly but without a grid (blue noise); stipple_mm is the dot spacing
             (0.2-0.35 mm reads like hand stipple; passing grain_mm != 0.12 also sets it for compatibility).
    mode  -- 'ink' lays the tone; 'white' scrapes tone and ink away (tone scratching for highlights).
    soft_mm -- 0 = a hard edge, cut with a knife. Above 0 the tone fades out toward the mask's edge over this
             many mm (a soft shadow, like gradation tone).
    """
    lvl_arg = level
    if isinstance(level, tuple) and len(level) == 4:
        lvl_arg = {'gradient': [float(level[0]), float(level[1]), list(map(float, level[2])),
                                list(map(float, level[3]))]}
    elif isinstance(level, np.ndarray):
        lvl_arg = {'file': sheet._save_array(level.astype(np.float32), 'level')}
    else:
        lvl_arg = float(level)
    stip_arg = None
    if kind == 'stipple':
        # prefer explicit stipple_mm (or [tone] stipple_mm); fall back to legacy grain_mm override when != 0.12
        stip_arg = stipple_mm if stipple_mm != 0.3 else (grain_mm if grain_mm != 0.12 else stipple_mm)
    sheet._log({'op': 'tone', 'mask': sheet._arg_mask(mask, 'tonemask'), 'level': lvl_arg, 'lpi': lpi,
                'angle': angle, 'kind': kind, 'phase': list(phase), 'mode': mode, 'seed': seed,
                'grain_mm': grain_mm,
                **({'soft_mm': soft_mm} if soft_mm else {}),
                **({'stipple_mm': stip_arg} if stip_arg is not None else {})})
    sheet._n += 1
    sheet.stats['tones'] += 1
    _tone(sheet, mask, level, lpi, angle, kind, phase, mode, seed, grain_mm, soft_mm, stip_arg)


def _level_array(sheet, level, region=None):
    if isinstance(level, dict) and 'gradient' in level:
        level = tuple(level['gradient'])
    if isinstance(level, tuple) and len(level) == 4:
        lo, hi, (x0, y0), (x1, y1) = level
        ry0, ry1, rx0, rx1 = (0, sheet.H, 0, sheet.W) if region is None else region
        Y, X = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float32)
        X /= sheet.k
        Y /= sheet.k
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((X - x0) * dx + (Y - y0) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
        return lo + (hi - lo) * t
    if isinstance(level, np.ndarray):
        a = sheet.raster(level)
        if region is not None:
            ry0, ry1, rx0, rx1 = region
            return a[ry0:ry1, rx0:rx1]
        return a
    return float(level)


def _tone(sheet, mask, level, lpi, angle, kind, phase, mode, seed, grain_mm, soft_mm=0.0, stipple_mm=None):
    m = sheet.mask(mask)
    win = getattr(sheet, '_win', None)
    if win is not None:                                  # quick-try window: only that part of the mask
        wx0, wy0, wx1, wy1 = win
        ys, xs = np.nonzero(m[wy0:wy1, wx0:wx1] > 0.001)
        ys, xs = ys + wy0, xs + wx0
    else:
        ys, xs = np.nonzero(m > 0.001)
    if len(ys) == 0:
        return
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    lv = _level_array(sheet, level, region=(y0, y1, x0, x1))
    shape = (y1 - y0, x1 - x0)
    if soft_mm and soft_mm > 0:
        lv = lv * _edge_fade(m[y0:y1, x0:x1], soft_mm * sheet.ppm)
    if kind == 'noise':
        cov = _noise_region(sheet, lv, grain_mm, seed, y0, y1, x0, x1)
    elif kind == 'stipple':
        spacing = stipple_mm if stipple_mm is not None else (0.3 if grain_mm == 0.12 else grain_mm)
        cov = _stipple_region(sheet, lv, spacing, seed, y0, y1, x0, x1)
        if getattr(sheet, 'snap_screens', False):
            cov = (cov >= 0.5).astype(np.float32)
    else:
        cov = screen(lv, shape, sheet.ppm, lpi, angle, kind, phase, origin=(x0 / sheet.k, y0 / sheet.k), k=sheet.k,
                     snap=getattr(sheet, 'snap_screens', False))
    cov = cov * m[y0:y1, x0:x1]
    sheet._put(cov, x0, y0, mode)


def _edge_fade(m, soft_px):
    """0 at the mask's edge rising to 1 at `soft_px` inside it (smoothstep), for soft-edged tone."""
    from scipy import ndimage as nd
    inside = np.pad(m > 0.5, 1)
    d = nd.distance_transform_edt(inside)[1:-1, 1:-1]
    t = np.clip(d / max(soft_px, 1e-6), 0, 1).astype(np.float32)
    return t * t * (3 - 2 * t)


def _noise_region(sheet, lv, grain_mm, seed, y0, y1, x0, x1):
    # grains fixed in mm on the sheet, so the same seed gives the same sand at any scale
    gpx = max(grain_mm * sheet.ppm, 1.0)
    gy0, gy1 = int(y0 / gpx), int(np.ceil(y1 / gpx)) + 1
    gx0, gx1 = int(x0 / gpx), int(np.ceil(x1 / gpx)) + 1
    rng = np.random.default_rng(seed)
    full_h, full_w = int(np.ceil(sheet.H / gpx)) + 1, int(np.ceil(sheet.W / gpx)) + 1
    r = rng.random((full_h, full_w)).astype(np.float32)[gy0:gy1, gx0:gx1]
    yy = (np.arange(y0, y1) / gpx).astype(int) - gy0
    xx = (np.arange(x0, x1) / gpx).astype(int) - gx0
    r = r[np.clip(yy, 0, r.shape[0] - 1)][:, np.clip(xx, 0, r.shape[1] - 1)]
    return (r < lv).astype(np.float32)


# ------------------------------------------------------------------ stipple
_BLUE = {}


@cache.disk
def _blue_noise_build(n, sigma):
    from scipy import ndimage as nd
    rng = np.random.default_rng(12345)
    on = np.zeros((n, n), bool)
    rank = np.zeros((n, n), np.float32)
    energy = rng.random((n, n)) * 1e-6
    for i in range(n * n):
        e = np.where(on, np.inf, energy)
        y, x = np.unravel_index(int(np.argmin(e)), e.shape)
        on[y, x] = True
        rank[y, x] = (i + 0.5) / (n * n)
        imp = np.zeros((n, n)); imp[y, x] = 1.0
        energy = energy + nd.gaussian_filter(imp, sigma, mode='wrap')
    return rank


def blue_noise(n=32, sigma=1.5):
    """An n x n rank matrix (0..1) whose first k points of any count are spread evenly (void and cluster).

    Each next point goes where the points so far are thinnest (lowest Gaussian energy, wrapping round the tile),
    so any level picks an even subset: no clumps and no holes, unlike white noise."""
    key = (int(n), float(sigma))
    if key not in _BLUE:
        _BLUE[key] = _blue_noise_build(*key)
    return _BLUE[key]


def _hash01(a, b, salt):
    h = (a * 73856093) ^ (b * 19349663) ^ (salt * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0x1000000)


_STIP_CAL = {}


def _stipple_dots(t, s, r0):
    """Dot fraction and radius for a stipple parameter t: up to 1 the dots switch on, past 1 they grow."""
    t = np.asarray(t, np.float32)
    p = np.clip(t, 0, 1)
    rad = np.where(t > 1, r0 + (t - 1) * (0.78 * s - r0), r0)
    return p, rad


def _stipple_render(t, y0, y1, x0, x1, s, r0, seed):
    B = blue_noise()
    nb = B.shape[0]
    tf = np.broadcast_to(np.asarray(t, np.float32), (y1 - y0, x1 - x0))
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
    ci0, cj0 = int(np.floor(y0 / s)) - 1, int(np.floor(x0 / s)) - 1
    ci1, cj1 = int(np.floor(y1 / s)) + 2, int(np.floor(x1 / s)) + 2
    I, J = np.mgrid[ci0:ci1, cj0:cj1]
    salt = int(seed) + 7
    jy = (_hash01(I, J, salt) - 0.5) * 0.55
    jx = (_hash01(J, I, salt + 1) - 0.5) * 0.55
    py, px = (I + 0.5 + jy) * s, (J + 0.5 + jx) * s
    rank = B[(I + seed * 7) % nb, (J + seed * 13) % nb]
    yy = np.clip((py - y0).astype(int), 0, y1 - y0 - 1)
    xx = np.clip((px - x0).astype(int), 0, x1 - x0 - 1)
    T = tf[yy, xx]
    p, rad = _stipple_dots(T, s, r0)
    on = (rank < p) & (T > 0.003)
    rad = np.where(on, rad, 0.0)
    cov = np.zeros((y1 - y0, x1 - x0), np.float32)
    gi = np.floor(Y / s).astype(int) - ci0
    gj = np.floor(X / s).astype(int) - cj0
    reach = 1 + int(np.ceil(rad.max() / s)) if rad.size else 1
    for di in range(-reach, reach + 1):
        for dj in range(-reach, reach + 1):
            a, b = np.clip(gi + di, 0, I.shape[0] - 1), np.clip(gj + dj, 0, I.shape[1] - 1)
            d = np.hypot(Y - py[a, b], X - px[a, b])
            cov = np.maximum(cov, np.clip(rad[a, b] - d + 0.5, 0, 1))
    return cov


@cache.disk
def _stipple_calibration_build(s_key, r0_ratio):
    s = float(s_key)
    r0 = float(r0_ratio) * s
    ts = np.linspace(0, 2, 41, dtype=np.float32)
    n = int(max(8 * 32 * s / 8, 96))
    cov = [float(_stipple_render(t, 0, n, 0, n, s, r0, 0).mean()) if t > 0 else 0.0 for t in ts]
    cov = np.maximum.accumulate(np.array(cov, np.float32))
    return ts, cov


def _stipple_calibration(s, r0):
    """Coverage as a function of the stipple parameter, measured once per dot spacing (in px, rounded)."""
    s_key = round(float(s), 2)
    r0_ratio = round(float(r0) / max(float(s), 1e-6), 4)
    key = (s_key, r0_ratio)
    if key not in _STIP_CAL:
        _STIP_CAL[key] = _stipple_calibration_build(s_key, r0_ratio)
    return _STIP_CAL[key]


def _stipple_region(sheet, lv, spacing_mm, seed, y0, y1, x0, x1):
    """Pen stipple: one possible dot per cell of a jittered lattice fixed in mm on the sheet (so replay at any scale
    puts the same dots in the same places). Up to a middle level, dots of one size switch on in blue-noise order
    (evenly spread at every level); past it every dot is on and they grow until they merge. The level is turned
    into that switch-on/grow parameter through a coverage curve measured once per spacing."""
    s = spacing_mm * sheet.ppm
    r0 = 0.36 * s
    ts, cov = _stipple_calibration(s, r0)
    lvf = np.asarray(lv, np.float32)
    t = np.interp(lvf, cov, ts).astype(np.float32)
    out = _stipple_render(t, y0, y1, x0, x1, s, r0, seed)
    out = np.where(np.broadcast_to(lvf, out.shape) >= 0.997, 1.0, out)
    return out.astype(np.float32)
