"""Hatching and cross-hatching: pen strokes laid in parallel rows, densest where the tone map is darkest.

Every hatch line is an ordinary pen stroke (taper, pressure, wobble), journaled one by one, so a hatched area
replays and scales like hand inking. Layers stack the way an inker builds value: first one direction, then a
cross direction only where it must get darker, then a third. When `field=` is given, streamlines bend to follow
the direction field while maintaining even spacing (`spacing_mm`) without bunching or leaving bald spots.
"""
import math

import numpy as np

from .settings import configurable


def _sample(a, x, y):
    H, W = a.shape
    xi = np.clip(np.round(x).astype(int), 0, W - 1)
    yi = np.clip(np.round(y).astype(int), 0, H - 1)
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return np.where(inside, a[yi, xi], 0.0)


@configurable('hatch')
def hatch(sheet, tone, mask=None, pen='maru', angle=45.0, spacing_mm=0.7,
          layers=((0.2, 0.0), (0.45, 90.0), (0.7, 45.0)),
          pressure=(0.25, 0.85), stroke_mm=(5.0, 11.0), min_mm=1.2, jitter=0.12, angle_jitter=1.2,
          bow=0.15, seed=0, field=None):
    """Hatch `mask` (bool array or polygon, base px) following a darkness map `tone` (0 = paper, 1 = black).

    angle   -- degrees, direction of the first layer (0 = horizontal, 90 = vertical, y down).
    layers  -- (threshold, extra angle) per layer: the layer is drawn only where tone > threshold.
    pressure-- pressure range mapped from how far tone goes past the threshold (thicker lines = darker).
    stroke_mm -- a hand stroke is this long (random in range); long runs are broken with small overlaps/gaps.
    field   -- optional array of angles (degrees, base px): lines bend to follow it with even spacing.
    Returns the number of strokes laid.
    """
    rng = np.random.default_rng(seed)
    H, W = sheet.H0, sheet.W0
    if mask is None:
        m = np.ones((H, W), bool)
    elif isinstance(mask, (list, tuple)):
        from .sheet import _poly_mask
        m = _poly_mask(mask, W, H) > 0.5
    else:
        m = np.asarray(mask, bool)
    T = np.broadcast_to(np.asarray(tone, np.float32), (H, W))
    F = None
    if field is not None:
        F = np.asarray(field, np.float32)
        if F.shape != (H, W):
            raise ValueError(f'field must be {(H, W)}, got {F.shape}')
    ppm = sheet.ppm0
    sp = spacing_mm * ppm
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return 0
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    R = 0.5 * np.hypot(bx1 - bx0, by1 - by0) + 2
    n = 0
    for li, (thr, extra) in enumerate(layers):
        if F is not None:
            active = m & (T > thr)
            if not active.any():
                continue
            rad = np.deg2rad(F + extra)
            C = np.cos(2.0 * rad).astype(np.float32)
            S = np.sin(2.0 * rad).astype(np.float32)
            lines, step = _even_streamlines(C, S, active, sp, min_mm * ppm, jitter, rng)
            for pts in lines:
                n += _streamline_to_strokes(sheet, pts, step, T, thr, pen, pressure, stroke_mm, min_mm, bow, rng, ppm)
            continue
        th = np.deg2rad(angle + extra)
        d = np.array([np.cos(th), np.sin(th)])
        nv = np.array([-d[1], d[0]])
        offs = np.arange(-R, R, sp)
        offs = offs + rng.uniform(-0.5, 0.5) * sp
        for o in offs:
            o2 = o + rng.normal(0, jitter * sp)
            ang = np.deg2rad(rng.normal(0, angle_jitter))
            dd = np.array([np.cos(th + ang), np.sin(th + ang)])
            t = np.arange(-R, R, 1.0)
            px = cx + o2 * nv[0] + t * dd[0]
            py = cy + o2 * nv[1] + t * dd[1]
            inside = _sample(m.astype(np.float32), px, py) > 0.5
            tv = _sample(T, px, py)
            on = inside & (tv > thr)
            n += _runs_to_strokes(sheet, px, py, on, tv, thr, pen, pressure, stroke_mm, min_mm, bow, rng, ppm)
    return n


def _runs_to_strokes(sheet, px, py, on, tv, thr, pen, pressure, stroke_mm, min_mm, bow, rng, ppm):
    n = 0
    if not on.any():
        return 0
    e = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    starts, ends = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]
    for a, b in zip(starts, ends):
        if (b - a) < min_mm * ppm:
            continue
        i = a
        while i < b:
            L = int(rng.uniform(*stroke_mm) * ppm)
            j = min(b, i + L)
            if b - j < min_mm * ppm * 0.8:
                j = b
            seg = slice(i, j)
            sx, sy, st = px[seg], py[seg], tv[seg]
            if len(sx) >= 2:
                k = max(2, min(5, len(sx) // 25 + 2))
                idx = np.linspace(0, len(sx) - 1, k).round().astype(int)
                depth = np.clip((st[idx] - thr) / max(1 - thr, 1e-3), 0, 1)
                pr = pressure[0] + (pressure[1] - pressure[0]) * depth ** 0.7
                pts = np.stack([sx[idx], sy[idx], pr], 1)
                if bow and len(idx) > 2:   # a hand stroke arcs slightly
                    dx, dy = sx[idx[-1]] - sx[idx[0]], sy[idx[-1]] - sy[idx[0]]
                    Ln = max(np.hypot(dx, dy), 1e-6)
                    nx, ny = -dy / Ln, dx / Ln
                    tt = np.linspace(0, 1, len(idx))
                    amt = bow * ppm * rng.uniform(-1, 1) * 4 * tt * (1 - tt)
                    pts[:, 0] += nx * amt
                    pts[:, 1] += ny * amt
                sheet.stroke(pts, pen=pen, seed=int(rng.integers(1 << 30)))
                n += 1
            gap = int(rng.normal(0.0, 0.35) * ppm)   # small overlap or gap between strokes
            i = j + gap if j < b else b
            i = max(i, a)
            if j >= b:
                break
    return n


def _even_streamlines(C, S, active, sp, min_len, jitter, rng):
    """Jobard-Lefer evenly spaced streamlines in an axial direction field (doubled-angle C=cos 2a, S=sin 2a)."""
    H, W = active.shape
    ys, xs = np.nonzero(active)
    if len(ys) == 0:
        return [], 1.0
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    d_sep = max(float(sp), 1.5)
    d_test = 0.55 * d_sep
    d_seed = max(d_test + 0.5, 0.88 * d_sep)
    d_test2 = d_test * d_test
    d_seed2 = d_seed * d_seed
    step = max(1.0, min(2.2, 0.3 * d_sep))
    sample_stride = max(1, int(round(0.45 * d_test / step)))
    lag = max(4, int(math.ceil(2.0 * d_test / step)))

    cell = max(d_test, 1.0)
    inv_cell = 1.0 / cell
    gw = int(math.ceil((bx1 - bx0) / cell)) + 2
    gh = int(math.ceil((by1 - by0) / cell)) + 2
    grid = [[] for _ in range(gw * gh)]

    Cm = memoryview(np.ascontiguousarray(C, np.float32))
    Sm = memoryview(np.ascontiguousarray(S, np.float32))
    Am = memoryview(np.ascontiguousarray(active, np.uint8))

    def dir_at(x, y):
        if x < 0.0 or x >= W - 1.0001 or y < 0.0 or y >= H - 1.0001:
            xi = min(max(int(x), 0), W - 1)
            yi = min(max(int(y), 0), H - 1)
            c, s = Cm[yi, xi], Sm[yi, xi]
        else:
            xi, yi = int(x), int(y)
            fx, fy = x - xi, y - yi
            w00 = (1.0 - fx) * (1.0 - fy)
            w10 = fx * (1.0 - fy)
            w01 = (1.0 - fx) * fy
            w11 = fx * fy
            c = w00 * Cm[yi, xi] + w10 * Cm[yi, xi + 1] + w01 * Cm[yi + 1, xi] + w11 * Cm[yi + 1, xi + 1]
            s = w00 * Sm[yi, xi] + w10 * Sm[yi, xi + 1] + w01 * Sm[yi + 1, xi] + w11 * Sm[yi + 1, xi + 1]
        if c * c + s * s < 0.0225:
            return None
        ang = 0.5 * math.atan2(s, c)
        return math.cos(ang), math.sin(ang)

    def too_close(x, y, thr2, extra=None):
        gx = int((x - bx0) * inv_cell)
        gy = int((y - by0) * inv_cell)
        y0 = 0 if gy < 1 else gy - 1
        y1 = gh - 1 if gy + 1 >= gh else gy + 1
        x0 = 0 if gx < 1 else gx - 1
        x1 = gw - 1 if gx + 1 >= gw else gx + 1
        for cy in range(y0, y1 + 1):
            row = cy * gw
            for cx in range(x0, x1 + 1):
                ci = row + cx
                for ox, oy in grid[ci]:
                    dx = x - ox
                    dy = y - oy
                    if dx * dx + dy * dy < thr2:
                        return True
                if extra is not None:
                    pts_c = extra.get(ci)
                    if pts_c:
                        for ox, oy in pts_c:
                            dx = x - ox
                            dy = y - oy
                            if dx * dx + dy * dy < thr2:
                                return True
        return False

    def add_pt(x, y):
        gx = int((x - bx0) * inv_cell)
        gy = int((y - by0) * inv_cell)
        if 0 <= gx < gw and 0 <= gy < gh:
            grid[gy * gw + gx].append((x, y))

    def add_extra(extra, x, y):
        gx = int((x - bx0) * inv_cell)
        gy = int((y - by0) * inv_cell)
        if 0 <= gx < gw and 0 <= gy < gh:
            ci = gy * gw + gx
            lst = extra.get(ci)
            if lst is None:
                extra[ci] = [(x, y)]
            else:
                lst.append((x, y))

    max_steps = int(2.5 * (bx1 - bx0 + by1 - by0) / step) + 4

    def rk2_step(x, y, vx, vy):
        mx = x + 0.5 * step * vx
        my = y + 0.5 * step * vy
        if mx < 0.0 or mx >= W or my < 0.0 or my >= H:
            return None
        d2 = dir_at(mx, my)
        if d2 is None:
            return None
        ux, uy = d2
        dot = ux * vx + uy * vy
        if dot < 0.0:
            ux, uy = -ux, -uy
            dot = -dot
        if dot < 0.5:
            return None
        return x + step * ux, y + step * uy, ux, uy, math.acos(min(1.0, dot))

    def integrate(x0, y0):
        d0 = dir_at(x0, y0)
        if d0 is None:
            return None
        vx0, vy0 = d0
        fwd = []
        self_cells = {}
        closed = False
        far = False
        cum_turn = 0.0
        px, py, vx, vy = x0, y0, vx0, vy0
        far_thr2 = max(3.5 * step, 1.3 * d_test) ** 2
        close_thr2 = max(2.0 * step, 1.05 * d_test) ** 2
        for k in range(max_steps):
            nxt = rk2_step(px, py, vx, vy)
            if nxt is None:
                break
            nx, ny, vx, vy, dth = nxt
            xi, yi = int(nx), int(ny)
            if not (0 <= xi < W and 0 <= yi < H) or not Am[yi, xi]:
                break
            cum_turn += dth
            if cum_turn >= 2.0 * math.pi + 0.25:
                break
            if too_close(nx, ny, d_test2):
                break
            dx0, dy0 = nx - x0, ny - y0
            r02 = dx0 * dx0 + dy0 * dy0
            if r02 > far_thr2:
                far = True
            elif far and k >= 6 and r02 < close_thr2:
                # wait until closest approach to (x0, y0) so the loop closes smoothly without a chord
                if (dx0 * vx + dy0 * vy) >= 0.0 or r02 <= (0.85 * step) ** 2:
                    fwd.append((x0, y0))
                    closed = True
                    break
            if k >= lag and (k - lag) % sample_stride == 0:
                if k == lag:
                    add_extra(self_cells, x0, y0)
                else:
                    add_extra(self_cells, *fwd[k - lag - 1])
            if not (far and k >= 6 and r02 < close_thr2) and too_close(nx, ny, d_test2, self_cells):
                break
            fwd.append((nx, ny))
            px, py = nx, ny

        bwd = []
        if not closed:
            self_cells = {}
            for idx in range(lag, len(fwd), sample_stride):
                add_extra(self_cells, *fwd[idx])
            px, py, vx, vy = x0, y0, -vx0, -vy0
            cum_turn_b = 0.0
            for k in range(max_steps):
                nxt = rk2_step(px, py, vx, vy)
                if nxt is None:
                    break
                nx, ny, vx, vy, dth = nxt
                xi, yi = int(nx), int(ny)
                if not (0 <= xi < W and 0 <= yi < H) or not Am[yi, xi]:
                    break
                cum_turn_b += dth
                if cum_turn + cum_turn_b >= 2.0 * math.pi:
                    break
                fidx = lag - 1 - k
                if 0 <= fidx < len(fwd) and fidx % sample_stride == 0:
                    add_extra(self_cells, *fwd[fidx])
                if k >= lag and (k - lag) % sample_stride == 0:
                    if k == lag:
                        add_extra(self_cells, x0, y0)
                    else:
                        add_extra(self_cells, *bwd[k - lag - 1])
                if too_close(nx, ny, d_test2, self_cells):
                    break
                bwd.append((nx, ny))
                px, py = nx, ny

        pts = bwd[::-1] + [(x0, y0)] + fwd
        if (len(pts) - 1) * step < min_len:
            return None
        for idx in range(0, len(pts), sample_stride):
            add_pt(*pts[idx])
        if (len(pts) - 1) % sample_stride != 0:
            add_pt(*pts[-1])
        return pts

    gstep = max(d_sep, 2.0)
    gx_arr = np.arange(bx0 + 0.5 * gstep, bx1, gstep)
    gy_arr = np.arange(by0 + 0.5 * gstep, by1, gstep)
    fallbacks = []
    for gy in gy_arr:
        for gx in gx_arr:
            sx = float(gx + rng.uniform(-0.35, 0.35) * gstep)
            sy = float(gy + rng.uniform(-0.35, 0.35) * gstep)
            xi, yi = int(sx), int(sy)
            if 0 <= xi < W and 0 <= yi < H and Am[yi, xi]:
                fallbacks.append((sx, sy))
    rng.shuffle(fallbacks)

    lines = []
    fb_i = 0
    cand_stride = max(1, int(round(0.9 * d_sep / step)))
    while True:
        seed_pt = None
        while fb_i < len(fallbacks):
            sx, sy = fallbacks[fb_i]
            fb_i += 1
            if not too_close(sx, sy, d_seed2):
                seed_pt = (sx, sy)
                break
        if seed_pt is None:
            break
        first = integrate(*seed_pt)
        if first is None:
            continue
        lines.append(first)
        queue = [first]
        qi = 0
        while qi < len(queue):
            pts = queue[qi]
            qi += 1
            n_pts = len(pts)
            if n_pts < 2:
                continue
            off = int(rng.integers(0, cand_stride))
            for idx in range(off, n_pts, cand_stride):
                x, y = pts[idx]
                i0 = max(0, idx - 1)
                i1 = min(n_pts - 1, idx + 1)
                tx = pts[i1][0] - pts[i0][0]
                ty = pts[i1][1] - pts[i0][1]
                tl = math.hypot(tx, ty)
                if tl < 1e-6:
                    continue
                nx, ny = -ty / tl, tx / tl
                for sgn in (1.0, -1.0):
                    dist = d_sep * (1.0 + float(np.clip(rng.normal(0.0, jitter), -0.08, 0.28)))
                    cx_ = x + sgn * dist * nx
                    cy_ = y + sgn * dist * ny
                    xi, yi = int(cx_), int(cy_)
                    if 0 <= xi < W and 0 <= yi < H and Am[yi, xi] and not too_close(cx_, cy_, d_seed2):
                        nl = integrate(cx_, cy_)
                        if nl is not None:
                            lines.append(nl)
                            queue.append(nl)
    return lines, step


def _streamline_to_strokes(sheet, pts, step, T, thr, pen, pressure, stroke_mm, min_mm, bow, rng, ppm):
    """Split a curved streamline into hand-length strokes, keeping curvature faithful and avoiding over-bowing."""
    P = np.asarray(pts, np.float32)
    b = len(P)
    if b < 2:
        return 0
    min_n = max(2, int(round(min_mm * ppm / step)))
    if b < min_n:
        return 0
    # randomize starting phase along closed loops so concentric rings don't align their joins
    if b > 8 and math.hypot(float(P[0, 0] - P[-1, 0]), float(P[0, 1] - P[-1, 1])) < 1.5 * step:
        rot = int(rng.integers(0, b - 1))
        ring = np.roll(P[:-1], -rot, axis=0)
        P = np.vstack([ring, ring[:1]])
    tv = _sample(T, P[:, 0], P[:, 1])
    n = 0
    i = 0
    while i < b - 1:
        L = max(2, int(round(rng.uniform(*stroke_mm) * ppm / step)))
        j = min(b, i + L)
        if b - j < min_n * 0.8:
            j = b
        if j - i < min_n:
            break
        sx, sy, st = P[i:j, 0], P[i:j, 1], tv[i:j]
        if len(sx) >= 2:
            seg_len = (len(sx) - 1) * step
            k = min(len(sx), max(2, min(16, int(round(seg_len / max(8.0, 1.5 * step))) + 2)))
            idx = np.linspace(0, len(sx) - 1, k).round().astype(int)
            depth = np.clip((st[idx] - thr) / max(1 - thr, 1e-3), 0, 1)
            pr = pressure[0] + (pressure[1] - pressure[0]) * depth ** 0.7
            pts_k = np.stack([sx[idx], sy[idx], pr], 1)
            if bow and len(idx) > 2:
                dx, dy = float(sx[idx[-1]] - sx[idx[0]]), float(sy[idx[-1]] - sy[idx[0]])
                chord = math.hypot(dx, dy)
                straight = min(1.0, chord / max(seg_len, 1e-6)) ** 4
                if chord > 1e-6 and straight > 0.05:
                    nx, ny = -dy / chord, dx / chord
                    tt = np.linspace(0, 1, len(idx))
                    amt = bow * straight * ppm * rng.uniform(-1, 1) * 4 * tt * (1 - tt)
                    pts_k[:, 0] += nx * amt
                    pts_k[:, 1] += ny * amt
            sheet.stroke(pts_k, pen=pen, seed=int(rng.integers(1 << 30)))
            n += 1
        if j >= b:
            break
        gap = int(round(rng.normal(0.0, 0.35) * ppm / step))
        i = max(i + 1, j + gap)
    return n
