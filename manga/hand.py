"""Ink a hand over its construction (sketch.hand): the outline of each part where nothing nearer covers it.

    from manga import pose, sketch, hand
    h = sketch.hand(sh, pose.place(joints, centre=(600, 800), size=300), width=0.85)
    hand.ink(sh, h)

The parts are inked nearest first (sketch.hand sorts them), and a farther part's outline stops where a nearer
part covers it, so an overlap reads as one line ending against another, as an inker draws it. The hand's outer
edge gets the full pen and the lines inside the silhouette (a finger over the palm, a finger over a finger)
a lighter one.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from . import geom


def _raster(polys, W, H):
    im = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        if len(p) > 2:
            d.polygon([tuple(q) for q in np.asarray(p, float)], fill=255)
    return np.asarray(im) > 127


def masks(h, W, H):
    """Each part's filled mask (base px), in the order of h['parts'] (nearest first), and the silhouette."""
    ms = [_raster(p['polys'] if 'polys' in p else [p['poly']], W, H) for p in h['parts']]
    return ms, np.logical_or.reduce(ms)


def _wrist_vis(W, H, wrist_cut, ax, tol):
    """Mask out the bottom closing line of the forearm wrist cuff while keeping both wrist side lines."""
    if len(wrist_cut) >= 3:
        pts_pair = ((wrist_cut[0], wrist_cut[2]), (wrist_cut[2], wrist_cut[1]))
    else:
        pts_pair = ((wrist_cut[0], wrist_cut[1]),)
    yy, xx = np.mgrid[:H, :W]
    hide = np.zeros((H, W), bool)
    for p0, p1 in pts_pair:
        ab = p1 - p0
        lab2 = float(np.dot(ab, ab))
        if lab2 < 1e-6:
            continue
        u = np.clip(((xx - p0[0]) * ab[0] + (yy - p0[1]) * ab[1]) / lab2, 0.0, 1.0)
        px = p0[0] + u * ab[0]
        py = p0[1] + u * ab[1]
        dist = np.hypot(xx - px, yy - py)
        along_ax = (xx - px) * ax[0] + (yy - py) * ax[1]
        hide |= (dist < tol) & (along_ax < tol * 0.85)
    return ~hide


def ink(sh, h, pen='g_pen', pressure=0.6, inner=0.65, creases=0.35, nails=0.35,
        knuckles=0.35, palm_lines=0.30, wrist_open=True, gap=1.5, min_len=6.0,
        soft=0.22, detail_pen='maru', seed=None):
    """Ink the anatomical hand built by sketch.hand.

    pressure   -- outer silhouette pressure; inner -- overlapping lines inside silhouette, fraction of pressure.
    creases    -- joint flexion/dorsal creases (0 = none), fraction of pressure (drawn with `detail_pen`).
    nails      -- fingernails on visible dorsal/side tips (0 = none), fraction of pressure.
    knuckles   -- MCP knuckle bumps and dorsal tendons on back views (0 = none), fraction of pressure.
    palm_lines -- thenar & transverse palm creases when palm faces viewer (0 = none), fraction of pressure.
    wrist_open -- leave the bottom forearm cuff line open when sketch.hand built a wrist.
    gap        -- px a farther outline stops short of a nearer part's edge.
    soft       -- outline rounding across joints, in segment radii.
    Returns the full closed silhouette mask (base px) for tone or a white fill under the hand."""
    W, H = sh.W0, sh.H0
    segs = h.get('segments') or [dict(p, finger=p['name'], fuse_palm=False) for p in h['parts']]
    seg_ms = [_raster(s['polys'] if 'polys' in s else [s['poly']], W, H) for s in segs]
    sil = np.logical_or.reduce(seg_ms)
    edge = sil & ~nd.binary_erosion(sil, iterations=2)

    anatomy = h.get('anatomy') or {}
    P, rad = h['joints'], h['radius']
    L = float(h.get('palm_len', max(float(np.hypot(*(P[9] - P[0]))), 1.0)))
    palm_facing = float(anatomy.get('palm_facing', 1.0))
    dorsal_normals = anatomy.get('dorsal_normals', {})
    curls = anatomy.get('curls', {})
    wrist_cut = anatomy.get('wrist_cut') if wrist_open else None
    ax = anatomy.get('ax')

    palm_idx = next((i for i, s in enumerate(segs) if s.get('finger') == 'palm'), None)
    palm_mask = seg_ms[palm_idx] if palm_idx is not None else np.zeros((H, W), bool)

    fused_prox = [seg_ms[i] for i, s in enumerate(segs) if s.get('fuse_palm')]
    if fused_prox:
        fused_union = nd.binary_erosion(np.logical_or.reduce(fused_prox), iterations=1)
    else:
        fused_union = np.zeros((H, W), bool)

    wrist_vis = _wrist_vis(W, H, wrist_cut, ax, max(5.0, 0.12 * L)) if (
        wrist_cut is not None and ax is not None) else None

    covered_all = np.zeros((H, W), bool)
    covered_non_palm = np.zeros((H, W), bool)
    tip_vis = {}
    joint_vis = {}
    rng = np.random.default_rng(seed)
    g_it = max(1, int(round(gap)))

    from .sketch import HAND_FINGERS
    tip_to_finger = {idx[-1]: fn for fn, idx in HAND_FINGERS.items()}

    def _stroke_contour(C, vis):
        C = np.asarray(C, float)
        if len(C) < 2:
            return
        xi = np.clip(C[:, 0].astype(int), 0, W - 1)
        yi = np.clip(C[:, 1].astype(int), 0, H - 1)
        hid = np.nonzero(~vis[yi, xi])[0]
        if np.hypot(*(C[0] - C[-1])) < 3 and len(hid):
            C = np.roll(C[:-1], -hid[0], axis=0)
        for run in geom.visible_runs(C, vis, step=2.0, min_len=0):
            R = np.asarray(run)
            if len(R) < 2 or geom.arclen(R)[-1] < min_len:
                continue
            xi2 = np.clip(R[:, 0].astype(int), 0, W - 1)
            yi2 = np.clip(R[:, 1].astype(int), 0, H - 1)
            outer = edge[yi2, xi2].mean() > 0.5
            sh.stroke([tuple(q) for q in R], pen=pen, pressure=pressure * (1.0 if outer else inner),
                      seed=int(rng.integers(1 << 30)))

    yy_grid, xx_grid = None, None
    for s, m in zip(segs, seg_ms):
        fname = s.get('finger', s['name'])
        occ = covered_non_palm if s.get('fuse_palm') else covered_all
        s_vis_interior = m & ~nd.binary_dilation(occ, iterations=1)
        s_idx = s.get('indices', ())
        if fname in tip_to_finger.values() and HAND_FINGERS[fname][-1] in s_idx:
            tip_vis[fname] = s_vis_interior
        for jj in s_idx:
            joint_vis.setdefault((fname, jj), s_vis_interior)

        if fname == 'palm':
            vis = ~nd.binary_dilation(covered_all, iterations=g_it) if covered_all.any() else np.ones((H, W), bool)
            if fused_union.any():
                vis = vis & ~fused_union
            if wrist_vis is not None:
                vis = vis & wrist_vis
        elif s.get('fuse_palm'):
            vis = ~nd.binary_dilation(covered_non_palm, iterations=g_it) if covered_non_palm.any() else np.ones((H, W), bool)
            if palm_mask.any():
                if yy_grid is None:
                    yy_grid, xx_grid = np.mgrid[:H, :W]
                mcp = P[s['mcp']]
                up = s['u_prox']
                lup = max(float(np.hypot(*up)), 1e-6)
                ux, uy = up[0] / lup, up[1] / lup
                proj = (xx_grid - mcp[0]) * ux + (yy_grid - mcp[1]) * uy
                # Hide the hidden bottom semicircle cap inside the palm cleanly without eating the sides
                cap_cut = palm_mask & (proj < 0.05 * rad[s['mcp']])
                vis = vis & ~cap_cut
        else:
            vis = ~nd.binary_dilation(covered_all, iterations=g_it) if covered_all.any() else np.ones((H, W), bool)

        f = nd.gaussian_filter(m.astype(float), max(1.0, soft * s.get('r', 6.0)))
        for c in geom.outlines(f, 0.5, min_len=min_len):
            _stroke_contour(c, vis)

        covered_all |= m
        if fname != 'palm':
            covered_non_palm |= m

    # Build occlusion map for the palm's interior lines (pixels covered by nearer non-palm segments)
    palm_cov = np.zeros((H, W), bool)
    if palm_idx is not None:
        for i in range(palm_idx):
            palm_cov |= seg_ms[i]

    def _draw_detail(pts, vis, p_frac):
        R = np.asarray(pts, float)
        if len(R) < 2:
            return
        for run in geom.visible_runs(R, vis, step=1.5, min_len=0):
            rr = np.asarray(run)
            if len(rr) >= 2 and geom.arclen(rr)[-1] >= 2.0:
                sh.stroke([tuple(q) for q in rr], pen=detail_pen, pressure=pressure * p_frac,
                          seed=int(rng.integers(1 << 30)))

    # 1. Fingernails on dorsal and side views (single crisp open cuticle U-arc or dorsal sliver)
    if nails > 0 and dorsal_normals:
        for fname, f_idx in HAND_FINGERS.items():
            dns = dorsal_normals.get(fname)
            if not dns:
                continue
            dn = dns[-1]
            a_j, b_j = f_idx[-2], f_idx[-1]
            r_tip = float(rad[b_j])
            if r_tip < 3.5:
                continue
            d_tip = P[b_j] - P[a_j]
            L_tip = float(np.hypot(*d_tip))
            if L_tip < 1e-4:
                continue
            f_vis = tip_vis.get(fname)
            if f_vis is None or not f_vis.any():
                continue
            t = d_tip / L_tip
            nv = np.array([-t[1], t[0]])
            dn_z = float(dn[2])
            d2_norm = float(np.hypot(dn[0], dn[1]))
            lat_off = float(np.dot(dn[:2], nv))
            c_nail = P[b_j] - t * (0.12 * r_tip) + nv * (0.24 * r_tip * lat_off)
            if dn_z < -0.22:
                u_angles = np.linspace(-0.56 * np.pi, 0.56 * np.pi, 9)
                n_w = 0.55 * r_tip * (0.65 + 0.35 * abs(dn_z))
                n_l = 0.52 * r_tip * (0.75 + 0.25 * (L_tip / max(L_tip, r_tip)))
                arc = [c_nail + (-t * n_l * np.cos(u) + nv * n_w * np.sin(u)) for u in u_angles]
                _draw_detail(arc, f_vis, nails * 0.85)
            elif dn_z <= 0.25 and d2_norm > 0.35 and L_tip > 0.7 * r_tip:
                side_d = np.array([dn[0], dn[1]]) / d2_norm
                rim_s = P[b_j] + side_d * (0.76 * r_tip) - t * (0.04 * r_tip)
                sliver = [
                    rim_s - t * (0.48 * r_tip) - side_d * (0.18 * r_tip),
                    rim_s - t * (0.18 * r_tip) - side_d * (0.18 * r_tip),
                    rim_s + t * (0.16 * r_tip) - side_d * (0.05 * r_tip),
                ]
                _draw_detail(sliver, f_vis, nails * 0.85)

    # 2. Restrained MCP knuckle bumps and dorsal tendons on back/knuckle views
    if knuckles > 0 and rad[9] >= 3.5 and ax is not None and palm_facing < -0.15:
        mean_mcp = float(np.mean([curls.get(f, (0,))[0] for f in ('index', 'middle', 'ring', 'little')]))
        kn_region = nd.binary_dilation(palm_mask, iterations=max(2, int(round(0.45 * rad[9])))) if palm_mask.any() else np.ones((H, W), bool)
        kn_vis = kn_region & ~nd.binary_dilation(palm_cov, iterations=1)
        side_p = np.array([-ax[1], ax[0]])
        for j in (5, 9, 13, 17):
            r_j = float(rad[j])
            kc = P[j] + ax * (0.14 * r_j)
            bump = [kc + side_p * (0.42 * r_j * s) + ax * (0.10 * r_j * (1.0 - s * s))
                    for s in np.linspace(-1.0, 1.0, 5)]
            _draw_detail(bump, kn_vis, knuckles * (0.75 if mean_mcp > 45.0 else 0.55))
        if palm_facing < -0.50 and mean_mcp < 25.0 and rad[9] >= 5.0 and palm_mask.any():
            p_inner = nd.binary_erosion(palm_mask, iterations=max(2, int(round(0.06 * L)))) & ~palm_cov
            for j in (5, 9):
                d_t = P[j] - P[0]
                _draw_detail([P[0] + d_t * 0.44, P[0] + d_t * 0.78], p_inner, knuckles * 0.38)

    # 3. Finger joint creases (palmar, dorsal, side-aware)
    if creases > 0:
        for fname, j in (('index', 6), ('middle', 10), ('ring', 14), ('little', 18), ('thumb', 3)):
            r_j = float(rad[j])
            if r_j < 3.5:
                continue
            f_vis = joint_vis.get((fname, j))
            if f_vis is None or not f_vis.any():
                continue
            a, b = P[j - 1], P[j + 1]
            d = b - a
            ld = max(float(np.hypot(*d)), 1e-6)
            d_hat = d / ld
            n = np.array([-d_hat[1], d_hat[0]])
            dns = dorsal_normals.get(fname)
            if dns and len(dns) >= 2:
                dn_pip = dns[0] if fname == 'thumb' else dns[1]
                dn_z = float(dn_pip[2])
            else:
                dn_z = 1.0 if palm_facing >= 0 else -1.0

            if dn_z > 0.25:
                bend_dir = P[j + 1] - P[j]
                bd = float(np.hypot(*bend_dir))
                bow_dir = d_hat if bd < 1e-4 else (bend_dir / bd)
                c1 = [P[j] + n * r_j * s + bow_dir * (0.14 * r_j * (1 - s * s)) for s in np.linspace(-0.46, 0.46, 5)]
                _draw_detail(c1, f_vis, creases)
                if r_j >= 5.5:
                    c2 = [P[j] - d_hat * (0.22 * r_j) + n * r_j * s * 0.78 for s in np.linspace(-0.40, 0.40, 4)]
                    _draw_detail(c2, f_vis, creases * 0.60)
            elif dn_z < -0.25:
                t1 = [P[j] - d_hat * (0.12 * r_j) + n * r_j * s for s in np.linspace(-0.32, 0.32, 4)]
                t2 = [P[j] + d_hat * (0.14 * r_j) + n * r_j * s for s in np.linspace(-0.24, 0.24, 4)]
                _draw_detail(t1, f_vis, creases * 0.65)
                if r_j >= 5.5:
                    _draw_detail(t2, f_vis, creases * 0.50)
            else:
                palmar_2d = np.array([-dn_pip[0], -dn_pip[1]])
                pn = float(np.hypot(*palmar_2d))
                p_dir = n if pn < 1e-4 else (palmar_2d / pn)
                tick = [P[j] + p_dir * (0.18 * r_j), P[j] + p_dir * (0.54 * r_j) + d_hat * (0.08 * r_j)]
                _draw_detail(tick, f_vis, creases * 0.80)

            if fname != 'thumb' and r_j >= 5.0 and dn_z > 0.35:
                jd = j + 1
                jd_vis = joint_vis.get((fname, jd), f_vis)
                dd = P[jd + 1] - P[jd - 1]
                ldd = max(float(np.hypot(*dd)), 1e-6)
                nd_p = np.array([-dd[1], dd[0]]) / ldd
                _draw_detail([P[jd] + nd_p * rad[jd] * s for s in np.linspace(-0.30, 0.30, 4)], jd_vis, creases * 0.55)

    # 4. Graceful non-colliding palm creases when palm faces viewer
    if palm_lines > 0 and palm_facing > 0.20 and L >= 40.0 and palm_mask.any():
        palm_inner = nd.binary_erosion(palm_mask, iterations=max(2, int(round(0.06 * L)))) & ~nd.binary_dilation(
            palm_cov, iterations=2)
        if palm_inner.any():
            th_o = anatomy.get('thumb_out')
            th_vec = np.zeros(2) if th_o is None else th_o
            # Smooth thenar (life) line curving gently inward around base of thumb
            p_t0 = 0.54 * P[5] + 0.28 * P[2] + 0.18 * P[0]
            p_t1 = 0.42 * P[5] + 0.24 * P[9] + 0.34 * P[0] - th_vec * (0.04 * L)
            p_t2 = 0.16 * P[9] + 0.24 * P[1] + 0.60 * P[0] - th_vec * (0.08 * L)
            p_t3 = 0.78 * P[0] + 0.12 * P[1] + 0.10 * P[13]
            _draw_detail(geom.catmull([p_t0, p_t1, p_t2, p_t3], per=8), palm_inner, palm_lines)
            # Transverse upper-mid palm crease, cleanly separate from the thenar curve
            h_0 = 0.64 * P[17] + 0.36 * P[0]
            h_1 = 0.58 * P[13] + 0.14 * P[9] + 0.28 * P[0]
            h_2 = 0.62 * P[9] + 0.20 * P[5] + 0.18 * P[0]
            _draw_detail(geom.catmull([h_0, h_1, h_2], per=8), palm_inner, palm_lines * 0.85)
            # Subtle wrist crease tick
            if ax is not None and th_o is not None:
                w_c = P[0] + ax * (0.06 * L)
                _draw_detail([w_c - th_o * 0.26 * rad[0], w_c + th_o * 0.26 * rad[0]],
                             palm_inner, palm_lines * 0.60)

    return sil
