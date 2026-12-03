"""Measure anime proportions on generated references (ComfyUI colour + manga pass + DWPose JSON).

    python3 measure.py DIR            # DIR holds NAME_colour_00001_.png, NAME_manga_00001_.png, NAME_pose_00001.json
    -> measurements.json (one row per picture, everything in head heights or face widths) and overlay-NAME.png

Head height is crown (top of the hair) to chin, the way an artist counts "heads tall". The crown is the topmost
figure pixel above the face; the figure is everything that isn't the plain light background reaching the
picture's edge. DWPose gives the body joints, the 68 face points and the two pupils.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd


def figure_mask(rgb):
    a = rgb.astype(np.float32) / 255
    V = a.max(2)
    S = (V - a.min(2)) / np.maximum(V, 1e-3)
    light = (V > 0.82) & (S < 0.14)
    lab, n = nd.label(light)
    edge = np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]])
    bg = np.isin(lab, edge[edge > 0])
    bg = nd.binary_opening(bg, iterations=2)
    fig = nd.binary_fill_holes(~bg)
    lab, n = nd.label(fig)
    if n > 1:
        fig = lab == (np.argmax(nd.sum(fig, lab, range(1, n + 1))) + 1)
    return fig, V


def read_pose(path):
    J = json.load(open(path))
    J = J[0] if isinstance(J, list) else J
    if not J['people']:
        return None, None
    p = J['people'][0]

    def arr(k, n):
        v = p.get(k) or []
        if len(v) < n * 3:
            return np.full((n, 2), np.nan)
        a = np.asarray(v, float).reshape(-1, 3)[:n]
        out = a[:, :2].copy()
        out[a[:, 2] <= 0.05] = np.nan
        return out
    return arr('pose_keypoints_2d', 18), arr('face_keypoints_2d', 70)


def width_across(mask, p, d, lim):
    """Width of `mask` through point p along unit direction d (both ways until the mask ends)."""
    h, w = mask.shape
    tot = 0
    for s in (1, -1):
        for t in range(1, int(lim)):
            x, y = (p + s * t * d).round().astype(int)
            if not (0 <= x < w and 0 <= y < h) or not mask[y, x]:
                break
            tot += 1
    return tot + 1


def line_weight(manga, fig):
    """Median width of the ink lines (px): dark thin marks, the distance transform read on their ridge."""
    M = manga.astype(np.float32) / 255
    dark = (M < 0.4) & fig
    dt = nd.distance_transform_edt(dark)
    thin = dark & ~nd.binary_dilation(dt > 4, iterations=5)                 # lines only, not black masses
    ridge = thin & (dt >= nd.maximum_filter(dt * thin, 3) - 1e-6)
    return float(thin.sum() / max(ridge.sum(), 1))                          # area over length


def measure(name, colour, manga, posef, out_dir):
    rgb = np.asarray(Image.open(colour).convert('RGB'))
    M = np.asarray(Image.open(manga).convert('L'))
    fig, V = figure_mask(rgb)
    B, F = read_pose(posef)
    if B is None:
        return None
    dist = lambda a, b: float(np.linalg.norm(a - b))
    r = {'name': name}
    chin = F[8]
    nose = F[30]
    face_w = dist(F[0], F[16])
    cols = np.arange(fig.shape[1])
    band = np.abs(cols - nose[0]) < 0.6 * face_w
    rows = np.nonzero(fig[:, band].any(1))[0]
    crown = float(rows[rows < chin[1]].min())
    head_h = float(chin[1] - crown)
    r.update(head_h_px=head_h, crown_y=crown, chin_y=float(chin[1]))
    H = lambda v: v / head_h
    # the body (full-length pictures: the lowest figure pixel is the shoe)
    ys = np.nonzero(fig.any(1))[0]
    if name.startswith('full'):
        r['heads_tall'] = H(ys.max() - crown)
    neck, rs, ls, rh, lh = B[1], B[2], B[5], B[8], B[11]
    r['shoulders'] = H(dist(rs, ls))
    r['hips'] = H(dist(rh, lh))
    r['neck_to_chin'] = H(neck[1] - chin[1])
    hip_c = (rh + lh) / 2
    r['torso'] = H(dist(neck, hip_c))
    r['upper_arm'] = np.nanmean([H(dist(B[2], B[3])), H(dist(B[5], B[6]))])
    r['forearm'] = np.nanmean([H(dist(B[3], B[4])), H(dist(B[6], B[7]))])
    r['thigh'] = np.nanmean([H(dist(B[8], B[9])), H(dist(B[11], B[12]))])
    r['shin'] = np.nanmean([H(dist(B[9], B[10])), H(dist(B[12], B[13]))])
    # limb thickness across the middle of each forearm and shin, on the skin (sleeves and the body beside an arm
    # would make the figure's own width run on)
    a_ = rgb.astype(np.float32) / 255
    skin = (a_[..., 0] > a_[..., 1]) & (a_[..., 1] > a_[..., 2]) & (a_[..., 0] - a_[..., 2] > 0.06) & (V > 0.45) & fig
    skin = nd.binary_opening(skin, iterations=1)
    th = {}
    for k, (a, b) in {'forearm_w': ((3, 4), (6, 7)), 'shin_w': ((9, 10), (12, 13))}.items():
        vals = []
        for i, j in (a, b):
            if np.isnan(B[i]).any() or np.isnan(B[j]).any():
                continue
            d = (B[j] - B[i]) / max(dist(B[i], B[j]), 1)
            vals.append(H(width_across(skin, (B[i] + B[j]) / 2, np.array([-d[1], d[0]]), 0.6 * head_h)))
        vals = [v for v in vals if v > 0.03]
        th[k] = float(np.median(vals)) if vals else float('nan')
    r.update(th)
    # the head
    r['face_w'] = H(face_w)
    sy = int(np.nanmean([rs[1], ls[1]]) + 0.15 * head_h)
    if 0 <= sy < fig.shape[0] and fig[sy].any():
        xs_ = np.nonzero(fig[sy])[0]
        r['shoulder_sil'] = H(np.ptp(xs_))
    hair_rows = fig[int(crown):int(chin[1])]
    wid = [np.ptp(np.nonzero(rw)[0]) if rw.any() else 0 for rw in hair_rows]
    r['hair_w_over_face'] = float(max(wid) / face_w)
    r['chin_below_eye'] = H(chin[1] - (F[36:48, 1].mean()))
    r['eye_line'] = H(F[36:48, 1].mean() - crown)
    eyes = []
    for lo in (36, 42):
        E = F[lo:lo + 6]
        w = dist(E[0], E[3])
        h = (dist(E[1], E[5]) + dist(E[2], E[4])) / 2
        eyes.append((w, h))
    ew = np.mean([e[0] for e in eyes]); eh = np.mean([e[1] for e in eyes])
    r['eye_w_over_face'] = float(ew / face_w)
    r['eye_h_over_w'] = float(eh / ew)
    r['eye_gap_over_face'] = float(dist(F[36:42].mean(0), F[42:48].mean(0)) / face_w)
    r['mouth_w_over_face'] = float(dist(F[48], F[54]) / face_w)
    r['mouth_open'] = H(dist(F[62], F[66]))
    # the iris: dark pixels inside each eye's six-point outline, as a share of the eye's width and height
    ir = []
    for lo in (36, 42):
        E = F[lo:lo + 6]
        img = Image.new('L', fig.shape[::-1], 0)
        ImageDraw.Draw(img).polygon([tuple(p) for p in E], fill=1)
        em = nd.binary_dilation(np.asarray(img, bool), iterations=3)
        dk = em & (V < 0.5)
        if dk.sum() > 10:
            yy, xx = np.nonzero(dk)
            ir.append((np.ptp(xx) / max(dist(E[0], E[3]), 1), np.ptp(yy)))
    if ir:
        r['iris_w_over_eye'] = float(np.mean([i[0] for i in ir]))
    # the eye's open height read from the picture (DWPose's lids are trained on real eyes and sit too close):
    # the dark lash-and-iris shape round the eye's centre, its height over the corner-to-corner width
    eh_ = []
    for lo in (36, 42):
        E = F[lo:lo + 6]
        w = dist(E[0], E[3]); c = E.mean(0)
        x0, x1 = int(c[0] - 0.8 * w), int(c[0] + 0.8 * w)
        y0, y1 = int(c[1] - 0.9 * w), int(c[1] + 0.9 * w)
        if x0 < 0 or y0 < 0 or x1 >= fig.shape[1] or y1 >= fig.shape[0]:
            continue
        dk = V[y0:y1, x0:x1] < 0.45
        lab, n = nd.label(dk)
        if not n:
            continue
        k = lab[int(c[1]) - y0, int(c[0]) - x0]
        if k == 0:
            cy_, cx_ = int(c[1]) - y0, int(c[0]) - x0
            dd = [(np.hypot(*(np.array(nd.center_of_mass(lab == i)) - (cy_, cx_))), i) for i in range(1, n + 1)]
            k = min(dd)[1]
        yy_, xx_ = np.nonzero(lab == k)
        eh_.append(np.ptp(yy_) / max(w, 1))
    if eh_:
        r['eye_open_over_w'] = float(np.median(eh_))
    r['line_w'] = H(line_weight(M, fig))
    r['line_w_px'] = line_weight(M, fig)
    r['hand_like'] = None
    # overlay to check the points by eye
    im = Image.open(colour).convert('RGB')
    d = ImageDraw.Draw(im)
    for p in list(B) + list(F):
        if not np.isnan(p).any():
            d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=(255, 0, 0))
    d.line([(0, crown), (im.width, crown)], fill=(0, 160, 0), width=2)
    d.line([(0, chin[1]), (im.width, chin[1])], fill=(0, 160, 0), width=2)
    for k in range(1, 10):
        y = crown + k * head_h
        if y < im.height:
            d.line([(0, y), (40, y)], fill=(0, 0, 255), width=3)
    im.save(os.path.join(out_dir, f'overlay-{name}.png'))
    return {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}


if __name__ == '__main__':
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else src
    rows = []
    for c in sorted(glob.glob(os.path.join(src, '*_colour_*.png'))):
        name = os.path.basename(c).split('_colour_')[0]
        m = glob.glob(os.path.join(src, name + '_manga_*.png'))
        p = glob.glob(os.path.join(src, name + '_pose_*.json'))
        if not (m and p):
            continue
        try:
            r = measure(name, c, m[0], p[0], out)
        except ValueError as e:            # no face read (DWPose missed it): nothing to measure against
            print('skip', name, e)
            r = None
        if r:
            rows.append(r)
            print(r)
    json.dump(rows, open(os.path.join(out, 'measurements.json'), 'w'), indent=1)
