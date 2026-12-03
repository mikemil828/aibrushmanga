"""Build the traced hand shapes (manga/pose_library/hand_shapes.json) from the hand library's photos.

    python3 manga/examples/pose_library/build_hand_shapes.py PHOTO_DIR [preview_dir]

For every pose in hands.json: the photo's DWPose hand is matched to the library's joints (a similarity, mirrored
when the library mirrored the photo), the hand is cut out of the photo by skin colour (the component round the
palm, cut off just past the wrist), and its outline and inner lines (finger edges against the palm, the
gaps between touching fingers, the main creases: edges in the photo inside the hand) are stored in the
library's own units (wrist at 0,0, palm length 100), so manga.handkit can lay them on any placed pose.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage import feature, morphology, measure

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import pose  # noqa: E402

LIB = os.path.join(HERE, '..', '..', 'pose_library', 'hands.json')
OUT = os.path.join(HERE, '..', '..', 'pose_library', 'hand_shapes.json')
MAX_LINES = 7
# the skin cut takes in more than the hand here (the face behind the chin rest, the phone's edge): left out
SKIP = {'chin_rest', 'phone'}


def fit(A, B, reflect=False):
    """Similarity (scale, rotation, optional reflection, shift) taking points A to B, least squares."""
    ok = ~(np.isnan(A).any(1) | np.isnan(B).any(1))
    A, B = A[ok], B[ok]
    if reflect:
        A = A * np.array([-1, 1])
    ca, cb = A.mean(0), B.mean(0)
    a, b = A - ca, B - cb
    U, S, Vt = np.linalg.svd(a.T @ b)
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        S[-1] *= -1
        R = (U @ Vt).T
    s = S.sum() / (a ** 2).sum()
    err = np.linalg.norm((a @ R.T) * s - b, axis=1).mean()
    def f(P):
        P = np.asarray(P, float)
        if reflect:
            P = P * np.array([-1, 1])
        return (P - ca) @ R.T * s + cb
    def inv(Q):
        P = (np.asarray(Q, float) - cb) @ R / s + ca
        return P * np.array([-1, 1]) if reflect else P
    return f, inv, err, s


def skin(im):
    a = np.asarray(im.convert('HSV'), np.float32) / 255
    rgb = np.asarray(im, np.float32) / 255
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    warm = (rgb[..., 0] > rgb[..., 2] + 0.06) & (rgb[..., 0] >= rgb[..., 1])
    return warm & ((h < 0.12) | (h > 0.94)) & (s > 0.12) & (v > 0.2)


def walk(pix):
    """Order a thin component's pixels into a polyline (greedy from an end)."""
    pts = [tuple(p) for p in pix]
    S = set(pts)
    def nb(p):
        return [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (p[0] + dy, p[1] + dx) in S]
    ends = [p for p in pts if len(nb(p)) == 1]
    cur = ends[0] if ends else pts[0]
    out, seen = [cur], {cur}
    while True:
        nxt = [q for q in nb(cur) if q not in seen]
        if not nxt:
            break
        cur = nxt[0]
        seen.add(cur)
        out.append(cur)
    return np.array(out, float)[:, ::-1]      # (x, y)


def main(src, prev=None):
    lib = json.load(open(LIB))
    out = {'_note': 'Traced hand outlines and inner lines for manga.handkit, in the hand library\'s units (wrist 0,0, '
                    'palm 100, right hand). Built by examples/pose_library/build_hand_shapes.py from the library photos.'}
    for name, rec in lib.items():
        if name.startswith('_'):
            continue
        k = rec['n']
        if name in SKIP:
            print(f'{k:02d} {name}: in SKIP'); continue
        im = Image.open(os.path.join(src, f'{k:02d}-photo_00001_.png')).convert('RGB')
        op = pose.from_openpose(os.path.join(src, f'{k:02d}-photo_00002.json'))
        L = np.array(rec['points'], float)
        best = None
        for side in ('hand_r', 'hand_l'):
            if op[side] is None:
                continue
            B = np.asarray(op[side], float)
            if (~np.isnan(B).any(1)).sum() < 12:
                continue
            f, inv, err, s = fit(L, B, reflect=rec['mirrored'])
            if best is None or err < best[2]:
                best = (f, inv, err, s)
        if best is None:
            print(f'{k:02d} {name}: no DWPose hand, skipped'); continue
        f, inv, err, s = best
        P = f(L)                                     # library joints in photo px
        palm = np.linalg.norm(P[9] - P[0])
        if err > 0.25 * palm:
            print(f'{k:02d} {name}: joints disagree ({err / palm:.2f} palm), skipped'); continue
        # work on the hand's crop scaled up 3x, so the gaps between fingers (a few photo px) survive the cut
        ok = ~np.isnan(P).any(1)
        x0, y0 = np.maximum(P[ok].min(0) - 0.8 * palm, 0).astype(int)
        x1, y1 = np.minimum(P[ok].max(0) + 0.8 * palm, [im.width, im.height]).astype(int)
        UP = 3
        crop = im.crop((x0, y0, x1, y1)).resize(((x1 - x0) * UP, (y1 - y0) * UP), Image.BICUBIC)
        Pc = (P - [x0, y0]) * UP
        palm_c = palm * UP
        m = skin(crop)
        m = nd.binary_opening(m, morphology.disk(3))
        m = nd.binary_closing(m, morphology.disk(2))
        holes = nd.binary_fill_holes(m) & ~m
        hl, hn = nd.label(holes)
        if hn:
            sizes = nd.sum(holes, hl, range(1, hn + 1))
            m |= np.isin(hl, 1 + np.flatnonzero(sizes < (0.12 * palm_c) ** 2))      # specks, not the OK ring
        H, W = m.shape
        yy, xx = np.mgrid[:H, :W]
        u = (Pc[9] - Pc[0]) / palm_c
        along = (xx - Pc[0][0]) * u[0] + (yy - Pc[0][1]) * u[1]
        m &= along > -0.12 * palm_c
        near = np.zeros_like(m)
        for q in Pc[ok]:
            near |= np.hypot(xx - q[0], yy - q[1]) < 0.55 * palm_c
        lab, n = nd.label(m & nd.binary_dilation(near, iterations=int(0.3 * palm_c)))
        if n == 0:
            print(f'{k:02d} {name}: no skin found'); continue
        votes = np.bincount(lab[near & (lab > 0)].ravel(), minlength=n + 1)
        votes[0] = 0
        hand = lab == int(np.argmax(votes))
        hand = nd.gaussian_filter(hand.astype(float), 2.0) > 0.5
        cs = measure.find_contours(hand.astype(float), 0.5)
        oc = max(cs, key=len)[:, ::-1]
        # smooth the traced edge (the pen's line, not the pixels'), then back to photo px
        oc = np.stack([nd.gaussian_filter1d(oc[:, j], 3.0, mode='wrap') for j in (0, 1)], 1)
        outline = oc / UP + [x0, y0]
        outline = outline[::max(1, len(outline) // 260)]
        hand_full = np.zeros((im.height, im.width), bool)
        small = Image.fromarray(hand.astype(np.uint8) * 255).resize((x1 - x0, y1 - y0), Image.BILINEAR)
        hand_full[y0:y1, x0:x1] = np.asarray(small) > 127
        hand = hand_full
        # inner lines: photo edges inside the hand, away from its outline
        g = np.asarray(im.convert('L'), np.float32) / 255
        e = feature.canny(g, sigma=3.0, low_threshold=0.04, high_threshold=0.1)
        e &= nd.binary_erosion(hand, iterations=max(3, int(0.08 * palm)))
        e = morphology.skeletonize(nd.binary_dilation(e, morphology.disk(1)))
        lines = []
        lab2, n2 = nd.label(e, structure=np.ones((3, 3)))
        for i in range(1, n2 + 1):
            pix = np.argwhere(lab2 == i)
            if len(pix) < 0.22 * palm:
                continue
            pl = walk(pix)
            if len(pl) < 0.22 * palm:
                continue
            lines.append(pl[::3])
        # an inker draws a handful: the longest (finger edges over the palm, the gaps, a main crease)
        lines = [np.round(inv(pl), 1).tolist() for pl in sorted(lines, key=len, reverse=True)[:MAX_LINES]]
        out[name] = {'n': k, 'outline': np.round(inv(outline), 1).tolist(), 'lines': lines,
                     'fit_err': round(float(err / palm), 3)}
        print(f'{k:02d} {name:20s} fit {err / palm:.3f} palm, outline {len(outline)} pts, {len(lines)} lines')
        if prev:
            from PIL import ImageDraw
            x0, y0 = np.maximum(P[~np.isnan(P).any(1)].min(0) - palm, 0).astype(int)
            x1, y1 = np.minimum(P[~np.isnan(P).any(1)].max(0) + palm, [W, H]).astype(int)
            v = im.copy(); d = ImageDraw.Draw(v)
            d.line([tuple(q) for q in outline] + [tuple(outline[0])], fill=(255, 0, 0), width=3)
            for pl in lines:
                d.line([tuple(q) for q in f(np.array(pl))], fill=(0, 90, 255), width=2)
            v.crop((x0, y0, x1, y1)).save(os.path.join(prev, f'{k:02d}-{name}.png'))
    with open(OUT, 'w') as fh:
        fh.write('{\n' + ',\n'.join(f' {json.dumps(k)}: {json.dumps(v)}' for k, v in out.items()) + '\n}\n')
    print(OUT)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
