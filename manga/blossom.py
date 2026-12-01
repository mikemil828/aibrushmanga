"""Small cherry blossoms drawn, not traced: each one a five-petal flower with notched petal tips, thin maru
outline, short lines between the petals, a few stamens with dot tips and a light stipple at the heart, as in
Michael's sakura sheet (first used on the cherry-blossom panel).

    flowers = blossom.find(lightness, zone, traced_lines)     # where the reference has a small flower (ref px)
    blossom.draw(sh, flowers, fr, heart_tone=lambda m: tone(sh, m, level=0.12, lpi=60),
                 far=lambda x, y: y < 300)                    # far ones: a thin outline only

Flowers sit where the reference has a small dark heart ringed by white petals and no traced outline already
draws one. They are drawn front (lowest on the page) to back, each inking only where no flower in front of it
lies, so a cluster reads as overlapping petals and not as a tangle of rings."""
import numpy as np
from scipy import ndimage as nd


def find(Lr, zone, lines_r, min_d=24):
    """Flower centres in reference px: (x, y, radius, turn). zone: bool (ref px) where to look; lines_r: bool,
    the traced lines at reference scale (flowers already outlined there are left alone)."""
    W = nd.gaussian_filter(Lr, 1.0) > 0.82
    yy, xx = np.mgrid[-12:13, -12:13]
    rr = np.hypot(xx, yy)
    ring = ((rr >= 5) & (rr <= 11)).astype(np.float32); ring /= ring.sum()
    white_ring = nd.convolve(W.astype(np.float32), ring, mode='nearest')
    heart = nd.gaussian_filter(Lr, 1.6)
    score = np.where(zone & (heart < 0.80) & (heart > 0.25), white_ring, 0)
    peak = (score == nd.maximum_filter(score, size=min_d)) & (score > 0.70)
    lines_near = nd.uniform_filter(lines_r.astype(np.float32), 21)
    out = []
    rng = np.random.default_rng(5)
    for y, x in zip(*np.nonzero(peak)):
        if lines_near[y, x] > 0.05:
            continue
        ds = []
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            d = 3
            while d < 22:
                px, py = int(x + d * np.cos(a)), int(y + d * np.sin(a))
                if not (0 <= px < W.shape[1] and 0 <= py < W.shape[0]) or (d > 6 and not W[py, px]):
                    break
                d += 1
            ds.append(d)
        r = float(np.clip(np.percentile(ds, 70) * 1.35, 12, 19))
        out.append((float(x), float(y), r, float(rng.uniform(0, 2 * np.pi / 5))))
    return out


def outline(cx, cy, R, turn, n=360):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    phi = ((th - turn) * 5 / (2 * np.pi)) % 1.0 - 0.5          # -0.5..0.5 across one petal
    r = R * (0.42 + 0.58 * np.sqrt(np.clip(np.cos(phi * np.pi), 0, 1)))
    r -= 0.16 * R * np.exp(-(phi / 0.07) ** 2)                 # the notch at each petal tip
    return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])


def _runs(pts, ok, min_n=3):
    runs, cur = [], []
    for p, o in zip(pts, ok):
        if o:
            cur.append(p)
        elif cur:
            if len(cur) >= min_n: runs.append(cur)
            cur = []
    if len(cur) >= min_n: runs.append(cur)
    return runs


def draw(sh, flowers, fr, heart_tone=None, far=None, reserve=True):
    """Draw the flowers (from find) through the Frame fr. heart_tone(mask): lays the light tone at each heart;
    far(x, y) -> True for flowers that should fall back (thin outline only). The paper they cover is filled white
    first, so they sit in front of the tone. With reserve, their area is reserved on the sheet (Sheet.reserve).
    Returns the page mask of the flowers drawn."""
    from PIL import Image, ImageDraw
    P, S = fr.P, fr.s
    RH, RW = fr.RH, fr.RW
    H, W = fr.H, fr.W
    rng = np.random.default_rng(9)
    cover = Image.new('L', (RW * 2, RH * 2), 0)              # front flowers so far, at 2x reference scale
    cov = np.zeros((RH * 2, RW * 2), bool)
    paper = Image.new('L', (W, H), 0); dP = ImageDraw.Draw(paper)
    hearts = Image.new('L', (W, H), 0); dH = ImageDraw.Draw(hearts)
    dots = Image.new('L', (W, H), 0); dD = ImageDraw.Draw(dots)
    strokes = []

    def free(x, y):
        xi, yi = int(x * 2), int(y * 2)
        return not (0 <= xi < RW * 2 and 0 <= yi < RH * 2) or not cov[yi, xi]

    for cx, cy, R, turn in sorted(flowers, key=lambda f: -f[1]):
        O = outline(cx, cy, R, turn)
        ok = [free(x, y) for x, y in O]
        if sum(ok) < 0.25 * len(ok):
            continue
        dP.polygon([P(x, y) for x, y in O], fill=1)
        k = int(np.argmin(ok)) if not all(ok) else 0       # start the line where it is hidden, so runs don't split
        O2, ok2 = np.roll(O, -k, 0), np.roll(ok, -k)
        if all(ok):
            O2 = np.vstack([O2, O2[:6]]); ok2 = np.r_[ok2, [True] * 6]
        dist = far is not None and far(cx, cy)          # distant flowers: a thinner line only, they fall back
        for run in _runs(O2, ok2, 6):
            strokes.append(([P(x, y) for x, y in run], 'maru', 0.28 if dist else 0.55))
        if dist:
            ImageDraw.Draw(cover).polygon([(x * 2, y * 2) for x, y in O], fill=1)
            cov = np.asarray(cover, bool)
            continue
        for i in range(5):                                   # seams between the petals
            a = turn + (i + 0.5) * 2 * np.pi / 5
            q0 = (cx + 0.16 * R * np.cos(a), cy + 0.16 * R * np.sin(a))
            q1 = (cx + 0.44 * R * np.cos(a), cy + 0.44 * R * np.sin(a))
            if free(*q0) and free(*q1):
                strokes.append(([P(*q0), P(*q1)], 'maru', 0.32))
        if free(cx, cy):
            hx, hy = P(cx, cy); hr = 0.36 * R * S
            dH.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=1)
            for j in range(int(rng.integers(4, 7))):         # stamens with dot tips
                a = rng.uniform(0, 2 * np.pi); L = rng.uniform(0.24, 0.38) * R
                p1 = P(cx + L * np.cos(a), cy + L * np.sin(a))
                strokes.append(([P(cx, cy), p1], 'maru', 0.22))
                d = max(1.0, 0.055 * R * S)
                dD.ellipse([p1[0] - d, p1[1] - d, p1[0] + d, p1[1] + d], fill=1)
        ImageDraw.Draw(cover).polygon([(x * 2, y * 2) for x, y in O], fill=1)
        cov = np.asarray(cover, bool)
    pm = np.asarray(paper, bool)
    sh.fill(pm, mode='white')
    if heart_tone is not None:
        heart_tone(np.asarray(hearts, bool) & pm)
    for pts, pen, pr in strokes:
        sh.stroke(pts, pen=pen, pressure=pr, taper=(0.15, 0.3))
    sh.fill(np.asarray(dots, bool))
    if reserve and hasattr(sh, 'reserve'):
        sh.reserve(pm)
    return pm
