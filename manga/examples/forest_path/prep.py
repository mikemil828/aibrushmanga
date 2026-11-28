"""Region map of the forest-path reference (ref px, 1920 x 1080). Writes zones.npz and zones_preview.png.

Colour alone can't separate a dark trunk from dark canopy (tried: the classes overlap), so the trunks, the
ground line and the path are hand shapes read off tools.gridcrop (trunks.py, below). Colour only splits things
inside a zone: lit bark from shaded bark, lit leaves from shadow, the white butterflies.

Zones: sky (paper gaps in the canopy), back (canopy, far trunks, undergrowth above the ground line),
near / mid (trunk masks), ground (below the ground line), path, rock, butterfly.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from manga import geom
import trunks

a = np.asarray(Image.open('ref.png').convert('RGB'), np.float32) / 255
r, g, b = a[..., 0], a[..., 1], a[..., 2]
L = a.mean(2)
H, W = L.shape
yy, xx = np.mgrid[:H, :W]


def poly(pts, smooth=0):
    p = np.asarray(pts, float)
    if smooth:
        p = geom.catmull(np.vstack([p, p[:1]]), smooth)
    im = Image.new('L', (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(q) for q in p[:, :2]], fill=1)
    return np.asarray(im, bool)


def under(pts):
    """Everything below a curve given left to right."""
    C = geom.catmull(np.array(pts, float), 10)
    return poly([tuple(p) for p in C] + [(W + 20, H + 20), (-20, H + 20)])


# ---- the ground line: where the moss banks and the path begin (read off the reference)
GROUND = [(-20, 695), (80, 700), (160, 715), (230, 738), (300, 722), (360, 705), (420, 722), (480, 762),
          (560, 786), (640, 792), (720, 800), (840, 810), (935, 815), (1000, 812), (1100, 812), (1200, 808),
          (1290, 800), (1350, 770), (1380, 720), (1395, 660), (1420, 700), (1450, 770), (1560, 775),
          (1700, 760), (1800, 738), (1940, 722)]
ground = under(GROUND)

# ---- the path, from the far bend to the bottom edge
PATH = [(1010, 796), (990, 803), (950, 812), (930, 830), (895, 850), (865, 870), (860, 890), (875, 915), (895, 945), (915, 985),
        (935, 1030), (948, 1085), (1165, 1085), (1140, 1040), (1110, 1005), (1080, 985), (1040, 965), (1000, 950),
        (965, 915), (952, 895), (980, 872), (1010, 855), (1000, 835), (985, 820), (1000, 808), (1022, 799)]
path = poly(PATH, 6) & ground

# ---- trunks
near = np.zeros((H, W), bool); mid = np.zeros((H, W), bool)
label = np.zeros((H, W), np.uint8)
for k, (name, t) in enumerate(trunks.TRUNKS.items(), 1):
    m = poly(trunks.poly(t))
    (near if t['depth'] == 'near' else mid)[m] = True
    label[m & (label == 0)] = k
mid &= ~near

# ---- sky: the white gaps in the canopy
sky = (nd.gaussian_filter(L, 1.0) > 0.86) & (yy < 430) & ~near & ~mid & ((a.max(2) - a.min(2)) < 0.12)
sky = nd.binary_opening(sky, iterations=1)

# ---- rocks: blue-grey, in the dark foreground
rock = (b > r + 0.02) & (L > 0.18) & (L < 0.55) & ground & ~path & (yy > 820) & (g < b + 0.06)
rock = nd.binary_opening(nd.binary_closing(rock, iterations=3), iterations=3)
lab, n = nd.label(rock)
area = nd.sum(rock, lab, np.arange(1, n + 1))
keep = np.zeros(n + 1, bool); keep[1:] = area > 2500
rock = nd.binary_fill_holes(keep[lab])

# ---- butterflies: small, pure white blobs
wht = (L > 0.93) & ((a.max(2) - a.min(2)) < 0.12) & (yy > 380)
lab, n = nd.label(nd.binary_closing(wht, iterations=1))
area = nd.sum(wht, lab, np.arange(1, n + 1))
keep = np.zeros(n + 1, bool); keep[1:] = (area > 25) & (area < 1500)
bfly = keep[lab]

back = ~ground & ~near & ~mid & ~sky

np.savez_compressed('zones.npz', sky=sky, back=back, near=near, mid=mid, label=label, ground=ground, path=path,
                    rock=rock, butterfly=bfly, ground_line=np.array(GROUND))

cols = {'back': (60, 140, 90), 'sky': (255, 255, 255), 'near': (20, 20, 20), 'mid': (110, 110, 110),
        'ground': (150, 120, 60), 'path': (240, 200, 150), 'rock': (90, 110, 170), 'butterfly': (255, 0, 255)}
out = np.zeros((H, W, 3), np.uint8)
for k in ['back', 'sky', 'ground', 'mid', 'near', 'path', 'rock', 'butterfly']:
    out[locals()[k] if k != 'butterfly' else bfly] = cols[k]
prev = (0.55 * out + 0.45 * a * 255).astype(np.uint8)
Image.fromarray(prev).resize((W // 2, H // 2)).save('zones_preview.png')
lab, n = nd.label(bfly)
print('butterflies', n, [tuple(int(v) for v in c[::-1]) for c in nd.center_of_mass(bfly, lab, range(1, n + 1))])
print('rocks', nd.label(rock)[1])
