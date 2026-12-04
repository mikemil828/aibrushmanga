"""Measures the reference once and saves parts.npz (about 10 s).

At page scale (the reference upscaled into the panel): dark ridge lines (the reference's ink lines) and light
ridges (white streaks: hair shine, wet-stone glints, blade edges). At reference scale: the value with its screen
blurred away (lines taken out first, so no grey halo forms beside a line), and the hand-placed zones, read off
tools.gridcrop. ref-colour.png is the colour original, registered to ref.png (an affine fit on 920 matched SIFT
points, about 1 px left over; the raw image is 1152 x 1728 and 2-3% smaller).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from geo import *


def ridges(L, sigmas, dark=True):
    """Line strength (Frangi-like): one strong curvature across, little along. dark=True finds dark lines on
    light, False light lines on dark."""
    best = np.zeros_like(L)
    for s in sigmas:
        Lxx = nd.gaussian_filter(L, s, order=(0, 2)); Lyy = nd.gaussian_filter(L, s, order=(2, 0))
        Lxy = nd.gaussian_filter(L, s, order=(1, 1))
        tr = Lxx + Lyy; d = np.sqrt(((Lxx - Lyy) / 2) ** 2 + Lxy ** 2)
        a, b = (tr / 2 + d, tr / 2 - d) if dark else (-(tr / 2 - d), -(tr / 2 + d))
        rb = np.abs(b) / (np.abs(a) + 1e-6)
        best = np.maximum(best, np.where(a > 0, a * s * s * np.exp(-rb ** 2 / 0.5), 0))
    return best.astype(np.float32)


def poly(pts, shape=(RH, RW)):
    im = Image.new('L', shape[::-1], 0); ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in pts], fill=1)
    return np.asarray(im, bool)


# ---- zones, read off tools.gridcrop (reference px)
# the white-robed samurai (right): a generous hull; the robe itself is the light part of it in the colour original
ROBE_HULL = [(470, 1390), (520, 1200), (560, 1060), (600, 960), (588, 880), (590, 820), (600, 780), (640, 730),
             (700, 640), (760, 590), (830, 600), (900, 650), (960, 720), (985, 800), (992, 880), (1002, 960),
             (1012, 1050), (1032, 1150), (1062, 1250), (1100, 1320), (1140, 1380), (1120, 1450), (1080, 1460),
             (1100, 1560), (1100, 1600), (985, 1590), (960, 1500), (680, 1515), (660, 1560), (600, 1560),
             (560, 1470)]
# the two faces (skin paper; only real shadow toned)
FACE_L = [(452, 450), (480, 425), (530, 430), (560, 450), (572, 490), (560, 530), (540, 560), (505, 560),
          (470, 540), (455, 500)]
FACE_R = [(690, 560), (740, 560), (765, 580), (770, 640), (745, 690), (710, 690), (690, 660), (680, 620)]
# the two heads of hair
HAIR_L = [(410, 360), (470, 330), (520, 360), (560, 420), (590, 470), (570, 500), (540, 450), (490, 440),
          (455, 470), (440, 520), (400, 500), (380, 440)]
HAIR_R = [(630, 560), (650, 520), (700, 480), (770, 470), (830, 500), (850, 560), (820, 610), (780, 610),
          (760, 570), (720, 580), (690, 610), (660, 620)]
# the cherry tree right of the white samurai (not the lantern below it)
TREE = [(930, 600), (990, 420), (1184, 380), (1184, 700), (1110, 700), (1060, 720), (1000, 760), (1040, 850),
        (1040, 1150), (960, 1150), (930, 900)]
SPARK = (655.0, 372.0)          # where the blades cross: the flash's centre
MOON = (716.0, 222.0, 61.0)     # centre and radius (round 9: refitted to the disc's edge at 4x; it was too small)

if __name__ == '__main__':
    Lr = np.asarray(Image.open('ref.png').convert('L'), np.float32) / 255
    Lp = np.asarray(Image.open('ref.png').convert('L').resize((PW, PH), Image.BICUBIC), np.float32) / 255
    Rd = ridges(Lp, (1.6, 2.5, 3.8), dark=True)
    Rl = ridges(Lp, (1.6, 2.5), dark=False)
    lr = np.asarray(Image.fromarray(((Rd > 0.10) & (nd.gaussian_filter(Lp, 1.2) < 0.55)).astype(np.uint8) * 255)
                    .resize((RW, RH), Image.BILINEAR)) > 40
    lr = nd.binary_dilation(lr, iterations=1)
    w = (~lr).astype(np.float32)
    V = nd.gaussian_filter(Lr * w, 2.2) / np.maximum(nd.gaussian_filter(w, 2.2), 1e-3)
    V = np.where(nd.gaussian_filter(w, 2.2) > 0.15, V, nd.gaussian_filter(Lr, 2.2))
    Vplain = nd.gaussian_filter(Lr, 2.0)
    C = np.asarray(Image.open('ref-colour.png').convert('RGB'), np.float32) / 255
    Cm = nd.gaussian_filter(C.mean(2), 1.5)
    # the robe: the light part of the hull in the screened reference (the colour original's grey-blue robe and the
    # navy night are too close in lightness to part by colour)
    robe = nd.binary_fill_holes(nd.binary_closing(poly(ROBE_HULL) & (nd.gaussian_filter(V, 6) > 0.6), iterations=6))
    r, g, b = C[..., 0], C[..., 1], C[..., 2]
    skin = (r > b + 0.06) & (r >= g) & (C.max(2) > 0.22)
    face = poly(FACE_L) | poly(FACE_R)
    np.savez_compressed('parts.npz', Rd=Rd.astype(np.float16), Rl=Rl.astype(np.float16), Lp=Lp.astype(np.float16),
                        Lr=Lr, V=V.astype(np.float32), Vplain=Vplain.astype(np.float32), Cm=Cm.astype(np.float32),
                        robe=robe, skin=skin, face=face, hair=(poly(HAIR_L) | poly(HAIR_R)) & ~face,
                        tree=poly(TREE))
    print('parts.npz', robe.mean(), skin.mean())
