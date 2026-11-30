"""Measures the reference once and saves parts.npz (about 10 s).

At page scale (the reference upscaled into the panel): dark ridge lines (the ink lines of the reference) and light
ridges (the white streaks in the hair). At reference scale: the value with its screen blurred away (lines taken
out first, so no grey halo forms beside a line), the black mask, and the hand-placed zones.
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
FACE = [(415, 500), (470, 470), (560, 462), (700, 468), (762, 478), (748, 560), (722, 622), (690, 672), (620, 706),
        (560, 692), (480, 632), (432, 562)]
HAIRZ = [(320, 270), (830, 270), (880, 560), (910, 760), (760, 800), (742, 1000), (600, 1000), (560, 880),
         (420, 1000), (420, 1125), (50, 1125), (50, 960), (150, 700), (250, 520), (300, 330)]
# the irises: centre and radii, read at 6x (the tops are under the lash band)
IRIS = {'left': (492.0, 552.5, 29.0, 26.0), 'right': (668.5, 511.0, 28.5, 27.0)}
PUPIL = {'left': (493.5, 551.0, 7.0, 11.0), 'right': (662.0, 504.0, 6.5, 11.0)}     # tall ovals
LIGHT = {'left': (496.0, 541.0, 4.5), 'right': (661.0, 494.5, 5.0)}                  # round catch-lights
EYEZ = {'left': (405, 524, 545, 592), 'right': (600, 462, 712, 552)}
# freckles and the dots under the eyes; blush strokes
DOTZ = [(440, 570), (530, 572), (560, 540), (700, 540), (712, 560), (640, 590), (580, 600), (520, 612), (440, 600)]
SKIRT = [(470, 1170), (560, 1150), (760, 1150), (870, 1140), (945, 1200), (975, 1450), (992, 1760), (150, 1760),
         (142, 1600), (200, 1500), (330, 1420), (455, 1330)]
CROWN = [(366, 252), (392, 142), (450, 100), (560, 84), (680, 92), (770, 118), (800, 180), (806, 246), (700, 266),
         (560, 274), (450, 266)]
BRIM = [(366, 248), (300, 262), (232, 298), (186, 344), (158, 400), (152, 452), (172, 500), (214, 546), (262, 566),
        (330, 470), (430, 340), (600, 320), (760, 400), (850, 590), (902, 578), (952, 548), (988, 510), (1004, 452),
        (988, 400), (944, 340), (872, 290), (806, 244)]
MOUTH = [(556, 641), (600, 630), (652, 616), (654, 640), (626, 663), (590, 671), (563, 661)]
NOSE = [(574.0, 600.0), (576.5, 605.0), (578.0, 610.0)]      # the nose: one short tick
BLOSSOMZ = [[(0, 0), (345, 0), (345, 236), (250, 288), (165, 370), (150, 470), (180, 520), (230, 560), (240, 600),
             (150, 720), (0, 820)],
            [(800, 0), (1184, 0), (1184, 800), (1075, 800), (1010, 610), (962, 560), (1008, 452), (944, 334),
             (812, 250)]]
# the path's edges: where the lit path meets the grass verges either side (read off gridcrop)
PATH_EDGES = [[(40, 1150), (100, 1166), (150, 1181), (195, 1201), (220, 1236), (235, 1276)],
              [(1000, 1136), (1060, 1126), (1120, 1119), (1184, 1113)]]
HAT_C = (585.0, 330.0, 430.0, 250.0)        # the brim's weave rings: centre and radii of the outer ring
BLUSHZ = {'left': [(470, 590), (535, 588), (528, 625), (470, 628)], 'right': [(635, 552), (700, 548), (700, 590),
                                                                           (635, 595)]}

if __name__ == '__main__':
    Lr = np.asarray(Image.open('ref.png').convert('L'), np.float32) / 255
    Lp = np.asarray(Image.open('ref.png').convert('L').resize((PW, PH), Image.BICUBIC), np.float32) / 255
    Rd = ridges(Lp, (1.6, 2.5, 3.8), dark=True)
    Rl = ridges(Lp, (1.6, 2.5), dark=False)
    # value without the lines: lines (and their blur) left out of the average
    lr = np.asarray(Image.fromarray(((Rd > 0.10) & (nd.gaussian_filter(Lp, 1.2) < 0.55)).astype(np.uint8) * 255)
                    .resize((RW, RH), Image.BILINEAR)) > 40
    lr = nd.binary_dilation(lr, iterations=1)
    w = (~lr).astype(np.float32)
    V = nd.gaussian_filter(Lr * w, 2.2) / np.maximum(nd.gaussian_filter(w, 2.2), 1e-3)
    V = np.where(nd.gaussian_filter(w, 2.2) > 0.15, V, nd.gaussian_filter(Lr, 2.2))
    Vplain = nd.gaussian_filter(Lr, 2.0)
    face_m = poly(FACE)
    np.savez_compressed('parts.npz', Rd=Rd.astype(np.float16), Rl=Rl.astype(np.float16), Lp=Lp.astype(np.float16),
                        Lr=Lr, V=V.astype(np.float32), Vplain=Vplain.astype(np.float32), face=face_m,
                        hairz=poly(HAIRZ) & ~face_m, dotz=poly(DOTZ),
                        blush=poly(BLUSHZ['left']) | poly(BLUSHZ['right']), skirt=poly(SKIRT),
                        crown=poly(CROWN), mouth=poly(MOUTH), blossomz=poly(BLOSSOMZ[0]) | poly(BLOSSOMZ[1]), brim=poly(BRIM) & ~poly(CROWN))
    print('parts.npz')
