"""Zones for the neon-city panel, measured on ref.png (1920 x 1080). Writes zones.npz and zones_preview.png.

Colour separates the light sources well: pink and cyan neon are their own hues, lit windows and shop fronts are a
warm yellow, and the tubes inside a sign are near white. It can't separate the sky from the purple-lit facades or
the orange signs from the lit shops, so those are hand data: a skyline polyline (the top of the near buildings),
quads for the orange/yellow/green signs, and polygons for the road and the two foreground buildings.
"""
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
RW, RH = 1920, 1080
ref = np.asarray(Image.open('ref.png').convert('RGB'), np.float32) / 255
R, G, B = ref[..., 0], ref[..., 1], ref[..., 2]
L = ref.mean(2)
YY, XX = np.mgrid[:RH, :RW]

# the top of the near buildings, read off gridcrops (x, y): above it is sky and the far city
SKYLINE = [(0, 470), (78, 470), (82, 342), (222, 342), (224, 140), (292, 128), (292, 0), (505, 0), (505, 112),
           (560, 135), (660, 180), (700, 215), (745, 228), (875, 228), (888, 205), (952, 205), (955, 300),
           (998, 300), (1000, 470), (1150, 470), (1152, 300), (1172, 300), (1175, 240), (1240, 240),
           (1245, 130), (1415, 130), (1420, 205), (1495, 205), (1500, 40), (1640, 40), (1642, 190), (1780, 190),
           (1782, 345), (1920, 345)]

# signs colour doesn't find (orange, yellow, green), as quads (x, y)
SIGN_QUADS = {
    'yellow_left': [(203, 302), (262, 300), (276, 557), (217, 560)],
    'orange_mid': [(803, 310), (830, 310), (831, 492), (805, 492)],
    'orange_top': [(1168, 190), (1236, 183), (1236, 262), (1170, 270)],
    'green': [(1204, 245), (1232, 245), (1232, 347), (1205, 347)],
    'yellow_right': [(1273, 362), (1305, 362), (1305, 522), (1275, 522)],
    'orange_low': [(1450, 902), (1530, 902), (1530, 1080), (1450, 1080)],
    'lightbox': [(306, 925), (382, 925), (382, 1080), (306, 1080)],
}

ROAD = [(1040, 478), (1088, 478), (1128, 640), (1160, 790), (1185, 880), (1225, 925), (1320, 955), (1450, 985),
        (1450, 1080), (385, 1080), (390, 965), (560, 935), (690, 905), (745, 860), (850, 745), (930, 640),
        (1000, 545)]
FG_LEFT = [(0, 615), (90, 615), (240, 690), (300, 740), (302, 1080), (0, 1080)]
FG_RIGHT = [(1530, 640), (1590, 615), (1700, 610), (1830, 550), (1920, 545), (1920, 1080), (1530, 1080)]


def poly(pts):
    im = Image.new('L', (RW, RH), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=1)
    return np.asarray(im, bool)


def skyline_mask():
    im = Image.new('L', (RW, RH), 0)
    ImageDraw.Draw(im).polygon([(0, 0)] + SKYLINE + [(RW, 0)], fill=1)
    return np.asarray(im, bool)


def main():
    mx, mn = ref.max(2), ref.min(2)
    pink = (R > 0.72) & (B > 0.5) & (G < 0.62 * R)
    cyan = (B > 0.65) & (G > 0.6) & (R < 0.62 * G)
    neon = nd.binary_closing(pink | cyan, iterations=3)
    back = skyline_mask()
    # a sign is a fair-sized neon blob that isn't a reflection on the road
    road = poly(ROAD)
    lab, n = nd.label(neon & ~road)
    area = nd.sum(neon, lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = area > 120
    signs = nd.binary_fill_holes(keep[lab])
    quads = np.zeros((RH, RW), bool)
    for q in SIGN_QUADS.values():
        quads |= poly(q)
    signs |= quads
    signs = nd.binary_opening(signs, iterations=1)
    tubes = signs & (mn > 0.78)
    warm = (R > 0.62) & (G > 0.42) & (B < 0.8 * G) & ~signs
    lit = nd.binary_opening(warm, iterations=1)
    fg = poly(FG_LEFT) | poly(FG_RIGHT)
    # far city: inside the back zone, below the open sky, darker and less purple than the sky around it
    Lb = nd.gaussian_filter(L, 2)
    far = back & (YY > 170) & (Lb < nd.gaussian_filter(L, 25) + 0.02) & (B - R < 0.2)
    far = nd.binary_opening(nd.binary_closing(far, iterations=3), iterations=2)
    np.savez_compressed('zones.npz', back=back, far=far, signs=signs, tubes=tubes, lit=lit, road=road, fg=fg,
                        quads=quads)
    o = (ref * 255 * 0.35).astype(np.uint8)
    for m, c in [(back & ~far, (40, 60, 160)), (far, (90, 90, 90)), (road, (60, 40, 40)), (fg, (0, 0, 0)),
                 (lit, (230, 180, 60)), (signs, (255, 60, 200)), (tubes, (255, 255, 255))]:
        o[m] = c
    Image.fromarray(o).save('zones_preview.png')
    for k, m in dict(back=back, far=far, signs=signs, tubes=tubes, lit=lit, road=road, fg=fg).items():
        print(f'{k:6s} {m.mean():.3f}')


if __name__ == '__main__':
    main()
