"""Close-ups of the drawn panel beside the same area of the reference, for review.

    python3 review.py panel.png outdir [name ...]
"""
import os, sys
from PIL import Image

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OX, OY, S = 80, 80, 2752 / 1920
AREAS = {
    'left-top': (200, 0, 900, 480), 'right-top': (1150, 0, 1920, 480), 'sky': (650, 0, 1350, 330),
    'street': (650, 440, 1300, 920), 'left-low': (0, 560, 700, 1080), 'right-low': (1200, 540, 1920, 1080),
    'crossing': (700, 700, 1320, 1080),
}


def closeup(panel, ref, box, height=900):
    x0, y0, x1, y1 = box
    d = panel.crop((int(OX + S * x0), int(OY + S * y0), int(OX + S * x1), int(OY + S * y1)))
    r = ref.crop(box)
    w = int(d.width * height / d.height)
    d, r = d.resize((w, height), Image.LANCZOS), r.resize((w, height), Image.LANCZOS)
    im = Image.new('RGB', (2 * w + 12, height), 'white')
    im.paste(r, (0, 0)); im.paste(d.convert('RGB'), (w + 12, 0))
    return im


if __name__ == '__main__':
    panel = Image.open(sys.argv[1]).convert('RGB')
    ref = Image.open(os.environ.get('REF', 'ref.png')).convert('RGB').resize((1920, 1080), Image.LANCZOS)
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for k in (sys.argv[3:] or AREAS):
        closeup(panel, ref, AREAS[k]).save(os.path.join(out, f'closeup-{k}.png'))
