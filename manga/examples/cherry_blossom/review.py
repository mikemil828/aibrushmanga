"""Review sheets for the cherry-blossom panel: tiles of drawing beside reference, and close-ups.

    python3 review.py [outdir]
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from PIL import Image
from manga import tools, Frame
from geo import *

FR = Frame((W, H), (RW, RH), (M, M), S, lpi=LPI)
CLOSEUPS = {'eyes': (400, 460, 740, 640), 'face': (380, 420, 800, 760), 'hat': (150, 60, 1010, 600),
            'hair-left': (40, 500, 460, 1130), 'blouse': (380, 650, 1060, 1200), 'skirt': (140, 1150, 1000, 1760),
            'hand': (900, 1150, 1184, 1480), 'blossoms-left': (0, 0, 330, 700), 'blossoms-right': (800, 0, 1184, 700),
            'ground': (0, 1050, 500, 1760)}

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'review')
    os.makedirs(out, exist_ok=True)
    panel = Image.open(os.path.join(HERE, 'panel.png')).convert('RGB')
    ref = Image.open(os.path.join(HERE, 'ref.png')).convert('RGB')
    tools.tiles(panel, ref, FR, cols=2, rows=3, out=os.path.join(out, 'tile_{r}{c}.png'), height=900)
    for name, rb in CLOSEUPS.items():
        tools.compare(panel, ref, FR.page_box(rb), rb, out=os.path.join(out, f'closeup-{name}.png'), height=900)
    print(out)
