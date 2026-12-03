"""Every pose in the hand and head libraries, as sheets to pick a pose from by eye.

    python3 manga/examples/pose_library/demo.py        # about 30 s, writes library.png and heads.png here

library.png: each hand built by sketch.hand (pencil) and inked by hand.ink; the name under it is what
pose.hand_pose() takes. heads.png: each head built by sketch.head (pencil construction); the name is what
pose.head_pose() takes, with its turn, nod and tilt (* = some set by eye, see 'by_eye').
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import effects, hand, pose, sketch  # noqa: E402
from manga.sheet import Sheet  # noqa: E402

COLS, CELL, CELL_H, SIZE = 6, 300, 320, 220


def heads():
    names = pose.head_poses()
    cols, cell, cell_h = 7, 270, 330
    rows = (len(names) + cols - 1) // cols
    sh = Sheet(cols * cell, rows * cell_h)
    for i, name in enumerate(names):
        cx, cy = (i % cols) * cell + cell // 2, (i // cols) * cell_h + 120
        h = pose.head_pose(name)
        sketch.head(sh, (cx, cy), 62, seed=i, **h['head'])
        x0 = cx - cell // 2 + 12
        effects.caption(sh, (x0, cy + 128), f"H{h['n']:02d} {name}", size_mm=2.4, box=False, bold=False)
        t = ' '.join(f"{k[0]}{h['head'][k]:+.2f}" if k != 'tilt' else f"r{h['head'][k]:+.0f}" for k in
                     ('turn', 'nod', 'tilt'))
        effects.caption(sh, (x0, cy + 152), t + (' *' if h['by_eye'] else ''),
                        size_mm=2.0, box=False, bold=False)
    sh.png(os.path.join(HERE, 'heads.png'), sketch=True)


def main():
    names = pose.hand_poses()
    rows = (len(names) + COLS - 1) // COLS
    sh = Sheet(COLS * CELL, rows * CELL_H)
    for i, name in enumerate(names):
        cx, cy = (i % COLS) * CELL + CELL // 2, (i // COLS) * CELL_H + 135
        h = pose.hand_pose(name, centre=(cx, cy), size=SIZE)
        b = sketch.hand(sh, h['points'], depth=h['depth'], width=0.9, seed=i)
        hand.ink(sh, b, seed=i)
        effects.caption(sh, (cx - CELL // 2 + 12, cy + 135), f"{h['n']:02d} {name}", size_mm=2.6, box=False,
                        bold=False)
    sh.png(os.path.join(HERE, 'library.png'), sketch=True)


if __name__ == '__main__':
    main()
    heads()
