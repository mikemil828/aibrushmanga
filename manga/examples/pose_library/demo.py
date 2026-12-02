"""Every pose in the hand library, built by sketch.hand (pencil) and inked by hand.ink.

    python3 manga/examples/pose_library/demo.py        # about 30 s, writes library.png here

Use this sheet to pick a pose by eye; the name under each hand is what pose.hand_pose() takes.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from manga import effects, hand, pose, sketch  # noqa: E402
from manga.sheet import Sheet  # noqa: E402

COLS, CELL, CELL_H, SIZE = 6, 300, 320, 220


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
