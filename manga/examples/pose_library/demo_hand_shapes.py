"""The traced hand shapes (manga.handkit) inked on their library poses, one per cell.

    python3 manga/examples/pose_library/demo_hand_shapes.py [out.png]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from manga import Sheet, pose, handkit, effects  # noqa: E402

CELL = 300


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'hand-shapes.png'
    names = list(handkit.shapes())
    cols = 6
    rows = (len(names) + cols - 1) // cols
    sh = Sheet(CELL * cols, CELL * rows, px_per_mm=8.0, seed=2)
    for i, name in enumerate(names):
        c = ((i % cols + 0.5) * CELL, (i // cols + 0.5) * CELL)
        hp = pose.hand_pose(name, centre=c, size=0.78 * CELL)
        hk = handkit.place(name, hp['points'], slim_k=float(os.environ.get('SLIM', '0')))
        handkit.draw(sh, hk, width=2.6, seed=i)
        effects.caption(sh, (c[0] - 0.45 * CELL, c[1] + 0.4 * CELL), name, size_mm=2.2, box=False)
    sh.png(out)
    print(out)


if __name__ == '__main__':
    main()
