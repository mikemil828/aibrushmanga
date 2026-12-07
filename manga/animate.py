"""Animate a page being drawn, from its journal:  python -m manga.animate page.jsonl --out drawing.mp4

The journal is replayed once and a frame is kept every so often, so the film shows the page in the order it
was drawn: tones and fills first where the script laid them first, then the strokes. Each tone or fill counts
as several strokes' worth of screen time (`--weight`), so the big areas don't flash past while thousands of
grass blades take minutes. Screen time is also shared with visible change (`--even`), so a run of tiny
strokes that barely alter the picture moves along faster. The last frame is held for `--hold` seconds. `--order lines` shows it the way an artist works instead: the
pen lines first on bare paper, then the tones and blacks filling in under them.

Writes MP4 (H.264) and/or GIF with ffmpeg, which must be on the PATH.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from .replay import replay

HEAVY = ('tone', 'fill', 'apply', 'border', 'caption', 'balloon')


def pick(work, smalls, n_frames, even=0.5):
    """Choose n_frames candidate indices. Progress through the film is a blend of work done (strokes, with
    tones counted heavier) and visible change on screen, so big early tones don't flash past and long runs
    of tiny strokes that barely change the picture don't drag. even=1 is pure work, 0 pure change."""
    change = np.array([0.0] + [float(np.abs(b - a).mean()) for a, b in zip(smalls, smalls[1:])])
    seen = np.cumsum(change)
    w = work / (work[-1] or 1.0)
    c = seen / (seen[-1] or 1.0)
    prog = even * w + (1 - even) * c
    targets = np.linspace(0.0, 1.0, n_frames)
    return [int(min(np.searchsorted(prog, x), len(prog) - 1)) for x in targets]


def _collect(journal, ops_filter, cost_of, n_frames, width, tmp, tag, progress, under=None):
    """Replay the journal (only ops_filter ops when given) and keep candidate frames: (work so far, png path, small
    grey array). under: a finished image (PIL, film size) laid under as the darker of the two (lines-first order)."""
    cand = []
    state = {'acc': 0.0, 'next': 0.0, 'i': 0}
    with open(journal, encoding='utf-8') as f:
        ops = [json.loads(line)['op'] for line in f]
    kept = [k for k, o in enumerate(ops) if ops_filter is None or o in ops_filter or o in ('sheet', 'clip', 'unclip')]
    cost = {k: cost_of(ops[k]) for k in kept}
    total = float(sum(cost.values())) or 1.0
    step = total / (2 * n_frames)
    under_a = None if under is None else np.asarray(under.convert('RGB'))

    def grab(sh):
        im = sh.image()
        h = int(round(im.height * width / im.width / 2)) * 2
        im = im.resize((width, h), Image.LANCZOS)
        if under_a is not None:
            im = Image.fromarray(np.minimum(np.asarray(im.convert('RGB')), under_a))
        path = os.path.join(tmp, f'{tag}{len(cand):05d}.png')
        im.save(path)
        small = np.asarray(im.convert('L').resize((width // 4, h // 4), Image.BOX), np.float32)
        cand.append((state['acc'], path, small))

    def on_op(i, op, sh):
        if not cand:
            grab(sh)                                     # the blank sheet
        c = cost.get(i, 0)
        state['acc'] += c
        if (ops[i] in HEAVY and c) or state['acc'] >= state['next'] + step:
            state['next'] = state['acc']
            grab(sh)

    sh = replay(journal, on_op=on_op, progress=progress, ops=ops_filter)
    grab(sh)
    return cand


def animate(journal, out, seconds=20.0, fps=24, width=720, weight=12, hold=2.5, gif=None, gif_width=480,
            gif_fps=12, even=0.5, progress=True, order='script', lines_share=0.45):
    """order='script' replays the page in the order the script drew it (often tone first). order='lines' shows it
    the way an artist works: the pen lines first on bare paper, then the tones and blacks filling in under them
    (lines_share of the film for the lines); the finished page is held at the end either way."""
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('ffmpeg is needed to write the animation')
    n_frames = max(int(seconds * fps), 2)
    cost_of = lambda o: weight if o in HEAVY else (1 if o == 'stroke' else 0)
    tmp = tempfile.mkdtemp(prefix='manga-anim-')
    t = time.time()
    if order == 'lines':
        n1 = max(int(n_frames * lines_share), 2)
        c1 = _collect(journal, {'stroke'}, cost_of, n1, width, tmp, 'l', progress)
        lines = Image.open(c1[-1][1]).convert('RGB')
        c2 = _collect(journal, None, cost_of, n_frames - n1, width, tmp, 't', progress, under=lines)
        f1 = pick(np.array([c[0] for c in c1]), [c[2] for c in c1], n1, even)
        f2 = pick(np.array([c[0] for c in c2]), [c[2] for c in c2], n_frames - n1, even)
        seq = [c1[j][1] for j in f1] + [c2[j][1] for j in f2]
        # the true finished page (white scraped over a line stays white) for the hold
        sh = replay(journal)
        im = sh.image()
        h = int(round(im.height * width / im.width / 2)) * 2
        last = os.path.join(tmp, 'final.png')
        im.resize((width, h), Image.LANCZOS).save(last)
        seq += [last] * int(hold * fps)
    elif order == 'script':
        c = _collect(journal, None, cost_of, n_frames, width, tmp, 'c', progress)
        f = pick(np.array([x[0] for x in c]), [x[2] for x in c], n_frames, even)
        seq = [c[j][1] for j in f] + [c[-1][1]] * int(hold * fps)
    else:
        raise ValueError("order is 'script' or 'lines'")
    for k, path in enumerate(seq):
        os.link(path, os.path.join(tmp, f'{k:05d}.png'))
    n_out = len(seq)
    pattern = os.path.join(tmp, '%05d.png')
    written = []
    if out:
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', pattern,
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', out],
                       check=True)
        written.append(out)
    if gif:
        vf = (f'fps={gif_fps},scale={gif_width}:-1:flags=lanczos,split[a][b];'
              f'[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', pattern,
                        '-vf', vf, gif], check=True)
        written.append(gif)
    shutil.rmtree(tmp, ignore_errors=True)
    if progress:
        print(f'{", ".join(written)}: {n_out} frames, {time.time() - t:.0f}s')
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('journal')
    ap.add_argument('--out', help='MP4 file to write')
    ap.add_argument('--gif', help='GIF file to write (smaller, lower frame rate)')
    ap.add_argument('--seconds', type=float, default=20.0, help='length before the final hold')
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--width', type=int, default=720, help='MP4 width in px')
    ap.add_argument('--weight', type=float, default=12, help='screen time of a tone or fill, in strokes')
    ap.add_argument('--even', type=float, default=0.5,
                    help='0..1: share of screen time spread by work done; the rest follows visible change')
    ap.add_argument('--hold', type=float, default=2.5, help='seconds to hold the finished page')
    ap.add_argument('--order', choices=('script', 'lines'), default='script',
                    help="'lines': pen lines first on bare paper, then tone and blacks fill in under them")
    a = ap.parse_args()
    if not a.out and not a.gif:
        ap.error('give --out and/or --gif')
    animate(a.journal, a.out, a.seconds, a.fps, a.width, a.weight, a.hold, a.gif, even=a.even, order=a.order)


if __name__ == '__main__':
    main()
