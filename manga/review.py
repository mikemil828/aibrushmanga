"""One command for a review round: build, check, and lay out everything the round needs, numbered.

    python -m manga.review examples/forest_path/panel.py --build --print 2
    python -m manga.review examples/cherry_blossom/panel.py            # review the panel.png that is there

Next to the script it expects ref.png (the reference) and panel.png (the drawing), and the script must define
W, H and FR (its Frame), as every example does. Each run writes review/round-N/ (N counts up, earlier rounds
stay) with:

  tile_RC.png          drawing | reference tiles (tools.tiles)
  before-after.png     the areas that changed since the last round (the panel.png of round N-1 is kept as
                       round-N/previous.png), when there was a last round
  checks-overlay.png   red too black, blue too white, orange bare tone cuts (checks.report)
  outline-gaps.png     reference edges that carry no ink line (checks.outline_check)
  moire.txt            beating of overlapping dot tones in the print file, when there is one
  strokes.txt          stroke count per area against a hand (manga.strokes), when the journal is there
  report.txt           all the notes of the above in one place, and the weak-spot list to fill in

With --build the script is built first (manga.build; --print SCALE also makes the print file, which the moire
check reads). The report ends with a weak-spots section: write it honestly, a short list means you did not look
hard enough.
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from . import tools, checks


def next_round(root):
    os.makedirs(root, exist_ok=True)
    k = [int(n[6:]) for n in os.listdir(root) if n.startswith('round-') and n[6:].isdigit()]
    return max(k, default=0) + 1


def changed_boxes(old, new, min_area=400, limit=6, thresh=0.08):
    """Boxes (drawing px) where two renders of a panel differ."""
    a = np.asarray(old.convert('L'), np.float32) / 255
    b = np.asarray(new.convert('L'), np.float32) / 255
    if a.shape != b.shape:
        return []
    diff = nd.gaussian_filter(np.abs(a - b), 2) > thresh
    return checks._boxes(diff, min_area=min_area, pad=24, limit=limit)


def review(script, build=False, print_scale=None, ref=None, panel=None, out=None, cols=2, rows=3,
           journal='page.jsonl', cached=False, dpi=None, fit=None, bw=False,
           black=0.08, paper=0.85, ignore=None, zones=None):
    script = os.path.abspath(script)
    here = os.path.dirname(script)
    ref = ref or os.path.join(here, 'ref.png')
    panel = panel or os.path.join(here, 'panel.png')
    root = out or os.path.join(here, 'review')
    lines = []

    def say(t):
        print(t); lines.append(t)

    prev = None
    if build:
        if os.path.exists(panel):
            prev = Image.open(panel).convert('RGB').copy()
        from . import build as _b
        pr = _b.build(script, journal, scale=print_scale, dpi=dpi, fit=fit, cached=cached, bw=bw)
    else:
        pr = None
    rn = next_round(root)
    d = os.path.join(root, f'round-{rn}')
    os.makedirs(d)
    if prev is None and rn > 1:
        p = os.path.join(root, f'round-{rn - 1}', 'panel.png')
        prev = Image.open(p).convert('RGB') if os.path.exists(p) else None
    mod, _ = tools.load_script(script, '_review_')
    FR = mod.FR
    new = Image.open(panel).convert('RGB')
    refim = Image.open(ref).convert('RGB')
    new.save(os.path.join(d, 'panel.png'))
    say(f'review round {rn}: {os.path.basename(script)}')
    tools.tiles(new, refim, FR, cols=cols, rows=rows, out=os.path.join(d, 'tile_{r}{c}.png'), height=900)
    say(f'- tiles: {rows * cols} in {d}')
    if prev is not None:
        prev.save(os.path.join(d, 'previous.png'))
        bx = changed_boxes(prev, new)
        if bx:
            tools.before_after(prev, new, bx, out=os.path.join(d, 'before-after.png'))
            say(f'- before/after: {len(bx)} changed area(s): {bx}')
        else:
            say('- before/after: nothing changed since the last round')
    jr = os.path.join(here, journal)
    jr = jr if os.path.exists(jr) and os.path.isdir(jr + '.d') else None
    if zones is None:
        zones = getattr(mod, 'CHECK_ZONES', None)
    if ignore is None:
        ignore = getattr(mod, 'CHECK_IGNORE', None)
    zones = checks._resolve_hook(zones, mod)
    ignore = checks._resolve_hook(ignore, mod)
    say('checks:')
    try:
        vr, bc = checks.report(new, refim, frame=FR, out=os.path.join(d, 'checks-overlay.png'), journal=jr,
                               black=black, paper=paper, ignore=ignore, zones=zones)
        if vr.get('zone_notes'):
            lines.append('  Zone overrides: ' + '; '.join(vr['zone_notes']))
        for n in vr['notes'] + bc['notes']:
            lines.append('  ' + n)
        gaps = bc['outline']['gaps']
        if gaps.any():
            checks.overlay(np.asarray(refim.convert('L')), [gaps], out=os.path.join(d, 'outline-gaps.png'),
                           colours=((255, 0, 0),))
    except Exception as e:                                      # a check must never stop a review
        say(f'  checks failed: {e}')
    if pr and os.path.exists(pr):
        mr = checks.moire_check(Image.open(pr).convert('L'))
        say('moire (print file): ' + mr['notes'][0])
        with open(os.path.join(d, 'moire.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(mr['notes']) + '\n')
    if jr:
        from . import strokes
        sr = strokes.report(jr)
        with open(os.path.join(d, 'strokes.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(sr['notes']) + '\n')
        say('strokes: ' + sr['notes'][0])
        for n in sr['notes'][1:6]:
            say('  ' + n)
    say('')
    say('Weak spots (write them honestly; a short list means you did not look hard enough):')
    say('- ')
    with open(os.path.join(d, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('script')
    ap.add_argument('--build', action='store_true', help='build the script first (manga.build)')
    ap.add_argument('--cached', action='store_true', help='with --build: skip the build when inputs are unchanged')
    ap.add_argument('--print', dest='scale', type=float, default=None, help='with --build: also the print, at this scale')
    ap.add_argument('--dpi', type=float, default=None, help='with --build: replay print for this printer resolution')
    ap.add_argument('--fit', default=None, help='with --dpi: paper to fit (letter, a4, b4, legal)')
    ap.add_argument('--bw', action='store_true', help='with --build: 1-bit black and white print output')
    ap.add_argument('--ref'); ap.add_argument('--panel'); ap.add_argument('--out')
    ap.add_argument('--cols', type=int, default=2); ap.add_argument('--rows', type=int, default=3)
    a = ap.parse_args()
    review(a.script, a.build, a.scale, a.ref, a.panel, a.out, a.cols, a.rows,
           cached=a.cached, dpi=a.dpi, fit=a.fit, bw=a.bw)


if __name__ == '__main__':
    main()
