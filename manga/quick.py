"""Draw one area of a drawing script, for a quick try:

    python -m manga.quick examples/forest_path/panel.py --ref-box 700 800 1250 1080 --out try.png
    python -m manga.quick panel.py --box 1080 1230 1870 1630 --zoom 2 --out try.png --old panel.png --ref ref.png
    python -m manga.quick panel.py --box 1080 1230 1870 1630 --paste panel.png     # edit the panel in place
    python -m manga.quick panel.py --ref-box 860 640 1260 960 --fast --out try.png    # quicker, near-exact

The script must define draw(sh) and W, H; FR (its Frame) for --ref-box and --ref. The area comes out exactly as
the full drawing has it (see tools.quick), in a fraction of the time. With --old (the current panel) and --ref
(the reference), the output is old | new | reference side by side (tools.trio), the review sheet for one fix.
With --paste PANEL the new area is pasted into that panel image (the previous one is kept as PANEL.before.png),
so a small fix is an exact-area redraw of the panel instead of a full rebuild. Slow reference analysis can be
cached on disk between runs (manga.cache); with it most of a quick run is the drawing itself. The journal is not touched:
rebuild (manga.build --cached) before a print or a final.
"""
import argparse
import importlib.util
import os
import sys

from . import tools


def _page_box(script, box, ref_box):
    script = os.path.abspath(script)
    here = os.path.dirname(script)
    sys.path.insert(0, here)
    cwd = os.getcwd(); os.chdir(here)
    try:
        spec = importlib.util.spec_from_file_location('_quick_paste', script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd); sys.path.remove(here)
    return tuple(int(round(v)) for v in (box or mod.FR.page_box(ref_box)))


def paste(script, panel, new, box, ref_box, zoom=1):
    """Paste a quick() result into the panel image `panel`, keeping the old one as <panel>.before.png."""
    from PIL import Image
    pb = tuple(box) if box else _page_box(script, None, ref_box)
    old = Image.open(panel).convert('RGB')
    stem, ext = os.path.splitext(panel)
    old.save(stem + '.before' + ext)
    n = new.convert('RGB')
    if zoom != 1:
        n = n.resize((pb[2] - pb[0], pb[3] - pb[1]))
    old.paste(n, pb[:2])
    old.save(panel)
    print(panel, 'updated; previous kept as', stem + '.before' + ext)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('script')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--box', type=float, nargs=4, help='page px: x0 y0 x1 y1')
    g.add_argument('--ref-box', type=float, nargs=4, help='reference px: x0 y0 x1 y1 (needs FR in the script)')
    ap.add_argument('--out')
    ap.add_argument('--paste', help='paste the new area into this panel image (a backup .before.png is kept)')
    ap.add_argument('--zoom', type=int, default=1)
    ap.add_argument('--fast', action='store_true',
                    help='scale reference arrays up for the area alone: faster, near-exact (see tools.fragment)')
    ap.add_argument('--seed', type=int, help="the sheet's seed (default: the script's SEED, else 7)")
    ap.add_argument('--old', help='the current panel image: output becomes old | new | reference')
    ap.add_argument('--ref', help='the reference image (with --old)')
    a = ap.parse_args()
    box = tuple(int(round(v)) for v in a.box) if a.box else None
    if not (a.out or a.paste):
        ap.error('give --out or --paste')
    new = tools.quick(a.script, box=box, ref_box=a.ref_box, zoom=a.zoom, seed=a.seed, fast=a.fast)
    if a.paste:
        paste(a.script, a.paste, new, box, a.ref_box, a.zoom)
        if not a.out:
            return
    if not a.old:
        new.save(a.out)
        print(a.out)
        return
    # old | new | reference for the same area: paste the try into a copy of the old panel, then cut all three
    from PIL import Image
    script = os.path.abspath(a.script)
    here = os.path.dirname(script)
    sys.path.insert(0, here)
    cwd = os.getcwd(); os.chdir(here)
    try:
        spec = importlib.util.spec_from_file_location('_quick_frame', script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd); sys.path.remove(here)
    pb = box or mod.FR.page_box(a.ref_box)
    rb = a.ref_box or tuple(mod.FR.to_ref(pb[0], pb[1]) + mod.FR.to_ref(pb[2], pb[3]))
    old = Image.open(a.old).convert('RGB')
    page = old.copy()
    page.paste(new if a.zoom == 1 else new.resize((pb[2] - pb[0], pb[3] - pb[1])), pb[:2])
    tools.trio(old, page, a.ref or os.path.join(here, 'ref.png'), mod.FR, rb, out=a.out)
    print(a.out)


if __name__ == '__main__':
    main()
