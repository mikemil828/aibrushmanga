"""Draw one area of a drawing script, for a quick try:

    python -m manga.quick examples/forest_path/panel.py --ref-box 700 800 1250 1080 --out try.png
    python -m manga.quick panel.py --box 1080 1230 1870 1630 --zoom 2 --out try.png --old panel.png --ref ref.png

The script must define draw(sh) and W, H; FR (its Frame) for --ref-box and --ref. The area comes out exactly as
the full drawing has it (see tools.quick), in a fraction of the time. With --old (the current panel) and --ref
(the reference), the output is old | new | reference side by side (tools.trio), the review sheet for one fix.
"""
import argparse
import importlib.util
import os
import sys

from . import tools


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('script')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--box', type=float, nargs=4, help='page px: x0 y0 x1 y1')
    g.add_argument('--ref-box', type=float, nargs=4, help='reference px: x0 y0 x1 y1 (needs FR in the script)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--zoom', type=int, default=1)
    ap.add_argument('--old', help='the current panel image: output becomes old | new | reference')
    ap.add_argument('--ref', help='the reference image (with --old)')
    a = ap.parse_args()
    box = tuple(int(round(v)) for v in a.box) if a.box else None
    new = tools.quick(a.script, box=box, ref_box=a.ref_box, zoom=a.zoom)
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
