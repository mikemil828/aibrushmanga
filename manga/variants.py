"""Two or three strengths of one setting side by side, so a "darker" or "lighter" request is settled in one look:

    python -m manga.variants panel.py --set SHINE_LEVEL=0.32,0.45,0.55,0.7 --ref-box 560 1250 900 1560 \\
        --ref ref.png --out shine.png

The script's module-level constant NAME is set to each value in turn and only the box is drawn (tools.fragment,
exact, a few seconds each), labelled with its value; with --ref the reference's same area comes last. The
script's draw(sh) must read NAME when it runs (a module constant, not a number written inline). Send the sheet
and let the reader pick one, instead of a round per step (cherry blossom: the skirt streaks took two rounds).
"""
import argparse
import ast
import importlib.util
import os
import sys

from PIL import Image, ImageDraw, ImageFont

from . import tools


def _load(script):
    script = os.path.abspath(script)
    here = os.path.dirname(script)
    sys.path.insert(0, here); cwd = os.getcwd(); os.chdir(here)
    try:
        spec = importlib.util.spec_from_file_location('_variants_' + os.path.basename(script)[:-3], script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd); sys.path.remove(here)
    return mod, here


def variants(script, name, values, box=None, ref_box=None, ref=None, zoom=1, height=520, out=None, seed=None):
    """Draw the box once per value of the script's constant `name` and lay the results side by side, labelled.
    Returns the sheet (PIL image). The script is imported once; draw(sh) runs per value."""
    mod, here = _load(script)
    if not hasattr(mod, name):
        raise AttributeError(f'{script} has no module constant {name}: make the number a constant draw() reads')
    if box is None:
        box = mod.FR.page_box(ref_box)
    old = getattr(mod, name)
    tiles = []
    cwd = os.getcwd(); os.chdir(here)
    try:
        for v in values:
            setattr(mod, name, v)
            c = tools.fragment(mod.draw, (mod.W, mod.H), box, px_per_mm=getattr(mod, 'PPM', 8.0), zoom=zoom,
                               seed=7 if seed is None else seed)
            tiles.append((f'{name} = {v}' + ('  (now)' if v == old else ''), c.convert('RGB')))
    finally:
        setattr(mod, name, old); os.chdir(cwd)
    if ref is not None:
        rb = ref_box or (mod.FR.to_ref(box[0], box[1]) + mod.FR.to_ref(box[2], box[3]))
        tiles.append(('reference', Image.open(ref).convert('RGB').crop(tuple(int(round(t)) for t in rb))))
    font = ImageFont.load_default()
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        pass
    lab = 34
    ims = [(t, im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS)) for t, im in tiles]
    sheet = Image.new('RGB', (sum(im.width for _, im in ims) + 12 * (len(ims) - 1), height + lab), 'white')
    d = ImageDraw.Draw(sheet)
    x = 0
    for t, im in ims:
        sheet.paste(im, (x, lab))
        d.text((x + 6, 6), t, fill=(200, 40, 40), font=font)
        x += im.width + 12
    if out:
        sheet.save(out)
    return sheet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('script')
    ap.add_argument('--set', required=True, help='NAME=v1,v2,v3: the module constant and the values to try')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--box', type=float, nargs=4, help='page px: x0 y0 x1 y1')
    g.add_argument('--ref-box', type=float, nargs=4, help='reference px: x0 y0 x1 y1 (needs FR in the script)')
    ap.add_argument('--ref', help='the reference image: its same area comes last')
    ap.add_argument('--zoom', type=int, default=1)
    ap.add_argument('--height', type=int, default=520)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    name, vals = a.set.split('=', 1)
    values = [ast.literal_eval(v.strip()) for v in vals.split(',')]
    box = tuple(int(round(v)) for v in a.box) if a.box else None
    ref = os.path.abspath(a.ref) if a.ref else None
    variants(a.script, name.strip(), values, box=box, ref_box=a.ref_box, ref=ref, zoom=a.zoom, height=a.height,
             out=a.out)
    print(a.out)


if __name__ == '__main__':
    main()
