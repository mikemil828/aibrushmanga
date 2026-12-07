"""Stroke count against what a person would draw, per area: the "painting pixels" trap, caught early.

    python -m manga.strokes page.jsonl [--cells 4x6] [--areas areas.json]

A hand lays down a few long strokes where a machine lays many short ones. From the journal this counts, per
cell of a grid (or per named area), the strokes, their median length and width, the share that are shorter than
about three line widths ("dots, not strokes"), and the share of the sheet's strokes the cell holds. It flags:

  * pixel painting   -- over 40% of at least 30 strokes are shorter than three widths or 1.5 mm: strokes that
                        are specks, the smallest pen going over the whole area;
  * crowding         -- a cell with over 4x the sheet's median stroke count and short strokes;
  * a recipe         -- one pen for over 95% of the strokes of a whole sheet of 100 or more (one recipe for the
                        whole sheet: the CLAUDE.md warning).

`areas` maps a name to a box in page px; `expect` (name -> a strokes range (lo, hi) a person would use) adds a
line when the count is outside it. The numbers are a prompt to look, not a verdict: tone-only areas have no strokes.
"""
import json
import sys
from collections import Counter

import numpy as np


def read(journal):
    """Strokes of a journal as a list of dicts: pts (Nx2 base px), pen (name), width_mm, length_mm; and the sheet
    info (width, height, px_per_mm)."""
    out, info = [], None
    with open(journal, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d['op'] == 'sheet':
                info = dict(width=d['width'], height=d['height'], ppm=d['px_per_mm'])
            elif d['op'] == 'stroke':
                p = np.asarray(d['points'], float)
                ppm = info['ppm']
                if len(p) < 2:
                    continue
                L = float(np.hypot(*np.diff(p, axis=0).T).sum()) / ppm
                pen = d['pen']
                w = pen['min_mm'] + (pen['max_mm'] - pen['min_mm']) * (d['pressure'] ** pen.get('gamma', 1.0))
                out.append(dict(pts=p, pen=pen['name'], width_mm=float(w), length_mm=L, mid=p.mean(0)))
    return out, info


def _stats(ss):
    n = len(ss)
    if n == 0:
        return dict(n=0, length_mm=0.0, width_mm=0.0, tiny=0.0, pens={})
    L = np.array([s['length_mm'] for s in ss]); W = np.array([s['width_mm'] for s in ss])
    tiny = float(np.mean((L < 3 * W) | (L < 1.5)))
    return dict(n=n, length_mm=float(np.median(L)), width_mm=float(np.median(W)), tiny=tiny,
                pens=dict(Counter(s['pen'] for s in ss)))


def report(journal, cells=(4, 6), areas=None, expect=None, min_n=30):
    """Returns dict: total, by_cell {(r, c): stats}, by_area, flags, notes."""
    ss, info = read(journal)
    Wp, Hp = info['width'], info['height']
    tot = _stats(ss)
    notes, flags = [], []
    by_cell, by_area = {}, {}
    cols, rows = cells[1], cells[0]
    cell_of = lambda s: (min(int(s['mid'][1] / Hp * rows), rows - 1), min(int(s['mid'][0] / Wp * cols), cols - 1))
    groups = {}
    for s in ss:
        groups.setdefault(cell_of(s), []).append(s)
    for r in range(rows):
        for c in range(cols):
            by_cell[(r, c)] = _stats(groups.get((r, c), []))
    counts = [v['n'] for v in by_cell.values() if v['n']]
    med = float(np.median(counts)) if counts else 0.0
    for (r, c), v in by_cell.items():
        box = (int(c * Wp / cols), int(r * Hp / rows), int((c + 1) * Wp / cols), int((r + 1) * Hp / rows))
        if v['n'] >= min_n and v['tiny'] > 0.4:
            flags.append(('pixel painting', (r, c), box))
            notes.append(f"cell {r},{c} {box}: {v['n']} strokes, {v['tiny']:.0%} are specks (median "
                         f"{v['length_mm']:.1f} mm long vs {v['width_mm']:.2f} mm wide): pixel painting? draw "
                         f"fewer, longer strokes that follow the form")
        elif med and v['n'] > 4 * med and v['tiny'] > 0.25:
            flags.append(('crowding', (r, c), box))
            notes.append(f"cell {r},{c} {box}: {v['n']} strokes, over 4x the typical cell ({med:.0f}), many short")
    for name, box in (areas or {}).items():
        inside = [s for s in ss if box[0] <= s['mid'][0] < box[2] and box[1] <= s['mid'][1] < box[3]]
        st = _stats(inside)
        by_area[name] = st
        if expect and name in expect:
            lo, hi = expect[name]
            if not lo <= st['n'] <= hi:
                notes.append(f"{name}: {st['n']} strokes, a person would use about {lo} to {hi}")
                flags.append(('count', name, box))
    if tot['n'] >= 100 and tot['pens']:
        pen, k = max(tot['pens'].items(), key=lambda t: t[1])
        if k / tot['n'] > 0.95:
            flags.append(('one recipe', None, None))
            notes.append(f"{k / tot['n']:.0%} of {tot['n']} strokes use one pen ({pen}): one recipe for the whole "
                         f"sheet. Different things are drawn with different pens, directions and weights")
    notes.insert(0, f"{tot['n']} strokes in all, median {tot['length_mm']:.1f} mm long and {tot['width_mm']:.2f} mm wide, "
                    f"{tot['tiny']:.0%} specks; pens " + ', '.join(f'{k} {v}' for k, v in tot['pens'].items()))
    return dict(total=tot, by_cell=by_cell, by_area=by_area, flags=flags, notes=notes)


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    a = sys.argv[1:]
    cells = (4, 6)
    areas = None
    if '--cells' in a:
        r_, c_ = a[a.index('--cells') + 1].split('x'); cells = (int(r_), int(c_))
    if '--areas' in a:
        with open(a[a.index('--areas') + 1], encoding='utf-8') as f:
            areas = {k: tuple(v) for k, v in json.load(f).items()}
    for n in report(a[0], cells=cells, areas=areas)['notes']:
        print('-', n)


if __name__ == '__main__':
    main()
