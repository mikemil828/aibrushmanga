"""Automatic checks on a finished drawing: the black/white share against the reference, and bare tone cuts.

Two rules Michael set while reviewing, now measured instead of eyeballed:

* Solid black only where the reference is black, pure paper only where the reference is white (use the full
  contrast range that is there). `value_report` compares the share of each, says where the drawing is blacker or
  whiter than the reference, and how much of the reference's contrast range the drawing uses.
* Where two tones or patterns meet there is a drawn line or a gradual blend, never a bare cut.
  `blend_check` finds step edges between two inked areas that carry no ink line.

`value_grid` compares value and local contrast cell by cell. `outline_check` finds strong reference edges that no ink line carries (a silhouette gone invisible), and
`moire_check` looks for beating between overlapping dot tones in a 1-bit print. `report` runs the first three.

All take the drawing as a Sheet, a rendered picture (anything `PIL.Image` opens: read through `ink_value`, so
paper is 1 and solid ink 0 whatever colours the page renders them in) or an array of values (1 = paper), and the
reference as a grey picture. If the drawing is a whole page and the reference only fills part of it, pass the `Frame`
(or a `box` in page px) and the drawing is cut to the reference's area and scaled to it first.

    python -m manga.checks drawing.png ref.png [x0 y0 x1 y1] [--journal=page.jsonl]   # report + checks-overlay.png

Give the journal when you have it: the bare-cut check then knows exactly which marks are drawn lines.
"""
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd


def _grey(img):
    if isinstance(img, (str, bytes)) or hasattr(img, '__fspath__'):
        img = Image.open(img)
    if isinstance(img, Image.Image):
        a = np.asarray(img.convert('L'), np.float32) / 255
    else:
        a = np.asarray(img, np.float32)
        if a.ndim == 3:
            a = a.mean(2)
        if a.max() > 1.5:
            a = a / 255
    return a


def _luma(rgb):
    r, g, b = rgb
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def ink_value(drawn, paper=None, ink=None):
    """A drawing as the value the print will have: 1 = bare paper, 0 = solid ink, a tone = 1 - its coverage.

    A Sheet is read from its ink buffer directly. A rendered picture (a file or PIL image of a page) is mapped
    from the sheet's paper and ink colours (off-white 0.96 and dark grey 0.07 on screen by default) to 1 and 0:
    read raw, a page's paper never reaches pure white and its darkest tone looks a step lighter than it is, which
    is how a round of the city panel went into "fixing" a dot screen that was right. An array is taken as values
    already."""
    from .sheet import PAPER, INK
    from . import settings
    if hasattr(drawn, 'ink') and hasattr(drawn, 'image'):
        return 1.0 - np.clip(np.asarray(drawn.ink, np.float32), 0, 1)
    rendered = isinstance(drawn, (str, bytes, Image.Image)) or hasattr(drawn, '__fspath__')
    g = _grey(drawn)
    if not rendered:
        return g
    sec = settings.section('sheet')
    p = _luma(paper if paper is not None else sec.get('paper', PAPER))
    q = _luma(ink if ink is not None else sec.get('ink', INK))
    return np.clip((g - q) / (p - q), 0, 1).astype(np.float32)


def to_reference(drawn, ref, box=None, frame=None):
    """Cut `drawn` to the reference's area and scale it to the reference's size. Returns (drawn, ref) greys at the
    reference's size. box = (x0, y0, x1, y1) in drawn px, or a Frame (its page box is used). The drawing is
    read as print values (ink_value), the reference as it is."""
    d, r = ink_value(drawn), _grey(ref)
    if frame is not None:
        box = (frame.ox, frame.oy, frame.ox + frame.RW * frame.s, frame.oy + frame.RH * frame.s)
    if box is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        d = d[y0:y1, x0:x1]
    if d.shape != r.shape:
        im = Image.fromarray((d * 255).astype(np.uint8)).resize((r.shape[1], r.shape[0]), Image.BOX)
        d = np.asarray(im, np.float32) / 255
    return d, r


def _blur_to(d, sigma):
    return nd.gaussian_filter(d, sigma) if sigma > 0 else d


_ZONE_KEYS = frozenset({
    'mask', 'box', 'black', 'paper', 'ignore', 'ignore_black', 'ignore_paper', 'name', 'note',
})


def _to_ref_array(arr, ref_shape, box=None, frame=None, is_mask=False):
    """Align a mask or threshold map (ref-sized, panel-sized, or page-sized with box/frame) to `ref_shape`."""
    H, W = ref_shape
    a = np.asarray(arr)
    if a.ndim == 3:
        a = a.mean(axis=-1)
    if a.shape != (H, W):
        if frame is not None:
            box = (frame.ox, frame.oy, frame.ox + frame.RW * frame.s, frame.oy + frame.RH * frame.s)
        if box is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            if 0 <= y0 < y1 <= a.shape[0] and 0 <= x0 < x1 <= a.shape[1] and (
                a.shape != (y1 - y0, x1 - x0) or (x0 == 0 and y0 == 0)
            ):
                a = a[y0:y1, x0:x1]
    if a.shape != (H, W):
        if is_mask:
            m = a.astype(np.uint8) * 255 if a.dtype == bool else (a > 0).astype(np.uint8) * 255
            im = Image.fromarray(m).resize((W, H), Image.NEAREST)
            return np.asarray(im) > 0
        im = Image.fromarray(a.astype(np.float32), mode='F').resize((W, H), Image.NEAREST)
        return np.asarray(im, np.float32)
    return (a > 0) if (is_mask and a.dtype != bool) else (a if is_mask else a.astype(np.float32))


def _zone_mask(spec, ref_shape, box=None, frame=None):
    """Resolve a zone selector (`mask` polygon or raster array, and/or `box` in ref px) to a boolean mask."""
    H, W = ref_shape
    m = None
    ms = spec.get('mask')
    if ms is not None:
        if isinstance(ms, (list, tuple)):
            if len(ms) > 0 and isinstance(ms[0], (list, tuple)) and len(ms[0]) == 2:
                if len(ms) < 3:
                    m = np.zeros((H, W), dtype=bool)
                else:
                    im = Image.new('L', (W, H), 0)
                    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in ms], fill=255)
                    m = np.asarray(im) > 0
            elif len(ms) == 0:
                m = np.zeros((H, W), dtype=bool)
            else:
                m = _to_ref_array(ms, ref_shape, box=box, frame=frame, is_mask=True)
        else:
            m = _to_ref_array(ms, ref_shape, box=box, frame=frame, is_mask=True)
    bx = spec.get('box')
    if bx is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in bx]
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = max(0, y0), min(H, y1)
        bm = np.zeros((H, W), dtype=bool)
        if x1 > x0 and y1 > y0:
            bm[y0:y1, x0:x1] = True
        m = bm if m is None else (m & bm)
    if m is None:
        m = np.ones((H, W), dtype=bool)
    return m


def zone_maps(ref_shape, black=0.08, paper=0.85, ignore=None, zones=None, box=None, frame=None):
    """Build per-pixel `(black_map, paper_map, ign_all, ign_black, ign_paper, zone_notes)` for `ref_shape`.

    Each entry in `zones` is a dict with optional selectors (`box=(x0, y0, x1, y1)` in ref px,
    `mask` as a polygon `[(x, y), ...]` in ref px or 2D raster array in ref or page coordinates; omitted means
    the full reference) and any of `black`, `paper`, `ignore`, `ignore_black`, `ignore_paper`, `name`, `note`.
    Zones apply in painter's order (later zones overwrite earlier ones where they overlap).
    """
    H, W = ref_shape
    black_map = np.full((H, W), float(black), dtype=np.float32)
    paper_map = np.full((H, W), float(paper), dtype=np.float32)
    ign_all = np.zeros((H, W), dtype=bool)
    ign_b = np.zeros((H, W), dtype=bool)
    ign_w = np.zeros((H, W), dtype=bool)
    if ignore is not None:
        ign_all |= _to_ref_array(ignore, ref_shape, box=box, frame=frame, is_mask=True)
    zone_notes = []
    for idx, z in enumerate(zones or ()):
        bad = set(z) - _ZONE_KEYS
        if bad:
            raise ValueError(f"Unknown zone keys {sorted(bad)}; expected one of {sorted(_ZONE_KEYS)}")
        m = _zone_mask(z, ref_shape, box=box, frame=frame)
        if 'black' in z and z['black'] is not None:
            black_map[m] = float(z['black'])
        if 'paper' in z and z['paper'] is not None:
            paper_map[m] = float(z['paper'])
        if 'ignore' in z:
            ign_all[m] = bool(z['ignore'])
        if 'ignore_black' in z:
            ign_b[m] = bool(z['ignore_black'])
        if 'ignore_paper' in z:
            ign_w[m] = bool(z['ignore_paper'])
        parts = []
        if 'black' in z and z['black'] is not None:
            parts.append(f"black={float(z['black']):.2f}")
        if 'paper' in z and z['paper'] is not None:
            parts.append(f"paper={float(z['paper']):.2f}")
        if z.get('ignore'):
            parts.append('ignored')
        else:
            if z.get('ignore_black'):
                parts.append('ignore black')
            if z.get('ignore_paper'):
                parts.append('ignore paper')
        if z.get('note'):
            parts.append(str(z['note']))
        if parts:
            label = z.get('name') or f"zone {idx + 1}"
            zone_notes.append(f"{label}: {', '.join(parts)}")
    return black_map, paper_map, ign_all, (ign_all | ign_b), (ign_all | ign_w), zone_notes


def value_report(drawn, ref, box=None, frame=None, black=0.08, paper=0.85, sigma=2.0, min_area=150,
                 ignore=None, zones=None):
    """Compare how much solid black and pure paper the drawing has with what the reference has.

    black -- default reference lightness below which a place counts as black (blurred; the engine's own BLACK).
    paper -- default reference lightness above which a place counts as white.
    sigma -- blur in reference px before measuring, so tone dots read as their grey and line work stays dark.
    ignore -- optional mask (ref-sized or page-sized via box/frame) of pixels excluded from measurement.
    zones -- optional list of zone override dicts (see `zone_maps`) overriding `black`/`paper` or ignoring regions.

    Returns a dict:
      black_ref, black_drawn, paper_ref, paper_drawn  -- shares of the measured area (0..1)
      ignored_share -- fraction of reference pixels excluded by `ignore` / ignored zones
      zone_notes -- human-readable summary of applied zone overrides
      range_ref, range_drawn -- 2nd to 98th percentile of blurred lightness (the contrast range in use)
      too_black, too_white -- masks (reference size) of places that break the rule: black in the drawing where the
                              reference is not black; paper in the drawing where the reference is not white
      too_black_boxes, too_white_boxes -- the biggest such places as (x0, y0, x1, y1), largest first
      notes -- plain sentences saying what to fix
    """
    d, r = to_reference(drawn, ref, box, frame)
    db, rb = _blur_to(d, sigma), _blur_to(r, sigma)
    black_map, paper_map, ign_all, ign_b, ign_w, zone_notes = zone_maps(
        d.shape, black=black, paper=paper, ignore=ignore, zones=zones, box=box, frame=frame)
    ref_black, ref_paper = rb < black_map, rb > paper_map
    # the drawing's black is solid ink, so test it after a smaller blur than the tone's; paper is the same
    dk = nd.gaussian_filter(d, sigma * 0.6)
    dr_black, dr_paper = dk < 0.12, dk > 0.96
    # where the reference is clearly not black / not white, with some slack at the edges of such places
    # (no slack when a zone forbids black <= 0.0 or paper >= 1.0)
    ok_black = nd.binary_dilation(ref_black, iterations=4) | (rb < np.where(black_map > 0.0, black_map + 0.06, -1.0))
    ok_paper = nd.binary_dilation(ref_paper, iterations=4) | (rb > np.where(paper_map < 1.0, paper_map - 0.08, 2.0))
    too_black = nd.binary_opening(dr_black & ~ok_black & ~ign_b, iterations=1)
    too_white = nd.binary_opening(dr_paper & ~ok_paper & ~ign_w, iterations=1)
    vb, vw, va = ~ign_b, ~ign_w, ~ign_all
    nb, nw = float(vb.sum()), float(vw.sum())
    out = dict(black_ref=float((ref_black & vb).sum()) / nb if nb > 0 else 0.0,
               black_drawn=float((dr_black & vb).sum()) / nb if nb > 0 else 0.0,
               paper_ref=float((ref_paper & vw).sum()) / nw if nw > 0 else 0.0,
               paper_drawn=float((dr_paper & vw).sum()) / nw if nw > 0 else 0.0,
               ignored_share=float(ign_all.sum()) / float(d.size),
               zone_notes=zone_notes,
               range_ref=tuple(np.percentile(rb[va], [2, 98]).round(3)) if va.any() else (0.0, 0.0),
               range_drawn=tuple(np.percentile(db[va], [2, 98]).round(3)) if va.any() else (0.0, 0.0),
               too_black=too_black, too_white=too_white)
    out['too_black_boxes'] = _boxes(too_black, min_area)
    out['too_white_boxes'] = _boxes(too_white, min_area)
    notes = []
    if out['black_drawn'] > out['black_ref'] * 1.25 + 0.01:
        notes.append(f"Black share {out['black_drawn']:.1%} against {out['black_ref']:.1%} in the reference: "
                     f"{len(out['too_black_boxes'])} places are black where the reference is not "
                     f"(dark tone stepped by value instead; dense stipple at 0.85-0.96 for near-black).")
    elif out['black_drawn'] < out['black_ref'] * 0.6 - 0.005:
        notes.append(f"Black share {out['black_drawn']:.1%} against {out['black_ref']:.1%}: the darkest places "
                     f"are not reaching black, so the drawing is flatter than the reference.")
    if out['paper_drawn'] > out['paper_ref'] * 1.25 + 0.01:
        notes.append(f"Paper share {out['paper_drawn']:.1%} against {out['paper_ref']:.1%}: "
                     f"{len(out['too_white_boxes'])} places are bare paper where the reference is only light "
                     f"(give them at least a light tone).")
    elif out['paper_drawn'] < out['paper_ref'] * 0.6 - 0.005:
        notes.append(f"Paper share {out['paper_drawn']:.1%} against {out['paper_ref']:.1%}: the real highlights "
                     f"do not stand out; scrape more paper where the reference is white.")
    lo_r, hi_r = out['range_ref']; lo_d, hi_d = out['range_drawn']
    if (hi_d - lo_d) < (hi_r - lo_r) - 0.12:
        notes.append(f"Contrast range {lo_d:.2f}..{hi_d:.2f} against the reference's {lo_r:.2f}..{hi_r:.2f}: "
                     f"use more of the range.")
    if not notes:
        notes.append('Black and paper shares match the reference overall.')
    if out['too_black_boxes'] and not any('Black share' in n for n in notes):
        notes.append(f"{len(out['too_black_boxes'])} places are solid black where the reference is not "
                     f"(largest at {out['too_black_boxes'][0]}).")
    if out['too_white_boxes'] and not any('Paper share' in n for n in notes):
        notes.append(f"{len(out['too_white_boxes'])} places are bare paper where the reference is only light "
                     f"(largest at {out['too_white_boxes'][0]}); check they are real highlights.")
    out['notes'] = notes
    return out


def value_grid(drawn, ref, box=None, frame=None, cols=8, rows=6, sigma=2.0, local=12.0, ignore=None):
    """The drawing's value against the reference's, cell by cell: the check that kept the city panel's tone honest.

    Each cell gets the mean value (after a `sigma` blur, so dots read as their grey) and the local contrast (mean
    absolute difference from a `local` px blur: how much the area varies inside, which a flat tone loses). Returns
    a dict with 'value' and 'contrast' arrays (rows x cols) of drawing minus reference, the overall 'value_gap'
    and 'contrast_ratio' (drawing / reference), and 'notes' naming the worst cells (row, col). The drawing is read
    as print values (ink_value). Optional `ignore` mask excludes pixels from cell and overall averages."""
    d, r = to_reference(drawn, ref, box, frame)
    ign = _to_ref_array(ignore, d.shape, box=box, frame=frame, is_mask=True) if ignore is not None else None
    valid = ~ign if ign is not None else np.ones(d.shape, dtype=bool)
    if ign is not None and ign.any():
        vf = valid.astype(np.float32)

        def _blur(a, s):
            if s <= 0:
                return a
            w = nd.gaussian_filter(vf, s)
            return np.where(w > 1e-6, nd.gaussian_filter(np.where(valid, a, 0.0), s) / np.maximum(w, 1e-6), a)

        db, rb = _blur(d, sigma), _blur(r, sigma)
        cd, cr = np.abs(db - _blur(db, local)), np.abs(rb - _blur(rb, local))
    else:
        db, rb = _blur_to(d, sigma), _blur_to(r, sigma)
        cd, cr = np.abs(db - nd.gaussian_filter(db, local)), np.abs(rb - nd.gaussian_filter(rb, local))
    H, W = d.shape
    val, con = np.zeros((rows, cols)), np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            sl = (slice(i * H // rows, (i + 1) * H // rows), slice(j * W // cols, (j + 1) * W // cols))
            vm = valid[sl]
            if vm.any():
                val[i, j] = db[sl][vm].mean() - rb[sl][vm].mean()
                con[i, j] = cd[sl][vm].mean() - cr[sl][vm].mean()
    cr_mean = float(cr[valid].mean()) if valid.any() else 0.0
    cd_mean = float(cd[valid].mean()) if valid.any() else 0.0
    out = dict(value=val.round(3), contrast=con.round(3),
               value_gap=float(db[valid].mean() - rb[valid].mean()) if valid.any() else 0.0,
               contrast_ratio=(cd_mean / cr_mean) if cr_mean > 1e-6 else 1.0)
    notes = []
    for name, a, lim, word in (('value', val, 0.06, ('lighter', 'darker')),
                               ('contrast', con, 0.03, ('busier', 'flatter'))):
        k = np.unravel_index(np.argmax(np.abs(a)), a.shape)
        if abs(a[k]) > lim:
            notes.append(f"Cell {tuple(int(v) for v in k)} is {word[0] if a[k] > 0 else word[1]} than the reference "
                         f"by {abs(a[k]):.2f} ({name}).")
    if out['contrast_ratio'] < 0.8:
        notes.append(f"Local contrast is {out['contrast_ratio']:.0%} of the reference's: the tone is flatter; push "
                     f"each place away from its surroundings before cutting it into steps.")
    out['notes'] = notes or ['Value and local contrast match the reference cell by cell.']
    return out


def _boxes(mask, min_area=150, pad=6, limit=12):
    lab, n = nd.label(nd.binary_dilation(mask, iterations=6))
    if n == 0:
        return []
    area = nd.sum(mask, lab, np.arange(1, n + 1))
    objs = nd.find_objects(lab)
    out = []
    for i in np.argsort(-area):
        if area[i] < min_area or len(out) >= limit:
            break
        sl = objs[i]
        out.append((max(sl[1].start - pad, 0), max(sl[0].start - pad, 0), sl[1].stop + pad, sl[0].stop + pad))
    return out


def _line_ink(ink, length=13, width=5):
    """Ink that is stroke-like: long thin runs of solid ink, in four directions. Fat ink (black fills, dense tone)
    and tone dots (shorter than `length`) drop out."""
    r = max(int(width), 1)
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    fat = nd.binary_opening(ink, structure=(xx * xx + yy * yy) <= r * r)
    thin = ink & ~nd.binary_dilation(fat, iterations=1)
    keep = np.zeros_like(ink)
    k = length
    for se in (np.ones((1, k), bool), np.ones((k, 1), bool), np.eye(k, dtype=bool), np.eye(k, dtype=bool)[::-1]):
        keep |= nd.binary_opening(thin, structure=se)
    # a stroke is a sparse curve in its bounding box; a screen's lattice fills its box
    lab, n = nd.label(keep, structure=np.ones((3, 3)))
    ok = np.zeros(n + 1, bool)
    for i, sl in enumerate(nd.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        ok[i] = max(h, w) >= 1.5 * k and (lab[sl] == i).sum() < 0.3 * h * w
    return ok[lab]


def blend_check(drawn, box=None, frame=None, sigma=3.0, step=0.2, reach=4, line_len=13,
                ignore_paper=True, region=None, min_len=25, lines=None, margin=16):
    """Find bare cuts: places where one tone meets another along a sharp step with no drawn line on it.

    A step is a change of at least `step` in lightness within `reach` px, seen through a blur of `sigma` (so tone
    dots read as their grey). A drawn line (a thin solid stroke at least `line_len` px long) within `sigma` px of
    the step makes it fine, and so does a gradual change (less than `step` over `reach` px). With ignore_paper, a tone cut to paper is not
    flagged (that is how tone is laid); set it False to see those as well. `region` limits the check to a mask
    (a panel's inside); `margin` px at the box's edge are skipped. `lines` is a mask of the drawn line work (same size as `drawn`; see `line_mask`): exact,
    and much better than the default, which guesses strokes from the picture (it cannot tell a stroke from the
    row of a dense screen). box / frame cut the drawing to the panel first, at drawing resolution.

    Returns a dict: cuts (mask), length (px of bare cut), boxes (the longest places, (x0, y0, x1, y1), largest
    first), share (bare cut length as a fraction of all step-edge length), notes.
    """
    d = ink_value(drawn)
    if frame is not None:
        box = (frame.ox, frame.oy, frame.ox + frame.RW * frame.s, frame.oy + frame.RH * frame.s)
    if box is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        d = d[y0:y1, x0:x1]
    # a step: lightness (blurred by `sigma`, so tone dots read as their grey) changes by `step` within a window
    # of 2 * reach + 1 px. A blend spreads the same change over a wider band and stays under it. Only the core
    # of each edge counts (a strong step also has a broad skirt).
    db = nd.gaussian_filter(d, sigma)
    size = 2 * reach + 1
    contrast = nd.maximum_filter(db, size=size) - nd.minimum_filter(db, size=size)
    g = np.hypot(nd.sobel(db, 0), nd.sobel(db, 1))
    edge = (contrast >= step) & (g >= 0.6 * nd.maximum_filter(g, size=size))
    if ignore_paper:
        pap = nd.binary_opening(nd.gaussian_filter(d, 1.0) > 0.96, iterations=2)
        edge &= ~nd.binary_dilation(pap, iterations=reach)
    # a line stands out from the tone around it; the rows of a dense tone do not
    fine = nd.gaussian_filter(d, 0.7)
    if lines is None:
        ink = (fine < 0.35) & (nd.gaussian_filter(d, 4.0) - fine > 0.12)
        lines = _line_ink(ink, line_len)
    else:
        lines = np.asarray(lines, bool)
        if box is not None or frame is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            lines = lines[y0:y1, x0:x1]
    lines = nd.binary_dilation(lines, iterations=int(round(sigma)) + reach)
    if region is not None:
        edge &= np.asarray(region, bool)
    if margin:
        edge[:margin] = edge[-margin:] = False        # the panel border and the cut of the box itself
        edge[:, :margin] = edge[:, -margin:] = False
    cuts = nd.binary_opening(edge & ~lines, iterations=1)
    # keep only stretches of real length (a cut is a line, not a speck): the longer side of the bounding box
    lab, n = nd.label(cuts, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for i, sl in enumerate(nd.find_objects(lab), 1):
        keep[i] = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) >= min_len
    cuts &= keep[lab]
    band = 2.0 * reach                      # an edge band is about this many px wide, so area / band ~ length
    length = int(cuts.sum() / band)
    total = int(edge.sum() / band)
    out = dict(cuts=cuts, length=length, share=length / max(total, 1), boxes=_boxes(cuts, min_len, limit=12))
    if length == 0:
        out['notes'] = ['No bare tone cuts found.']
    else:
        out['notes'] = [f"{len(out['boxes'])} places where two tones meet in a bare cut, {length} px of edge in all "
                        f"({out['share']:.0%} of the step edges): ink a line there, or blend the tones."]
    return out


def outline_check(drawn, ref, box=None, frame=None, lines=None, step=0.22, sigma=2.5, reach=4, min_len=18,
                  min_area=60):
    """Is every strong edge of the reference carried by an ink line? A silhouette that goes invisible (an ear, a
    cheek, a sleeve against the background) shows up here.

    An edge counts when the reference's blurred lightness changes by `step` or more across it. It is carried when
    ink lies within `reach` px of it in the drawing (`lines`: the line work as a bool mask at the reference's
    size or the page's, e.g. `line_mask(journal)`; without it, any dark pixel of the drawing counts, so a black
    area or a dark tone also carries an edge). Gaps shorter than `min_len` px are ignored.

    Returns dict: edge_px, carried (share 0..1), gaps (bool mask), gap_boxes (largest first), notes."""
    d, r = to_reference(drawn, ref, box, frame)
    rb = _blur_to(r, sigma)
    gy, gx = nd.sobel(rb, 0) / 8, nd.sobel(rb, 1) / 8
    mag = np.hypot(gx, gy)
    hi = nd.maximum_filter(rb, 5) - nd.minimum_filter(rb, 5)
    edge = (mag > step / 4) & (hi > step)
    edge &= mag >= nd.maximum_filter(mag, 3) * 0.8             # thin: keep the crest of each edge
    if lines is not None:
        ink = np.asarray(lines, bool)
        bx = box if box is not None else (None if frame is None else (frame.ox, frame.oy, frame.ox + frame.RW * frame.s,
                                                                       frame.oy + frame.RH * frame.s))
        if bx is not None and ink.shape[0] > d.shape[0] * 1.2:       # a whole-page mask: cut it to the same area
            x0, y0, x1, y1 = [int(round(v)) for v in bx]
            ink = ink[y0:y1, x0:x1]
        if ink.shape != d.shape:
            ink = np.asarray(Image.fromarray(ink.astype(np.uint8) * 255).resize((d.shape[1], d.shape[0]),
                                                                              Image.BOX)) > 40
    else:
        ink = nd.gaussian_filter(d, 0.8) < 0.45
    near = nd.binary_dilation(ink, iterations=int(reach)) if reach > 0 else ink
    gaps = edge & ~near
    lab, n = nd.label(nd.binary_dilation(gaps, iterations=3))
    keep = np.zeros_like(gaps)
    for i, sl in enumerate(nd.find_objects(lab), 1):
        part = gaps[sl] & (lab[sl] == i)
        if part.sum() >= min_len:
            keep[sl] |= part
    boxes = _boxes(nd.binary_dilation(keep, iterations=4), min_area=min_area)
    ne, ng = int(edge.sum()), int(keep.sum())
    carried = 1.0 - ng / max(ne, 1)
    notes = []
    if boxes:
        notes.append(f'{carried:.0%} of the reference edges carry an ink line; {len(boxes)} stretch(es) of edge '
                     f'go without one (largest at {boxes[0]}): ink a thin line there or let a tone step carry it')
    else:
        notes.append(f'{carried:.0%} of the reference edges carry an ink line; no gaps over {min_len}px')
    return dict(edge_px=ne, carried=carried, gaps=keep, gap_boxes=boxes, notes=notes)


def moire_check(drawn, period=None, box=None, tile=96, ripple=0.1, min_tiles=1):
    """Look for beating between overlapping dot tones: blur the 1-bit drawing to one dot period and look for a
    slow ripple where the tone should be even. `drawn` is the page (print scale is best); `period` the dot
    pitch in px (default: read from the drawing's strongest high-frequency peak, usually 25 to 4 px).

    Per tile of `tile` px: ripple = std of the drawing blurred to one dot period, after a plain gradient is fitted
    out, relative to the tile's mean grey; tiles that are almost white or black or hold hard edges are ignored. A tile above
    `ripple` has a pattern that shows on paper as woven or banded tone; its dominant ripple wavelength is given.

    A first pass, not a verdict: a steep tone gradient also ripples, so look at the worst tiles by eye
    (`tools.strip(img, [t[0] for t in r['flagged'][:8]])`).

    Returns dict: period, tiles (list of (box, ripple, wavelength_px)) worst first, flagged (those over the
    limit), notes."""
    d = ink_value(drawn)
    if box is not None:
        x0, y0, x1, y1 = [int(v) for v in box]
        d = d[y0:y1, x0:x1]
    if period is None:
        # read the dot pitch from the most screen-like patch: a 512 px crop whose mean grey is mid-tone
        best, c = None, d[:512, :512]
        for yy in range(0, max(d.shape[0] - 512, 0) + 1, 256):
            for xx in range(0, max(d.shape[1] - 512, 0) + 1, 256):
                t = d[yy:yy + 512, xx:xx + 512]
                score = abs(float(t.mean()) - 0.65) + (0.5 if t.std() < 0.2 else 0)
                if best is None or score < best:
                    best, c = score, t
        F = np.abs(np.fft.rfft2(c - c.mean()))
        fy = np.fft.fftfreq(c.shape[0])[:, None]
        fx = np.fft.rfftfreq(c.shape[1])[None, :]
        rad = np.hypot(fy, fx)
        F[(rad < 1 / 16) | (rad > 0.45)] = 0
        if F.max() > 0:
            # a dot screen shows its pitch and, at higher frequency, its diagonal harmonics: take the lowest
            # frequency peak that is at least half as strong as the strongest
            strong = (F >= F.max() * 0.5) & (F > 0)
            period = float(1 / rad[strong].min())
        else:
            period = 8.0
    period = float(np.clip(period, 3, 30))
    fine = nd.gaussian_filter(d, period * 1.6)          # a bit over one period: the dots themselves are gone
    w = 2 * int(period) + 1
    black_mass = nd.maximum_filter(d, w) < 0.1              # ink with no paper gap over two dot periods
    paper_mass = nd.minimum_filter(d, w) > 0.9              # paper with no dot over two dot periods
    res = []
    H, W = d.shape
    ox, oy = (int(box[0]), int(box[1])) if box is not None else (0, 0)
    yy, xx = np.mgrid[0:tile, 0:tile]
    A = np.column_stack([xx.ravel(), yy.ravel(), np.ones(tile * tile)])
    pad = int(3 * period)                                 # the blur is unreliable at the picture's own border
    for y in range(pad, H - tile - pad + 1, tile):
        for x in range(pad, W - tile - pad + 1, tile):
            t = fine[y:y + tile, x:x + tile]
            m = float(t.mean())
            if m < 0.12 or m > 0.92 or np.ptp(t) > 0.6:
                continue                                  # near white, near black, or a hard edge in the tile
            if black_mass[y:y + tile, x:x + tile].mean() > 0.01 or paper_mass[y:y + tile, x:x + tile].mean() > 0.2:
                continue                                  # solid ink or a clear edge of the tone: not an even screen
            coef = np.linalg.lstsq(A, t.ravel(), rcond=None)[0]
            dif = (t.ravel() - A @ coef).reshape(tile, tile)      # a smooth gradient is not moire: take it out
            rip = float(dif.std() / max(m, 0.05))
            F = np.abs(np.fft.rfft2(dif - dif.mean()))
            fy = np.fft.fftfreq(tile)[:, None]; fx = np.fft.rfftfreq(tile)[None, :]
            F[0, 0] = 0
            i = np.unravel_index(np.argmax(F), F.shape)
            wl = float(1 / max(np.hypot(fy[i[0], 0], fx[0, i[1]]), 1e-3))
            res.append(((x + ox, y + oy, x + tile + ox, y + tile + oy), rip, wl))
    res.sort(key=lambda t: -t[1])
    flagged = [t for t in res if t[1] > ripple]
    notes = []
    if len(flagged) >= min_tiles:
        b, rp, wl = flagged[0]
        notes.append(f'{len(flagged)} of {len(res)} even-tone tiles ripple above {ripple} at one dot period '
                     f'({period:.1f}px); worst {b} ripple {rp:.3f}, wavelength {wl:.0f}px: overlapping tones at '
                     f'different angles or lpi beat here, or a steep tone gradient: look at the worst tiles, and match '
                     f'angle and lpi or separate the tones')
    else:
        notes.append(f'no moire: {len(res)} even-tone tiles checked at a {period:.1f}px dot period')
    return dict(period=period, tiles=res, flagged=flagged, notes=notes)


def line_mask(journal, scale=1.0):
    """The line work alone, from a journal: replays only the strokes (journal `page.jsonl`) and returns a
    boolean mask the size of the sheet. Pass it to `blend_check(lines=...)`."""
    from .replay import replay
    sh = replay(journal, scale=scale, ops={'stroke'})
    return np.asarray(sh.image().convert('L'), np.float32) / 255 < 0.6


def overlay(drawn, masks, out=None, colours=((255, 0, 0), (0, 120, 255))):
    """The drawing in grey with each mask in a colour; returns a PIL image (and saves it when `out` is given)."""
    d = ink_value(drawn)
    rgb = np.stack([d, d, d], -1) * 0.75 + 0.25
    for m, c in zip(masks, colours):
        m = nd.binary_dilation(np.asarray(m, bool), iterations=2)
        if m.shape == d.shape:
            rgb[m] = np.asarray(c, np.float32) / 255
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    if out:
        im.save(out)
    return im


def _resolve_hook(val, mod):
    if callable(val):
        import inspect
        req = [p for p in inspect.signature(val).parameters.values()
               if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        return val(mod) if req else val()
    return val


def report(drawn, ref, box=None, frame=None, out=None, journal=None, outline=True,
           black=0.08, paper=0.85, ignore=None, zones=None):
    """Run the value report, the value grid (kept as vr['grid']) and the cut and outline checks, print the notes, and save an overlay (red: too black, blue: too white, orange: bare cuts)
    when `out` is given. Returns (value_report, blend_check)."""
    vr = value_report(drawn, ref, box=box, frame=frame, black=black, paper=paper, ignore=ignore, zones=zones)
    lines = line_mask(journal) if journal else None
    bc = blend_check(drawn, box=box, frame=frame, lines=lines)
    d = ink_value(drawn)
    if frame is not None:
        box = (frame.ox, frame.oy, frame.ox + frame.RW * frame.s, frame.oy + frame.RH * frame.s)
    if box is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        d = d[y0:y1, x0:x1]
    vr = dict(vr)
    for k in ('too_black', 'too_white'):
        vr[k + '_page'] = np.asarray(Image.fromarray(vr[k].astype(np.uint8) * 255).resize(
            (d.shape[1], d.shape[0]), Image.NEAREST)) > 0
    if outline:
        oc = outline_check(drawn, ref, box=box, frame=frame, lines=lines)
        bc = dict(bc, outline=oc, notes=bc['notes'] + oc['notes'])
    grid_ignore = None
    if ignore is not None or zones:
        _, _, grid_ignore, _, _, _ = zone_maps(vr['too_black'].shape, black=black, paper=paper,
                                                ignore=ignore, zones=zones, box=box, frame=frame)
    vg = value_grid(drawn, ref, box=box, frame=frame, ignore=grid_ignore)
    vr['grid'] = vg
    if vr.get('zone_notes'):
        print('- Zone overrides: ' + '; '.join(vr['zone_notes']))
    for n in vr['notes'] + vg['notes'] + bc['notes']:
        print('-', n)
    if out:
        im = overlay(d, [vr['too_black_page'], vr['too_white_page']])
        a = np.asarray(im).copy()
        m = nd.binary_dilation(bc['cuts'], iterations=2)
        h, w = min(m.shape[0], a.shape[0]), min(m.shape[1], a.shape[1])        # a frame can round a pixel off
        a[:h, :w][m[:h, :w]] = (255, 140, 0)
        Image.fromarray(a).save(out)
    return vr, bc


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    jr = None
    black, paper = 0.08, 0.85
    script = None
    args = []
    for a in sys.argv[1:]:
        if a.startswith('--journal='):
            jr = a.split('=', 1)[1]
        elif a.startswith('--black='):
            black = float(a.split('=', 1)[1])
        elif a.startswith('--paper='):
            paper = float(a.split('=', 1)[1])
        elif a.startswith('--script='):
            script = a.split('=', 1)[1]
        else:
            args.append(a)
    if len(args) < 2:
        print(__doc__)
        sys.exit(1)
    bx = tuple(float(v) for v in args[2:6]) if len(args) >= 6 else None
    zones = ignore = frame = None
    if script is not None:
        from . import tools
        mod, _ = tools.load_script(script, '_checks_')
        frame = getattr(mod, 'FR', None) if bx is None else None
        zones = _resolve_hook(getattr(mod, 'CHECK_ZONES', None), mod)
        ignore = _resolve_hook(getattr(mod, 'CHECK_IGNORE', None), mod)
    report(args[0], args[1], box=bx, frame=frame, out='checks-overlay.png', journal=jr,
           black=black, paper=paper, ignore=ignore, zones=zones)


if __name__ == '__main__':
    main()
