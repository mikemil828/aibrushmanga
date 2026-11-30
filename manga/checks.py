"""Automatic checks on a finished drawing: the black/white share against the reference, and bare tone cuts.

Two rules Michael set while reviewing, now measured instead of eyeballed:

* Solid black only where the reference is black, pure paper only where the reference is white (use the full
  contrast range that is there). `value_report` compares the share of each, says where the drawing is blacker or
  whiter than the reference, and how much of the reference's contrast range the drawing uses.
* Where two tones or patterns meet there is a drawn line or a gradual blend, never a bare cut.
  `blend_check` finds step edges between two inked areas that carry no ink line.

Both take the drawing as a grey picture (anything `PIL.Image` opens, or an array, 1 = paper) and the reference
the same way. If the drawing is a whole page and the reference only fills part of it, pass the `Frame`
(or a `box` in page px) and the drawing is cut to the reference's area and scaled to it first.

    python -m manga.checks drawing.png ref.png [x0 y0 x1 y1] [--journal=page.jsonl]   # report + checks-overlay.png

Give the journal when you have it: the bare-cut check then knows exactly which marks are drawn lines.
"""
import sys

import numpy as np
from PIL import Image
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


def to_reference(drawn, ref, box=None, frame=None):
    """Cut `drawn` to the reference's area and scale it to the reference's size. Returns (drawn, ref) greys at the
    reference's size. box = (x0, y0, x1, y1) in drawn px, or a Frame (its page box is used)."""
    d, r = _grey(drawn), _grey(ref)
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


def value_report(drawn, ref, box=None, frame=None, black=0.08, paper=0.85, sigma=2.0, min_area=150):
    """Compare how much solid black and pure paper the drawing has with what the reference has.

    black -- reference lightness below which a place counts as black (blurred; the engine's own BLACK).
    paper -- reference lightness above which a place counts as white.
    sigma -- blur in reference px before measuring, so tone dots read as their grey and line work stays dark.

    Returns a dict:
      black_ref, black_drawn, paper_ref, paper_drawn  -- shares of the area (0..1)
      range_ref, range_drawn -- 2nd to 98th percentile of blurred lightness (the contrast range in use)
      too_black, too_white -- masks (reference size) of places that break the rule: black in the drawing where the
                              reference is not black; paper in the drawing where the reference is not white
      too_black_boxes, too_white_boxes -- the biggest such places as (x0, y0, x1, y1), largest first
      notes -- plain sentences saying what to fix
    """
    d, r = to_reference(drawn, ref, box, frame)
    db, rb = _blur_to(d, sigma), _blur_to(r, sigma)
    ref_black, ref_paper = rb < black, rb > paper
    # the drawing's black is solid ink, so test it after a smaller blur than the tone's; paper is the same
    dk = nd.gaussian_filter(d, sigma * 0.6)
    dr_black, dr_paper = dk < 0.12, dk > 0.96
    # where the reference is clearly not black / not white, with some slack at the edges of such places
    ok_black = nd.binary_dilation(ref_black, iterations=4) | (rb < black + 0.06)
    ok_paper = nd.binary_dilation(ref_paper, iterations=4) | (rb > paper - 0.08)
    too_black = nd.binary_opening(dr_black & ~ok_black, iterations=1)
    too_white = nd.binary_opening(dr_paper & ~ok_paper, iterations=1)
    n = float(d.size)
    out = dict(black_ref=ref_black.sum() / n, black_drawn=dr_black.sum() / n,
               paper_ref=ref_paper.sum() / n, paper_drawn=dr_paper.sum() / n,
               range_ref=tuple(np.percentile(rb, [2, 98]).round(3)),
               range_drawn=tuple(np.percentile(db, [2, 98]).round(3)),
               too_black=too_black, too_white=too_white)
    out['too_black_boxes'] = _boxes(too_black, min_area)
    out['too_white_boxes'] = _boxes(too_white, min_area)
    notes = []
    if out['black_drawn'] > out['black_ref'] * 1.25 + 0.01:
        notes.append(f"Black share {out['black_drawn']:.1%} against {out['black_ref']:.1%} in the reference: "
                     f"{len(out['too_black_boxes'])} places are black where the reference is not "
                     f"(dark tone stepped by value instead).")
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
    d = _grey(drawn)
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
            lines = lines[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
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


def line_mask(journal, scale=1.0):
    """The line work alone, from a journal: replays only the strokes (journal `page.jsonl`) and returns a
    boolean mask the size of the sheet. Pass it to `blend_check(lines=...)`."""
    from .replay import replay
    sh = replay(journal, scale=scale, ops={'stroke'})
    return np.asarray(sh.image().convert('L'), np.float32) / 255 < 0.6


def overlay(drawn, masks, out=None, colours=((255, 0, 0), (0, 120, 255))):
    """The drawing in grey with each mask in a colour; returns a PIL image (and saves it when `out` is given)."""
    d = _grey(drawn)
    rgb = np.stack([d, d, d], -1) * 0.75 + 0.25
    for m, c in zip(masks, colours):
        m = nd.binary_dilation(np.asarray(m, bool), iterations=2)
        if m.shape == d.shape:
            rgb[m] = np.asarray(c, np.float32) / 255
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    if out:
        im.save(out)
    return im


def report(drawn, ref, box=None, frame=None, out=None, journal=None):
    """Run both checks, print the notes, and save an overlay (red: too black, blue: too white, orange: bare cuts)
    when `out` is given. Returns (value_report, blend_check)."""
    vr = value_report(drawn, ref, box=box, frame=frame)
    bc = blend_check(drawn, box=box, frame=frame, lines=line_mask(journal) if journal else None)
    d = _grey(drawn)
    if frame is not None:
        box = (frame.ox, frame.oy, frame.ox + frame.RW * frame.s, frame.oy + frame.RH * frame.s)
    if box is not None:
        d = d[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
    vr = dict(vr)
    for k in ('too_black', 'too_white'):
        vr[k + '_page'] = np.asarray(Image.fromarray(vr[k].astype(np.uint8) * 255).resize(
            (d.shape[1], d.shape[0]), Image.NEAREST)) > 0
    for n in vr['notes'] + bc['notes']:
        print('-', n)
    if out:
        im = overlay(d, [vr['too_black_page'], vr['too_white_page']])
        a = np.asarray(im).copy()
        m = nd.binary_dilation(bc['cuts'], iterations=2)
        a[m] = (255, 140, 0)
        Image.fromarray(a).save(out)
    return vr, bc


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    args = [a for a in sys.argv[1:] if not a.startswith('--journal=')]
    jr = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--journal=')), None)
    bx = tuple(float(v) for v in args[2:6]) if len(args) >= 6 else None
    report(args[0], args[1], box=bx, out='checks-overlay.png', journal=jr)
