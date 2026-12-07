"""Manga effects and page furniture: focus lines, speed lines, flash, panel layouts, borders, captions."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .settings import configurable
from .humanize.core import in_part


@configurable('effects.focus_lines')
@in_part('effects')
def focus_lines(sheet, center, inner, outer_box, count=220, pen='g_pen', pressure=(0.55, 1.0),
                reach=0.35, bundles=True, seed=0):
    """Concentrated lines (shuchu-sen): strokes from outside toward `center`, stopping around an inner ellipse.

    center    -- (x, y) base px.  inner -- (rx, ry) of the clear ellipse.
    outer_box -- (x0, y0, x1, y1): strokes start on (or beyond) this box, usually the panel.
    reach     -- how irregular the inner ends are (fraction of the inner radius).
    """
    rng = np.random.default_rng(seed)
    cx, cy = center
    rx, ry = inner
    x0, y0, x1, y1 = outer_box
    big = 2 * max(x1 - x0, y1 - y0)
    if bundles:
        nb = count // 5 + 1                      # bundles spread evenly round the circle, jittered
        base = (np.arange(nb) + rng.uniform(0.15, 0.85, nb)) * 2 * np.pi / nb
        ang = np.concatenate([b + rng.normal(0, 0.03, rng.integers(3, 8)) for b in base])[:count]
    else:
        ang = (np.arange(count) + rng.uniform(0, 1, count)) * 2 * np.pi / count
    n = 0
    for a in ang:
        dx, dy = np.cos(a), np.sin(a)
        # where the ray leaves the box
        ts = []
        for t in ((x0 - cx) / dx if dx else np.inf, (x1 - cx) / dx if dx else np.inf,
                  (y0 - cy) / dy if dy else np.inf, (y1 - cy) / dy if dy else np.inf):
            if t > 0:
                ts.append(t)
        t_out = min(ts) if ts else big
        e = 1.0 / np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)       # ellipse radius along the ray
        t_in = e * (1 + reach * rng.uniform(-0.3, 1.0))
        if t_in >= t_out:
            continue
        t_start = t_out + 4
        p = rng.uniform(*pressure)
        pts = [(cx + dx * t_start, cy + dy * t_start, p), (cx + dx * t_in, cy + dy * t_in, p * 0.9)]
        sheet.stroke(pts, pen=pen, taper=(0.0, (t_start - t_in) / sheet.ppm0 * rng.uniform(0.5, 0.85)),
                     seed=int(rng.integers(1 << 30)))
        n += 1
    return n


@configurable('effects.speed_lines')
@in_part('effects')
def speed_lines(sheet, box, angle=0.0, count=90, length=(0.3, 0.9), pen='maru', pressure=(0.4, 0.9),
                fade='both', seed=0):
    """Parallel speed lines (ryusen) inside box (x0, y0, x1, y1). length -- fraction of the box span."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    th = np.deg2rad(angle)
    d = np.array([np.cos(th), np.sin(th)])
    nv = np.array([-d[1], d[0]])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) - [cx, cy]
    span_d = np.ptp(corners @ d)
    span_n = np.ptp(corners @ nv)
    for _ in range(count):
        o = rng.uniform(-span_n / 2, span_n / 2)
        L = rng.uniform(*length) * span_d
        c = rng.uniform(-span_d / 2 + L / 2, span_d / 2 - L / 2) if span_d > L else 0
        a = np.array([cx, cy]) + nv * o + d * (c - L / 2)
        b = np.array([cx, cy]) + nv * o + d * (c + L / 2)
        p = rng.uniform(*pressure)
        tl = L / sheet.ppm0
        taper = {'both': (tl * 0.35, tl * 0.45), 'end': (0.3, tl * 0.7), 'start': (tl * 0.7, 0.3)}[fade]
        sheet.stroke([(a[0], a[1], p), (b[0], b[1], p)], pen=pen, taper=taper, seed=int(rng.integers(1 << 30)))
    return count


@configurable('effects.flash')
@in_part('effects')
def flash(sheet, center, r_in, r_out, count=160, pen='maru', pressure=(0.4, 0.9), seed=0):
    """Beta-flash / uni-flash: thin radial lines between two radii, tapered at both ends."""
    rng = np.random.default_rng(seed)
    cx, cy = center
    for a in rng.uniform(0, 2 * np.pi, count):
        ri = r_in * rng.uniform(0.85, 1.15)
        ro = r_out * rng.uniform(0.6, 1.1)
        dx, dy = np.cos(a), np.sin(a)
        p = rng.uniform(*pressure)
        L = (ro - ri) / sheet.ppm0
        sheet.stroke([(cx + dx * ri, cy + dy * ri, p), (cx + dx * ro, cy + dy * ro, p)], pen=pen,
                     taper=(L * 0.3, L * 0.6), seed=int(rng.integers(1 << 30)))
    return count


@configurable('effects.layout')
def layout(width, height, rows, margin_mm=10.0, gutter_mm=(3.0, 6.0), px_per_mm=8.0, slant=None):
    """Panel rectangles for a page. rows -- list of (height_weight, [width_weights...]).

    gutter_mm -- (between columns, between rows): manga uses narrower vertical gutters than horizontal ones.
    slant     -- optional {(row, col): (dx_top, dx_bottom)} to slant a panel's right edge (base px).
    Returns a list of rows of polygons [(x, y) x 4].
    """
    m = margin_mm * px_per_mm
    gx, gy = gutter_mm[0] * px_per_mm, gutter_mm[1] * px_per_mm
    hw = np.array([r[0] for r in rows], float)
    avail_h = height - 2 * m - gy * (len(rows) - 1)
    hs = avail_h * hw / hw.sum()
    out = []
    y = m
    for ri, (_, cols) in enumerate(rows):
        cw = np.array(cols, float)
        avail_w = width - 2 * m - gx * (len(cols) - 1)
        ws = avail_w * cw / cw.sum()
        x = m
        row = []
        for ci, w in enumerate(ws):
            poly = [(x, y), (x + w, y), (x + w, y + hs[ri]), (x, y + hs[ri])]
            row.append(poly)
            x += w + gx
        out.append(row)
        y += hs[ri] + gy
    if slant:
        for (ri, ci), (dt, db) in slant.items():
            p = out[ri][ci]
            p[1] = (p[1][0] + dt, p[1][1])
            p[2] = (p[2][0] + db, p[2][1])
            if ci + 1 < len(out[ri]):
                q = out[ri][ci + 1]
                q[0] = (q[0][0] + dt, q[0][1])
                q[3] = (q[3][0] + db, q[3][1])
    return out


@configurable('effects.border')
def border(sheet, poly, width_mm=0.8):
    """Ruled panel border: a crisp closed outline of constant width, square corners (drawn 4x and downsampled)."""
    sheet._log({'op': 'border', 'poly': [[float(x), float(y)] for x, y in poly], 'width_mm': width_mm})
    sheet._n += 1
    _border(sheet, poly, width_mm)


def _border(sheet, poly, width_mm):
    ss = 4
    k = sheet.k * ss
    P = np.array(poly, float) * k
    w = width_mm * sheet.ppm * ss
    x0, y0 = np.floor(P.min(0) - w).astype(int)
    x1, y1 = np.ceil(P.max(0) + w).astype(int)
    im = Image.new('L', (x1 - x0, y1 - y0), 0)
    pts = [(x - x0, y - y0) for x, y in P]
    ImageDraw.Draw(im).line(pts + [pts[0], pts[1]], fill=255, width=max(1, int(round(w))), joint='curve')
    im = im.resize(((x1 - x0) // ss, (y1 - y0) // ss), Image.BOX)
    was = sheet._replaying
    sheet._replaying = True
    try:
        sheet._clips, saved = [], sheet._clips
        sheet._put(np.asarray(im, np.float32) / 255.0, x0 // ss, y0 // ss, 'ink')
    finally:
        sheet._clips = saved
        sheet._replaying = was


FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
# lettering faces bundled with the engine, all SIL Open Font License (licences in fonts/OFL-*.txt).
# A face is a role, as in published lettering: pass the role name as `face`, or a path to your own .ttf.
FACES = {
    'dialogue': 'ComicNeue-Bold.ttf',           # balloons (default)
    'caption': 'ComicNeue-BoldItalic.ttf',      # narration boxes
    'shout': 'ShantellSans-SemiBold.ttf',    # hand-lettered, slightly bouncy dialogue
    'sfx': 'Bangers-Regular.ttf',               # bold slanted Latin sound effects
    'sfx_outline': 'RampartOne-Regular.ttf',    # outlined Latin + Japanese sound effects
    'sfx_heavy': 'DelaGothicOne-Regular.ttf',   # heavy Japanese display type, for big SFX
    'japanese': 'NotoSansJP-Bold.ttf',          # Japanese dialogue, gothic
    'japanese_serif': 'NotoSerifJP-Bold.ttf',   # Japanese dialogue, mincho (the traditional manga setting)
    'note': 'Kalam-Bold.ttf',                   # handwritten asides
    'note_light': 'PatrickHand-Regular.ttf',    # lighter handwriting
}
# faces that carry kana/kanji (Noto faces are subset to JIS X 0208)
_JP_FACES = {'sfx_outline', 'sfx_heavy', 'japanese', 'japanese_serif'}


# vertical Japanese typesetting (tategaki) character classes
_VERT_ROTATE = set('ー〜～—―–-=…‥「」『』（）()【】《》〈〉[]{}')
_VERT_OPEN = set('「『（(【《〈[{')
_VERT_CLOSE = set('」』）)】》〉]}')
_VERT_TOP_RIGHT = set('、。,.')
_VERT_SMALL_KANA = set('ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ')
_VERT_PAIR = set('！？!?')


def _is_latin(text):
    return all(ord(c) < 0x250 or c in '\u2018\u2019\u201c\u201d\u2026\u2013\u2014' for c in text)


def _font(size_px, bold=True, face=None, text=None, vertical=False):
    """Lettering font. With `text`, a face without kana/kanji falls back to a Japanese face when the text
    needs them, so mixed lines never turn to empty boxes."""
    if text and not _is_latin(text):
        if not face:
            face = 'japanese_serif' if vertical else 'japanese'
        elif FACES.get(face, face) not in {FACES[f] for f in _JP_FACES}:
            face = 'japanese_serif' if vertical and face == 'dialogue' else 'japanese'
    names = ['DejaVuSans-Bold.ttf', 'FreeSansBold.ttf'] if bold else ['DejaVuSans.ttf', 'FreeSans.ttf']
    if face:
        names = [os.path.join(FONTS, FACES.get(face, face))] + names
    # the bundled face last, so a system without DejaVu/FreeSans (Windows, macOS) still letters at the asked size
    names.append(os.path.join(FONTS, FACES['dialogue']))
    for n in names:
        try:
            return ImageFont.truetype(n, max(1, int(round(size_px))))
        except OSError:
            continue
    return ImageFont.load_default(max(1, int(round(size_px))))


def _glyph_crop(ch, font, size_px):
    """Render one glyph onto a scratch canvas and return its tight alpha crop (PIL 'L'), or None if blank."""
    s = max(16, int(round(size_px * 2.4)))
    im = Image.new('L', (s, s), 0)
    dr = ImageDraw.Draw(im)
    dr.text((s // 4, s // 4), ch, font=font, fill=255)
    bb = im.getbbox()
    return im.crop(bb) if bb is not None else None


def _tokenize_vertical(col):
    """Split a vertical column into tokens, pairing adjacent !/? for tate-chu-yoko."""
    toks = []
    i = 0
    n = len(col)
    while i < n:
        if i + 1 < n and col[i] in _VERT_PAIR and col[i + 1] in _VERT_PAIR:
            toks.append((col[i:i + 2], True))
            i += 2
        else:
            toks.append((col[i], False))
            i += 1
    return toks


def _render_text(text, font, size_px, vertical=False, align='left', bold=True, face=None):
    """Render horizontal or vertical (tategaki) text to a tight float32 alpha mask (0..1).

    In vertical mode, `text.split('\\n')` defines columns laid out right-to-left (manga reading order),
    with characters top-to-bottom: dashes/brackets/ellipses rotate 90 deg clockwise, Japanese commas and
    periods shift to the upper-right of their cell, small kana nudge slightly right, and `!?`/`!!` pairs
    set side-by-side (tate-chu-yoko).
    """
    lines = text.split('\n')
    if not vertical:
        tmp = ImageDraw.Draw(Image.new('L', (1, 1)))
        bbs = [tmp.textbbox((0, 0), ln or ' ', font=font) for ln in lines]
        widths = [max(0, b[2] - b[0]) for b in bbs]
        tw = max(max(widths, default=1), 1)
        lh = size_px * 1.25
        th = max(int(round(lh * len(lines))), 1)
        margin = max(4, int(round(size_px * 0.25)))
        im = Image.new('L', (int(round(tw)) + 2 * margin, th + 2 * margin), 0)
        dr = ImageDraw.Draw(im)
        for i, (ln, b, w) in enumerate(zip(lines, bbs, widths)):
            if not ln:
                continue
            x = margin - b[0] if align == 'left' else margin + 0.5 * (tw - w) - b[0]
            dr.text((x, margin + i * lh), ln, font=font, fill=255)
        bb = im.getbbox()
        if bb is None:
            return np.zeros((max(1, int(round(size_px))), max(1, int(round(size_px)))), np.float32)
        crop = im.crop(bb)
        return np.asarray(crop, np.float32) / 255.0

    # vertical (tategaki): columns run right-to-left, characters top-to-bottom
    col_toks = [_tokenize_vertical(ln) for ln in lines]
    char_step = size_px * 1.06
    col_step = size_px * 1.38
    max_chars = max((len(t) for t in col_toks), default=1)
    max_chars = max(max_chars, 1)
    pad = max(4, int(round(size_px * 0.35)))
    W = int(round(len(col_toks) * col_step)) + 2 * pad
    H = int(round(max_chars * char_step)) + 2 * pad
    im = Image.new('L', (max(W, 1), max(H, 1)), 0)
    pair_font = None
    for ci, toks in enumerate(col_toks):
        # column 0 on the right, subsequent columns stepping left
        cx = pad + (len(col_toks) - 1 - ci + 0.5) * col_step
        y = float(pad)
        for tok, is_pair in toks:
            if is_pair:
                if pair_font is None:
                    pair_font = _font(size_px * 0.72, bold=bold, face=face, text=tok, vertical=True)
                g0 = _glyph_crop(tok[0], pair_font, size_px * 0.72)
                g1 = _glyph_crop(tok[1], pair_font, size_px * 0.72)
                if g0 is not None and g1 is not None:
                    gap = max(1, int(round(size_px * 0.05)))
                    pw = g0.width + gap + g1.width
                    ph = max(g0.height, g1.height)
                    x0 = int(round(cx - pw * 0.5))
                    cy0 = int(round(y + (char_step - ph) * 0.5))
                    im.paste(g0, (x0, cy0 + (ph - g0.height) // 2), g0)
                    im.paste(g1, (x0 + g0.width + gap, cy0 + (ph - g1.height) // 2), g1)
                y += char_step
                continue
            if tok == ' ':
                y += char_step * 0.55
                continue
            if tok == '\u3000':
                y += char_step
                continue
            g = _glyph_crop(tok, font, size_px)
            if g is None:
                y += char_step
                continue
            if tok in _VERT_ROTATE:
                g = g.rotate(-90, expand=True)
                gx = int(round(cx - g.width * 0.5))
                if tok in _VERT_OPEN:
                    gy = int(round(y + char_step - g.height - 0.06 * size_px))
                elif tok in _VERT_CLOSE:
                    gy = int(round(y + 0.06 * size_px))
                else:
                    gy = int(round(y + (char_step - g.height) * 0.5))
            elif tok in _VERT_TOP_RIGHT:
                gx = int(round(cx + 0.14 * size_px))
                gy = int(round(y + 0.06 * size_px))
            elif tok in _VERT_SMALL_KANA:
                gx = int(round(cx - g.width * 0.5 + 0.10 * size_px))
                gy = int(round(y + (char_step - g.height) * 0.5 - 0.06 * size_px))
            else:
                gx = int(round(cx - g.width * 0.5))
                gy = int(round(y + (char_step - g.height) * 0.5))
            im.paste(g, (gx, gy), g)
            y += char_step
    bb = im.getbbox()
    if bb is None:
        return np.zeros((max(1, int(round(size_px))), max(1, int(round(size_px)))), np.float32)
    return np.asarray(im.crop(bb), np.float32) / 255.0


@configurable('effects.caption')
def caption(sheet, xy, text, size_mm=3.6, pad_mm=1.6, box=True, bold=True, face=None, vertical=False):
    """Narration box with lettering. xy = top-left (base px). Set vertical=True for Japanese tategaki
    (columns right-to-left, characters top-to-bottom). Lettering is rendered at sheet scale and journaled."""
    k = sheet.k
    size = size_mm * sheet.ppm
    f = _font(size, bold, face, text, vertical=vertical)
    pad = pad_mm * sheet.ppm
    x0, y0 = int(round(xy[0] * k)), int(round(xy[1] * k))
    sheet._log({'op': 'caption', 'xy': list(xy), 'text': text, 'size_mm': size_mm, 'pad_mm': pad_mm,
                'box': box, 'bold': bold, 'face': face, **({'vertical': True} if vertical else {})})
    sheet._n += 1
    if not vertical:
        lines = text.split('\n')
        tmp = ImageDraw.Draw(Image.new('L', (1, 1)))
        ws = [tmp.textbbox((0, 0), ln, font=f) for ln in lines]
        tw = max(b[2] - b[0] for b in ws)
        lh = size * 1.25
        th = lh * len(lines)
        bw, bh = int(tw + 2 * pad), int(th + 2 * pad)
    else:
        txt = _render_text(text, f, size, vertical=True, bold=bold, face=face)
        th, tw = txt.shape
        bw, bh = int(round(tw + 2 * pad)), int(round(th + 2 * pad))
    was = sheet._replaying
    sheet._replaying = True
    try:
        if box:
            white = np.ones((bh, bw), np.float32)
            sheet._put(white, x0, y0, 'white')
            ring = np.zeros((bh, bw), np.float32)
            t = max(1, int(round(0.3 * sheet.ppm)))
            ring[:t, :] = ring[-t:, :] = 1
            ring[:, :t] = ring[:, -t:] = 1
            sheet._put(ring, x0, y0, 'ink')
        if not vertical:
            im = Image.new('L', (bw, bh), 0)
            dr = ImageDraw.Draw(im)
            for i, ln in enumerate(lines):
                dr.text((pad, pad + i * lh), ln, font=f, fill=255)
            sheet._put(np.asarray(im, np.float32) / 255, x0, y0, 'ink')
        else:
            tx = x0 + int(round((bw - tw) * 0.5))
            ty = y0 + int(round((bh - th) * 0.5))
            sheet._put(txt, tx, ty, 'ink')
    finally:
        sheet._replaying = was
    return (xy[0], xy[1], xy[0] + bw / k, xy[1] + bh / k)


def _superellipse(cx, cy, rx, ry, n=128, power=2.35):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ct, st = np.cos(t), np.sin(t)
    e = 2.0 / power
    xs = cx + rx * np.sign(ct) * (np.abs(ct) ** e)
    ys = cy + ry * np.sign(st) * (np.abs(st) ** e)
    return np.column_stack([xs, ys])


def _tail_polygon(cx, cy, rx, ry, tail, ppm, power=2.35):
    """A gently curved tapered speech tail anchored inside the balloon and pointing to `tail`."""
    tx, ty = tail
    dx, dy = tx - cx, ty - cy
    dist = float(np.hypot(dx, dy))
    if dist < 1e-3:
        return None
    ux, uy = dx / dist, dy / dist
    # approximate radius of the superellipse along (ux, uy)
    r_edge = 1.0 / ((abs(ux / max(rx, 1e-6)) ** power + abs(uy / max(ry, 1e-6)) ** power) ** (1.0 / power))
    if dist <= r_edge * 1.05:
        return None
    nx, ny = -uy, ux
    root_d = r_edge * 0.72
    w_root = min(0.18 * min(rx, ry), 4.2 * ppm)
    w_root = max(w_root, 1.4 * ppm)
    p0_l = np.array([cx + ux * root_d + nx * w_root, cy + uy * root_d + ny * w_root])
    p0_r = np.array([cx + ux * root_d - nx * w_root, cy + uy * root_d - ny * w_root])
    tip = np.array([tx, ty])
    # slight curve perpendicular to the tail axis
    tail_len = dist - r_edge
    bend_sign = 1.0 if (ux * 0.7 - uy * 0.3) >= 0 else -1.0
    bend = bend_sign * min(0.14 * tail_len, 4.0 * ppm)
    mid = np.array([cx + ux * (r_edge + 0.5 * tail_len) + nx * bend,
                    cy + uy * (r_edge + 0.5 * tail_len) + ny * bend])
    ctrl_l = mid + np.array([nx, ny]) * (w_root * 0.35)
    ctrl_r = mid - np.array([nx, ny]) * (w_root * 0.25)
    ts = np.linspace(0, 1, 20)[:, None]
    left = (1 - ts) ** 2 * p0_l + 2 * (1 - ts) * ts * ctrl_l + ts ** 2 * tip
    right = (1 - ts) ** 2 * tip + 2 * (1 - ts) * ts * ctrl_r + ts ** 2 * p0_r
    return np.vstack([left, right[1:]])


def _draw_dashed(dr, pts, dash_px, gap_px, width_px, closed=True):
    """Draw a polyline as alternating dashes of physical length `dash_px` / `gap_px`."""
    P = np.asarray(pts, float)
    if closed:
        P = np.vstack([P, P[:1]])
    seg = np.diff(P, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(s[-1])
    if total < 1e-3:
        return
    step = dash_px + gap_px
    pos = 0.0
    while pos < total:
        a, b = pos, min(pos + dash_px, total)
        ts = np.linspace(a, b, max(2, int(np.ceil((b - a) / 4.0)) + 1))
        xs = np.interp(ts, s, P[:, 0])
        ys = np.interp(ts, s, P[:, 1])
        dr.line(list(zip(xs, ys)), fill=255, width=width_px, joint='curve')
        pos += step


BALLOON_KINDS = ('oval', 'thought', 'shout', 'whisper')


@configurable('effects.balloon')
def balloon(sheet, center, text, size_mm=3.6, pad_mm=3.5, kind='oval', tail=None, vertical=False,
            face='dialogue', width_mm=0.35, radius=None, bold=True, seed=0):
    """Manga speech balloon with lettering, white-out interior, outline, and optional tail.

    center   -- (cx, cy) in base px.
    kind     -- 'oval' (classic dialogue superellipse), 'thought' (puffy cloud + trailing bubbles),
                'shout' (spiky starburst), or 'whisper' (dashed oval).
    tail     -- optional (tx, ty) in base px pointing toward the speaker.
    vertical -- True for Japanese vertical lettering (tategaki, columns right-to-left).
    radius   -- optional (rx, ry) in base px to override the auto-fitted balloon radii.
    Respects `sheet.clip(...)` (call inside `with sh.clip(panel):` to clip edge balloons, or outside
    to let a balloon float across panel borders). Returns bounding box (x0, y0, x1, y1) in base px.
    """
    if kind not in BALLOON_KINDS:
        raise ValueError(f'balloon kind must be one of {BALLOON_KINDS}, not {kind!r}')
    cx0, cy0 = float(center[0]), float(center[1])
    tail0 = (float(tail[0]), float(tail[1])) if tail is not None else None
    rad0 = (float(radius[0]), float(radius[1])) if radius is not None else None
    sheet._log({'op': 'balloon', 'center': [cx0, cy0], 'text': text, 'size_mm': size_mm, 'pad_mm': pad_mm,
                'kind': kind, 'tail': list(tail0) if tail0 is not None else None, 'vertical': bool(vertical),
                'face': face, 'width_mm': width_mm, 'radius': list(rad0) if rad0 is not None else None,
                'bold': bold, 'seed': int(seed)})
    sheet._n += 1
    return _balloon(sheet, (cx0, cy0), text, size_mm, pad_mm, kind, tail0, vertical, face, width_mm, rad0, bold, seed)


def _balloon(sheet, center, text, size_mm, pad_mm, kind, tail, vertical, face, width_mm, radius, bold, seed):
    from scipy import ndimage as nd
    k, ppm = sheet.k, sheet.ppm
    rng = np.random.default_rng(int(seed))
    size_px = size_mm * ppm
    f = _font(size_px, bold=bold, face=face, text=text, vertical=vertical)
    txt = _render_text(text, f, size_px, vertical=vertical, align='center', bold=bold, face=face)
    th, tw = txt.shape
    pad = pad_mm * ppm
    cx, cy = center[0] * k, center[1] * k
    if radius is not None:
        rx, ry = radius[0] * k, radius[1] * k
    else:
        # superellipse of power 2.35 encloses a (tw+2pad, th+2pad) box cleanly at scale ~2^(1/2.35)
        if vertical:
            rx = max(0.5 * (tw + 2.0 * pad) * 1.28, 5.5 * ppm)
            ry = max(0.5 * (th + 1.5 * pad) * 1.18, 5.5 * ppm)
            if ry < rx * 1.12 and len(text.replace('\n', '')) >= 3:
                ry = rx * 1.12               # tall Japanese balloons read naturally upright
        else:
            grow = 2.0 ** (1.0 / 2.35)
            rx = max(0.5 * (tw + 2.0 * pad) * grow, 5.5 * ppm)
            ry = max(0.5 * (th + 2.0 * pad) * grow, 4.5 * ppm)

    # Build balloon + tail shapes in sheet px
    tail_pt = (tail[0] * k, tail[1] * k) if tail is not None else None
    polys = []
    discs = []                               # (x, y, r) for thought cloud puffs & trailing bubbles
    stroke_w = width_mm * ppm * (1.25 if kind == 'shout' else 1.0)
    whisper_ring = None
    whisper_tail = None

    if kind == 'oval':
        body = _superellipse(cx, cy, rx, ry)
        polys.append(body)
        if tail_pt is not None:
            tp = _tail_polygon(cx, cy, rx, ry, tail_pt, ppm)
            if tp is not None:
                polys.append(tp)
    elif kind == 'thought':
        core = _superellipse(cx, cy, rx * 0.96, ry * 0.96)
        polys.append(core)
        perim = np.pi * (3 * (rx + ry) - np.sqrt((3 * rx + ry) * (rx + 3 * ry)))
        lobe_r = np.clip(0.24 * min(rx, ry), 2.4 * ppm, 6.0 * ppm)
        n_lobes = int(np.clip(round(perim / (1.35 * lobe_r)), 10, 24))
        ang = np.linspace(0, 2 * np.pi, n_lobes, endpoint=False) + rng.uniform(-0.08, 0.08, n_lobes)
        e = 2.0 / 2.35
        for a in ang:
            ca, sa = np.cos(a), np.sin(a)
            lx = cx + rx * 0.94 * np.sign(ca) * (abs(ca) ** e)
            ly = cy + ry * 0.94 * np.sign(sa) * (abs(sa) ** e)
            discs.append((lx, ly, lobe_r * rng.uniform(0.86, 1.12)))
        if tail_pt is not None:
            dx, dy = tail_pt[0] - cx, tail_pt[1] - cy
            dist = float(np.hypot(dx, dy))
            if dist > 1e-3:
                ux, uy = dx / dist, dy / dist
                r_edge = 1.0 / ((abs(ux / max(rx, 1e-6)) ** 2.35 + abs(uy / max(ry, 1e-6)) ** 2.35) ** (1.0 / 2.35))
                wall = r_edge * 0.94 + lobe_r * 1.14
                radii = (1.85 * ppm, 1.25 * ppm, 0.75 * ppm)
                start = wall + radii[0] + 1.6 * ppm
                end = dist - radii[-1]
                span = end - start
                nx, ny = -uy, ux
                if span >= 2.0 * ppm:
                    fracs = (0.0, 0.52, 1.0) if span >= 5.5 * ppm else (0.0, 1.0)
                    use_r = radii if len(fracs) == 3 else (radii[0], radii[2])
                    for frac, br in zip(fracs, use_r):
                        d_along = start + frac * span
                        arc = np.sin(frac * np.pi) * min(0.10 * span, 2.2 * ppm)
                        discs.append((cx + ux * d_along + nx * arc, cy + uy * d_along + ny * arc, br))
                elif dist > wall + radii[1] + 0.8 * ppm:
                    d_along = 0.5 * (wall + dist)
                    discs.append((cx + ux * d_along, cy + uy * d_along, radii[1]))
    elif kind == 'shout':
        perim = np.pi * (3 * (rx + ry) - np.sqrt((3 * rx + ry) * (rx + 3 * ry)))
        n_spikes = int(np.clip(round(perim / max(4.8 * ppm, 0.30 * min(rx, ry))), 14, 28))
        e = 2.0 / 2.35
        pts = []
        base_r = min(rx, ry)
        for i in range(n_spikes):
            a_in = (2 * np.pi * i) / n_spikes + rng.uniform(-0.04, 0.04)
            a_out = (2 * np.pi * (i + 0.5)) / n_spikes + rng.uniform(-0.05, 0.05)
            for a, mult in ((a_in, rng.uniform(0.98, 1.06)),
                            (a_out, 1.0 + rng.uniform(0.24, 0.48) * (base_r / max(rx, ry) * 0.5 + 0.5))):
                ca, sa = np.cos(a), np.sin(a)
                vx = cx + rx * mult * np.sign(ca) * (abs(ca) ** e)
                vy = cy + ry * mult * np.sign(sa) * (abs(sa) ** e)
                pts.append((vx, vy))
        polys.append(np.array(pts, float))
        if tail_pt is not None:
            tp = _tail_polygon(cx, cy, rx, ry, tail_pt, ppm)
            if tp is not None:
                polys.append(tp)
    elif kind == 'whisper':
        body = _superellipse(cx, cy, rx, ry)
        polys.append(body)
        whisper_ring = body
        if tail_pt is not None:
            tp = _tail_polygon(cx, cy, rx, ry, tail_pt, ppm)
            if tp is not None:
                polys.append(tp)
                whisper_tail = tp

    # Tight bounding box around all geometry (sheet px)
    xs, ys = [], []
    for p in polys:
        xs.extend([float(p[:, 0].min()), float(p[:, 0].max())])
        ys.extend([float(p[:, 1].min()), float(p[:, 1].max())])
    for dx_, dy_, dr_ in discs:
        xs.extend([dx_ - dr_, dx_ + dr_])
        ys.extend([dy_ - dr_, dy_ + dr_])
    margin = int(np.ceil(stroke_w + 4.0))
    bx0 = int(np.floor(min(xs))) - margin
    by0 = int(np.floor(min(ys))) - margin
    bx1 = int(np.ceil(max(xs))) + margin + 1
    by1 = int(np.ceil(max(ys))) + margin + 1
    bw, bh = max(bx1 - bx0, 1), max(by1 - by0, 1)

    # Adaptive supersampling: 2x at screen scale (< 16 px/mm), 1x at print scale (>= 16 px/mm)
    ss = 2 if ppm < 16.0 else 1
    if kind == 'whisper':
        ss = 4 if ppm <= 12.0 else 2
    sw, sh_ = bw * ss, bh * ss
    im_in = Image.new('L', (sw, sh_), 0)
    dr_in = ImageDraw.Draw(im_in)
    for p in polys:
        dr_in.polygon([((x - bx0) * ss, (y - by0) * ss) for x, y in p], fill=255)
    for dx_, dy_, dr_ in discs:
        x_, y_, r_ = (dx_ - bx0) * ss, (dy_ - by0) * ss, dr_ * ss
        dr_in.ellipse((x_ - r_, y_ - r_, x_ + r_, y_ + r_), fill=255)
    white_im = im_in.resize((bw, bh), Image.BOX) if ss > 1 else im_in
    white_cov = np.asarray(white_im, np.float32) / 255.0

    if kind == 'whisper':
        im_out = Image.new('L', (sw, sh_), 0)
        dr_out = ImageDraw.Draw(im_out)
        w_ss = max(1, int(round(stroke_w * ss)))
        dash_ss, gap_ss = 2.1 * ppm * ss, 1.35 * ppm * ss
        ring_ss = np.column_stack([(whisper_ring[:, 0] - bx0) * ss, (whisper_ring[:, 1] - by0) * ss])
        if whisper_tail is not None:
            tail_ss = np.column_stack([(whisper_tail[:, 0] - bx0) * ss, (whisper_tail[:, 1] - by0) * ss])
            im_t = Image.new('L', (sw, sh_), 0)
            ImageDraw.Draw(im_t).polygon([tuple(q) for q in tail_ss], fill=255)
            im_b = Image.new('L', (sw, sh_), 0)
            ImageDraw.Draw(im_b).polygon([tuple(q) for q in ring_ss], fill=255)
            # dashes along the oval body outside the tail root
            _draw_dashed(dr_out, ring_ss, dash_ss, gap_ss, w_ss, closed=True)
            arr_ring = np.asarray(im_out).copy()
            arr_ring[np.asarray(im_t) > 127] = 0
            # dashes along the tail edges outside the oval body
            im_td = Image.new('L', (sw, sh_), 0)
            _draw_dashed(ImageDraw.Draw(im_td), tail_ss, dash_ss * 0.85, gap_ss * 0.85, w_ss, closed=False)
            arr_tail = np.asarray(im_td).copy()
            arr_tail[np.asarray(im_b) > 127] = 0
            im_out = Image.fromarray(np.maximum(arr_ring, arr_tail))
        else:
            _draw_dashed(dr_out, ring_ss, dash_ss, gap_ss, w_ss, closed=True)
        out_cov = np.asarray(im_out.resize((bw, bh), Image.BOX), np.float32) / 255.0
    else:
        inside = np.asarray(im_in) > 127
        d_out = nd.distance_transform_edt(~inside)
        d_in = nd.distance_transform_edt(inside)
        edge_d = np.maximum(d_out, d_in) - 0.5
        half = max(0.5 * stroke_w * ss, 0.6)
        band = np.clip(half + 0.5 - edge_d, 0.0, 1.0)
        if ss > 1:
            band = np.asarray(Image.fromarray((band * 255 + 0.5).astype(np.uint8)).resize((bw, bh), Image.BOX),
                              np.float32) / 255.0
        out_cov = band.astype(np.float32)

    was = sheet._replaying
    sheet._replaying = True
    try:
        sheet._put(white_cov, bx0, by0, 'white')
        sheet._put(out_cov, bx0, by0, 'ink')
        tx = int(round(cx - tw * 0.5))
        ty = int(round(cy - th * 0.5))
        sheet._put(txt, tx, ty, 'ink')
    finally:
        sheet._replaying = was
    return (bx0 / k, by0 / k, bx1 / k, by1 / k)


@configurable('effects.halo')
def halo(sheet, figure, width_px=None, width_mm=1.2):
    """A white gap round a figure (kuchinuki), as published pages cut a figure off from a patterned or toned
    background: paper `width` wide just outside the figure's mask. Lay the background first, then the halo, then
    the figure's outline over its edge. `figure` is a bool mask at the sheet's size."""
    import numpy as np
    from scipy import ndimage as nd
    w = width_px if width_px is not None else width_mm * sheet.ppm
    f = np.asarray(figure, bool)
    ring = (nd.distance_transform_edt(~f) <= w) & ~f
    if ring.any():
        sheet.fill(ring, mode='white')
    return ring


def ink_visible(sheet, pts, visible, margin=0, min_len=None, step=3.0, **stroke_kw):
    """Ink a line only where it lies on `visible`, one stroke per run (see geom.visible_runs).

    margin > 0 shrinks the mask first, so a strand tapers out just inside a shape's outline instead of running
    into it and stopping dead; margin < 0 grows it, a tolerance band for an edge that should follow a shape's
    border without flickering on and off where it crosses another outline. min_len (px, default 1 mm) drops
    stubs. Returns the runs drawn.
    """
    from scipy import ndimage as nd
    from .geom import visible_runs
    m = np.asarray(visible, bool)
    if margin > 0:
        m = nd.binary_erosion(m, iterations=int(margin))
    elif margin < 0:
        m = nd.binary_dilation(m, iterations=int(-margin))
    if min_len is None:
        min_len = sheet.ppm0
    runs = visible_runs(pts, m, step=step, min_len=min_len)
    for r in runs:
        sheet.stroke(r, **stroke_kw)
    return runs
