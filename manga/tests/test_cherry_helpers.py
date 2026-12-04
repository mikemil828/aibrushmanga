"""Checks for the helpers taken from the cherry-blossom panel: reserve, round_iris, blossom, texture, prep colour
helpers, marks, variants, animate order."""
import os
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from manga import Sheet, Frame, face, blossom, texture, prep, trace, marks


def test_reserve_keeps_traced_lines_out():
    sh = Sheet(200, 200, px_per_mm=8)
    lines = np.zeros((200, 200), bool); lines[100:102, 20:180] = True
    box = np.zeros((200, 200), bool); box[80:120, 80:120] = True
    sh.reserve(box, pad_px=2)
    trace.ink_line_art(sh, lines)
    assert sh.ink[95:105, 85:115].max() == 0          # nothing traced inside the reserved area
    assert sh.ink[95:105, 30:60].max() > 0.5          # the rest of the line is inked
    sh2 = Sheet(200, 200, px_per_mm=8); sh2.reserve(box)
    trace.ink_line_art(sh2, lines, respect_reserved=False)
    assert sh2.ink[95:105, 85:115].max() > 0.5


def test_reserve_takes_polygons_and_checks_size():
    sh = Sheet(100, 100, px_per_mm=8)
    r = sh.reserve([(10, 10), (50, 10), (50, 50), (10, 50)])
    assert r[30, 30] and not r[80, 80]
    with pytest.raises(ValueError):
        sh.reserve(np.zeros((10, 10), bool))


def test_round_iris_has_round_rim_lights_and_tone():
    fr = Frame((300, 300), (150, 150), (0, 0), 2.0)
    sh = Sheet(300, 300, px_per_mm=8)
    m = face.round_iris(sh, fr, (75, 75, 30, 30), (75, 72, 7, 11), (79, 60, 5))
    ink = sh.ink
    assert ink[150, 150] > 0.9                         # pupil
    assert ink[120, 158] == 0                          # big catch-light
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    rim = [ink[int(150 + 57.6 * np.sin(t)), int(150 + 57.6 * np.cos(t))] for t in th]
    assert np.mean(np.array(rim) > 0.5) > 0.9          # the rim is one closed circle
    inside = m & ~nd.binary_dilation(~m, iterations=8)
    assert 0.15 < ink[inside].mean() < 0.85            # toned, not black or paper
    assert ink[~nd.binary_dilation(m, iterations=4)].max() == 0


def test_round_iris_rim_skips_cover():
    fr = Frame((300, 300), (150, 150), (0, 0), 2.0)
    a, b = Sheet(300, 300, px_per_mm=8), Sheet(300, 300, px_per_mm=8)
    cover = np.zeros((300, 300), bool); cover[:110, :] = True
    face.round_iris(a, fr, (75, 75, 30, 30), (75, 72, 7, 11), (79, 60, 5))
    face.round_iris(b, fr, (75, 75, 30, 30), (75, 72, 7, 11), (79, 60, 5), cover=cover)
    top = (slice(80, 100), slice(120, 180))
    assert a.ink[top].sum() > b.ink[top].sum() + 20    # the rim is left out under the cover
    assert b.ink[205:210, 140:160].max() > 0.5         # and drawn at the bottom


def test_reserve_iris_then_trace():
    fr = Frame((300, 300), (150, 150), (0, 0), 2.0)
    sh = Sheet(300, 300, px_per_mm=8)
    face.reserve_iris(sh, fr, (75, 75, 30, 30), pad_ref=3)
    lines = np.zeros((300, 300), bool); lines[148:151, :] = True
    trace.ink_line_art(sh, lines)
    assert sh.ink[140:160, 100:200].max() == 0


def _flower_ref():
    L = np.full((200, 200), 0.6, np.float32)
    yy, xx = np.mgrid[:200, :200]
    for cx, cy in ((60, 60), (140, 130)):
        r = np.hypot(xx - cx, yy - cy)
        L[r < 12] = 1.0
        L[r < 3] = 0.5
    return L


def test_blossom_find_and_draw():
    L = _flower_ref()
    fl = blossom.find(L, np.ones_like(L, bool), np.zeros_like(L, bool))
    assert len(fl) == 2
    assert {(round(x / 10), round(y / 10)) for x, y, _, _ in fl} == {(6, 6), (14, 13)}
    fr = Frame((400, 400), (200, 200), (0, 0), 2.0)
    sh = Sheet(400, 400, px_per_mm=8)
    pm = blossom.draw(sh, fl, fr)
    assert pm[120, 120] and not pm[10, 300]
    assert sh.ink[pm].mean() > 0.02                    # outlines and stamens
    assert sh.reserved() is not None and sh.reserved()[120, 120]


def test_weave_rings_stay_in_visible_area():
    fr = Frame((400, 400), (200, 200), (0, 0), 2.0)
    sh = Sheet(400, 400, px_per_mm=8)
    vis = np.zeros((400, 400), bool); vis[200:, :] = True
    n = texture.weave_rings(sh, fr, (100, 100, 90, 90), vis, value=np.full((400, 400), 0.5))
    assert n > 50
    assert sh.ink[:190].max() == 0
    assert sh.ink[220:390].mean() > 0.02


def test_colour_original_alignment_and_fold_tone(tmp_path):
    rng = np.random.default_rng(0)
    g = nd.gaussian_filter(rng.random((120, 160)), 4)
    g = (g - g.min()) / (g.max() - g.min())
    rgb = np.stack([g, g * 0.9, g * 0.8], 2)
    Image.fromarray((nd.shift(rgb, (3, -2, 0), mode='nearest') * 255).astype(np.uint8)).save(tmp_path / 'c.png')
    out, info = prep.colour_original(str(tmp_path / 'c.png'), g)
    assert (info['dx'], info['dy']) == (2, -3) and info['corr'] > 0.9
    assert np.abs(out.mean(2) - g * 0.9)[10:-10, 10:-10].mean() < 0.03
    lum = np.full((50, 50), 0.8, np.float32); lum[20:30] = 0.6
    m = np.ones((50, 50), bool)
    lv = prep.fold_tone(lum, m)
    assert lv[0, 0] == 0 and lv[25, 25] == pytest.approx(0.55)


def test_marks_reads_lines_and_boxes(tmp_path):
    im = Image.new('RGB', (300, 200), (230, 230, 230))
    d = ImageDraw.Draw(im)
    d.line([(20, 180), (120, 80)], fill=(230, 100, 60), width=5)
    d.rectangle([180, 40, 260, 120], outline=(230, 100, 60), width=4)
    d.line([(10, 10), (290, 10)], fill=(40, 40, 40), width=4)      # grey ink: not a mark
    im.save(tmp_path / 'm.png')
    got = marks.find(str(tmp_path / 'm.png'))
    kinds = sorted(g['kind'] for g in got)
    assert kinds == ['box', 'line']
    box = [g for g in got if g['kind'] == 'box'][0]['box']
    assert box == pytest.approx((178, 38, 263, 123), abs=4)
    line = [g for g in got if g['kind'] == 'line'][0]['points']
    assert line[0] == pytest.approx((120, 80), abs=5) and line[-1] == pytest.approx((20, 180), abs=5)
    fr = Frame((300, 200), (150, 100), (0, 0), 2.0)
    ref = marks.to_ref(got, fr)
    assert [g for g in ref if g['kind'] == 'box'][0]['box'] == pytest.approx((89, 19, 131.5, 61.5), abs=3)


SCRIPT = '''
import numpy as np
from manga import Frame
W, H, PPM = 200, 120, 8.0
FR = Frame((W, H), (100, 60), (0, 0), 2.0)
LEVEL = 0.5
def draw(sh):
    m = np.zeros((H, W), bool); m[10:110, 10:190] = True
    sh.fill(m, amount=LEVEL)
'''


def test_variants_draws_one_tile_per_value(tmp_path):
    from manga import variants
    p = tmp_path / 'scr.py'; p.write_text(SCRIPT)
    im = variants.variants(str(p), 'LEVEL', [0.2, 0.5, 0.8], box=(0, 0, 200, 120), height=120)
    a = np.asarray(im.convert('L'), float)
    cols = [a[34 + 60, x] for x in (100, 100 + 212, 100 + 424)]
    assert cols[0] > cols[1] > cols[2]                 # darker left to right
    with pytest.raises(AttributeError):
        variants.variants(str(p), 'NOPE', [1], box=(0, 0, 10, 10))


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs ffmpeg')
def test_animate_lines_first(tmp_path):
    from manga import animate
    j = str(tmp_path / 'p.jsonl')
    sh = Sheet(160, 120, px_per_mm=8, journal=j)
    from manga import tone
    m = np.zeros((120, 160), bool); m[20:100, 20:140] = True
    tone(sh, m, level=0.3, lpi=40)
    sh.stroke([(10, 60), (150, 60)], pen='g_pen', pressure=0.8)
    sh.close()
    out = animate.animate(j, None, seconds=1, fps=6, width=160, hold=0.5, gif=str(tmp_path / 'a.gif'),
                          gif_width=160, order='lines', progress=False)
    g = Image.open(out[0])
    assert g.n_frames >= 4
    g.seek(1)
    early = np.asarray(g.convert('L'), float)
    assert early[30, 80] > 200                         # tone not there yet early on
