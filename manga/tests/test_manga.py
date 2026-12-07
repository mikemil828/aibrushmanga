"""Automated checks for the manga ink engine.

Run from the repo root:  python3 -m pytest manga/tests -q
They draw small sheets only, so the whole file runs in a few seconds.
"""
import os

import numpy as np
import pytest
from scipy import ndimage as nd

from manga import Sheet, tone, hatch, effects, trace
from manga.pens import get as get_pen
from manga.replay import replay

PPM = 8.0


def blank(w=400, h=300, **kw):
    return Sheet(w, h, px_per_mm=PPM, seed=1, **kw)


# ---------------------------------------------------------------- strokes

def test_stroke_draws_along_its_path_only():
    sh = blank()
    sh.stroke([(50, 150), (350, 150)], pen='g_pen', pressure=0.8, seed=2)
    ink = sh.ink
    assert ink[150, 120:280].min() > 0.9, 'the middle of the line should be solid ink'
    assert ink[:100].max() == 0 and ink[200:].max() == 0, 'no ink far from the line'
    assert sh.stats['strokes'] == 1


def test_stroke_width_matches_pen_at_any_resolution():
    """Widths are in mm, so the same stroke measures the same in mm at 8 and 16 px/mm."""
    widths = []
    for ppm in (8.0, 16.0):
        sh = Sheet(int(50 * ppm), int(30 * ppm), px_per_mm=ppm, seed=1)
        y = 15 * ppm
        sh.stroke([(5 * ppm, y), (45 * ppm, y)], pen='fineliner', pressure=1.0, seed=3)
        col = sh.ink[:, int(25 * ppm)]
        widths.append((col > 0.5).sum() / ppm)
    expect = get_pen('fineliner').width_mm(1.0)
    for w in widths:
        assert w == pytest.approx(expect, abs=0.2)
    assert widths[0] == pytest.approx(widths[1], abs=0.15)


def test_more_pressure_makes_a_wider_line():
    sh = blank()
    sh.stroke([(50, 80), (350, 80)], pen='g_pen', pressure=0.2, seed=4)
    sh.stroke([(50, 220), (350, 220)], pen='g_pen', pressure=1.0, seed=4)
    thin_w = (sh.ink[30:130, 200] > 0.5).sum()
    thick_w = (sh.ink[170:270, 200] > 0.5).sum()
    assert thick_w > 2 * thin_w


def test_taper_thins_the_ends():
    sh = blank()
    sh.stroke([(50, 150), (350, 150)], pen='g_pen', pressure=0.9, seed=5)
    mid = (sh.ink[100:200, 200] > 0.5).sum()
    end = (sh.ink[100:200, 56] > 0.5).sum()
    assert end < mid


def test_white_mode_scrapes_ink_away():
    sh = blank()
    sh.fill(np.ones((300, 400), bool))
    sh.stroke([(50, 150), (350, 150)], pen='white', pressure=1.0, mode='white', seed=6)
    assert sh.ink[150, 200] < 0.1
    assert sh.ink[20, 200] == pytest.approx(1.0)


def test_clip_keeps_ink_inside_the_panel():
    sh = blank()
    m = np.zeros((300, 400), bool)
    m[:, :200] = True
    with sh.clip(m):
        sh.stroke([(20, 150), (380, 150)], pen='marker', pressure=1.0, seed=7)
    assert sh.ink[150, 100] > 0.9
    assert sh.ink[:, 202:].max() == 0


# ---------------------------------------------------------------- screentone

@pytest.mark.parametrize('kind', ['dot', 'line', 'noise', 'stipple'])
@pytest.mark.parametrize('level', [0.15, 0.3, 0.6])
def test_flat_tone_has_the_right_coverage(kind, level):
    sh = blank(600, 600)
    tone(sh, np.ones((600, 600), bool), level=level, lpi=42, kind=kind, seed=8)
    cov = sh.ink[50:550, 50:550].mean()
    assert cov == pytest.approx(level, abs=0.05)


def test_tone_stays_inside_its_mask():
    sh = blank()
    m = np.zeros((300, 400), bool)
    m[100:200, 100:300] = True
    tone(sh, m, level=0.4)
    assert sh.ink[~nd.binary_dilation(m, iterations=1)].max() == 0
    assert sh.ink[m].mean() == pytest.approx(0.4, abs=0.07)


def test_tone_gradient_goes_from_light_to_dark():
    sh = blank(600, 300)
    tone(sh, np.ones((300, 600), bool), level=(0.1, 0.7, (0, 0), (600, 0)))
    left, right = sh.ink[:, 20:120].mean(), sh.ink[:, 480:580].mean()
    assert left < 0.2 and right > 0.55


def test_tone_scratch_removes_tone():
    sh = blank()
    full = np.ones((300, 400), bool)
    tone(sh, full, level=0.5)
    m = np.zeros((300, 400), bool)
    m[100:200, 100:300] = True
    tone(sh, m, level=1.0, mode='white')
    assert sh.ink[110:190, 110:290].max() < 0.05


# ---------------------------------------------------------------- hatching, tracing, layout

def test_hatching_is_darker_where_the_tone_is_darker():
    sh = blank(600, 300)
    t = np.zeros((300, 600), np.float32)
    t[:, :300] = 0.25
    t[:, 300:] = 0.8
    n = hatch(sh, t, np.ones((300, 600), bool), seed=9)
    assert n > 0
    assert sh.ink[20:280, 320:580].mean() > 1.5 * sh.ink[20:280, 20:280].mean()


def test_curved_hatching_stays_evenly_spaced_without_bunching():
    # Radial converging field: lines must stay evenly spaced instead of piling up near the centre
    sh = blank(400, 400)
    yy, xx = np.mgrid[:400, :400]
    r = np.hypot(xx - 200, yy - 200)
    mask = (r > 20) & (r < 180)
    field = np.degrees(np.arctan2(yy - 200, xx - 200)).astype(np.float32)
    n = hatch(sh, np.full((400, 400), 0.6, np.float32), mask=mask, spacing_mm=0.7,
              layers=((0.2, 0.0),), field=field, seed=1)
    assert n > 20
    inner = sh.ink[(r > 28) & (r < 68)].mean()
    outer = sh.ink[(r > 120) & (r < 170)].mean()
    assert 0.65 < (inner / max(outer, 1e-6)) < 1.55

    # Circular field: closed loops cover all quadrants evenly without multi-lap over-inking
    sh2 = blank(360, 360)
    yy2, xx2 = np.mgrid[:360, :360]
    dx2, dy2 = xx2 - 180, yy2 - 180
    r2 = np.hypot(dx2, dy2)
    field2 = (np.degrees(np.arctan2(dy2, dx2)) + 90.0).astype(np.float32)
    m2 = r2 < 150
    n2 = hatch(sh2, np.full((360, 360), 0.6, np.float32), mask=m2, spacing_mm=0.7,
               layers=((0.2, 0.0),), field=field2, seed=2)
    assert n2 > 15
    ring = (r2 > 30) & (r2 < 140)
    quads = [
        sh2.ink[ring & (dx2 >= 0) & (dy2 >= 0)].mean(),
        sh2.ink[ring & (dx2 < 0) & (dy2 >= 0)].mean(),
        sh2.ink[ring & (dx2 < 0) & (dy2 < 0)].mean(),
        sh2.ink[ring & (dx2 >= 0) & (dy2 < 0)].mean(),
    ]
    assert min(quads) > 0.65 * max(quads)
    assert sh2.ink[ring].mean() < 0.45


def test_curved_hatching_covers_disconnected_islands_and_replays(tmp_path):
    j = str(tmp_path / 'curved.jsonl')
    sh = blank(440, 320, journal=j)
    yy, xx = np.mgrid[:320, :440]
    m_light = ((xx - 110) ** 2 + (yy - 110) ** 2) < 70 ** 2
    m_dark = ((xx - 320) ** 2 + (yy - 200) ** 2) < 80 ** 2
    mask = m_light | m_dark
    tone_map = np.where(m_light, 0.35, np.where(m_dark, 0.8, 0.0)).astype(np.float32)
    field = (30.0 * np.sin(xx / 40.0) + 15.0 * np.cos(yy / 50.0)).astype(np.float32)
    n = hatch(sh, tone_map, mask=mask, spacing_mm=0.7,
              layers=((0.2, 0.0), (0.55, 75.0)), field=field, seed=3)
    assert n > 10
    assert sh.ink[m_light].mean() > 0.04
    assert sh.ink[m_dark].mean() > 1.4 * sh.ink[m_light].mean()
    assert sh.ink[~nd.binary_dilation(mask, iterations=4)].max() == 0
    live = sh.ink.copy()
    sh.close()

    r1 = replay(j)
    diff1 = np.abs(r1.ink - live)
    assert diff1.max() < 0.02 and diff1.mean() < 1e-3
    r2 = replay(j, scale=2.0)
    small = r2.ink.reshape(320, 2, 440, 2).mean((1, 3))
    assert np.abs(nd.gaussian_filter(live, 2) - nd.gaussian_filter(small, 2)).mean() < 0.03


def test_curved_hatching_rejects_mismatched_field_shape():
    sh = blank(200, 150)
    with pytest.raises(ValueError, match='field must be'):
        hatch(sh, 0.5, field=np.zeros((10, 10), np.float32))


def test_ink_line_art_draws_a_traced_ring_as_strokes():
    yy, xx = np.mgrid[:300, :400]
    r = np.hypot(xx - 200, yy - 150)
    ring = (r > 80) & (r < 83)
    sh = blank()
    n, _ = trace.ink_line_art(sh, ring, pens=('maru', 'g_pen'), seed=10)
    assert 1 <= n <= 12, 'one ring should become a few long strokes, not many fragments'
    near = nd.binary_dilation(ring, iterations=4)
    assert sh.ink[ring].mean() > 0.5, 'the ring is inked'
    assert sh.ink[~near].max() < 0.05, 'nothing drawn away from the ring'


def test_layout_panels_fit_the_page_without_overlap():
    W, H = 2056, 2912
    rows = effects.layout(W, H, [(1.0, [1, 1]), (1.4, [1, 2, 1])], margin_mm=10, px_per_mm=PPM)
    boxes = []
    for row in rows:
        for p in row:
            xs, ys = [q[0] for q in p], [q[1] for q in p]
            assert min(xs) >= 10 * PPM - 1 and max(xs) <= W - 10 * PPM + 1
            assert min(ys) >= 10 * PPM - 1 and max(ys) <= H - 10 * PPM + 1
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            overlap = min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
            assert not overlap


def test_lettering_uses_the_bundled_font():
    f = effects._font(40, face='dialogue')
    assert os.path.basename(getattr(f, 'path', '')) == 'ComicNeue-Bold.ttf'
    sh = blank()
    effects.caption(sh, (20, 20), 'HEY!', size_mm=5, face='dialogue')
    assert sh.ink[20:120, 20:250].sum() > 100


def test_every_lettering_role_loads_and_has_a_licence():
    for role, fn in effects.FACES.items():
        f = effects._font(40, face=role)
        assert os.path.basename(getattr(f, 'path', '')) == fn
        assert f.getbbox('Ab')[2] > 0
    lic = os.listdir(effects.FONTS)
    for fn in effects.FACES.values():
        stem = fn.split('-')[0].replace('Bold', '').replace('Italic', '')
        assert any(n.startswith('OFL') and n.lower()[4:-4].replace('jp', '') in stem.lower() for n in lic) or 'Noto' in fn


def test_japanese_text_falls_back_to_a_kana_face():
    f = effects._font(40, face='dialogue', text='ドン！')
    assert os.path.basename(f.path) == 'NotoSansJP-Bold.ttf'
    assert effects._font(40, face='sfx_heavy', text='ドン！').path.endswith('DelaGothicOne-Regular.ttf')
    sh = blank()
    effects.caption(sh, (20, 20), 'ドン！', size_mm=5, face='dialogue')
    assert sh.ink[20:120, 20:250].sum() > 100


def test_vertical_japanese_caption_right_to_left_and_replay(tmp_path):
    j = str(tmp_path / 'vert.jsonl')
    sh = blank(400, 500, journal=j)
    # column 0 (right) is tall (7 chars), column 1 (left) is short (2 chars)
    box = effects.caption(sh, (80, 40), '「待って！」\nはい。', size_mm=4.0, vertical=True)
    live = sh.ink.copy()
    sh.close()
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    assert (y1 - y0) > (x1 - x0), 'vertical multi-character caption should be taller than wide'
    mid_x = (x0 + x1) // 2
    low_y = y0 + int((y1 - y0) * 0.65)
    # lower portion has ink on the right (long col 0) and bare paper on the left (short col 1)
    assert live[low_y:y1 - 8, mid_x:x1 - 6].sum() > 30
    assert live[low_y:y1 - 8, x0 + 6:mid_x - 4].sum() < 5
    # replays identically at 1x and cleanly at 2x
    r1 = replay(j)
    assert np.abs(r1.ink - live).max() < 1e-5
    r2 = replay(j, scale=2.0)
    assert r2.ink.shape == (1000, 800) and r2.ink.sum() > 3 * live.sum()


def test_speech_balloons_all_kinds_whiteout_clip_and_replay(tmp_path):
    j = str(tmp_path / 'balloons.jsonl')
    sh = blank(700, 500, journal=j)
    # lay a dense dark tone everywhere so we can verify white-out clears balloon interiors
    tone(sh, np.ones((500, 700), bool), level=0.6, lpi=36)
    b_oval = effects.balloon(sh, (170, 130), 'HELLO\nWORLD', kind='oval', tail=(250, 230))
    effects.balloon(sh, (500, 130), 'thinking...', kind='thought', tail=(410, 230), seed=2)
    effects.balloon(sh, (170, 360), 'WATCH\nOUT!!', kind='shout', face='shout', tail=(270, 460), seed=3)
    effects.balloon(sh, (500, 360), '「しーっ…」\n静かに！？', kind='whisper', vertical=True,
                    tail=(420, 450), size_mm=3.6, seed=4)
    # verify interior around oval center was cleared of the 0.6 background tone (only lettering remains)
    assert sh.ink[120:140, 160:180].mean() < 0.35
    # verify bounding box returned in base px covers the center
    assert b_oval[0] < 170 < b_oval[2] and b_oval[1] < 130 < b_oval[3]
    live = sh.ink.copy()
    sh.close()

    # replay at 1x matches live sheet and 2x scales cleanly
    assert np.abs(replay(j).ink - live).max() < 1e-5
    big = replay(j, scale=2.0)
    assert big.ink.shape == (1000, 1400)
    small = big.ink.reshape(500, 2, 700, 2).mean((1, 3))
    assert np.abs(nd.gaussian_filter(live, 2) - nd.gaussian_filter(small, 2)).mean() < 0.04

    # clipping: a balloon drawn inside sh.clip(left_half) never leaks into the right half
    sh_c = blank(300, 200)
    left = np.zeros((200, 300), bool); left[:, :150] = True
    with sh_c.clip(left):
        effects.balloon(sh_c, (150, 100), 'CLIPPED!', radius=(90, 50))
    assert sh_c.ink[:, 152:].max() == 0

    with pytest.raises(ValueError, match='balloon kind'):
        effects.balloon(sh_c, (100, 100), 'x', kind='square')


# ---------------------------------------------------------------- journal and replay

def _draw_everything(sh):
    sh.stroke([(40, 60), (200, 90), (360, 60)], pen='g_pen', pressure=0.8, seed=11)
    sh.stroke([(40, 120), (360, 140)], pen='brush', pressure=0.9, seed=12)
    m = np.zeros((300, 400), bool)
    m[160:280, 20:200] = True
    with sh.clip(m):
        tone(sh, np.ones((300, 400), bool), level=np.linspace(0.1, 0.6, 400, dtype=np.float32)[None].repeat(300, 0))
        sh.stroke([(0, 220), (400, 220)], pen='white', pressure=0.8, mode='white', seed=13)
    sh.fill([(220, 170), (380, 170), (380, 280), (220, 280)])
    hatch(sh, np.full((300, 400), 0.5, np.float32), [(230, 180), (370, 180), (370, 270), (230, 270)], seed=14)
    effects.border(sh, [(5, 5), (395, 5), (395, 295), (5, 295)], 0.8)
    effects.caption(sh, (230, 20), 'NOW.', size_mm=3.5, face='caption')


def test_replay_matches_the_live_sheet(tmp_path):
    j = str(tmp_path / 'page.jsonl')
    sh = blank(journal=j)
    _draw_everything(sh)
    live = sh.ink.copy()
    sh.close()
    again = replay(j)
    assert again.ink.shape == live.shape
    # the journal keeps stroke points to 0.01 px, so tiny edge differences are expected;
    # they must stay within one grey level of the 8-bit PNG
    assert np.abs(again.ink - live).max() < 1 / 255
    png_diff = np.abs(np.asarray(again.image(), int) - np.asarray(sh.image(), int))
    assert png_diff.max() <= 1
    assert again.stats['strokes'] == sh.stats['strokes']


def test_replay_at_double_scale_matches_when_shrunk(tmp_path):
    j = str(tmp_path / 'page.jsonl')
    sh = blank(journal=j)
    _draw_everything(sh)
    live = sh.ink.copy()
    sh.close()
    big = replay(j, scale=2.0)
    assert big.ink.shape == (600, 800)
    small = big.ink.reshape(300, 2, 400, 2).mean((1, 3))
    # blur both so the finer screen dots at x2 compare as the tone value, not dot for dot
    a, b = nd.gaussian_filter(live, 3), nd.gaussian_filter(small, 3)
    assert np.abs(a - b).mean() < 0.03


def test_stipple_is_even_not_clumped():
    """Blue noise: at a light level, the inked dots keep apart (no clumps like white noise)."""
    sh = blank(600, 600)
    tone(sh, np.ones((600, 600), bool), level=0.15, kind='stipple', seed=2)
    lab, n = nd.label(sh.ink[50:550, 50:550] > 0.5)
    sizes = nd.sum(np.ones_like(lab), lab, range(1, n + 1))
    assert n > 200
    assert np.percentile(sizes, 95) < 3 * np.median(sizes)          # few merged dots


def test_stipple_replays_the_same_dots(tmp_path):
    from manga import Sheet
    from manga import replay
    j = tmp_path / 'p.jsonl'
    sh = Sheet(300, 200, px_per_mm=8.0, seed=1, journal=str(j))
    tone(sh, np.ones((200, 300), bool), level=0.35, kind='stipple', seed=4)
    sh.close()
    r = replay.replay(str(j))
    assert np.abs(r.ink - sh.ink).max() < 1e-5
