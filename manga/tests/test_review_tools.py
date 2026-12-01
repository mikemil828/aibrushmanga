"""Checks for outline_check, moire_check, manner, flat, strokes, gallery, build cache, quick paste."""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from manga import Sheet, checks, flat, manner, strokes, gallery, tools
from manga import build as mbuild


def _ref():
    r = np.ones((200, 200), np.float32)
    r[50:150, 50:150] = 0.3
    return r


def test_outline_check_finds_missing_line():
    ref = _ref()
    drawn = np.ones((200, 200), np.float32)
    drawn[48:52, 50:150] = 0; drawn[148:152, 50:150] = 0; drawn[50:150, 48:52] = 0     # right side missing
    oc = checks.outline_check(drawn, ref)
    assert 0.5 < oc['carried'] < 0.95
    assert oc['gap_boxes'] and oc['gap_boxes'][0][0] > 120                              # the gap is on the right
    drawn[50:150, 148:152] = 0
    assert checks.outline_check(drawn, ref)['carried'] > 0.97


def test_moire_check_flags_beating_not_single_tone():
    from manga.tone import tone

    def page(angle2):
        sh = Sheet(500, 500, px_per_mm=8, seed=1)
        m = [(20, 20), (480, 20), (480, 480), (20, 480)]
        tone(sh, m, 0.3, 40, 45)
        if angle2 is not None:
            tone(sh, m, 0.3, 40, angle2)
        return np.asarray(sh.image(bw=True).convert('L'), np.float32) / 255
    ok = checks.moire_check(page(None), tile=96)
    bad = checks.moire_check(page(52), tile=96)
    assert not ok['flagged'] and bad['flagged']
    assert 'moire' in bad['notes'][0] or 'beat' in bad['notes'][0]


def test_manner_measures_width_length_direction():
    im = Image.new('L', (400, 300), 255)
    d = ImageDraw.Draw(im)
    for i in range(12):
        d.line([(30, 20 + i * 22), (330, 20 + i * 22)], fill=0, width=4)          # horizontal, 300 px, 4 px wide
    m = manner.measure(im, px_per_mm=8)
    assert abs(m['width_mm']['median'] - 0.5) < 0.2
    assert m['length_mm']['median'] > 25
    assert m['alignment'] > 0.8 and min(m['direction'], 180 - m['direction']) < 15
    assert tools.manner(im)['suggest']['notes']
    cmp = manner.compare(im, im)
    assert 'within' in cmp['notes'][0]


def test_flat_levels_few_values_and_black_rule():
    g = np.ones((120, 240), np.float32)
    g[:, 40:100] = 0.7; g[:, 100:160] = 0.4; g[:, 160:200] = 0.02
    g += np.random.default_rng(0).normal(0, 0.01, g.shape)
    lv = flat.flat_levels(g, n=2, sigma=1.5)
    assert set(np.unique(lv.index)) == {0, 1, 2, 3}
    assert (lv.index[:, 170:190] == 3).all() and (lv.index[:, :30] == 0).all()
    assert lv.index[:, 50:90].mean() == 2 or lv.index[:, 50:90].mean() == 1
    sh = Sheet(240, 120, px_per_mm=8)
    flat.lay(sh, lv)
    assert 'paper' in flat.report(lv)


def _journal(tmp_path):
    p = str(tmp_path / 'j.jsonl')
    sh = Sheet(300, 200, px_per_mm=8, journal=p, seed=1)
    for i in range(40):
        sh.stroke([(20 + i, 30), (22 + i, 31)], pen='maru', pressure=0.9)                # specks
    for i in range(10):
        sh.stroke([(20, 100 + i * 5), (280, 100 + i * 5)], pen='g_pen', pressure=0.6)    # long strokes
    sh.close()
    return p


def test_strokes_report_flags_specks(tmp_path):
    r = strokes.report(_journal(tmp_path), cells=(2, 3))
    assert r['total']['n'] == 50
    assert any(f[0] == 'pixel painting' for f in r['flags'])
    assert r['notes'][0].startswith('50 strokes')


def test_gallery_is_deterministic_and_matches_baseline():
    assert gallery.check() == []


def test_build_inputs_hash_and_cache(tmp_path):
    (tmp_path / 'panel.py').write_text(
        "import sys\nsys.path.insert(0, %r)\nfrom manga import Sheet\nsh = Sheet(60, 40, journal=sys.argv[1])\n"
        "sh.stroke([(5, 5), (50, 30)])\nsh.close()\n" % os.getcwd())
    s = str(tmp_path / 'panel.py')
    h1 = mbuild.inputs_hash(s)
    assert h1 == mbuild.inputs_hash(s)
    mbuild.build(s, cached=True)
    assert (tmp_path / 'page.jsonl.key').exists()
    t = os.path.getmtime(tmp_path / 'page.jsonl')
    mbuild.build(s, cached=True)                                  # reused: the journal is not rewritten
    assert os.path.getmtime(tmp_path / 'page.jsonl') == t
    (tmp_path / 'data.txt').write_text('changed')
    assert mbuild.inputs_hash(s) != h1


def test_quick_paste(tmp_path):
    from manga import quick
    (tmp_path / 'panel.py').write_text(
        "from manga import Sheet, Frame\nW, H = 100, 80\nFR = Frame((W, H), (W, H), (0, 0), 1.0)\n"
        "def draw(sh):\n    sh.stroke([(10, 40), (90, 40)], pen='g_pen', pressure=0.9)\n")
    panel = str(tmp_path / 'p.png')
    Image.new('RGB', (100, 80), 'white').save(panel)
    new = tools.quick(str(tmp_path / 'panel.py'), box=(0, 20, 100, 60))
    quick.paste(str(tmp_path / 'panel.py'), panel, new, (0, 20, 100, 60), None)
    assert os.path.exists(tmp_path / 'p.before.png')
    assert np.asarray(Image.open(panel).convert('L'))[40, 50] < 100
