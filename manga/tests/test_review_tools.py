"""Checks for outline_check, moire_check, manner, flat, strokes, gallery, build cache, quick paste."""
import os

import numpy as np
import pytest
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
    assert len(gallery.FRAGMENTS) == 16
    assert gallery.check() == []


def test_gallery_subset_check_and_unknown_name():
    assert gallery.check(names=['hand', 'blossom']) == []
    with pytest.raises(KeyError):
        gallery.check(names=['no-such-fragment'])
    with pytest.raises(KeyError):
        gallery.accept(['no-such-fragment'])


def test_gallery_sheet_labels(tmp_path):
    labeled = tmp_path / 'labeled.png'
    plain = tmp_path / 'plain.png'
    gallery.sheet(str(labeled), cols=4, labels=True)
    gallery.sheet(str(plain), cols=4, labels=False)
    im_l = Image.open(labeled)
    im_p = Image.open(plain)
    assert im_l.mode == 'L' and im_p.mode == 'L'
    assert im_l.size[0] == im_p.size[0]
    assert im_l.size[1] == im_p.size[1] + 4 * 18
    assert np.asarray(im_l).min() < 20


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


def test_build_bw_print_and_cache_key(tmp_path):
    (tmp_path / 'panel.py').write_text(
        "import sys\nsys.path.insert(0, %r)\nfrom manga import Sheet\nsh = Sheet(80, 60, journal=sys.argv[1])\n"
        "sh.stroke([(5, 30), (75, 30)], pen='g_pen', pressure=0.9)\nsh.close()\n" % os.getcwd())
    s = str(tmp_path / 'panel.py')
    pr_bw = mbuild.build(s, dpi=150, bw=True, cached=True)
    assert Image.open(pr_bw).mode == '1'
    t_bw = os.path.getmtime(pr_bw)
    # unchanged cached call reuses the 1-bit print
    mbuild.build(s, dpi=150, bw=True, cached=True)
    assert os.path.getmtime(pr_bw) == t_bw
    # toggling bw=False invalidates the print cache and produces an RGB print
    pr_rgb = mbuild.build(s, dpi=150, bw=False, cached=True)
    assert Image.open(pr_rgb).mode == 'RGB'


def test_quick_cli_loads_script_once(tmp_path, monkeypatch):
    import sys
    from manga import quick
    counter = tmp_path / 'loads.txt'
    (tmp_path / 'panel.py').write_text(
        f"from pathlib import Path\nPath({str(counter)!r}).open('a').write('1')\n"
        "from manga import Frame\nW, H = 100, 80\nFR = Frame((W, H), (W, H), (0, 0), 1.0)\n"
        "def draw(sh):\n    sh.stroke([(10, 40), (90, 40)], pen='g_pen', pressure=0.9)\n")
    Image.new('RGB', (100, 80), 'white').save(tmp_path / 'panel.png')
    Image.new('RGB', (100, 80), 'white').save(tmp_path / 'ref.png')
    out = tmp_path / 'trio.png'
    monkeypatch.setattr(sys, 'argv', [
        'quick', str(tmp_path / 'panel.py'), '--ref-box', '0', '20', '100', '60',
        '--paste', str(tmp_path / 'panel.png'), '--old', str(tmp_path / 'panel.png'),
        '--ref', str(tmp_path / 'ref.png'), '--out', str(out),
    ])
    quick.main()
    assert counter.read_text() == '1'
    assert out.exists() and (tmp_path / 'panel.before.png').exists()


def test_review_rounds_end_to_end(tmp_path):
    from manga import review as mreview
    ref = Image.new('RGB', (120, 120), 'white')
    ImageDraw.Draw(ref).rectangle([30, 30, 90, 90], fill=(80, 80, 80), outline=(0, 0, 0), width=3)
    ref.save(tmp_path / 'ref.png')
    script = tmp_path / 'panel.py'
    script.write_text(
        "import os, sys\nsys.path.insert(0, %r)\nfrom manga import Sheet, Frame\n"
        "W, H = 120, 120\nFR = Frame((W, H), (W, H), (0, 0), 1.0)\n"
        "def draw(sh):\n"
        "    sh.stroke([(30, 30), (90, 30), (90, 90), (30, 90), (30, 30)], pen='g_pen', pressure=0.8)\n"
        "    if os.environ.get('FILL'):\n"
        "        sh.fill([(35, 35), (85, 35), (85, 85), (35, 85)])\n"
        "if __name__ == '__main__':\n"
        "    sh = Sheet(W, H, px_per_mm=8.0, seed=1, journal=sys.argv[1] if len(sys.argv) > 1 else None)\n"
        "    draw(sh)\n    sh.png('panel.png')\n    sh.close()\n" % os.getcwd())
    r1 = mreview.review(str(script), build=True, cols=1, rows=1)
    assert os.path.basename(r1) == 'round-1'
    for name in ('panel.png', 'tile_00.png', 'checks-overlay.png', 'strokes.txt', 'report.txt'):
        assert os.path.exists(os.path.join(r1, name))
    # round 2 with a visible change creates previous.png and before-after.png
    old_env = os.environ.get('FILL')
    os.environ['FILL'] = '1'
    try:
        r2 = mreview.review(str(script), build=True, cols=1, rows=1)
    finally:
        if old_env is None:
            os.environ.pop('FILL', None)
        else:
            os.environ['FILL'] = old_env
    assert os.path.basename(r2) == 'round-2'
    assert os.path.exists(os.path.join(r2, 'previous.png'))
    assert os.path.exists(os.path.join(r2, 'before-after.png'))


def test_unified_cli_dispatch(capsys):
    import pytest
    from manga import __main__ as mcli

    mcli.main(['--help'])
    out = capsys.readouterr().out
    assert 'usage: manga' in out and 'build' in out and 'review' in out

    mcli.main(['settings'])
    assert 'pens in effect' in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        mcli.main(['not-a-command'])
    assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc:
        mcli.main(['build', '--help'])
    assert exc.value.code == 0
    assert '--bw' in capsys.readouterr().out


def test_review_picks_up_check_zones_from_script(tmp_path, monkeypatch, capsys):
    import sys
    import numpy as np
    from manga import checks as mchecks, review as mreview

    ref = Image.new('RGB', (120, 120), (128, 128, 128))
    ImageDraw.Draw(ref).rectangle([0, 0, 120, 59], fill=(230, 230, 230))   # 0.90 night sky
    ImageDraw.Draw(ref).rectangle([20, 80, 50, 105], fill=(245, 245, 245)) # real highlight
    ref.save(tmp_path / 'ref.png')
    script = tmp_path / 'panel.py'
    script.write_text(
        "import sys\nsys.path.insert(0, %r)\nimport numpy as np\n"
        "from manga import Sheet, Frame, tone\n"
        "W, H = 120, 120\nFR = Frame((W, H), (W, H), (0, 0), 1.0)\n"
        "CHECK_ZONES = [{'name': 'night sky', 'box': (0, 0, 120, 60), 'paper': 0.94}]\n"
        "def CHECK_IGNORE():\n"
        "    m = np.zeros((H, W), bool)\n    m[100:, :] = True\n    return m\n"
        "def draw(sh):\n"
        "    top = np.zeros((H, W), bool); top[:60, :] = True\n"
        "    mid = np.zeros((H, W), bool); mid[60:, :] = True\n"
        "    mid[80:105, 20:50] = False\n"
        "    tone(sh, top, level=0.15, kind='stipple')\n"
        "    tone(sh, mid, level=0.50, kind='stipple')\n"
        "if __name__ == '__main__':\n"
        "    sh = Sheet(W, H, px_per_mm=8.0, seed=1, journal=sys.argv[1] if len(sys.argv) > 1 else None)\n"
        "    draw(sh)\n    sh.png('panel.png')\n    sh.close()\n" % os.getcwd())
    r1 = mreview.review(str(script), build=True, cols=1, rows=1)
    rep = open(os.path.join(r1, 'report.txt')).read()
    assert 'Zone overrides: night sky: paper=0.94' in rep
    assert 'Paper share' not in rep

    # Verify CLI --script= also loads CHECK_ZONES and CHECK_IGNORE
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['checks', 'panel.png', 'ref.png', '--script=panel.py'])
    mchecks.main()
    out = capsys.readouterr().out
    assert '- Zone overrides: night sky: paper=0.94' in out
    assert not any('Paper share' in ln for ln in out.splitlines())
    assert np.isfinite(mchecks.ink_value('panel.png')).all()

