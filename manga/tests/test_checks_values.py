import numpy as np

from manga import Sheet, tone, checks


def test_ink_value_reads_a_rendered_page_as_print_values():
    sh = Sheet(200, 200, px_per_mm=8.0, seed=1)
    m = np.zeros((200, 200), bool); m[:, 100:] = True
    sh.fill(m)
    v = checks.ink_value(sh.image())
    assert v[:, :90].mean() > 0.99 and v[:, 110:].mean() < 0.01       # paper is 1, solid ink 0, not 0.96 / 0.07
    assert np.allclose(checks.ink_value(sh), 1 - sh.ink)


def test_value_grid_finds_the_flat_and_light_cells():
    ref = np.full((120, 160), 0.5, np.float32)
    ref[:, :80] = np.tile([0.3, 0.7], 40)[None, :]                  # left half busy
    drawn = np.full_like(ref, 0.5)
    drawn[60:, 80:] = 0.8                                              # bottom right too light
    g = checks.value_grid(drawn, ref, cols=2, rows=2, sigma=0.5)
    assert g['value'][1, 1] > 0.2 and abs(g['value'][0, 1]) < 0.02
    assert g['contrast'][0, 0] < 0
    assert any('lighter' in n for n in g['notes'])


def test_stipple_holds_near_black_where_the_screen_stops():
    sh = Sheet(400, 400, px_per_mm=8.0, seed=3)
    tone(sh, np.ones((400, 400), bool), level=0.9, kind='stipple', grain_mm=0.2)
    assert abs(sh.ink[50:350, 50:350].mean() - 0.9) < 0.02


def test_ink_value_respects_sheet_settings():
    from manga import settings
    settings.override('sheet', paper=[220, 210, 200], ink=[40, 35, 30])
    sh = Sheet(120, 120, px_per_mm=8.0, seed=1)
    m = np.zeros((120, 120), bool); m[:, 60:] = True
    sh.fill(m)
    v = checks.ink_value(sh.image())
    assert v[:, :50].mean() > 0.99 and v[:, 70:].mean() < 0.01


def test_checks_report_replays_line_mask_once(tmp_path, monkeypatch):
    j = str(tmp_path / 'p.jsonl')
    sh = Sheet(160, 160, px_per_mm=8.0, seed=1, journal=j)
    sh.stroke([(20, 40), (140, 40)], pen='g_pen', pressure=0.8)
    sh.close()
    ref = np.ones((160, 160), np.float32)
    ref[38:42, 20:140] = 0.0
    calls = []
    orig = checks.line_mask

    def counted(*a, **kw):
        calls.append(1)
        return orig(*a, **kw)

    monkeypatch.setattr(checks, 'line_mask', counted)
    checks.report(sh, ref, journal=j, outline=True)
    assert len(calls) == 1


def test_stipple_explicit_012_spacing_and_legacy_journal_replay(tmp_path):
    import json
    from scipy import ndimage as nd
    from manga import Frame
    from manga.replay import replay

    # at 24 px/mm (print scale), 0.12 mm spacing is ~2.9 px vs ~7.2 px for the 0.3 mm default
    j_fine = str(tmp_path / 'fine.jsonl')
    sh_def = Sheet(240, 240, px_per_mm=24.0, seed=2)
    tone(sh_def, np.ones((240, 240), bool), level=0.15, kind='stipple', seed=5)

    sh_fine = Sheet(240, 240, px_per_mm=24.0, seed=2, journal=j_fine)
    tone(sh_fine, np.ones((240, 240), bool), level=0.15, kind='stipple', stipple_mm=0.12, seed=5)
    sh_fine.close()

    _, n_def = nd.label(sh_def.ink[20:220, 20:220] > 0.5)
    _, n_fine = nd.label(sh_fine.ink[20:220, 20:220] > 0.5)
    assert n_fine > 3 * n_def
    assert np.abs(replay(j_fine).ink - sh_fine.ink).max() < 1e-5

    # Frame.lay forwards grain_mm=0.12 cleanly to stipple_mm
    sh_fr = Sheet(240, 240, px_per_mm=24.0, seed=2)
    fr = Frame((240, 240), (240, 240), (0, 0), 1.0)
    fr.lay(sh_fr, np.ones((240, 240), bool), 0.15, kind='stipple', grain_mm=0.12)
    _, n_fr = nd.label(sh_fr.ink[20:220, 20:220] > 0.5)
    assert n_fr > 3 * n_def

    # Legacy journal without stipple_mm (only grain_mm=0.12) still replays at 0.3 mm
    j_leg = tmp_path / 'legacy.jsonl'
    (tmp_path / 'legacy.jsonl.d').mkdir()
    for f in (tmp_path / 'fine.jsonl.d').iterdir():
        (tmp_path / 'legacy.jsonl.d' / f.name).write_bytes(f.read_bytes())
    lines = []
    with open(j_fine, encoding='utf-8') as fh:
        for ln in fh:
            rec = json.loads(ln)
            rec.pop('stipple_mm', None)
            lines.append(json.dumps(rec))
    j_leg.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    assert np.abs(replay(str(j_leg)).ink - sh_def.ink).max() < 1e-5


def test_tone_gradient_region_matches_full_sheet():
    import sys
    mt = sys.modules['manga.tone']
    sh = Sheet(300, 200, px_per_mm=8.0, seed=1)
    grad = (0.1, 0.8, (40, 20), (260, 180))
    full = mt._level_array(sh, grad)
    sub = mt._level_array(sh, grad, region=(50, 140, 80, 210))
    assert np.array_equal(sub, full[50:140, 80:210])
