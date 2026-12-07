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


def test_value_report_zone_paper_override_silences_night_bg_noise():
    # Night sky sits at 0.90 (above default paper=0.85) so default warns about missing bare paper,
    # even though the real highlight sits in the foreground at 0.95.
    ref = np.full((120, 160), 0.50, np.float32)
    ref[:60, :] = 0.90
    ref[75:105, 95:135] = 0.96
    drawn = np.full_like(ref, 0.50)
    drawn[:60, :] = 0.85                                               # intentional soft tone, not paper
    drawn[75:105, 95:135] = 0.99                                       # real highlight matches ref

    base = checks.value_report(drawn, ref, sigma=1.0)
    assert any('Paper share' in n or 'bare paper' in n or 'highlights' in n for n in base['notes'])

    zones = [{'name': 'night sky', 'box': (0, 0, 160, 60), 'paper': 0.94, 'note': 'PAPER_BG=0.94'}]
    zoned = checks.value_report(drawn, ref, sigma=1.0, zones=zones)
    assert not any('Paper share' in n for n in zoned['notes'])
    assert not zoned['too_white_boxes']
    assert zoned['zone_notes'] == ['night sky: paper=0.94, PAPER_BG=0.94']

    # paper=1.0 forbids bare paper without the -0.08 slack (0.94 in ref still fails if drawn is bare paper)
    drawn_white = drawn.copy()
    drawn_white[10:45, 20:80] = 1.0
    strict = checks.value_report(drawn_white, ref, sigma=1.0, min_area=50,
                                 zones=[{'box': (0, 0, 160, 60), 'paper': 1.0}])
    assert strict['too_white_boxes']


def test_value_report_zone_black_and_ignore_overrides():
    import pytest
    from manga import Frame

    ref = np.full((120, 120), 0.50, np.float32)
    ref[10:50, 10:50] = 0.03                                           # near-black ref (inside default black=0.08)
    ref[70:110, 70:110] = 0.50
    drawn = ref.copy()
    drawn[10:50, 10:50] = 0.0                                          # solid black drawn where stipple was expected
    drawn[70:110, 70:110] = 0.0                                        # stray solid black in midtone

    # black=0.0 forbids solid black even where ref is 0.03 (no +0.06 slack)
    no_blk = checks.value_report(drawn, ref, sigma=1.0, min_area=50,
                                 zones=[{'name': 'stipple', 'box': (0, 0, 60, 60), 'black': 0.0},
                                        {'box': (60, 60, 120, 120), 'ignore_paper': True}])
    assert no_blk['too_black'][20:40, 20:40].all()
    assert no_blk['too_black'][80:100, 80:100].all()

    # ignore_black suppresses black warnings on the stray block while ignore_paper suppresses only white
    drawn[70:110, 10:50] = 1.0                                         # bare paper on midtone
    partial = checks.value_report(
        drawn, ref, sigma=1.0, min_area=50,
        zones=[{'mask': [(60, 60), (120, 60), (120, 120), (60, 120)], 'ignore_black': True},
               {'box': (0, 60, 60, 120), 'ignore_paper': True},
               {'box': (0, 0, 60, 60), 'ignore': True}],
    )
    assert not partial['too_black_boxes']
    assert not partial['too_white_boxes']
    assert abs(partial['ignored_share'] - 0.25) < 0.02

    # Page-sized ignore mask cropped by Frame + painter's order on zone_maps
    fr = Frame((120, 120), (120, 120), (20, 10), 1.0)
    page_drawn = np.ones((150, 160), np.float32) * 0.5
    page_drawn[10:130, 20:140] = drawn
    page_mask = np.zeros((150, 160), bool)
    page_mask[10:70, 20:140] = True                                    # top half of ref
    page_mask[70:130, 80:140] = True                                   # bottom-right quadrant of ref
    masked = checks.value_report(page_drawn, ref, frame=fr, sigma=1.0, min_area=50, ignore=page_mask,
                                 zones=[{'box': (0, 60, 60, 120), 'ignore_paper': True}])
    assert not masked['too_black_boxes'] and not masked['too_white_boxes']

    bmap, pmap, _, _, _, _ = checks.zone_maps(
        (40, 40),
        zones=[{'paper': 0.95}, {'box': (10, 10, 20, 20), 'paper': 0.70, 'black': 0.02}],
    )
    assert np.allclose(pmap[0, 0], 0.95) and np.allclose(pmap[15, 15], 0.70)
    assert np.allclose(bmap[15, 15], 0.02)

    all_ign = checks.value_report(drawn, ref, sigma=1.0, ignore=np.ones_like(ref, bool))
    assert all_ign['ignored_share'] == 1.0
    assert all_ign['black_ref'] == 0.0 and all_ign['paper_drawn'] == 0.0
    assert all_ign['range_ref'] == (0.0, 0.0) and all_ign['range_drawn'] == (0.0, 0.0)

    with pytest.raises(ValueError):
        checks.zone_maps((20, 20), zones=[{'bogus_key': 1}])


def test_value_grid_respects_ignore_mask():
    ref = np.full((120, 160), 0.5, np.float32)
    drawn = ref.copy()
    drawn[60:, 80:] = 0.95                                             # bottom-right cell much lighter
    g_raw = checks.value_grid(drawn, ref, cols=2, rows=2, sigma=0.5)
    assert g_raw['value'][1, 1] > 0.3 and any('lighter' in n for n in g_raw['notes'])

    ign = np.zeros_like(ref, bool)
    ign[60:, 80:] = True
    g_ign = checks.value_grid(drawn, ref, cols=2, rows=2, sigma=0.5, ignore=ign)
    assert g_ign['value'][1, 1] == 0.0 and abs(g_ign['value_gap']) < 0.01
    assert g_ign['notes'] == ['Value and local contrast match the reference cell by cell.']

    vr, _ = checks.report(drawn, ref, outline=False,
                          zones=[{'name': 'sfx', 'box': (80, 60, 160, 120), 'ignore': True}])
    assert abs(vr['ignored_share'] - 0.25) < 0.01
    assert vr['grid']['notes'] == ['Value and local contrast match the reference cell by cell.']
    assert vr['zone_notes'] == ['sfx: ignored']

    g_all = checks.value_grid(drawn, ref, cols=2, rows=2, sigma=0.5, ignore=np.ones_like(ref, bool))
    assert g_all['value_gap'] == 0.0 and g_all['contrast_ratio'] == 1.0

    # Non-uniform textured reference with an ignored bright patch still reports contrast_ratio ~ 1.0
    tex = np.tile([0.35, 0.65], 80)[None, :].repeat(120, axis=0).astype(np.float32)
    tex_drawn = tex.copy()
    tex_drawn[60:, 80:] = 1.0
    g_tex = checks.value_grid(tex_drawn, tex, cols=2, rows=2, sigma=0.5, ignore=ign)
    assert abs(g_tex['contrast_ratio'] - 1.0) < 0.02
    assert g_tex['notes'] == ['Value and local contrast match the reference cell by cell.']

