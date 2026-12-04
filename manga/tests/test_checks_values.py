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
