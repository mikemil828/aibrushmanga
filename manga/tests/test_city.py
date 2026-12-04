import numpy as np

from manga import Sheet, city


def test_ruled_lines_finds_square_and_vanishing_edges():
    g = np.full((200, 300), 0.8, np.float32)
    g[60:140, 40:120] = 0.1                     # a dark box: two horizontal and two vertical edges
    vp = (250.0, 20.0)
    yy, xx = np.mgrid[:200, :300]
    # a dark wedge whose upper edge runs to the vanishing point
    side = (yy - vp[1]) * (200 - vp[0]) - (xx - vp[0]) * (180 - vp[1])
    g[(side < 0) & (xx > 150) & (xx < 240) & (yy > 60)] = 0.1
    segs = city.ruled_lines(g, vp=vp, min_len=30)
    ang = [np.degrees(np.arctan2(s[3] - s[1], s[2] - s[0])) % 180 for s in segs]
    assert any(a < 6 or a > 174 for a in ang)                    # horizontal
    assert any(84 < a < 96 for a in ang)                         # vertical
    to_vp = []
    for s in segs:
        d = np.array([s[2] - s[0], s[3] - s[1]]); v = np.array([vp[0] - s[0], vp[1] - s[1]])
        c = abs(d @ v) / (np.hypot(*d) * np.hypot(*v) + 1e-9)
        to_vp.append(c > 0.999 and s[0] > 150)
    assert any(to_vp)


def test_ruled_lines_dedupes_tilted_copies():
    g = np.full((100, 200), 0.8, np.float32)
    g[50:, :] = 0.1
    segs = city.ruled_lines(g, families=('h',), min_len=20)
    assert len(segs) == 1


def test_ruled_lines_line_mode_finds_thin_seams_not_steps():
    g = np.full((120, 200), 0.6, np.float32)
    g[40, 20:180] = 0.2                         # a thin dark seam across a face
    g[90:, :] = 0.2                             # and a step (a face against a darker face)
    segs = city.ruled_lines(g, families=('h',), min_len=40, mode='line', contrast=0.05)
    ys = [0.5 * (s[1] + s[3]) for s in segs]
    assert any(abs(y - 40) < 2 for y in ys)
    assert not any(85 < y < 95 for y in ys)     # the step's own edge is not a line
    dark = city.ruled_lines(g, families=('h',), min_len=40, mode='dark', contrast=0.05)
    assert any(abs(0.5 * (s[1] + s[3]) - 40) < 2 for s in dark)
    edges = city.ruled_lines(g, families=('h',), min_len=40)
    assert any(85 < 0.5 * (s[1] + s[3]) < 95 for s in edges)


def test_glow_and_stars():
    m = np.zeros((50, 50), bool); m[25, 25] = True
    gl = city.glow(m, 10)
    assert gl[25, 25] == 1 and gl[25, 40] == 0 and 0 < gl[25, 30] < 1
    g = np.full((60, 60), 0.2, np.float32); g[20, 30] = 0.9
    st = city.stars(g, np.ones_like(g, bool))
    assert st and st[0][:2] == (30.0, 20.0)


def test_rain_white_over_dark_ink_over_light():
    sh = Sheet(200, 200, px_per_mm=8)
    lv = np.zeros((200, 200), np.float32); lv[:, :100] = 0.9
    sh.fill(np.pad(np.ones((200, 100), bool), ((0, 0), (0, 100))))
    w, i = city.rain(sh, (0, 0, 200, 200), level=lv, rng=np.random.default_rng(1), count=200)
    assert w > 50 and i > 50


def test_lines_filled_takes_frames_out_of_the_tone():
    g = np.full((120, 160), 0.6, np.float32)
    g[60:62, 10:150] = 0.05                     # a frame line across a face
    filled, lines = city.lines_filled(g)
    assert lines[60, 80] and not lines[20, 80]
    assert abs(filled[60, 80] - 0.6) < 0.05     # the tone no longer carries the line


def test_frames_trims_and_drops_rain_on_walls():
    g = np.full((200, 300), 0.45, np.float32)   # a wall
    g[40:120, 40:160] = 0.9                     # a lit window
    g[40:120, 99:101] = 0.1                     # its mullion
    g[130:180, 220:222] = 0.15                  # a short rain streak on the wall
    g[40:42, 40:160] = 0.1; g[118:120, 40:160] = 0.1     # frame top and bottom
    segs = city.frames(g, np.ones_like(g, bool))
    xs = [0.5 * (s[0] + s[2]) for s in segs if abs(s[2] - s[0]) < 3]
    assert any(abs(x - 100) < 3 for x in xs)                 # the mullion is kept
    assert not any(abs(x - 221) < 4 for x in xs)             # the streak is not
    for s in segs:
        if abs(s[2] - s[0]) < 3 and abs(0.5 * (s[0] + s[2]) - 100) < 3:
            assert min(s[1], s[3]) > 38 and max(s[1], s[3]) < 122   # it stops inside the frame


def test_reflect_mirrors_squashes_and_streaks():
    m = np.zeros((100, 60), bool)
    m[20:50, 20:40] = True
    r = city.reflect(m, 50, squash=0.5, gap=2, streak=0.3, seed=1)
    ys, xs = np.nonzero(r)
    assert ys.min() >= 52 and ys.max() <= 52 + 15
    assert 0.4 < r[52:67, 20:40].mean() < 0.95               # broken into streaks


def test_glyphs_finds_white_strokes_and_grey_outlines():
    g = np.full((80, 80), 0.85, np.float32)                  # a pale sign face
    g[30:50, 36:44] = 1.0                                     # a white stroke
    g[28:30, 34:46] = g[50:52, 34:46] = 0.6; g[28:52, 34:36] = g[28:52, 44:46] = 0.6   # its grey outline
    sign = np.zeros_like(g, bool); sign[10:70, 10:70] = True
    st, ink, lvl = city.glyphs(g, sign)
    assert st[40, 40] and not st[20, 20]
    assert ink[40, 34:36].any() and not ink[20, 20]
    assert abs(lvl - 0.28) < 1e-6                             # the face floor: pale face still toned
