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
