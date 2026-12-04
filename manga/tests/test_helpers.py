"""Checks for the drawing helpers: Frame, nature, water, prep.ink_contour, tools."""
import numpy as np
import pytest
from scipy import ndimage as nd

from manga import Sheet, Frame, nature, water, prep, tools


def test_frame_maps_points_and_rasters():
    fr = Frame.fit((400, 300), (200, 150), box=(0, 0, 400, 300))
    assert fr.P(10, 20) == (20.0, 40.0)
    m = np.zeros((150, 200), bool); m[50:100, 50:100] = True
    big = fr.upm(m)
    assert big.shape == (300, 400)
    assert big[150, 150] and not big[50, 50]
    assert big.sum() == pytest.approx(4 * m.sum(), rel=0.05)


def test_frame_lay_tones_only_the_mask():
    fr = Frame((400, 300), (200, 150), (0, 0), 2.0)
    sh = Sheet(400, 300, px_per_mm=8)
    m = np.zeros((150, 200), bool); m[20:130, 20:180] = True
    fr.lay(sh, m, 0.4)
    inside = fr.upm(nd.binary_erosion(m, iterations=3))
    assert sh.ink[inside].mean() == pytest.approx(0.4, abs=0.07)
    assert sh.ink[~fr.upm(nd.binary_dilation(m, iterations=2))].max() == 0


def test_frame_poly_and_line_draw():
    fr = Frame((400, 300), (200, 150), (0, 0), 2.0)
    sh = Sheet(400, 300, px_per_mm=8)
    sh.fill(fr.poly([(50, 50), (150, 50), (150, 100), (50, 100)], smooth=0))
    assert sh.ink[150, 200] == 1 and sh.ink[20, 20] == 0
    fr.line(sh, [(10, 130), (100, 125), (190, 130)], pen='g_pen', pressure=0.6, mode='white')
    assert sh.ink[255, 200] == 0 or sh.ink[250:262, 200].min() < 0.5


def test_edge_grass_grows_on_edges_and_more_in_front():
    sh = Sheet(600, 600, px_per_mm=8)
    bank = np.zeros((600, 600), bool); bank[:, 250:350] = True
    n = nature.edge_grass(sh, bank, lambda y: y / 600, rng=np.random.default_rng(1))
    assert n > 50
    top, bottom = sh.ink[:200].sum(), sh.ink[400:].sum()
    assert bottom > 1.5 * top, 'nearer grass should be heavier'
    assert sh.ink[:, 290:310].sum() < 0.2 * sh.ink.sum(), 'blades grow from the edges, not the middle'


def test_depth_below_zero_skips():
    sh = Sheet(300, 300, px_per_mm=8)
    bank = np.zeros((300, 300), bool); bank[:, 100:200] = True
    nature.edge_grass(sh, bank, lambda y: (y - 150) / 150, rng=np.random.default_rng(2))
    nature.tufts(sh, bank, lambda y: (y - 150) / 150, rng=np.random.default_rng(3), prob=(0.01, 0.02))
    assert sh.ink[:120].sum() == 0


def test_seedlings_draw_one_plant_per_blob():
    sh = Sheet(400, 300, px_per_mm=8)
    blobs = np.zeros((300, 400), bool)
    for x in (80, 200, 320):
        blobs[150:180, x - 4:x + 4] = True
    n = nature.seedlings(sh, blobs, lambda y: 1.0)
    assert 9 <= n <= 3 * 8
    for x in (80, 200, 320):
        assert sh.ink[140:185, x - 15:x + 15].sum() > 20
    assert sh.ink[:, 120:160].sum() == 0


def test_fill_under_removes_halos():
    L = np.full((100, 100), 0.9, np.float32)
    obj = np.zeros((100, 100), bool); obj[40:60, 45:55] = True
    L[obj] = 0.1
    Lw, grown = water.fill_under(L, np.ones_like(obj), obj)
    assert Lw[obj].min() > 0.85
    assert grown.sum() > obj.sum()


def test_calm_level_ignores_vertical_streaks():
    L = np.full((100, 200), 0.7, np.float32)
    L[:, ::10] = 0.2                              # rows of dark seedlings
    lv = water.calm_level(L)
    assert lv.std() < 0.02


def test_mirror_flips_and_squashes():
    src = np.zeros((200, 50), bool); src[40:100, 20:30] = True       # a post, base at row 100
    out = water.mirror(src, src_line=100, dst_line=110, squash=0.5, rows=(100, 200))
    ys = np.nonzero(out[:, 25])[0]
    assert ys.min() >= 109 and ys.max() <= 141, 'a 60 px post reflects as about 30 px below the line'


def test_ripples_stay_on_the_mask():
    sh = Sheet(300, 200, px_per_mm=8)
    sh.fill(np.ones((200, 300), bool))
    m = np.zeros((200, 300), bool); m[50:150, 100:200] = True
    n = water.ripples(sh, m, rows=(50, 150), rng=np.random.default_rng(4))
    assert n > 5
    assert sh.ink[:, :90].min() == 1 and sh.ink[m].min() < 0.5


def test_ink_contour_selects_and_splits():
    yy, xx = np.mgrid[:300, :300]
    f = (np.hypot(xx - 150, yy - 150) < 100).astype(np.float32)
    sh = Sheet(300, 300, px_per_mm=8)
    n = prep.ink_contour(sh, nd.gaussian_filter(f, 1), keep=lambda Q: Q[:, 1] < 150, piece=20)
    assert n >= 2
    assert sh.ink[:140].sum() > 0 and sh.ink[160:].sum() == 0


def test_tools_gridcrop_fragment_compare(tmp_path):
    from PIL import Image
    im = Image.new('RGB', (200, 100), 'white')
    g = tools.gridcrop(im, (0, 0, 100, 50), step=10, scale=3)
    assert g.size == (300, 150)
    c = tools.fragment(lambda sh: sh.fill(np.ones((100, 200), bool)), (200, 100), (10, 10, 60, 40), zoom=2)
    assert c.size == (100, 60) and np.asarray(c.convert('L')).mean() < 50
    cmp_ = tools.compare(c, im, (0, 0, 100, 60), (0, 0, 100, 60), height=60)
    assert cmp_.size[1] == 60


def test_tools_pin_crops_round_the_comment(tmp_path):
    from PIL import Image
    page = Image.new('RGB', (1000, 2000), (255, 255, 255))
    c, box = tools.pin(page, 50, 25, size=200)
    assert box == (400, 400, 600, 600) and c.size == (200, 200)
    ref = Image.new('RGB', (500, 1000), (0, 0, 0))
    c2, _ = tools.pin(page, 50, 25, size=200, ref=ref, to_ref=lambda x, y: (x / 2, y / 2), height=100,
                      out=str(tmp_path / 'p.png'))
    assert c2.height == 100 and (tmp_path / 'p.png').exists()


def test_tools_cut_parts_finds_a_sawn_off_finger():
    m = np.zeros((100, 100), bool)
    m[40:90, 40:90] = True                       # palm
    m[60:66, 10:40] = True                       # thumb reaching left
    kept = m.copy(); kept[:, :30] = False        # a cut at x=30 takes the thumb's end
    parts = tools.cut_parts(m, kept, min_px=10)
    assert len(parts) == 1
    assert parts[0]['lost'] == 6 * 20 and parts[0]['bbox'] == (10, 60, 30, 66)
    assert tools.cut_parts(m, m) == []


def test_face_closed_eye_and_smile_ink_where_asked():
    from manga import face
    sh = Sheet(400, 300, px_per_mm=8)
    line = face.closed_eye(sh, (100, 100), (200, 110), to_page=lambda x, y: (x, y), sag=10)
    assert sh.ink[95:125, 100:200].sum() > 100
    assert sh.ink[:80].sum() < 1                 # nothing far above the eye
    assert line[len(line) // 2][1] > 105         # the lid bows downward
    face.closed_smile(sh, [(120, 200), (150, 212), (180, 202)], to_page=lambda x, y: (x, y))
    assert sh.ink[195:230, 110:190].sum() > 30


def _disc(shape, c, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (xx - c[0]) ** 2 + (yy - c[1]) ** 2 < r * r


def test_face_brow_is_solid_tapered_and_measurable():
    from manga import face
    sh = Sheet(400, 200, px_per_mm=8)
    pts = [(100, 100), (150, 90), (200, 88), (250, 95), (300, 110)]
    face.brow(sh, pts, [6, 12, 14, 10, 4])
    assert sh.ink[83:93, 195:205].mean() > 0.9             # solid in the middle
    assert sh.ink[:, 100:104].sum() < sh.ink[:, 198:202].sum() * 0.4   # pointed at the end
    got, wd = face.ribbon_of(sh.ink > 0.5, step=10)
    assert len(got) > 10 and 9 < wd.max() < 18              # the measured ribbon matches what was drawn
    assert abs(got[:, 0].min() - 100) < 12 and abs(got[:, 0].max() - 300) < 12


def test_face_iris_layers_pupil_and_lights():
    from manga import face
    sh = Sheet(300, 300, px_per_mm=8)
    m = _disc((300, 300), (150, 150), 60)
    yy = np.mgrid[:300, :300][0]
    lv = np.where(yy < 130, 0.86, 0.3).astype(np.float32) * m
    pupil = _disc((300, 300), (150, 150), 14)
    light = _disc((300, 300), (125, 120), 9)
    face.iris(sh, m, lv, pupil=pupil, lights=light, seed=1)
    assert sh.ink[100:115, 150:175].mean() > 0.95           # the layer under the lid is solid black
    assert 0.15 < sh.ink[175:195, 110:135].mean() < 0.6     # the lower layer is tone
    assert sh.ink[146:154, 146:154].mean() > 0.95           # pupil
    assert sh.ink[117:123, 122:128].mean() < 0.05           # the catch-light is paper, over everything
    assert sh.ink[:, :80].sum() < 1                         # nothing outside the eye


def test_face_eye_white_shadow_sits_under_the_lash():
    from manga import face
    sh = Sheet(200, 200, px_per_mm=8)
    white = np.zeros((200, 200), bool); white[80:140, 40:160] = True
    lash = np.zeros((200, 200), bool); lash[70:80, 40:160] = True
    s = face.eye_white(sh, white, lash, depth=6)
    assert s[80:86].any() and not s[90:].any()
    assert sh.ink[100:140].sum() < 1


def test_face_open_mouth_black_inside_toned_tongue_paper_teeth():
    from manga import face
    sh = Sheet(300, 300, px_per_mm=8)
    inside = np.zeros((300, 300), bool); inside[120:200, 80:220] = True
    tongue = _disc((300, 300), (150, 190), 30) & inside
    teeth = np.zeros((300, 300), bool); teeth[120:135, 100:200] = True
    face.open_mouth(sh, inside & ~tongue & ~teeth, tongue=tongue, teeth=teeth)
    assert sh.ink[145:155, 90:110].mean() > 0.95
    assert 0.1 < sh.ink[180:195, 140:160].mean() < 0.6
    assert sh.ink[124:131, 120:180].mean() < 0.05


def test_face_open_mouth_shaded_teeth_and_tongue_core():
    from manga import face
    sh = Sheet(300, 300, px_per_mm=8)
    inside = np.zeros((300, 300), bool); inside[120:200, 80:220] = True
    tongue = _disc((300, 300), (150, 190), 30) & inside
    core = _disc((300, 300), (150, 192), 16) & tongue
    teeth = np.zeros((300, 300), bool); teeth[120:135, 100:200] = True
    shade = teeth.copy(); shade[:, 125:] = False
    face.open_mouth(sh, inside & ~tongue & ~teeth, tongue=tongue, teeth=teeth, tongue_level=0.15, tongue_core=core,
                    core_level=0.45, teeth_shade=shade, shade_level=0.3)
    assert sh.ink[124:131, 104:122].mean() > 0.1          # the corner of the teeth is toned
    assert sh.ink[124:131, 140:190].mean() < 0.05         # the rest stays paper
    assert sh.ink[184:198, 142:158].mean() > sh.ink[168:176, 128:136].mean()   # core darker than rim


def test_face_blush_tone_fades_to_its_edge():
    from manga import face
    sh = Sheet(500, 240, px_per_mm=8)
    m = np.zeros((240, 500), bool); m[80:160, 60:440] = True
    face.blush_tone(sh, m, peak=0.3, soft_px=26)
    rows = [sh.ink[y:y + 10, 100:400].mean() for y in (82, 95, 115)]
    assert rows[0] < rows[1] < rows[2]                    # darker toward the middle
    assert abs(sh.ink[82:92, 100:400].mean() - sh.ink[148:158, 100:400].mean()) < 0.05
    assert sh.ink[:70].sum() < 1


def test_face_blush_gloom_and_sweat():
    from manga import face
    sh = Sheet(400, 300, px_per_mm=8)
    face.blush(sh, (100, 150), 50, 25, n=7, seed=1)
    box = sh.ink[115:185, 40:160]
    assert box.sum() > 50 and sh.ink[:, 200:].sum() < 1
    m = np.zeros((300, 400), bool); m[40:120, 220:380] = True
    before = sh.ink.copy()
    face.gloom(sh, m, seed=2)
    assert sh.ink[45:70, 230:370].mean() > sh.ink[95:118, 230:370].mean() > 0.02   # heavier at the top
    assert np.allclose(sh.ink[~m], before[~m])
    face.sweat(sh, (300, 220), 30)
    assert sh.ink[200:245, 285:315].sum() > 10               # an outline
    assert sh.ink[222:228, 302:308].mean() < 0.2             # paper inside


def test_tools_layers_before_after_strip_probe_keep(tmp_path, monkeypatch):
    from manga import tools
    from PIL import Image
    ref = np.zeros((40, 60, 3), np.uint8); ref[10:20, 10:30] = (255, 0, 0)
    drawn = np.full((60, 80, 3), 240, np.uint8); drawn[20:30, 20:40] = 0         # offset (10, 10)
    m = np.zeros((40, 60), bool); m[10:20, 10:30] = True
    c = tools.layers(Image.fromarray(ref), Image.fromarray(drawn), (5, 5, 35, 25), [(m, (0, 0, 255))],
                     offset=(10, 10), zoom=1)
    a = np.asarray(c)
    assert c.size == (90, 20)
    assert tuple(a[10, 15]) == (255, 0, 0) and a[10, 45].max() < 10 and tuple(a[10, 75]) == (0, 0, 255)
    old = Image.fromarray(np.full((50, 50, 3), 255, np.uint8)); new = Image.fromarray(np.zeros((50, 50, 3), np.uint8))
    ba = np.asarray(tools.before_after(old, new, [(0, 0, 20, 10), (10, 10, 30, 30)], width=40, gap=4))
    assert ba.shape == (20 + 4 + 40, 84, 3) and ba[5, 5].min() == 255 and ba[5, 60].max() == 0
    s = tools.strip(new, [(0, 0, 10, 10)] * 5, cols=4)
    assert s.size == (40, 20)
    P = {'red': m, 'none': np.zeros_like(m)}
    assert tools.probe(P, Image.fromarray(ref), [(15, 15), (50, 30)]) == [(15, 15, (255, 0, 0), ['red']),
                                                                          (50, 30, (0, 0, 0), [])]
    monkeypatch.delenv('DUMP', raising=False)
    assert tools.keep(a=m) is None
    p = tools.keep(str(tmp_path / 'd.npz'), a=m)
    assert np.load(p)['a'].sum() == m.sum()


def test_brow_stroke_is_one_thick_to_thin_stroke():
    from manga import face
    m = np.zeros((80, 200), bool)
    m[30:42, 20:70] = True                          # the thick wedge
    m[28:44, 66:72] = True                          # a steep fringe tip lying on its end
    cand = np.zeros_like(m)
    cand[35:37, 70:150] = True                      # the thin drawn tail that continues it
    pts, w, line = face.brow_stroke(m, cand, reach=120)
    assert pts[:, 0].max() > 140                    # it follows the tail: one stroke, not wedge + separate line
    k = int(np.argmax(w))
    assert np.all(np.diff(w[k:]) <= 1e-9)           # and only narrows after its widest point
    assert w.max() < 14 and w[-1] < 4               # the tip did not count as width
    assert line[36, 100] and not line[10, 100]


def test_iris_to_rim_fills_to_the_rim_and_stops_there():
    from manga import face
    yy, xx = np.mgrid[:100, :100]
    r = np.hypot(yy - 50, xx - 50)
    rim = (r > 20) & (r < 24)
    hull = (r < 17) | ((r < 30) & (yy > 70) & (np.abs(xx - 50) < 6))   # short of the rim, and a spill past it
    got = face.iris_to_rim(hull, rim)
    assert got is not None
    assert got[50, 50 + 18] and not got[50 + 27, 50]                   # out to the rim, nothing beyond
    assert face.iris_to_rim(hull, np.zeros_like(rim)) is None or face.iris_to_rim(hull, np.zeros_like(rim)).sum() < 1.6 * hull.sum()


def test_boxes_of_and_run_until(tmp_path):
    from manga import tools
    m = np.zeros((50, 100), bool)
    m[5:10, 5:15] = True; m[30:40, 60:70] = True; m[6:9, 50:60] = True
    bx = tools.boxes_of(m, pad=2)
    assert len(bx) == 3 and bx[0][0] < bx[1][0]
    s = tmp_path / 'draw.py'
    s.write_text("a = 1 + k\n# ---- ink\nraise SystemExit('drawn')\n")
    assert tools.run_until(str(s), '# ---- ink', k=2)['a'] == 3


def test_halo_clears_paper_round_a_figure():
    from manga import effects, tone
    sh = Sheet(200, 200, px_per_mm=8.0)
    tone(sh, np.ones((200, 200), bool), level=0.5, lpi=60)
    fig = np.zeros((200, 200), bool); fig[60:140, 60:140] = True
    ring = effects.halo(sh, fig, width_px=10)
    a = np.asarray(sh.image().convert("L"))
    assert ring[55, 100] and not ring[100, 100] and not ring[40, 100]
    if a is not None:
        assert a[55, 95:105].min() > 200 and a[30:50, 30:50].min() < 120


def test_snapped_screen_repeats_exactly_and_keeps_its_level():
    # 1-bit print: a fractional cell makes dots of drifting shape (a woven pattern on a laser printer)
    import importlib
    from scipy import ndimage as nd
    T = importlib.import_module('manga.tone')
    ppm = 600 / 25.4
    lpi, ang = T.snap_screen(60, 45, ppm)
    assert abs(lpi - 60) < 1.5 and ang == 45
    for lv in (0.1, 0.3, 0.5, 0.7):
        c = T.screen(lv, (400, 400), ppm, lpi=60, angle=45, snap=True)
        assert set(np.unique(c)) <= {0.0, 1.0}
        assert abs(c.mean() - lv) < 0.02
        assert nd.gaussian_filter(c, 12)[50:-50, 50:-50].std() < 1e-3


def test_replay_for_a_printer(tmp_path):
    import subprocess, sys, os
    from PIL import Image
    from manga import tone
    j = tmp_path / 'p.jsonl'
    sh = Sheet(240, 320, px_per_mm=8.0, journal=str(j))
    tone(sh, np.ones((320, 240), bool), level=0.4, lpi=60)
    sh.close()
    out = tmp_path / 'p.png'
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    subprocess.run([sys.executable, '-m', 'manga.replay', str(j), '--dpi', '300', '--fit', 'a4', '--bw',
                    '--out', str(out)], check=True, cwd=root, capture_output=True)
    im = Image.open(out)
    assert im.mode == '1' and round(im.info['dpi'][0]) == 300
    assert abs(im.width - round(30 / 25.4 * 300)) <= 1          # 30 mm wide page, fits A4, so no shrink
    assert abs((1 - np.asarray(im, np.float32)).mean() - 0.4) < 0.03


def test_pencil_layer_never_reaches_ink_or_print(tmp_path):
    from PIL import Image
    from manga import replay as rp
    j = tmp_path / 's.jsonl'
    sh = Sheet(200, 160, px_per_mm=8.0, journal=str(j))
    sh.pencil([(20, 20), (180, 140)], pressure=0.8)
    sh.stroke([(20, 140), (180, 20)], pen='g_pen', pressure=0.8)
    assert sh.sketch is not None and sh.sketch.max() > 0.2
    plain = np.asarray(sh.image().convert('L'))
    assert plain[40, 45] > 240                          # pencil only on that spot: not in the page image
    shown = np.asarray(sh.image(sketch=True))
    assert shown[40, 45, 2] > shown[40, 45, 0] + 30     # shown in blue on request
    assert np.array_equal(np.asarray(sh.image(bw=True, sketch=True)), np.asarray(sh.image(bw=True)))
    sh.erase([(10, 10), (60, 50)], width_mm=4)
    assert sh.sketch[40, 45] < 0.05
    sh.close()
    re = rp.replay(str(j))
    assert np.allclose(re.sketch, sh.sketch, atol=1e-5) and np.allclose(re.ink, sh.ink, atol=1e-5)


def test_head_construction_points():
    from manga import sketch
    sh = Sheet(600, 600, px_per_mm=8.0)
    front = sketch.head(sh, (300, 250), 100, draw=False)
    assert abs(front['eye_l'][1] - front['eye_r'][1]) < 1 and front['chin'][1] > front['mouth'][1] > front['eye_l'][1]
    assert abs(front['eye_size_l'][0] - front['eye_size_r'][0]) < 1e-6
    turned = sketch.head(sh, (300, 250), 100, turn=0.4, draw=True)
    assert turned['eye_size_r'][0] < turned['eye_size_l'][0]          # the far eye is the narrow one
    assert turned['chin'][0] > front['chin'][0]                         # the face swings toward the turn
    assert sh.sketch is not None and float(np.asarray(sh.image().convert('L')).min()) > 240


def test_head_side_planes_and_profile():
    from manga import sketch
    sh = Sheet(600, 600, px_per_mm=8.0)
    front = sketch.head(sh, (300, 250), 100, draw=False)
    assert front['side_l'] is None and front['side_r'] is None          # edge-on when facing us
    prof = sketch.head(sh, (300, 250), 100, turn=1.0, draw=False)
    assert prof['side_l'] is not None and prof['side_r'] is None        # the near side plane faces us
    assert prof['eye_vis_l'] and not prof['eye_vis_r']
    assert prof['ear_l'][0] < 300 + 5                                    # the ear sits behind the middle
    assert prof['nose'][0] > prof['chin'][0] > 300                      # nose and chin stand out in front
    # the profile eye is set back from the nose line and opens toward it: a wedge, its back corner furthest
    shape = np.array(prof['eye_shape_l'])
    assert prof['nose'][0] - shape[:, 0].max() > 15                    # well behind the nose line (r = 100)
    assert shape[:, 1].max() - shape[:, 1].min() > 1.5 * np.ptp(shape[:, 0][shape[:, 0] > shape[:, 0].max() - 3])
    # lids come back inner corner to outer, the upper above the lower, on the eye facing us
    up, lo = np.array(front['eye_upper_r']), np.array(front['eye_lower_r'])
    assert up[-1, 0] > up[0, 0] and up[len(up) // 2, 1] < front['eye_r'][1] < lo[len(lo) // 2, 1]
    # the far cheek on a turned head is a curve, not a ruler line: its middle stands out past the chord
    t3f = np.array(sketch.head(sh, (300, 250), 100, turn=0.3, draw=False)['jaw'])
    far = t3f[(t3f[:, 0] > 300) & (t3f[:, 1] > 260) & (t3f[:, 1] < 380)]
    a, b = far[np.argmin(far[:, 1])], far[np.argmax(far[:, 1])]
    d = b - a
    dev = [(d[0] * (p - a)[1] - d[1] * (p - a)[0]) / np.linalg.norm(d) for p in far]
    assert max(abs(v) for v in dev) > 5.0        # 4.5 with the bare contour: it swells and hollows, never ruled
    # the near jaw bows outward: on a turned head it stands well outside the straight line from corner to chin
    t3 = sketch.head(sh, (300, 250), 100, turn=0.3, draw=False)
    jaw = np.array(t3['jaw'])
    low = jaw[(jaw[:, 1] > t3['ear_l'][1] + 30) & (jaw[:, 0] < t3['chin'][0])]
    a, b = low[np.argmin(low[:, 1])], low[np.argmax(low[:, 1])]
    d = b - a
    bow = max((d[0] * (p - a)[1] - d[1] * (p - a)[0]) / np.linalg.norm(d) for p in low)
    assert bow > 13                                                      # it was 11 with the ruler-straight jaw
    # looking down bows the eye line downward in the middle (it wraps round the face)
    down = sketch.head(sh, (300, 250), 100, nod=0.6, draw=False)['lines']['eye']
    mid, ends = down[len(down) // 2][1], (down[0][1] + down[-1][1]) / 2
    assert mid > ends


def test_visible_runs_split_drop_stubs_and_never_bridge():
    from manga import geom
    vis = np.zeros((100, 200), bool)
    vis[:, 10:80] = True          # long run
    vis[:, 100:104] = True        # a stub
    vis[:, 130:190] = True        # second run, across a gap from the first
    runs = geom.visible_runs([(0, 50), (199, 50)], vis, step=2, min_len=10)
    assert len(runs) == 2
    for r in runs:
        xs = [p[0] for p in r]
        assert all(vis[50, int(round(x))] for x in xs)
    assert max(p[0] for p in runs[0]) < 100 and min(p[0] for p in runs[1]) > 120


def test_ink_visible_margin_keeps_ink_inside_the_shape():
    from manga import effects
    sh = Sheet(200, 120, px_per_mm=8.0)
    m = np.zeros((120, 200), bool); m[20:100, 40:160] = True
    effects.ink_visible(sh, [(0, 60), (199, 60)], m, margin=12, pen='maru', pressure=0.6)
    ink = sh.image(bw=True)
    a = np.asarray(ink.convert('L')) < 128
    cols = np.nonzero(a.any(axis=0))[0]
    assert cols.min() >= 50 and cols.max() <= 150


def test_owners_names_the_call_that_drew_a_point():
    from manga import tone
    sh = Sheet(200, 120, px_per_mm=8.0)
    m = np.zeros((120, 200), bool); m[10:50, 10:60] = True
    with tools.owners(sh, [(100, 80), (30, 30)], r=4) as log:
        sh.stroke([(80, 80), (120, 80)], pen='g_pen')
        sh.stroke([(150, 10), (190, 10)], pen='maru')     # far from both points
        tone(sh, m, level=0.3)
    kinds = [(k, kind) for k, kind, _, _ in log.hits]
    assert (0, 'stroke') in kinds and (1, 'tone/apply') in kinds
    assert len(log.hits) == 2
    assert all('test_helpers.py' in where for *_, where in log.hits)
    assert sh.stroke.__func__ is Sheet.stroke            # restored on exit

@pytest.mark.skipif(__import__('shutil').which('ffmpeg') is None, reason='needs ffmpeg')
def test_animate_a_journal(tmp_path):
    import subprocess
    from manga.animate import animate, pick
    j = tmp_path / 'p.jsonl'
    sh = Sheet(160, 120, px_per_mm=8.0, journal=str(j))
    for k in range(12):
        sh.stroke([(10, 10 + 8 * k), (150, 10 + 8 * k)], pen='maru')
    sh.close()
    out = tmp_path / 'd.mp4'
    animate(str(j), str(out), seconds=1, fps=10, width=80, hold=0.5, progress=False)
    n = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                        'stream=nb_read_frames', '-of', 'csv=p=0', str(out)], capture_output=True, text=True)
    assert int(n.stdout.strip()) == 15                          # 10 drawing frames + 5 held
    # pacing: one big change early, many small ones later; the big one must not take all the screen time
    smalls = [np.zeros((4, 4))] + [np.full((4, 4), 100.0 + k) for k in range(10)]
    frames = pick(np.arange(11.0), smalls, 11, even=0.5)
    assert frames == sorted(frames) and frames[0] == 0 and frames[-1] == 10
    assert len(set(frames)) > 6


def test_clump_edge_grows_a_bumpy_rim_only_where_kept():
    m = np.zeros((120, 160), bool); m[40:80, 40:120] = True
    out = nature.clump_edge(m, np.random.default_rng(0), keep=lambda Q: Q[:, 1] < 50)
    assert out[m].all()                                  # never eats into the shape
    grown = out & ~m
    assert grown.any()
    assert grown[:40].sum() > 5 * grown[80:].sum()        # bumps along the kept (top) edge only


def test_moss_marks_cluster_toward_the_edge_and_scallops_draw():
    sh = Sheet(200, 120, px_per_mm=8)
    m = np.zeros((120, 200), bool); m[20:100, 20:180] = True
    shade = np.zeros_like(m); shade[:, 150:] = True
    n = nature.moss(sh, m & ~shade, edge=shade, rng=np.random.default_rng(1), falloff=20)
    assert n > 0
    k = nature.scallops(Sheet(200, 120, px_per_mm=8), m, rng=np.random.default_rng(2))
    assert k > 10


def _scene(sh):
    from manga.tone import tone
    sh.stroke([(20, 20), (180, 80), (60, 140)], pen='g_pen', pressure=0.8)
    sh.fill([(120, 20), (190, 20), (190, 70)])
    tone(sh, [(10, 90), (110, 90), (110, 150), (10, 150)], level=0.4, lpi=40)
    tone(sh, np.pad(np.ones((40, 60), bool), ((100, 20), (120, 20))), level=0.3, kind='noise')


def test_only_window_draws_exactly_what_the_full_sheet_has_there():
    full = Sheet(200, 160, px_per_mm=8, seed=3)
    _scene(full)
    box = (50, 40, 150, 130)
    part = tools.fragment(_scene, (200, 160), box, seed=3)
    a = np.asarray(full.image().crop(box), float)
    b = np.asarray(part, float)
    assert np.abs(a - b).max() < 2
    win = Sheet(200, 160, px_per_mm=8, seed=3).only(box)
    _scene(win)
    outside = np.ones((160, 200), bool); outside[40:130, 50:150] = False
    assert win.ink[outside].max() == 0, 'nothing is drawn outside the window'


def test_frame_inverse_and_review_sheets(tmp_path):
    from PIL import Image
    fr = Frame((400, 300), (200, 150), (10, 20), 1.5)
    x, y = fr.P(30, 40)
    assert fr.to_ref(x, y) == pytest.approx((30, 40))
    assert fr.page_box((0, 0, 100, 50)) == (10, 20, 160, 95)
    page = Image.new('RGB', (400, 300), 'white'); ref = Image.new('RGB', (200, 150), 'green')
    t = tools.trio(page, page, ref, fr, (20, 20, 120, 100), height=100)
    assert t.height == 100 and t.width > 3 * 100
    ts = tools.tiles(page, ref, fr, cols=3, rows=2, out=str(tmp_path / 't{r}{c}.png'), height=80)
    assert len(ts) == 6 and (tmp_path / 't12.png').exists()


def test_quick_and_build_run_a_drawing_script(tmp_path):
    import subprocess, sys, os
    script = tmp_path / 'tiny.py'
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    script.write_text(f'''import sys
sys.path.insert(0, {root!r})
from manga import Sheet, Frame
W, H, PPM = 200, 160, 8.0
FR = Frame((W, H), (100, 80), (0, 0), 2.0)
def draw(sh):
    sh.stroke([(20, 20), (180, 140)], pen='g_pen', pressure=0.8)
if __name__ == '__main__':
    sh = Sheet(W, H, px_per_mm=PPM, journal=sys.argv[1] if len(sys.argv) > 1 else None, seed=7)
    draw(sh)
    sh.close()
    sh.png('panel.png')
''')
    q = tools.quick(str(script), ref_box=(0, 0, 50, 40))
    assert q.size == (100, 80) and np.asarray(q.convert('L')).min() < 100
    from manga import build
    out = build.build(str(script), scale=2)
    assert os.path.exists(out) and (tmp_path / 'page.jsonl').exists() and (tmp_path / 'page.jsonl.d').is_dir()
    assert not (tmp_path / 'page.jsonl.new').exists()


def test_canopy_lays_clumps_arcs_and_leaves_only_inside_the_mask():
    from scipy import ndimage as nd
    rng = np.random.default_rng(1)
    lum = nd.gaussian_filter(rng.random((200, 300)), 8); lum = (lum - lum.min()) / (lum.max() - lum.min())
    mask = np.zeros((200, 300), bool); mask[:, :200] = True
    sh = Sheet(300, 200, px_per_mm=8)
    r = nature.canopy(sh, lum, mask, depth=lambda y: 1 + 0 * y)
    assert r['clumps'] > 3 and r['arcs'] > 20
    assert sh.ink[:, 230:].max() == 0                      # nothing outside the mask
    assert set(np.unique(r['classes'][:, 200:])) == {0}


def test_rock_shades_in_planes_darker_away_from_the_light():
    sh = Sheet(400, 300, px_per_mm=8)
    m = nature.poly_mask([(60, 250), (80, 150), (160, 80), (260, 90), (330, 170), (340, 250)], (300, 400))
    r = nature.rock(sh, m, rng=np.random.default_rng(3), light=(-0.6, -0.8))
    assert r['border_lines'] > 5
    ink = np.asarray(sh.ink)
    assert ink[120:170, 120:170].mean() < ink[210:245, 230:320].mean()   # upper left is lit, lower right in shade
    assert len(np.unique(r['planes'])) >= 3


def test_value_report_flags_black_and_paper_that_the_reference_does_not_have():
    from manga import checks
    ref = np.full((120, 160), 0.5, np.float32); ref[:, :30] = 0.0; ref[:, 130:] = 1.0
    ok = ref.copy()
    bad = ref.copy(); bad[40:90, 60:110] = 0.0; bad[:20, 40:80] = 1.0
    good = checks.value_report(ok, ref)
    assert not good['too_black_boxes'] and not good['too_white_boxes']
    r = checks.value_report(bad, ref)
    assert r['too_black_boxes'] and r['too_white_boxes']
    assert r['black_drawn'] > r['black_ref'] and any('black' in n.lower() for n in r['notes'])


def test_blend_check_finds_a_bare_cut_but_not_a_lined_one_or_a_blend(tmp_path):
    from manga import checks
    from manga.tone import tone

    def two_tones(kind):
        sh = Sheet(300, 200, px_per_mm=8, journal=str(tmp_path / f'{kind}.jsonl'))
        if kind == 'blend':
            ramp = np.clip((np.arange(300) - 90) / 120.0, 0, 1)[None, :] * np.ones((200, 1))
            tone(sh, np.ones((200, 300), bool), level=(0.3 + 0.5 * ramp).astype(np.float32), lpi=40)
        else:
            tone(sh, np.pad(np.ones((200, 150), bool), ((0, 0), (0, 150))), level=0.3, lpi=40)
            tone(sh, np.pad(np.ones((200, 150), bool), ((0, 0), (150, 0))), level=0.8, lpi=40)
        if kind == 'line':
            sh.stroke([(150, 0), (150, 100), (150, 200)], pen='g_pen', pressure=0.9, taper=(0, 0))
        img = np.asarray(sh.image().convert('L'), np.float32) / 255
        sh._journal.flush()
        return img, checks.line_mask(str(tmp_path / f'{kind}.jsonl'))
    n = {}
    for k in ('bare', 'line', 'blend'):
        img, lines = two_tones(k)
        n[k] = checks.blend_check(img, lines=lines)['length']
    assert n['bare'] > 60
    assert n['line'] < 0.2 * n['bare']
    assert n['blend'] < 0.5 * n['bare']


def test_hair_flow_follows_stripes():
    from manga import hair
    yy, xx = np.mgrid[:120, :120]
    lum = (0.5 + 0.4 * np.sin(xx / 3.0)).astype(np.float32)          # vertical stripes: strands run up-down
    m = np.ones((120, 120), bool)
    ang = hair.flow(lum, m)
    a = np.abs(np.cos(ang[30:90, 30:90]))                              # |cos| near 0 means vertical
    assert np.median(a) < 0.2


def test_hair_draw_tones_mask_and_scratches_slivers():
    from manga import hair
    sh = Sheet(200, 200, px_per_mm=8)
    lum = np.full((200, 200), 0.3, np.float32)
    yy, xx = np.mgrid[:200, :200]
    lum[(np.abs(xx - 100) < 3) & (np.abs(yy - 100) < 20)] = 0.95      # one bright streak: a highlight
    m = (xx - 100) ** 2 + (yy - 100) ** 2 < 80 ** 2
    r = hair.draw(sh, lum, m, rng=np.random.default_rng(0))
    assert r['strands'] > 5 and r['highlights'] >= 1
    inner = nd.binary_erosion(m, iterations=6)
    assert 0.3 < sh.ink[inner].mean() < 0.95                           # toned, not black, not paper
    assert sh.ink[~nd.binary_dilation(m, iterations=3)].max() == 0     # nothing outside the hair


def test_review_fixes_visible_runs_closed_loop_and_offpage():
    from manga import geom
    t = np.linspace(0, 2 * np.pi, 60)
    loop = np.c_[50 + 20 * np.cos(t), 50 + 20 * np.sin(t)]
    loop[-1] = loop[0]
    assert len(geom.visible_runs(loop, np.ones((100, 100), bool), step=2.0, min_len=5.0)) == 1
    line = [(-30.0, 10.0), (-5.0, 10.0)]
    assert geom.visible_runs(line, np.ones((100, 100), bool), step=2.0) == []


def test_review_fixes_pad_crop_and_frame_negative_origin():
    from manga import tools
    a = np.ones((10, 10), bool)
    c = tools._pad_crop(a, (-4, -4, 6, 6))
    assert c.shape == (10, 10) and c[:4].sum() == 0 and c[4:, 4:].all()
    parts = {'a': a}
    assert tools.classmap(parts, (-5, -5, 15, 15)).size == (20, 20)


def test_review_fixes_build_hash_sees_panel_script(tmp_path):
    from manga import build
    s = tmp_path / 'panel.py'
    s.write_text('x = 1\n')
    k1 = build.inputs_hash(str(s))
    s.write_text('x = 2\n')
    assert build.inputs_hash(str(s)) != k1
