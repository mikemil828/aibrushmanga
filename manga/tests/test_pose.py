"""Checks for pose -> construction: head angles read back from points, finger bends, hand construction and ink.
None of these need mediapipe (detection itself is checked by eye: manga/examples/pose_construction)."""
import json
import os

import numpy as np
import pytest

from manga import Sheet, sketch, pose, hand

OPEN = np.array(json.load(open('manga/examples/pose_construction/poses.json'))['open_palm']['points'], float)


def _pts(h):
    return {k: h[k] for k in ('eye_l', 'eye_r', 'nose', 'chin')}


@pytest.mark.parametrize('turn,nod,tilt', [(0, 0, 0), (-0.5, 0.3, 0), (0.7, -0.6, 8), (0.3, 0.8, -12),
                                           (0, -1.5, 0), (0, 1.6, 5), (-0.3, -1.8, 0)])
def test_head_params_reads_the_engine_head_back(turn, nod, tilt):
    h = sketch.head(None, (500, 400), 120, turn=turn, nod=nod, tilt=tilt, draw=False)
    p = pose.head_params(**_pts(h))
    assert p['turn'] == pytest.approx(turn, abs=0.03)
    assert p['nod'] == pytest.approx(nod, abs=0.05)
    assert p['tilt'] == pytest.approx(tilt, abs=3)
    assert p['r'] == pytest.approx(120, rel=0.05)
    assert np.hypot(p['c'][0] - 500, p['c'][1] - 400) < 10
    assert p['fit'] < 0.05


def test_head_params_level_removes_an_artists_nose_height():
    level = dict(eye_l=(270, 222), eye_r=(410, 222), nose=(340, 282), chin=(338, 358))
    raw = pose.head_params(**level)
    assert raw['nod'] > 0.2                       # the engine reads her higher nose as a look down
    assert pose.head_params(**level, level=raw['ratio'])['nod'] == pytest.approx(0, abs=0.03)


def test_curl_keeps_lengths_and_shortens_bent_fingers():
    P0, z0 = pose.curl(OPEN)
    assert np.allclose(P0, OPEN) and np.allclose(z0, 0)
    P, z = pose.curl(OPEN, curls={'index': (80, 90, 40)})
    # 3D bone lengths are kept
    X0 = np.column_stack([OPEN, np.zeros(21)])
    X = np.column_stack([P, -z])
    for a, b in pose.HAND_EDGES:
        assert np.linalg.norm(X[a] - X[b]) == pytest.approx(np.linalg.norm(X0[a] - X0[b]), rel=1e-6)
    # the bent finger comes toward the viewer (palm faces us) and looks shorter; the others do not move
    assert z[8] < -20
    assert np.hypot(*(P[8] - P[5])) < 0.6 * np.hypot(*(OPEN[8] - OPEN[5]))
    assert np.allclose(P[9:], OPEN[9:])
    _, zb = pose.curl(OPEN, curls={'index': 60}, palm='away')
    assert zb[8] > 20


def test_curled_thumb_folds_across_the_palm():
    P, _ = pose.curl(OPEN, curls={'thumb': (30, 50, 40)})
    # the thumb tip moves toward the little finger's side
    assert np.hypot(*(P[4] - OPEN[17])) < np.hypot(*(OPEN[4] - OPEN[17])) - 40


def test_hand_construction_orders_and_inks():
    sh = Sheet(700, 600)
    P, z = pose.curl(OPEN, curls={'middle': (85, 95, 50)})
    h = sketch.hand(sh, P, depth=z)
    names = [p['name'] for p in h['parts']]
    assert set(names) == {'palm', 'thumb', 'index', 'middle', 'ring', 'little'}
    assert names[0] == 'middle' and names[-1] == 'palm'      # the bent finger is nearest, the palm farthest
    n0 = sh.stats['strokes']
    assert n0 > 30                                           # the pencil construction
    sil = hand.ink(sh, h, seed=1)
    assert sh.stats['strokes'] - n0 > 8
    assert sil[int(OPEN[9][1]) + 40, int(OPEN[9][0])]        # palm inside the silhouette
    assert not sil[20, 20]
    assert sh.ink[~sil].max() > 0.3                          # outlines are inked


def test_flat_hand_puts_fingers_over_palm():
    h = sketch.hand(None, OPEN, draw=False)
    assert [p['name'] for p in h['parts']][0] == 'thumb' and h['parts'][-1]['name'] == 'palm'


def test_openpose_import_and_save_load(tmp_path):
    hand_kp = np.column_stack([OPEN, np.ones(21)])
    hand_kp[20, 2] = 0
    face = np.zeros((70, 3))
    face[:, 2] = 1
    face[36:42, :2] = (270, 222)
    face[42:48, :2] = (410, 222)
    face[30, :2] = (340, 282)
    face[8, :2] = (338, 358)
    J = {'canvas_width': 1920, 'canvas_height': 1088,
         'people': [{'hand_right_keypoints_2d': hand_kp.ravel().tolist(), 'face_keypoints_2d': face.ravel().tolist()}]}
    r = pose.from_openpose(json.dumps([J]))
    assert r['hand_l'] is None
    assert np.allclose(r['hand_r'][:20], OPEN[:20]) and np.isnan(r['hand_r'][20]).all()
    hp = pose.head_params(r['face'])
    assert hp['turn'] == pytest.approx(0, abs=0.02)
    pose.save(tmp_path / 'p.json', hand={'points': OPEN, 'side': 'Right'}, head=hp)
    back = pose.load(tmp_path / 'p.json')
    assert np.allclose(back['hand']['points'], OPEN) and back['head']['turn'] == pytest.approx(hp['turn'], abs=0.01)


def test_place_fits_size_and_mirrors():
    Q = pose.place(OPEN, (100, 100), 200, mirror=True)
    assert np.ptp(Q, 0).max() == pytest.approx(200)
    assert np.mean(Q, 0) == pytest.approx(np.array([100, 100]), abs=40)
    assert (Q[4, 0] - Q[20, 0]) * (OPEN[4, 0] - OPEN[20, 0]) < 0      # thumb swaps sides


def test_hand_library_loads_and_places():
    names = pose.hand_poses()
    assert len(names) == 24 and 'thumbs_up' in names and 'point_at_viewer' not in names
    for n in names:
        h = pose.hand_pose(n)
        assert h['points'].shape == (21, 2) and h['depth'].shape == (21,)
        assert np.allclose(h['points'][0], 0) and abs(np.hypot(*h['points'][9]) - 100) < 1
    h = pose.hand_pose('wave', centre=(500, 400), size=300)
    lo, hi = h['points'].min(0), h['points'].max(0)
    assert abs((hi - lo).max() - 300) < 1e-6 and np.allclose((lo + hi) / 2, (500, 400))
    m = pose.hand_pose('wave', centre=(500, 400), size=300, mirror=True)
    assert np.allclose(m['points'][:, 0] - 500, -(h['points'][:, 0] - 500))
    with pytest.raises(KeyError):
        pose.hand_pose('jazz_hands')


def test_library_hand_builds_and_inks():
    sh = Sheet(500, 500)
    h = pose.hand_pose('fist_knuckles', centre=(250, 250), size=300)
    b = sketch.hand(sh, h['points'], depth=h['depth'], width=0.9, seed=1)
    sil = hand.ink(sh, b, seed=1)
    assert sil.sum() > 0.1 * 300 * 300


def test_head_library_loads_and_mirrors():
    names = pose.head_poses()
    assert len(names) == 21 and names[0] == 'front' and 'profile' in names and 'back' not in names
    for n in names:
        h = pose.head_pose(n)
        assert set(h['head']) == {'turn', 'nod', 'tilt'}
        assert -0.11 <= h['head']['turn'] <= 1 and -2 <= h['head']['nod'] <= 2
        mid = (h['points']['eye_l'] + h['points']['eye_r']) / 2
        assert np.allclose(mid, 0, atol=0.2) and abs(np.linalg.norm(h['points']['chin']) - 100) < 0.5
    m = pose.head_pose('turn_tilt', mirror=True)
    h = pose.head_pose('turn_tilt')
    assert m['head']['turn'] == -h['head']['turn'] and m['head']['tilt'] == -h['head']['tilt']
    assert np.allclose(m['points']['eye_l'], h['points']['eye_r'] * [-1, 1])
    with pytest.raises(KeyError):
        pose.head_pose('upside_down')


@pytest.mark.parametrize('name', ['turn_slight', 'three_quarter', 'down', 'three_quarter_down', 'tilt', 'turn_tilt'])
def test_head_library_points_read_back_as_its_angles(name):
    # the stored points are the photo's own: reading them again gives the stored angle (one reader; the stored
    # value is the mean of two, so a little slack)
    h = pose.head_pose(name)
    lv = json.load(open(os.path.join(pose.LIBRARY, 'heads.json')))['_levels']
    p = pose.head_params(level=lv['dw'], **h['points'])
    assert abs(p['turn'] - h['turn']) < 0.06 and abs(p['nod'] - h['nod']) < 0.15 and abs(p['tilt'] - h['tilt']) < 3


def test_library_head_builds():
    sh = Sheet(400, 400)
    for n in pose.head_poses():
        b = sketch.head(sh, (200, 180), 70, draw=False, **pose.head_pose(n)['head'])
        assert b['chin'][1] > 180


@pytest.mark.parametrize('turn', [0, 0.45, 0.85])
@pytest.mark.parametrize('nod', [-2, -1.5, 1.5, 2])
def test_steep_nod_outline_has_no_spikes(turn, nod):
    # past 30 degrees the jaw runs across the page; its outline must stay a smooth line (no hooks, no spikes)
    h = sketch.head(None, (0, 0), 1.0, turn=turn, nod=nod, draw=False)
    J = np.array(h['jaw'])
    seg = np.diff(J, axis=0)
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    ok = np.linalg.norm(seg, axis=1) > 0.01
    turns = np.abs((np.diff(ang[ok]) + np.pi) % (2 * np.pi) - np.pi)
    assert (turns > np.deg2rad(150)).sum() == 0


# ---- body pose library ----

def test_body_library_poses():
    names = pose.body_poses()
    assert len(names) == 52 and 'run_side' in names and 'stand_back' in names
    for n in names:
        b = pose.body_pose(n)
        assert {'neck', 'chest', 'pelvis', 'l_hand', 'r_foot'} <= set(b['joints'])
        assert np.allclose(b['joints']['pelvis'], 0, atol=1e-6)
        assert set(b['depth']) == set(b['points'])
        assert 8 < b['head_r'] < 30
        assert b['head'] is None or {'turn', 'nod', 'tilt'} == set(b['head'])
    assert pose.body_pose('stand_back')['head'] is None
    with pytest.raises(KeyError):
        pose.body_pose('cartwheel')


def test_body_pose_units_and_placement():
    b = pose.body_pose('stand_front')
    t = np.linalg.norm(b['joints']['neck'] - b['joints']['pelvis'])
    assert t == pytest.approx(100, abs=6)      # 100 is the true torso; the front view leans a little
    p = pose.body_pose('stand_front', at=(300, 500), torso=150)
    assert np.allclose(p['joints']['pelvis'], (300, 500))
    assert np.linalg.norm(p['joints']['neck'] - p['joints']['pelvis']) == pytest.approx(1.5 * t)
    assert p['head_r'] == pytest.approx(b['head_r'] * 1.5)
    # standing: the head is above the neck, the feet below the knees
    assert p['head_c'][1] < p['joints']['neck'][1] < p['joints']['pelvis'][1] < p['joints']['l_knee'][1] \
        < p['joints']['l_foot'][1]


def test_body_pose_mirror():
    b, m = pose.body_pose('wave'), pose.body_pose('wave', mirror=True)
    # her raised right hand becomes a raised left hand on the other side of the page
    assert np.allclose(m['points']['l_wrist'], b['points']['r_wrist'] * [-1, 1])
    assert m['head']['turn'] == -b['head']['turn'] and m['head']['tilt'] == -b['head']['tilt']
    assert m['depth']['l_wrist'] == b['depth']['r_wrist']


def test_body_side_view_faces_left():
    b = pose.body_pose('stand_side')
    assert b['head']['turn'] == -1.0
    assert b['points']['nose'][0] < b['joints']['neck'][0]


def test_from_openpose_body():
    J = {'canvas_width': 100, 'canvas_height': 200,
         'people': [{'pose_keypoints_2d': sum(([float(i), float(2 * i), 1.0] for i in range(17)), []) + [0, 0, 0]}]}
    r = pose.from_openpose(J)
    assert r['body'].shape == (18, 2)
    assert r['body'][3].tolist() == [3, 6] and np.isnan(r['body'][17]).all()


def test_body_figure_draws():
    sh = Sheet(500, 700)
    b = pose.body_pose('run_side', at=(250, 350), torso=120)
    sketch.figure(sh, b['joints'], b['head_r'], seed=1)
    sketch.head(sh, b['head_c'], b['head_r'], seed=1, **b['head'])


def test_body_lift_keeps_bones_and_faces():
    L = pose._lib('bodies', meta=True)['_lengths']
    b = pose.body_pose('reach_to_viewer')
    P, z = b['joints'], b['joint_z']
    # the reaching arm is short on the page and comes toward us; no bone gets longer than its true length
    arm = np.r_[P['r_hand'] - P['r_elbow'], z['r_hand'] - z['r_elbow']]
    assert z['r_hand'] < z['r_shoulder'] - 50 and np.linalg.norm(arm) <= L['forearm'] + 1
    assert np.allclose(pose.body_pose('wave', mirror=True)['joint_z']['l_hand'], pose.body_pose('wave')['joint_z']['r_hand'])


def test_figure3d_turns_with_the_body():
    sh = Sheet(600, 800)
    out = {}
    for n in ('stand_front', 'stand_side', 'stand_back'):
        b = pose.body_pose(n, at=(300, 400), torso=150)
        out[n] = sketch.figure(sh, b['joints'], b['head_r'], depth=b['joint_z'], feet=b['feet'], seed=1)['parts']
    F = lambda n: out[n]['ribcage'].ax[2][0]          # the chest's forward direction
    assert F('stand_front')[2] < -0.9                 # toward us
    assert F('stand_back')[2] > 0.9                   # away from us
    assert F('stand_side')[0] < -0.7                  # toward the left of the page
    assert sketch.figure(sh, pose.body_pose('stand_front', at=(300, 400), torso=150)['joints'], 20) is None


def test_body_arm_in_front_rubs_out_the_face():
    def ink_on_face(z):
        sh = Sheet(500, 500)
        b = pose.body_pose('stand_front', at=(250, 300), torso=130)
        hc = b['head_c']
        b['joints']['r_elbow'], b['joints']['r_hand'] = hc + [-90, 60], hc + [50, -10]
        b['joint_z']['r_elbow'], b['joint_z']['r_hand'] = b['joint_z']['head'] + 0.6 * z, b['joint_z']['head'] + z
        sketch.body(sh, b, seed=1)
        # pencil along the forearm's axis inside the head: the head's lines, unless the arm in front rubbed them out
        a, h = hc + [-90, 60], hc + [50, -10]
        pts = [a + (h - a) * t for t in np.linspace(0, 1, 200)]
        pts = [p for p in pts if np.hypot(*(p - hc)) < 0.9 * b['head_r']]
        return float(sum(sh.sketch[int(p[1]), int(p[0])] for p in pts))
    behind, front = ink_on_face(80), ink_on_face(-80)
    assert front < 0.5 * behind


def test_body_lift_keeps_standing_legs_upright():
    for n in ('stand_front', 'stand_side', 'stand_back'):
        z = pose.body_pose(n)['joint_z']
        for sd in 'lr':
            assert abs(z[f'{sd}_foot'] - z[f'{sd}_knee']) < 25


def test_curl_spread_and_pack_keep_bone_lengths():
    X0 = np.column_stack([OPEN, np.zeros(21)])
    P_wide, z_wide = pose.curl(OPEN, spread=12.0)
    P_tight, z_tight = pose.curl(OPEN, spread=-6.0)
    for P, z in ((P_wide, z_wide), (P_tight, z_tight)):
        X = np.column_stack([P, -z])
        for a, b in pose.HAND_EDGES:
            assert np.linalg.norm(X[a] - X[b]) == pytest.approx(np.linalg.norm(X0[a] - X0[b]), rel=1e-6)
    assert np.hypot(*(P_wide[8] - P_wide[20])) > np.hypot(*(P_tight[8] - P_tight[20])) + 40

    fist = {'index': (80, 100, 60), 'middle': (85, 100, 60), 'ring': (85, 100, 60),
            'little': (85, 100, 60), 'thumb': (30, 50, 40)}
    P_raw, _ = pose.curl(OPEN, curls=fist, pack=0.0)
    P_pack, z_pack = pose.curl(OPEN, curls=fist, pack=0.8)
    Xp = np.column_stack([P_pack, -z_pack])
    for a, b in pose.HAND_EDGES:
        assert np.linalg.norm(Xp[a] - Xp[b]) == pytest.approx(np.linalg.norm(X0[a] - X0[b]), rel=1e-6)
    assert np.hypot(*(P_pack[6] - P_pack[18])) < np.hypot(*(P_raw[6] - P_raw[18])) - 18
    assert np.hypot(*(P_pack[7] - P_pack[19])) < np.hypot(*(P_raw[7] - P_raw[19])) - 6
    assert np.hypot(*(P_pack[8] - P_pack[20])) <= np.hypot(*(P_raw[8] - P_raw[20])) + 1


def test_hand_anatomy_palm_vs_back_and_detail_controls(tmp_path):
    from manga.replay import replay

    palm_h = pose.hand_pose('relaxed_palm', centre=(200, 200), size=240)
    back_h = pose.hand_pose('relaxed_back', centre=(200, 200), size=240)
    left_palm = pose.hand_pose('relaxed_palm', centre=(200, 200), size=240, mirror=True)
    assert palm_h['side'] == 'right' and left_palm['side'] == 'left'

    sh_p = Sheet(400, 400)
    bp = sketch.hand(sh_p, palm_h['points'], depth=palm_h['depth'], side=palm_h['side'], draw=False)
    assert bp['anatomy']['palm_facing'] > 0.5
    hand.ink(sh_p, bp, seed=1)
    n_full = sh_p.stats['strokes']

    sh_min = Sheet(400, 400)
    hand.ink(sh_min, bp, creases=0, nails=0, knuckles=0, palm_lines=0, seed=1)
    assert sh_min.stats['strokes'] < n_full

    sh_nop = Sheet(400, 400)
    hand.ink(sh_nop, bp, palm_lines=0, seed=1)
    assert sh_nop.stats['strokes'] < n_full                      # palm creases drawn on palm view

    sh_b = Sheet(400, 400)
    bb = sketch.hand(sh_b, back_h['points'], depth=back_h['depth'], side=back_h['side'], draw=False)
    assert bb['anatomy']['palm_facing'] < -0.5
    hand.ink(sh_b, bb, seed=1)
    n_back = sh_b.stats['strokes']
    sh_bn = Sheet(400, 400)
    hand.ink(sh_bn, bb, palm_lines=0, seed=1)
    assert sh_bn.stats['strokes'] == n_back                         # no palm creases on back view

    sh_l = Sheet(400, 400)
    bl = sketch.hand(sh_l, left_palm['points'], depth=left_palm['depth'], side=left_palm['side'], draw=False)
    assert bl['anatomy']['palm_facing'] > 0.5

    Pa, za = pose.curl(OPEN, curls={'index': (75, 90, 50)}, palm='away')
    ba = sketch.hand(None, Pa, depth=za, draw=False)
    assert ba['anatomy']['palm_facing'] < -0.5

    jpath = str(tmp_path / 'hand.jsonl')
    sh_j = Sheet(400, 400, px_per_mm=8.0, seed=2, journal=jpath)
    bj = sketch.hand(sh_j, palm_h['points'], depth=palm_h['depth'], side=palm_h['side'], seed=2)
    hand.ink(sh_j, bj, seed=2)
    sh_j.close()
    diff = np.abs(replay(jpath, scale=1).ink - sh_j.ink)
    assert diff.mean() < 1e-3 and diff.max() < 0.02
    sh_x2 = replay(jpath, scale=2)
    assert sh_x2.ink.shape == (800, 800) and sh_x2.ink.max() > 0.5


def test_hand_all_24_library_poses_build_and_ink():
    sh = Sheet(320, 320, px_per_mm=8.0)
    for i, name in enumerate(pose.hand_poses()):
        sh.clear_sketch()
        sh.ink.fill(0)
        h = pose.hand_pose(name, centre=(160, 160), size=220)
        b = sketch.hand(sh, h['points'], depth=h['depth'], side=h['side'], width=0.9, seed=i)
        sil = hand.ink(sh, b, seed=i)
        assert sil.shape == (320, 320) and sil.sum() > 1500
        assert sh.ink.max() > 0.4 and np.isfinite(sh.ink).all()

