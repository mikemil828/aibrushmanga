"""Checks for pose -> construction: head angles read back from points, finger bends, hand construction and ink.
None of these need mediapipe (detection itself is checked by eye: manga/examples/pose_construction)."""
import json

import numpy as np
import pytest

from manga import Sheet, sketch, pose, hand

OPEN = np.array(json.load(open('manga/examples/pose_construction/poses.json'))['open_palm']['points'], float)


def _pts(h):
    return {k: h[k] for k in ('eye_l', 'eye_r', 'nose', 'chin')}


@pytest.mark.parametrize('turn,nod,tilt', [(0, 0, 0), (-0.5, 0.3, 0), (0.7, -0.6, 8), (0.3, 0.8, -12)])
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
