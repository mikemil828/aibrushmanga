import numpy as np

from manga import pose, proportions as pr, sketch


def test_fit_body_lengths_and_widths():
    b = pr.fit_body(pose.body_pose('stand_front', at=(400, 800), torso=300))
    J, Z, H = b['joints'], b['joint_z'], b['H']
    d = lambda a, c: np.linalg.norm(np.r_[J[a], Z[a]] - np.r_[J[c], Z[c]])
    assert abs(d('neck', 'pelvis') / H - pr.ANIME['torso']) < 1e-6
    assert abs(d('l_shoulder', 'r_shoulder') / H - pr.ANIME['shoulders']) < 1e-6
    assert abs(d('l_hip', 'l_knee') / H - pr.ANIME['thigh']) < 1e-6
    assert abs(2 * b['widths']['forearm'] / H - pr.ANIME['forearm_w']) < 1e-6
    assert abs(b['head_r'] * b['head_units'] - H) < 1e-6


def test_anime_face_restores_tables():
    before = (dict(sketch.HEAD), sketch.EYE_W, sketch.EYE_H, list(sketch.JAW))
    with pr.anime_face():
        assert sketch.HEAD['chin'] < before[0]['chin']
        assert sketch.HEAD['eye'] == before[0]['eye']
    assert (dict(sketch.HEAD), sketch.EYE_W, sketch.EYE_H, list(sketch.JAW)) == before
