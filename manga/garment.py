"""Garments hung on a shaped torso, for a figure drawn without a reference.

A box torso with a flat shirt is the second mannequin sign after tube arms. Cloth on a figure does three
things a box doesn't, and an artist draws each with a few lines:

  it hangs   from the highest points it rests on: the shoulders, then the chest. Below the bust a loose top
             falls straight to the hem instead of following the waist, so in a three-quarter view the far
             side's outline is the chest's profile, then a straight drop;
  it pulls   in diagonal folds from where it is held toward where it is stretched: armpit to bust, bust to
             waist, a raised arm pulling the side of the blouse up;
  it shades  in a few flat tones: the side turned from the light, the shadow under the bust where the cloth
             leaves the body, the shadow under the collar. Published manga keeps these few and light.

    from manga import garment
    g = garment.blouse(far_shoulder, near_shoulder, neck_c, waist_y, BR, far=-1, raised='far')
    g['outline']      # closed polygon (page px)
    g['folds']        # [(points, pressure), ...] for the maru pen
    g['shadow']       # list of polygons for a light dot tone (the shadow side and under the bust)
    g['hem']          # the hem line, for a heavier stroke

All lengths in BR, the body's own scale (pose.fit_body's body_r). `far` is the side the body turns away
from (-1 = the viewer's left): there the outline is the chest's profile.
"""
import numpy as np


def _lerp(a, b, t):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * t


def blouse(sF, sN, neck_c, waist_y, BR, far=-1, raised=None, bust=0.22, loose=0.12, crop=0.0, near_out=0.0):
    """A short-sleeved blouse body (sleeves are drawn with the arms). sF / sN: the far and near shoulder
    joints. bust: how far the chest's profile stands out past the armpit line (BR); loose: how far the hem
    stands off the waist; raised: 'far' or 'near' if that arm is raised (its side pulls up). crop: raise the
    hem by this many BR. near_out: the near side's outline this many BR further out (when the shoulder joint
    was read inside the silhouette, as in a three-quarter view where the raised arm hides the side)."""
    sF, sN, neck_c = (np.asarray(v, float) for v in (sF, sN, neck_c))
    f = float(far)
    n = -f
    hem_y = waist_y - crop * BR
    nb = 0.42 * BR
    nF = neck_c + np.array([f * nb, -0.05 * BR])
    nN = neck_c + np.array([n * nb, -0.05 * BR])
    # shoulders: along the trapezius to the cap, round the cap into the armpit
    trF = _lerp(nF, sF, 0.55) + np.array([0, -0.12 * BR])
    trN = _lerp(nN, sN, 0.55) + np.array([0, -0.12 * BR])
    capF = [sF + np.array([-f * -0.05 * BR, -0.25 * BR]), sF + np.array([f * 0.3 * BR, 0.1 * BR])]
    capN = [sN + np.array([n * 0.05 * BR, -0.25 * BR]), sN + np.array([n * 0.3 * BR, 0.1 * BR])]
    pitF = sF + np.array([-f * 0.12 * BR, 0.85 * BR])
    pitN = sN + np.array([-n * 0.05 * BR + n * near_out * BR, 0.85 * BR])
    lift = 0.12 * BR if raised else 0.0
    # far side: the chest's profile (out past the armpit line), then a straight drop from the bust to the hem
    apexF = sF + np.array([f * (bust - 0.12) * BR, 1.4 * BR])
    dropF = np.array([apexF[0] - f * 0.06 * BR, hem_y - (lift if raised == 'far' else 0)])
    # near side: the side seam, in a little at the waist, the hem standing off it
    # (the near side's chest shows too, smaller: out a little below the armpit, then the drop)
    chestN = sN + np.array([n * 0.04 * BR + n * near_out * BR, 1.3 * BR])
    midN = sN + np.array([-n * 0.06 * BR + n * near_out * BR, 1.95 * BR])
    dropN = np.array([midN[0] + n * loose * BR, hem_y - (lift if raised == 'near' else 0)])
    cx = (sF[0] + sN[0]) / 2
    # the hem: a shallow curve, lowest at the front centre (toward the far side in a turn), a small lift
    # between the front and the side where the cloth folds
    hem = [dropF, np.array([_lerp(dropF, dropN, 0.3)[0], hem_y + 0.1 * BR]),
           np.array([_lerp(dropF, dropN, 0.55)[0], hem_y + 0.06 * BR]),
           np.array([_lerp(dropF, dropN, 0.62)[0], hem_y + 0.1 * BR]),
           np.array([_lerp(dropF, dropN, 0.85)[0], hem_y + 0.04 * BR]), dropN]
    outline = [nF, trF] + capF + [pitF, _lerp(pitF, apexF, 0.55) + np.array([f * 0.04 * BR, 0]), apexF,
                                  _lerp(apexF, dropF, 0.5) + np.array([f * 0.01 * BR, 0])] + hem + \
              [midN, chestN, pitN] + capN[::-1] + [trN, nN]
    outline = [tuple(map(float, p)) for p in outline]

    folds = []
    # pull folds: from the far armpit toward the bust (the raised arm stretches these)
    for k, (t, bow, p) in enumerate(((0.35, 0.05, 0.34), (0.65, 0.07, 0.3))):
        a = pitF + np.array([-f * 0.06 * BR, 0.08 * BR * k])
        b = _lerp(apexF, np.array([cx, apexF[1]]), t) + np.array([0, -0.1 * BR + 0.12 * BR * k])
        m = _lerp(a, b, 0.5) + np.array([0, bow * BR])
        folds.append(([tuple(a), tuple(m), tuple(b)], p))
    # under the bust: the cloth leaves the chest; a curve under the apex, then the drop's fold lines
    ub0 = apexF + np.array([-f * 0.02 * BR, 0.05 * BR])
    ub1 = np.array([_lerp(apexF, sN, 0.2)[0], apexF[1] + 0.3 * BR])
    folds.append(([tuple(ub0), tuple(_lerp(ub0, ub1, 0.5) + np.array([0, 0.1 * BR])), tuple(ub1)], 0.36))
    # long drape folds from under the bust to the hem (two near the front, one on the near side)
    for t, ln, p in ((0.18, 0.9, 0.3), (0.45, 0.65, 0.26), (0.78, 0.5, 0.24)):
        x = _lerp(dropF, dropN, t)[0]
        y1 = hem_y + 0.05 * BR
        folds.append(([(float(x), float(y1 - ln * BR)), (float(x + 0.02 * BR), float(y1 - 0.5 * ln * BR)),
                       (float(x - 0.01 * BR), float(y1))], p))
    # the near side: a fold from the armpit down the side seam
    folds.append(([tuple(pitN + np.array([-n * 0.1 * BR, 0.1 * BR])), tuple(midN + np.array([-n * 0.12 * BR, -0.2 * BR]))],
                  0.24))

    # shadows: the far side's band (when the light is on the near side), the shadow under the bust
    shadow = [[tuple(pitF), tuple(apexF), tuple(dropF), tuple(dropF + np.array([-f * 0.32 * BR, 0])),
               tuple(apexF + np.array([-f * 0.25 * BR, 0.25 * BR])), tuple(pitF + np.array([-f * 0.2 * BR, 0.1 * BR]))],
              [tuple(ub0), tuple(ub1), tuple(ub1 + np.array([0, 0.22 * BR])),
               tuple(_lerp(ub0, ub1, 0.4) + np.array([0, 0.32 * BR]))]]
    return {'outline': outline, 'folds': folds, 'shadow': shadow, 'hem': [tuple(map(float, p)) for p in hem],
            'apex': tuple(apexF)}


def resample(line, step):
    """A polyline resampled every `step` px (an (N, 2) array)."""
    P = np.asarray(line, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.arange(0, d[-1] + 1e-9, step)
    return np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], 1)


def stitch(line, dash, gap, phase=0.0):
    """The running stitch along a hem: short dashes `dash` px long, `gap` px apart, on `line`. A list of
    two-point segments. Published manga draws it on the blouse's hem band and the sleeve cuffs, very thin."""
    P = resample(line, 1.0)
    out = []
    i = int(phase) % max(int(dash + gap), 1)
    while i + dash < len(P):
        out.append([tuple(P[i]), tuple(P[int(i + dash)])])
        i += int(dash + gap)
    return out


def hem_band(hem, shift):
    """The turned-up hem's top edge: the hem line moved `shift` (x, y) px, a little shorter at both ends where it
    meets the side seams."""
    P = resample(hem, 2.0) + np.asarray(shift, float)
    k = max(1, len(P) // 30)
    return [tuple(p) for p in P[k:-k]]
