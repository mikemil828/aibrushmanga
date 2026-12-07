"""Pose from a picture: hand joints, head angles and body joints, to feed the pencil construction (sketch.hand,
sketch.head, sketch.figure).

The point is to draw a hand or a head in a pose you have no drawing of: get the pose from anything that has it
(a photo of your own hand, a 3D doll, a DWPose/OpenPose run in ComfyUI, a rough doodle), turn it into a pencil
construction, and ink over the construction.

    from manga import pose, sketch
    h = pose.detect_hand('my_hand.jpg')                 # 21 joints (MediaPipe order), or None
    pose.save('my_hand.json', hand=h)                   # fix points by hand in the JSON if the detector slipped
    sketch.hand(sh, pose.place(h['points'], centre=(600, 800), size=300))

    h = pose.hand_pose('thumbs_up', centre=(600, 800), size=300)    # or one of 24 poses from the library
    sketch.hand(sh, h['points'], depth=h['depth'])                  # (pose.hand_poses() lists them)

    f = pose.detect_head('face.jpg')                    # face landmarks -> angles
    p = pose.head_params(f)                             # {'c','r','turn','tilt','nod'} in the picture's px
    sketch.head(sh, (600, 500), 220, turn=p['turn'], tilt=p['tilt'], nod=p['nod'])

    b = pose.body_pose('run_side', at=(600, 900), torso=200)    # one of 52 whole-body poses (pose.body_poses())
    sketch.body(sh, b)                                           # 3D figure and head in one depth order

Detection uses MediaPipe (optional: pip install mediapipe; the model files are downloaded on first use into
~/.cache/aibrushmanga, or set MANGA_POSE_MODELS to a folder holding hand_landmarker.task, face_landmarker.task
and, for detect_body, pose_landmarker_heavy.task). It is trained on photos, so on drawings it is hit and miss: it is run on several crops
and sizes and the most confident result is kept, but always look at the overlay (python -m manga.pose ... --out)
and correct the JSON when it is wrong. Poses from OpenPose/DWPose JSON (ComfyUI's pose preprocessors can save it)
are read with from_openpose() and need no detector at all.

Head angles do not trust the detector's 3D: they are read from four 2D points (both eye centres, nose tip, chin)
against the engine's own head model (sketch.head), so the angle that comes out is the one that rebuilds the same
face. That also works for OpenPose faces and points you place yourself.
"""
import json
import os
import urllib.request

import numpy as np

# MediaPipe / OpenPose hand order: 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; little 17-20
FINGERS = {'thumb': (1, 2, 3, 4), 'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12), 'ring': (13, 14, 15, 16),
           'little': (17, 18, 19, 20)}
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

# face points used for the head angle, per landmark scheme: eye contours (viewer's left eye, viewer's right
# eye), nose tip, chin
FACE_IDX = {
    'mediapipe': {'eye_l': [33, 133, 159, 145, 160, 144, 158, 153], 'eye_r': [263, 362, 386, 374, 387, 373, 385, 380],
                  'nose': [1], 'chin': [152]},
    'openpose': {'eye_l': list(range(36, 42)), 'eye_r': list(range(42, 48)), 'nose': [30], 'chin': [8]},
}

MODELS = {
    'hand': ('hand_landmarker.task', 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
                                     'hand_landmarker/float16/latest/hand_landmarker.task'),
    'face': ('face_landmarker.task', 'https://storage.googleapis.com/mediapipe-models/face_landmarker/'
                                     'face_landmarker/float16/latest/face_landmarker.task'),
    'body': ('pose_landmarker_heavy.task', 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
                                           'pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task'),
}

# OpenPose / DWPose body order (18 points); l_ and r_ are the person's own left and right
BODY = ('nose', 'neck', 'r_shoulder', 'r_elbow', 'r_wrist', 'l_shoulder', 'l_elbow', 'l_wrist', 'r_hip', 'r_knee',
        'r_ankle', 'l_hip', 'l_knee', 'l_ankle', 'r_eye', 'l_eye', 'r_ear', 'l_ear')
BODY_EDGES = [(1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
              (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
# MediaPipe Pose landmark for each BODY point (the neck is the shoulders' midpoint)
_MP_BODY = (0, None, 12, 14, 16, 11, 13, 15, 24, 26, 28, 23, 25, 27, 5, 2, 8, 7)
_DET = {}


def _model(kind):
    name, url = MODELS[kind]
    d = os.environ.get('MANGA_POSE_MODELS') or os.path.join(os.path.expanduser('~'), '.cache', 'aibrushmanga')
    path = os.path.join(d, name)
    if not os.path.exists(path):
        os.makedirs(d, exist_ok=True)
        urllib.request.urlretrieve(url, path + '.part')
        os.replace(path + '.part', path)
    return path


def _detector(kind):
    if kind not in _DET:
        try:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
        except ImportError as e:
            raise ImportError('pose detection needs mediapipe: pip install mediapipe') from e
        base = mpt.BaseOptions(model_asset_path=_model(kind))
        if kind == 'hand':
            _DET[kind] = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=base, num_hands=1, min_hand_detection_confidence=0.05,
                min_hand_presence_confidence=0.05, min_tracking_confidence=0.05))
        elif kind == 'body':
            _DET[kind] = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=base, num_poses=1, min_pose_detection_confidence=0.2,
                min_pose_presence_confidence=0.2))
        else:
            _DET[kind] = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=base, num_faces=1, min_face_detection_confidence=0.05,
                min_face_presence_confidence=0.05))
    return _DET[kind]


def close():
    """Close the detectors. Call it when done detecting in a script: mediapipe complains at exit otherwise."""
    for d in _DET.values():
        d.close()
    _DET.clear()


def _image(img):
    from PIL import Image
    if isinstance(img, Image.Image):
        return img.convert('RGB')
    if isinstance(img, (str, os.PathLike)):
        return Image.open(img).convert('RGB')
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    return Image.fromarray(a[..., :3])


def _tries(im, box, pads=(0.0, 0.5, 1.0), sizes=(256, 512, 800)):
    """Square crops of `box` with extra white margin, at several sizes; yields (image, to_px) where to_px maps
    the detector's normalised x, y back to the picture's px."""
    from PIL import Image
    x0, y0, x1, y1 = box
    crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
    w, h = crop.size
    for pad in pads:
        s = int(max(w, h) * (1 + pad))
        bg = Image.new('RGB', (s, s), (255, 255, 255))
        ox, oy = (s - w) // 2, (s - h) // 2
        bg.paste(crop, (ox, oy))
        for size in sizes:
            t = bg.resize((size, size))
            yield (np.ascontiguousarray(np.asarray(t)),
                   lambda x, y, s=s, ox=ox, oy=oy: (int(x0) + x * s - ox, int(y0) + y * s - oy))


def detect_hand(img, box=None, tries=None):
    """Find one hand in `img` (path, PIL image or array), inside `box` (x0, y0, x1, y1; default the whole
    picture). Returns {'points': (21, 2) px, 'depth': (21,) relative depth (negative = nearer, in the same
    units as x), 'side': 'Left'/'Right' as the detector reads it, 'score': 0..1} or None.

    Several crops and sizes are tried and the most confident hand is kept (`tries` = number of tries that
    found one is added as 'hits'). On drawings check the result: a confident wrong hand happens."""
    import mediapipe as mp
    im = _image(img)
    box = box or (0, 0, im.width, im.height)
    det = _detector('hand')
    best, hits = None, 0
    for arr, to_px in _tries(im, box):
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
        if not r.hand_landmarks:
            continue
        hits += 1
        sc = r.handedness[0][0].score
        if best is None or sc > best['score']:
            lm = r.hand_landmarks[0]
            pts = np.array([to_px(p.x, p.y) for p in lm])
            scale = (box[2] - box[0])
            best = {'points': pts, 'depth': np.array([p.z for p in lm]) * scale,
                    'side': r.handedness[0][0].category_name, 'score': float(sc)}
    if best:
        best['hits'] = hits
    return best


def detect_head(img, box=None):
    """Find one face in `img` inside `box`. Returns {'points': (478, 2) px (MediaPipe face mesh order),
    'scheme': 'mediapipe', 'score': fraction of tries that found it} or None. Feed it to head_params()."""
    import mediapipe as mp
    im = _image(img)
    box = box or (0, 0, im.width, im.height)
    det = _detector('face')
    found = []
    n = 0
    for arr, to_px in _tries(im, box):
        n += 1
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
        if r.face_landmarks:
            found.append(np.array([to_px(p.x, p.y) for p in r.face_landmarks[0]]))
    if not found:
        return None
    # the tries disagree on drawings; keep the one closest to the others (a medoid), not the first
    feats = np.array([_face_feats(f, 'mediapipe')[0] for f in found])
    med = np.median(feats, 0)
    k = int(np.argmin(np.abs(feats - med).sum(1)))
    return {'points': found[k], 'scheme': 'mediapipe', 'score': len(found) / n}


def detect_body(img):
    """Find one person's body in `img` with MediaPipe Pose. Returns {'points': (18, 2) px in BODY order (the
    same order as OpenPose/DWPose), 'depth': (18,) px, negative = nearer the camera (from MediaPipe's 3D
    world points, hip midpoint at 0, scaled to px by the shoulder-to-hip length), 'visible': (18,) 0..1,
    'feet': {'l_heel', 'r_heel', 'l_toe', 'r_toe'} px, 'feet_depth' (same names), 'world': (18, 3) and 'world_feet': MediaPipe's 3D points in metres, hip midpoint
    at 0} or None. The picture should show the whole body."""
    import mediapipe as mp
    im = _image(img)
    r = _detector('body').detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
    if not r.pose_landmarks:
        return None
    lm, wl = r.pose_landmarks[0], r.pose_world_landmarks[0]
    xy = np.array([(p.x * im.width, p.y * im.height) for p in lm])
    W = np.array([(p.x, p.y, p.z) for p in wl])
    vis = np.array([p.visibility for p in lm])

    def take(a, neck):
        return np.array([neck if i is None else a[i] for i in _MP_BODY])
    pts = take(xy, (xy[11] + xy[12]) / 2)
    world = take(W, (W[11] + W[12]) / 2)
    # world metres -> px: shoulder midpoint to hip midpoint, in 2D px and in 3D metres
    k = (np.linalg.norm((xy[11] + xy[12] - xy[23] - xy[24]) / 2) /
         max(np.linalg.norm((W[11] + W[12] - W[23] - W[24]) / 2), 1e-6))
    fi = {'l_heel': 29, 'r_heel': 30, 'l_toe': 31, 'r_toe': 32}
    return {'points': pts, 'depth': world[:, 2] * k, 'world': world, 'visible': take(vis, min(vis[11], vis[12])),
            'feet': {n: xy[i] for n, i in fi.items()}, 'feet_depth': {n: float(W[i, 2] * k) for n, i in fi.items()},
            'world_feet': {n: W[i] for n, i in fi.items()}}


def _face_feats(pts, scheme):
    """(fx, fy), eye midpoint, eye vector, length: the nose's offset from the eye midpoint across the eye
    line (in eye distances) and down it (in eye-to-chin lengths)."""
    idx = FACE_IDX[scheme]
    P = np.asarray(pts, float)
    el, er = P[idx['eye_l']].mean(0), P[idx['eye_r']].mean(0)
    nose, chin = P[idx['nose']].mean(0), P[idx['chin']].mean(0)
    return _feats(el, er, nose, chin)


def _feats(el, er, nose, chin):
    mid = (el + er) / 2
    ev = er - el
    d = max(np.hypot(*ev), 1e-6)
    ex = ev / d
    ey = np.array([-ex[1], ex[0]])     # down the face (y is down on the page)
    down = max(np.dot(chin - mid, ey), 1e-6)
    fx = np.dot(nose - mid, ex) / d
    fy = np.dot(nose - mid, ey) / down
    return np.array([fx, fy]), mid, ex, d, down


_GRID = None


def _grid():
    """The engine head's (fx, fy) over a grid of turn and nod, to read angles back from a face."""
    global _GRID
    if _GRID is None:
        from . import sketch
        rows = []
        for t in np.linspace(-0.9, 0.9, 37):
            for n in np.linspace(-2, 2, 41):
                h = sketch.head(None, (0, 0), 1.0, turn=t, nod=n, draw=False, _points_only=True)
                f, mid, ex, d, down = _feats(*(np.asarray(h[k], float) for k in ('eye_l', 'eye_r', 'nose', 'chin')))
                rows.append((t, n, f[0], f[1], d, down, mid[0], mid[1]))
        _GRID = np.array(rows)
    return _GRID


def head_params(face=None, *, eye_l=None, eye_r=None, nose=None, chin=None, scheme=None, level=None):
    """Head angles and placement for sketch.head from a face: {'turn', 'nod', 'tilt', 'c', 'r'} in the
    picture's px, plus 'fit' (how far off the engine head's eyes, nose and chin land, in cranium radii).

    face  -- a detect_head() result, or {'points': ..., 'scheme': 'mediapipe'|'openpose'}; or give the four
             points directly (eye centres as seen, nose tip, chin) for a face you marked by hand.
    level -- the nose's place between the eyes and the chin (head_params(...)['ratio']) on a face from the same
             artist that looks straight ahead. Artists set the nose higher or lower than the engine head, which
             reads as a nod; give a level face's ratio and the nod is read relative to it.
    Turn is limited to +-0.9: past that one eye is hidden and the points no longer say which way."""
    if face is not None:
        scheme = scheme or face.get('scheme', 'mediapipe')
        idx = FACE_IDX[scheme]
        P = np.asarray(face['points'], float)
        eye_l, eye_r = P[idx['eye_l']].mean(0), P[idx['eye_r']].mean(0)
        nose, chin = P[idx['nose']].mean(0), P[idx['chin']].mean(0)
    el, er, no, ch = (np.asarray(p, float) for p in (eye_l, eye_r, nose, chin))
    f, mid, ex, d, down = _feats(el, er, no, ch)
    ratio = float(f[1])
    G = _grid()
    if level is not None:
        g0 = G[np.argmin(np.abs(G[:, 0]) + np.abs(G[:, 1]))]
        f = np.array([f[0], f[1] + g0[3] - level])
        # move the nose to where the engine head would have it on a level face
        no = no + np.array([-ex[1], ex[0]]) * (g0[3] - level) * down
    turns, nods = np.unique(G[:, 0]), np.unique(G[:, 1])
    T = G[:, 2].reshape(len(turns), len(nods))      # fx over (turn, nod)
    N = G[:, 3].reshape(len(turns), len(nods))      # fy over (turn, nod)
    # alternate: nod from fy at the current turn, turn from fx at the current nod (a rough start) ...
    turn, nod = 0.0, 0.0
    for _ in range(4):
        i = int(np.argmin(np.abs(turns - turn)))
        o = np.argsort(N[i])
        nod = float(np.interp(f[1], N[i][o], nods[o]))
        j = int(np.argmin(np.abs(nods - nod)))
        o = np.argsort(T[:, j])
        turn = float(np.interp(f[0], T[:, j][o], turns[o]))
    # ... then fit the engine head itself on the same two measures and the eye line's slant. Its tilt is a roll
    # of the 3D head, not a turn of the page, so it shifts the measures a little and is fitted with them. Face
    # length against eye spacing is left out: artists vary it, and it would read as a nod.
    from scipy.optimize import least_squares
    from . import sketch
    S = np.array([el, er, no, ch])
    ang = np.arctan2(ex[1], ex[0])

    def head_pts(v):
        h = sketch.head(None, (0, 0), 1.0, turn=v[0], nod=v[1], tilt=v[2], draw=False)
        return np.array([h['eye_l'], h['eye_r'], h['nose'], h['chin']], float)

    def place(v):
        M = head_pts(v)
        mm, sm = M.mean(0), S.mean(0)
        r = ((M - mm) * (S - sm)).sum() / max(((M - mm) ** 2).sum(), 1e-9)
        return M, r, sm - r * mm

    def resid(v):
        g, _, ev, _, _ = _feats(*head_pts(v))
        da = np.arctan2(ev[1], ev[0]) - ang
        return [g[0] - f[0], 2 * (g[1] - f[1]), np.arctan2(np.sin(da), np.cos(da))]

    tilt0 = float(np.clip(np.degrees(np.arctan2(ex[1], ex[0])), -90, 90))
    res = least_squares(resid, [turn, nod, tilt0], bounds=([turns[0], nods[0], -90], [turns[-1], nods[-1], 90]),
                        diff_step=1e-3)
    turn, nod, tilt = (float(x) for x in res.x)
    if abs(nod) > nods[-1] - 1e-3:
        # past the engine head's 60 degrees: hold the nod at its limit and fit the turn and tilt alone, or they
        # bend to make up the missing nod
        res = least_squares(lambda v: [resid([v[0], nod, v[1]])[k] for k in (0, 2)], [turn, tilt],
                            bounds=([turns[0], -90], [turns[-1], 90]), diff_step=1e-3)
        turn, tilt = (float(x) for x in res.x)
    M, r, c = place([turn, nod, tilt])
    r = float(r)
    fit = float(np.sqrt(((M * r + c - S) ** 2).sum(1).mean()) / max(r, 1e-6))
    return {'turn': turn, 'nod': nod, 'tilt': tilt, 'c': (float(c[0]), float(c[1])), 'r': r, 'fit': fit,
            'ratio': ratio, 'past_limit': bool(abs(nod) > nods[-1] - 1e-3 or abs(turn) > turns[-1] - 1e-3)}


def from_openpose(src, person=0):
    """Read an OpenPose / DWPose JSON (a path, a JSON string or the parsed dict; ComfyUI's pose preprocessors
    write this). Returns {'body': (18, 2) in BODY order or None, 'hand_l', 'hand_r': (21, 2) or None,
    'hand_l_conf', 'hand_r_conf', 'face': {...} for head_params or None, 'canvas': (w, h) or None}. Points with zero confidence are NaN. Coordinates are px,
    or are scaled from 0..1 when the file stores normalised points (needs canvas_width/height)."""
    if isinstance(src, dict):
        J = src
    elif isinstance(src, str) and src.lstrip().startswith(('{', '[')):
        J = json.loads(src)
    else:
        with open(src) as fh:
            J = json.load(fh)
    if isinstance(J, list):        # ComfyUI saves a list of frames
        J = J[0] if J else {}
    canvas = (J.get('canvas_width'), J.get('canvas_height'))
    canvas = canvas if all(canvas) else None
    pp = J.get('people', [])
    if len(pp) <= person:
        return {'body': None, 'hand_l': None, 'hand_r': None, 'hand_l_conf': None, 'hand_r_conf': None, 'face': None,
                'canvas': canvas}
    p = pp[person]

    def pts(key, n):
        a = p.get(key)
        if not a:
            return None, None
        a = np.asarray(a, float).reshape(-1, 3)[:n]
        xy, cf = a[:, :2].copy(), a[:, 2]
        if canvas and np.nanmax(xy) <= 1.5:
            xy *= canvas
        xy[cf <= 0] = np.nan
        return xy, cf

    body, _ = pts('pose_keypoints_2d', 18)
    hl, cl = pts('hand_left_keypoints_2d', 21)
    hr, cr = pts('hand_right_keypoints_2d', 21)
    fc, _ = pts('face_keypoints_2d', 70)
    face = {'points': fc, 'scheme': 'openpose'} if fc is not None and not np.isnan(fc[[30, 8, 36, 45]]).any() else None
    return {'body': body, 'hand_l': hl, 'hand_r': hr, 'hand_l_conf': cl, 'hand_r_conf': cr, 'face': face, 'canvas': canvas}


def place(points, centre, size, angle=0.0, mirror=False):
    """Move a hand (21 points) onto the sheet: the hand's largest side becomes `size` px, its box centre goes to `centre`, turned by
    `angle` degrees (clockwise on the page), mirrored left-right first when `mirror` (a left hand from a right)."""
    P = np.asarray(points, float).copy()
    if mirror:
        P[:, 0] = -P[:, 0]
    lo, hi = np.nanmin(P, 0), np.nanmax(P, 0)
    P = (P - (lo + hi) / 2) * (size / max((hi - lo).max(), 1e-6))
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return P @ R.T + np.asarray(centre, float)


_LIB = {}
LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pose_library')


def hand_poses():
    """Names of the poses in the hand pose library (manga/pose_library/hands.json): 24 right hands read from
    reference photos (relaxed views, fists, pointing, gestures, holding things). See
    manga/examples/pose_library/library.png for what each looks like."""
    return list(_hand_lib())


def _lib(kind, meta=False):
    if kind not in _LIB:
        with open(os.path.join(LIBRARY, kind + '.json')) as fh:
            J = json.load(fh)
        _LIB[kind] = ({k: v for k, v in J.items() if not k.startswith('_')}, {k: v for k, v in J.items() if k.startswith('_')})
    return _LIB[kind][1 if meta else 0]


def _hand_lib():
    return _lib('hands')


def hand_pose(name, centre=None, size=None, angle=0.0, mirror=False):
    """A pose from the hand library: {'points': (21, 2), 'depth': (21,), 'what', 'n', ...}, ready for
    sketch.hand(sh, h['points'], depth=h['depth']). With `centre` and `size` it is placed on the sheet as
    place() does (largest side `size` px, turned `angle` degrees clockwise); depth is scaled with it. `mirror`
    gives the left hand. Without them it is in library units (wrist at 0, palm length 100). Bend it further
    with curl()."""
    lib = _hand_lib()
    if name not in lib:
        raise KeyError(f'no hand pose {name!r}; there are: {", ".join(lib)}')
    e = dict(lib[name])
    P, z = np.asarray(e['points'], float), np.asarray(e['depth'], float)
    if centre is not None:
        size = size or 300
        lo, hi = P.min(0), P.max(0)
        P = place(P, centre, size, angle, mirror)
        z = z * size / max((hi - lo).max(), 1e-6)
    elif mirror:
        P = P * [-1, 1]
    e.update(points=P, depth=z, side='left' if mirror else 'right')
    return e


def head_poses():
    """Names of the poses in the head pose library (manga/pose_library/heads.json): 21 head angles read from
    reference photos (turns from front to profile, looking down and up, leaning, seen from above and below).
    See manga/examples/pose_library/heads.png for what each looks like."""
    return list(_lib('heads'))


def head_pose(name, mirror=False):
    """A pose from the head library: {'head': {'turn', 'nod', 'tilt'} for sketch.head, 'what', 'n', 'by_eye'
    (values set by eye where the reader can't measure), 'readers' (what DWPose and MediaPipe read), 'points'
    (eye_l, eye_r, nose, chin with the eye midpoint at 0 and eye-to-chin 100)}. Every head turns toward the
    viewer's right; `mirror` turns it the other way (turn and tilt change sign, the eyes swap).

        h = pose.head_pose('three_quarter_down')
        b = sketch.head(sh, (400, 300), 80, **h['head'])"""
    lib = _lib('heads')
    if name not in lib:
        raise KeyError(f'no head pose {name!r}; there are: {", ".join(lib)}')
    e = dict(lib[name])
    pts = {k: np.asarray(v, float) for k, v in e['points'].items()}
    turn, tilt = e['turn'], e['tilt']
    if mirror:
        turn, tilt = -turn, -tilt
        pts = {'eye_l': pts['eye_r'] * [-1, 1], 'eye_r': pts['eye_l'] * [-1, 1], 'nose': pts['nose'] * [-1, 1],
               'chin': pts['chin'] * [-1, 1]}
    e.update(turn=turn, tilt=tilt, points=pts, head={'turn': turn, 'nod': e['nod'], 'tilt': tilt})
    return e


def body_poses():
    """Names of the poses in the body pose library (manga/pose_library/bodies.json): 52 whole-body poses read
    from reference photos (standing from five sides, walking, running, jumping, sitting, kneeling, lying,
    fighting and sword poses, reaching and carrying, body language, high and low cameras). See
    manga/examples/pose_library/bodies.png for what each looks like."""
    return list(_lib('bodies'))


_FIGURE = {'nose': 'nose', 'neck': 'neck', 'l_shoulder': 'l_shoulder', 'l_elbow': 'l_elbow', 'l_wrist': 'l_hand',
           'r_shoulder': 'r_shoulder', 'r_elbow': 'r_elbow', 'r_wrist': 'r_hand', 'l_hip': 'l_hip',
           'l_knee': 'l_knee', 'l_ankle': 'l_foot', 'r_hip': 'r_hip', 'r_knee': 'r_knee', 'r_ankle': 'r_foot'}


def _lift(P, mz, L):
    """Depth for a body's joints (library units, BODY order; NaN where missing). Each bone keeps its front-view
    length (L): how short it looks on the page says how far it points toward or away from us, and MediaPipe's
    depth (mz) says which way. For a limb the amount is the mean of the two readings: the bone's shortening
    (ignoring the last 5%, which a small error in the photo's scale would turn into a large tilt) and MediaPipe's
    own depth (capped at what the bone's length allows). The trunk (the spine and the shoulder and hip lines)
    takes MediaPipe's depth alone, capped the same way: it is read from four points, steady enough to keep a
    slight lean. Returns {joint name: z} with the pelvis at 0."""
    i = {n: k for k, n in enumerate(BODY)}

    def dz(a2, b2, za, zb, length, trunk=False):
        d = float(np.linalg.norm(b2 - a2))
        full = float(np.sqrt(max(length ** 2 - d ** 2, 0.0)))           # the most this bone can point at us
        m = zb - za
        if trunk:                  # the trunk: MediaPipe's own depth, read from four points, capped by the length
            return float(np.clip(m, -full, full))
        r = d / max(length, 1e-6)
        dead = length * float(np.sqrt(max(1 - (r / 0.95) ** 2, 0.0)))  # ignores the last 5%: scale noise
        return float(np.sign(m)) * 0.5 * (dead + min(abs(m), full))

    Z = {'pelvis': 0.0}
    pel = (P[i['l_hip']] + P[i['r_hip']]) / 2
    mpel = (mz[i['l_hip']] + mz[i['r_hip']]) / 2
    for a, b, centre, mc, half in (('l_hip', 'r_hip', pel, mpel, L['hips']),):
        h = dz(P[i[b]], P[i[a]], mz[i[b]], mz[i[a]], 2 * half, trunk=True) / 2
        Z[a], Z[b] = h, -h
    Z['neck'] = dz(pel, P[i['neck']], mpel, mz[i['neck']], L['torso'], trunk=True)
    h = dz(P[i['r_shoulder']], P[i['l_shoulder']], mz[i['r_shoulder']], mz[i['l_shoulder']],
           2 * L['shoulders'], trunk=True) / 2
    Z['l_shoulder'], Z['r_shoulder'] = Z['neck'] + h, Z['neck'] - h
    for sd in 'lr':
        for a, b, key in ((f'{sd}_shoulder', f'{sd}_elbow', 'upper_arm'), (f'{sd}_elbow', f'{sd}_wrist', 'forearm'),
                          (f'{sd}_hip', f'{sd}_knee', 'thigh'), (f'{sd}_knee', f'{sd}_ankle', 'shin')):
            if a in Z and not np.isnan(P[[i[a], i[b]]]).any():
                Z[b] = Z[a] + dz(P[i[a]], P[i[b]], mz[i[a]], mz[i[b]], L[key])
    Z['head'] = Z['neck'] + 0.4 * float(mz[i['nose']] - mz[i['neck']])
    return Z


def body_pose(name, at=None, torso=None, mirror=False):
    """A pose from the body library, ready for the pencil construction:

        b = pose.body_pose('run_side', at=(500, 700), torso=180)    # pelvis at (500, 700), neck 180 px above it
        sketch.body(sh, b)                                           # figure and head in one depth order
        # or by hand: sketch.figure(sh, b['joints'], b['head_r'], depth=b['joint_z'], feet=b['feet']) and,
        # unless b['head'] is None (the back views), sketch.head(sh, b['head_c'], b['head_r'], **b['head'])

    Returns {'joints': {'neck', 'chest', 'pelvis', 'l_shoulder', 'l_elbow', 'l_hand', 'l_hip', 'l_knee',
    'l_foot', 'r_...'} as sketch.figure takes them, 'points': {BODY name: (x, y)} (also the eyes, ears and
    nose), 'depth': {BODY name: z} (negative = nearer the viewer, read by MediaPipe), 'head_c', 'head_r' (the
    head ball), 'head': {'turn', 'nod', 'tilt'} for sketch.head or None, 'joint_z': depth of each joint (and
    'head') with every bone at its true length, for sketch.figure's depth=, 'feet': {'l_heel', 'l_toe', 'r_heel',
    'r_toe': (x, y, z)} or None, 'what', 'n', 'agree', 'by_hand'}. l_ and
    r_ are her own left and right. Without `at` and `torso` it is in library units: pelvis at (0, 0), 100 units
    from pelvis to neck in the front view. Side views face the left of the page and turns go toward the
    viewer's right, as photographed; `mirror` flips the pose left-right (her left and right swap too, as in a
    mirror, and the head turns the other way)."""
    lib = _lib('bodies')
    if name not in lib:
        raise KeyError(f'no body pose {name!r}; there are: {", ".join(lib)}')
    e = dict(lib[name])
    P = np.asarray(e['points'], float)
    z = np.asarray(e['depth'], float)
    Z = _lift(P, z, _lib('bodies', meta=True)['_lengths'])
    feet = {n: np.asarray(v, float) for n, v in e['feet'].items()} if e.get('feet') else None
    if feet:      # the feet's depth, relative to the lifted ankle
        for n in feet:
            a = BODY.index(n[:2] + 'ankle')
            if n[:2] + 'ankle' in Z:
                feet[n][2] = Z[n[:2] + 'ankle'] + feet[n][2] - z[a]
    hc = np.asarray(e['head_c'], float)
    head = dict(e['head']) if e['head'] else None
    names = list(BODY)
    swap = lambda n: n[:2].replace('l_', 'R').replace('r_', 'l_').replace('R', 'r_') + n[2:] if n[:2] in ('l_', 'r_') \
        else n
    if mirror:
        P, hc = P * [-1, 1], hc * [-1, 1]
        names = [swap(n) for n in names]
        Z = {swap(n): v for n, v in Z.items()}
        if feet:
            feet = {swap(n): v * [-1, 1, 1] for n, v in feet.items()}
        if head:
            head['turn'], head['tilt'] = -head['turn'], -head['tilt']
    k = 1.0 if torso is None else torso / 100.0
    o = np.zeros(2) if at is None else np.asarray(at, float)
    P, z, hc = P * k + o, z * k, hc * k + o
    pts = {n: P[i] for i, n in enumerate(names) if not np.isnan(P[i]).any()}
    J = {_FIGURE[n]: p for n, p in pts.items() if n in _FIGURE and n != 'nose'}
    if 'l_hip' in pts and 'r_hip' in pts:
        J['pelvis'] = (pts['l_hip'] + pts['r_hip']) / 2
        if 'neck' in J:
            J['chest'] = J['neck'] + 0.42 * (J['pelvis'] - J['neck'])
    if feet:
        feet = {n: np.r_[v[:2] * k + o, v[2] * k] for n, v in feet.items()}
    jz = {_FIGURE.get(n, n): v * k for n, v in Z.items()}
    if 'neck' in jz and 'pelvis' in jz:
        jz['chest'] = jz['neck'] + 0.42 * (jz['pelvis'] - jz['neck'])
    e.update(points=pts, depth={n: float(z[i]) for i, n in enumerate(names) if n in pts}, joints=J, head_c=hc,
             head_r=e['head_r'] * k, head=head, joint_z=jz, feet=feet)
    return e


def _rot_pt(v, ax, t):
    return v * np.cos(t) + np.cross(ax, v) * np.sin(t) + ax * np.dot(ax, v) * (1.0 - np.cos(t))


def curl(points, depth=None, curls=None, palm='toward', spread=None, pack=0.0):
    """Bend fingers of a hand pose in 3D and give back the new 2D joints and depth, for poses you have no picture
    of: start from any hand you have (an open palm is easiest) and close it.

    points -- (21, 2) joints; depth -- (21,) as detect_hand gives it (smaller = nearer), default flat (0).
    curls  -- {'index': (knuckle, middle joint, end joint) degrees, ...}; a single number bends all three
              joints by that much. Positive bends the finger toward the palm side; the thumb's first angle is
              at its base (joint 1) and it folds across the palm toward the little finger.
    palm   -- 'toward' when the palm faces the viewer (bent fingers come toward us), 'away' for the back of
              the hand (bent fingers go behind it).
    spread -- lateral abduction in degrees: scalar splays outward away from the middle finger (negative draws
              fingers together), or dict {'index': deg, ...} (positive toward the thumb side).
    pack   -- 0..1: draws curled fingers gently inward toward the middle finger and cups the outer metacarpals
              into a fist arch while preserving all 3D bone lengths.
    Returns (points, depth)."""
    P = np.asarray(points, float)
    z = -(np.zeros(21) if depth is None else np.asarray(depth, float))     # +z toward the viewer
    X = np.column_stack([P, z])
    n = np.cross(X[5] - X[0], X[17] - X[0])
    n = n / max(np.linalg.norm(n), 1e-9)
    if (n[2] < 0) == (palm == 'toward'):
        n = -n
    if abs(n[2]) < 1e-6:
        n = np.array([0, 0, 1.0 if palm == 'toward' else -1.0])
    pack_val = float(pack) if isinstance(pack, bool) else float(pack or 0.0)
    r_t = X[5] - X[17]
    r_t = r_t - n * np.dot(r_t, n)
    r_t = r_t / max(float(np.linalg.norm(r_t)), 1e-9)
    if spread is not None or pack_val > 0.0:
        ax_p = X[9] - X[0]
        ax_p = ax_p - n * np.dot(ax_p, n)
        ax_p = ax_p / max(float(np.linalg.norm(ax_p)), 1e-9)
        ax_s = n if np.dot(np.cross(n, ax_p), r_t) >= 0 else -n
        if spread is not None:
            if np.isscalar(spread):
                s_map = {'thumb': float(spread), 'index': float(spread), 'middle': 0.0,
                         'ring': -0.8 * float(spread), 'little': -1.4 * float(spread)}
            else:
                s_map = spread
            for f, deg in s_map.items():
                if not deg:
                    continue
                idx = FINGERS[f]
                t = np.deg2rad(float(deg))
                for m in idx[1:]:
                    X[m] = X[idx[0]] + _rot_pt(X[m] - X[idx[0]], ax_s, t)
        if pack_val > 0.0:
            curl_factor = {}
            for f in ('index', 'middle', 'ring', 'little'):
                ang = (curls or {}).get(f, 0.0)
                angs = (float(ang),) * 3 if np.isscalar(ang) else tuple(float(a) for a in ang)
                curl_factor[f] = float(np.clip((angs[0] + angs[1]) / 160.0, 0.0, 1.0) * pack_val)
            # cup ring & pinky metacarpals slightly forward around wrist-knuckle hinge axes (preserves HAND_EDGES)
            for pivot_kn, start_j, c in ((9, 13, 4.0 * curl_factor['ring']),
                                         (13, 17, 4.0 * curl_factor['little'])):
                if c <= 0:
                    continue
                h_ax = X[pivot_kn] - X[0]
                h_len = float(np.linalg.norm(h_ax))
                if h_len > 1e-9:
                    h_ax = h_ax / h_len
                    if np.dot(np.cross(h_ax, X[start_j] - X[0]), n) < 0:
                        h_ax = -h_ax
                    t = np.deg2rad(c)
                    for m in range(start_j, 21):
                        X[m] = X[0] + _rot_pt(X[m] - X[0], h_ax, t)
    for f, ang in (curls or {}).items():
        idx = FINGERS[f]
        angs = (ang,) * 3 if np.isscalar(ang) else tuple(ang)
        for j, a in zip(idx[:3], angs):
            k = list(idx).index(j)
            d = X[idx[k + 1]] - X[j]
            d = d / max(np.linalg.norm(d), 1e-9)
            # the thumb folds across the palm (toward the little finger's knuckle) as much as forward
            if f == 'thumb':
                acr = X[17] - X[j]
                acr = acr - d * np.dot(acr, d)
                acr = acr / max(np.linalg.norm(acr), 1e-9)
                tgt = 0.6 * n + 0.8 * acr
            else:
                tgt = n
            ax = np.cross(d, tgt)
            if np.linalg.norm(ax) < 1e-9:
                continue
            ax = ax / np.linalg.norm(ax)
            t = np.deg2rad(a)
            for m in idx[k + 1:]:
                X[m] = X[j] + _rot_pt(X[m] - X[j], ax, t)
    if pack_val > 0.0:
        # Roll curled outer fingers gently inward around the palm axis ax_p (moves flexed joints toward middle finger)
        ax_cup = ax_p if np.dot(np.cross(ax_p, n), r_t) >= 0 else -ax_p
        for f, roll_deg in (('index', -12.0), ('ring', 8.0), ('little', 12.0)):
            ang = (curls or {}).get(f, 0.0)
            angs = (float(ang),) * 3 if np.isscalar(ang) else tuple(float(a) for a in ang)
            c_p = float(np.clip((angs[0] + angs[1]) / 140.0, 0.0, 1.0) * pack_val)
            if c_p <= 0:
                continue
            idx = FINGERS[f]
            t = np.deg2rad(roll_deg * c_p)
            for m in idx[1:]:
                X[m] = X[idx[0]] + _rot_pt(X[m] - X[idx[0]], ax_cup, t)
    return X[:, :2].copy(), -X[:, 2]


def save(path, hand=None, head=None, **extra):
    """Write poses as JSON you can edit by hand: hand points as [[x, y], ...] in joint order."""
    def plain(v):
        if isinstance(v, np.ndarray):
            return np.round(v, 2).tolist()
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return float(v) if isinstance(v, np.floating) else v
    out = {k: plain(v) for k, v in dict(extra, hand=hand, head=head).items() if v is not None}
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)


def load(path):
    """Read a save()d pose; point lists come back as arrays."""
    with open(path) as fh:
        J = json.load(fh)
    for k, v in J.items():
        if isinstance(v, dict):
            J[k] = {kk: (np.asarray(vv, float) if kk in ('points', 'depth') else vv) for kk, vv in v.items()}
    return J


def overlay(img, hand=None, head=None, path=None, colour=(0, 110, 255)):
    """Draw detected hand joints and the engine head built from head_params over the picture (for checking)."""
    from PIL import ImageDraw
    im = _image(img).copy()
    dr = ImageDraw.Draw(im)
    w = max(2, im.width // 500)
    for hd in ([] if hand is None else hand if isinstance(hand, list) else [hand]):
        P = np.asarray(hd['points'] if isinstance(hd, dict) else hd, float)
        for a, b in HAND_EDGES:
            if not np.isnan(P[[a, b]]).any():
                dr.line([tuple(P[a]), tuple(P[b])], fill=colour, width=w)
        for i, p in enumerate(P):
            if not np.isnan(p).any():
                dr.ellipse([p[0] - 2 * w, p[1] - 2 * w, p[0] + 2 * w, p[1] + 2 * w],
                           fill=(255, 40, 40) if i in (4, 8, 12, 16, 20) else (255, 160, 0))
    for hp in ([] if head is None else head if isinstance(head, list) else [head]):
        from . import sketch
        h = sketch.head(None, hp['c'], hp['r'], turn=hp['turn'], tilt=hp['tilt'], nod=hp['nod'], draw=False)
        c, r = h['cranium'] if 'cranium' in h else (hp['c'], hp['r'])
        dr.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=colour, width=w)
        dr.line([tuple(p) for p in h['jaw']], fill=colour, width=w)
        if len(h['centre']) > 1:
            dr.line([tuple(p) for p in h['centre']], fill=(0, 200, 120), width=w)
        for k, pts in h['lines'].items():
            if len(pts) > 1:
                dr.line([tuple(p) for p in pts], fill=(0, 200, 120), width=max(1, w // 2))
        for k in ('eye_l', 'eye_r', 'nose', 'chin'):
            p = h[k]
            dr.ellipse([p[0] - 2 * w, p[1] - 2 * w, p[0] + 2 * w, p[1] + 2 * w], fill=(255, 40, 40))
    if path:
        im.save(path)
    return im


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python -m manga.pose', description=__doc__.split('\n')[0])
    ap.add_argument('image')
    ap.add_argument('--hand', action='store_true', help='find a hand')
    ap.add_argument('--head', action='store_true', help='find a face and read its angles')
    ap.add_argument('--box', type=float, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'), help='search inside this box')
    ap.add_argument('--out', help='overlay picture to check the result')
    ap.add_argument('--json', help='write the pose here (edit it by hand if needed)')
    a = ap.parse_args(argv)
    if not (a.hand or a.head):
        a.hand = a.head = True
    hand = detect_hand(a.image, a.box) if a.hand else None
    face = detect_head(a.image, a.box) if a.head else None
    hp = head_params(face) if face else None
    if a.hand:
        print('hand:', 'none found' if hand is None else
              f"{hand['side']} score {hand['score']:.2f} ({hand['hits']} of 9 tries)")
    if a.head:
        print('head:', 'none found' if hp is None else
              ' '.join(f'{k} {v:.2f}' for k, v in hp.items() if k in ('turn', 'nod', 'tilt', 'r', 'fit')))
    close()
    if a.out:
        overlay(a.image, hand, hp, a.out)
    if a.json:
        save(a.json, hand=hand, head=hp)


if __name__ == '__main__':
    main()
