# Pose to construction

Hands and heads drawn from joints and angles, so a pose you have no drawing of can still start from a sound
construction. Uses Michael's hand-pose and head-angle sheets in `manga/references/` (all rights reserved; see
`REF-LICENSE.txt`) only as a source of joints and angles.

    python3 manga/examples/pose_construction/demo.py     # about 15 s with mediapipe, 5 s without

- `hands.png`: one open hand, its 21 joints marked by hand on the sheet (`poses.json`), bent with `pose.curl` into
  relaxed, pointing, peace and fist. Each is built by `sketch.hand` (pencil, shown in blue) and inked by
  `hand.ink`.
- `heads.png`: the head-angle sheet with the engine head (`sketch.head`) rebuilt at the angles `pose.head_params`
  reads, from four marked points per face (blue) and from the detector (green). `heads_pencil.png` draws the
  same three heads alone, as the start of a new drawing.
- `detected.png`: what the hand detector (MediaPipe) finds on the six reference hands.

## How to use it for a new drawing

1. Get the pose. A photo of your own hand or face, a posed 3D doll, or a DWPose/OpenPose run in ComfyUI
   (`pose.from_openpose('pose.json')`) all work. `python -m manga.pose photo.png --out check.png --json pose.json`
   writes an overlay to check and a JSON to correct by hand when the detector slipped.
2. For a hand: `P = pose.place(points, centre, size)`, then optionally `P, z = pose.curl(P, z, {...})` to bend
   fingers. Then `h = sketch.hand(sh, P, depth=z)`, look at the pencil, and `hand.ink(sh, h)`.
3. For a head: `p = pose.head_params(face)` (or give `eye_l`, `eye_r`, `nose`, `chin` points), then
   `sketch.head(sh, c, r, turn=p['turn'], nod=p['nod'], tilt=p['tilt'])`. For one artist's faces, pass
   `level=` the `ratio` of their straight-ahead face: their nose height otherwise reads as a nod.

## What the detector does on drawings (2026-12-02)

- Hands: it finds something in all six boxes, but only the relaxed hand is right joint by joint. The peace
  sign and pointing are partly right. The open palm, fist and pencil grip are wrong, so their joints are
  marked by hand.
- Faces: it finds the front, three-quarter and looking-up faces, and reads their turns close to the marked
  points (front 0.06 against 0, three-quarter -0.43 against -0.53). It misses the profile, and the back
  views have no face.

## Weak spots

- The hand now includes finger pads, tapered tips, seamless webbing, wrist cuff, nails, knuckle bumps, dorsal tendons and
  palm creases (`sketch.hand`, `hand.ink`), though extreme perspective foreshortening and secondary skin folds still benefit
  from a drawn reference when available.
- `pose.curl` supports lateral spreading (`spread=`) and fist finger packing (`pack=`), while thumb opposition still uses
  one approximate across-the-palm hinge axis.
- `sketch.head` nods only to 30 degrees, and the looking-up face goes past that. `head_params` flags it as
  `past_limit` and holds the nod at the limit.
- The nod of the three-quarter face (-0.9 from the marked points, -0.3 from the detector) depends on where
  the chin is marked. Reading nods from four points is the least reliable part.
