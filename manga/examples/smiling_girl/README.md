# Smiling girl, no reference (2026-12-03)

A test of how the engine draws a character with no reference image, using the newer construction tools:
the body pose library (`pose.body_pose('wave')` and `sketch.body`, the 3D mannequin), `sketch.head`, the hand
pose library (`pose.hand_pose('wave')`, `sketch.hand`, `hand.ink`), `face.manga_iris` / `face.open_mouth` /
`face.blush`, `hair.radial_flow` / `hair.strands`, `effects.halo` and Humanize (strength 0.15).

    python3 thumbs.py     # thumbnails.png: three readings of the wave pose (B chosen)
    python3 draw.py       # about 15 s: sketch.png, page.png, page.jsonl, sketch-under-ink.png

The plan is written at the top of `draw.py`. `HUMANIZE=0` draws without the hand; `STAGE=sketch` stops after
the pencil construction.

## Weak spots

- Brows over the fringe read as thin lines tangled with the bangs; the fringe clumps are thin and spiky.
- The iris is cut flat at the bottom by the raised lower lid; the far eye's lash flick runs into the side lock.
- The hand is cylinders on a slab palm (no knuckles, nails or the curve of the thumb's base); the thumb reads
  almost like a fifth finger.
- Arms are plain tubes: no elbow or wrist shape; the hanging arm is long and stiff.
- The torso is a long box with little form (no chest or waist shape), faint folds, a pillow-shaped hem.
- The long hair is two flat slabs falling straight, no clumps or movement; the crown's light ring is scribbly.
- The background is a flat gradient.
