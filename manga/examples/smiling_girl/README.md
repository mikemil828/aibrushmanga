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

## Round 2: drawn over a generated reference (`draw_ref.py`)

Round 1's weak spots all came from building the figure out of construction shapes. Round 2 keeps the pose
(three-quarter, waving her right hand, open smile, long black hair, summer sailor uniform) but draws it over a
reference generated in ComfyUI (Krea 2 anime model, then an img2img manga pass at denoise 0.65): `ref/ref-colour.png`
and `ref/ref-manga.png`, pick `wave_34` seed 812. It is no longer a no-reference test.

How each part is drawn (`python3 draw_ref.py`, ~25 s, writes `page-r2.png`):
- lines: the manga version's line art traced as pen strokes (`trace.ink_line_art`), minus the filled masses and a
  5 px band inside the silhouette, which `prep.ink_outline` inks on its own with weight that follows the light;
- hair: `hair.draw` on the **manga** version's values (85 % of its hair is under 0.25, so the black rule makes it
  solid black with scratched strands; drawing it from the colour values made it grey);
- eyes: iris discs read off the colour picture (`IRISES`) and hung from the upper lid, the lash band from the dark
  outside the disc plus the lid line across its top, `face.manga_iris` with solid 0.42 / fade 0.95 / peak 0.72;
- mouth: inside split at its median value (darker black, lighter = tongue in tone), teeth paper;
- collar mid tone with paper stripes, scarf black, skirt black with each pleat one scratched white line along
  the manga version's light streak; skin shadow one line-tone step, blouse shade a smoothed light stipple.

Weak spots (round 2):
- the hair ends behind the arm are blobby, not tapered, and one wisp sticks out sideways;
- the blouse's shade shapes are still traced colour patches (one has a hole), not decided folds;
- line weight on the traced interior lines is even; the hand has few lines (no knuckle or nail marks);
- the fringe has a white gap along its edge where the halo meets the face;
- eyes and irises are placed by hand (`IRISES`), so a new reference needs them read off again.
