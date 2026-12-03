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

## Round 3: no reference again, with the measured anime proportions (`draw_r3.py`)

Round 1's code with only what 20 generated anime figures measured changed (manga/proportions.py, see
examples/proportions/README.md): bones fitted to anime lengths, the anime face (eyes lower, short lower face,
wider almond eyes), forearms 0.235 heads wide, a bigger hand, black hair as wide as the references' with a sheen
ring, thinner ink. `python3 draw_r3.py` (~18 s) writes `page-r3.png`.

Weak spots (round 3):
- the pose is still the library's 'wave': arm out to the side in the picture plane, body square on; the
  references turn the body three-quarter and bring the elbow down in front (the biggest gap left);
- eyes read narrow and sleepy at page size; the iris is cut by both lids;
- the hair's white strands still meet in a star near the crown;
- blouse, collar and skirt are round 1's flat shapes; no fabric volume;
- the hand and arms are still tubes and a cylinder hand.

## Round 4: round 3 with a three-quarter wave pose (`draw_r4.py`)

A new body pose, `wave_three_quarter` (library pose 53), read by DWPose from the generated full-length waving
girl (examples/proportions, `full_34_wave`) with the waving arm's joints marked by hand (DWPose put both wrists on
the raised hand). Body turned three-quarter, hand beside the face, the far arm out at the hip with a relaxed hand.
`proportions.fit_body` now places the head in the picture plane (the pose's head direction is mostly depth, which
sat the head on the shoulders). `python3 draw_r4.py` writes `page-r4.png`.

Weak spots (round 4):
- the raised arm's sleeve makes a bump where the upper arm meets the shoulder;
- the far hand is splayed and claw-like (the library hand, mirrored, not drawn for a hanging arm);
- the eyes look to the viewer's right while the face turns left;
- blouse, collar and skirt are still round 1's flat shapes; no fabric volume or folds;
- arms are still tubes, the near hand still a cylinder hand.

## Round 5: eyes and mouth read off the reference (`draw_r5.py`)

Michael: neither the eyes nor the mouth looked like the ComfyUI reference. Round 4 built both from the Loomis
head's lid curves (box-shaped openings with a lower lid all along, a grin with a teeth band). Round 5 draws them
as shapes measured on `ref/ref-manga.png` (head 427 px), tilted with the head and narrowed for the far eye:
- eye: a round arch over a flat bottom, 0.17 heads wide; a heavy upper lash (0.025 heads) running into a wing
  past the outer corner; no lower lid, only a short thin lash at the outer bottom; a big iris black in its top
  half fading to grey, a large pupil and one round catch-light; a thin crease; thin brows under the fringe;
  the eyes 0.30 heads apart;
- mouth: a sideways "D" 0.18 heads wide and 0.14 tall, the far corner pointed, a black upper lip line thickening
  into a wedge there, a sliver of teeth, the inside flat light tone, no tongue;
- nose: a short tick a third of the way from the eyes to the chin.

Then the jaw: `proportions.anime_face` now narrows sketch.head's cheeks and jaw into the anime V chin
(`V_JAW`, read off the front-view close-up: face 0.59 heads wide at the eye line, 0.49 halfway to the chin,
0.34 at three quarters, 0.17 at nine tenths, where the person's jaw is 0.61, 0.54, 0.45, 0.26; `jaw=None` keeps
the old one). Gaps between the hair masks beside the eyes, which the halo painted paper, now go black.

Then: the iris tone at 85 lpi (60, 85, 100 and noise tried side by side: 85 reads as smooth grey at page size;
`face.manga_iris` takes `kind=` now); the lash may run 0.2 R past the face's edge into the hair (cut at the
edge it ended in a block); the cheeks 0.95 of the preset's width here (`JAW_K`), which keeps the face from
looking broad in the three-quarter view.

Weak spots (round 5): no tone on the face (the reference has soft blush and a grey nose tip); the hair's outer
edge has a jog beside the far cheek; the near eye's wing tip is still a little heavy.
