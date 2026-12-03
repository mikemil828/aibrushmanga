# Anime proportions, measured

Why: drawn without a reference, the smiling girl (examples/smiling_girl, round 1) came out far from what a model
draws for the same description. The body pose library is read from photos of real people and `sketch.head` is a
Loomis head, so a no-reference figure had a person's proportions with guessed anime features. This folder
measures what anime figures actually look like, and `manga/proportions.py` turns the medians into defaults.

## How

1. 20 figures generated in ComfyUI (Krea 2 anime model, then the manga img2img pass, DWPose on the colour image):
   12 full-length (front, three-quarter, side; uniforms, dress, hoodie, yukata, gym clothes, one boy) and 8
   waist-up or head shots. Prompts and recipe: the `comfyui-references` notes; the pictures are in project files
   `manga/proportions/` (contact sheet and per-picture point overlays).
2. `python3 measure.py DIR [OUT]` reads each `NAME_colour_*.png`, `NAME_manga_*.png`, `NAME_pose_*.json` and
   writes `measurements.json`, every length in head heights (crown of the hair to chin, as artists count "heads
   tall") or face widths. DWPose found no person in 7 of the 8 close-ups, so the face numbers come from the
   full-length pictures.
3. Medians (girls; widths from the front views) became `proportions.ANIME`.

## What the references say, against round 1 (same head height)

| | anime median (range) | round 1 |
|---|---|---|
| torso, neck to hips | 1.64 heads (1.47-1.85) | 1.72 |
| shoulders, joint to joint | 0.90 (0.78-1.07) | 1.06 |
| width just below the shoulders | 1.41 (1.29-1.71) | 1.57 |
| forearm width | 0.235 (0.19-0.28) | 0.11 |
| thigh / torso | 0.89 | 0.76 (library) |
| heads tall | 6.3 (5.8-7.0) | ~5.5 (library legs) |
| eye line from the crown | 0.61 (0.56-0.64) | 0.54 |
| eyes to chin | 0.39 (0.36-0.44) | 0.46 |
| hair width / face width | 2.4 (2.0-3.3) | 1.9 |
| silhouette line | ~0.008 heads | 0.016 |

So the head was not too small (the torso matches); what was off is the face (eyes too high, lower face too
long), arms half as thick as they should be, shoulders 10-18 % wide, legs short, hair too narrow, lines twice
as heavy. The first comparison against the wave reference overstated the shoulders, because that reference is
a three-quarter view.

## Using it

```python
from manga import pose, proportions as pr, sketch
b = pr.fit_body(pose.body_pose('wave', at=(700, 1450), torso=733))
with pr.anime_face():
    sketch.body(sh, b)          # bones at anime lengths, body volumes apart from the head, thick arms
b['H'], b['widths'], pr.line_px(b['H'])
```

`demo.py` draws library vs preset side by side (`proportions.png`). examples/smiling_girl/draw_r3.py is round 1
redrawn with the preset.

Not measured well: leg thickness (the two legs touch, so `shin_w` runs on), eye height (DWPose's lids sit too
close on anime eyes; the picture-based reading is noisy), line weight (screentone dots count as lines).
