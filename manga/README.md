# aibrush manga: an ink engine for manga pages

This fork adds a manga mode next to the oil engine in `движок/`. It draws in black ink on paper: nib pens with pressure and taper, hatching, screentone, white-out, focus lines, speed lines, flash and ruled panel borders. Every call goes into a JSONL journal, and the journal can be replayed at any scale. A page drafted at 8 px/mm can be re-rendered for print at 16 or 24 px/mm with the same strokes.

It is a separate package because ink needs none of the oil physics (wet mixing, paint relief, lighting). It keeps the parts of aibrush that carry over: pressure paths, a stroke journal, replay at scale, and stencil-style masks. It also follows the same advice: decide first, then draw.

Requires Python 3.10+, NumPy, SciPy and Pillow (`pip install -e .`, or `pip install -e ".[dev]"` for tests and linting). Once installed, every CLI tool is available as either `python -m manga.<tool>` or `manga <tool>` (`manga --help`).

> **Provide a reference image for the best results.** The engine is at its best when it works from a
> drawing or illustration you supply (your own art, or art you have the rights to): the figure's shapes,
> materials and lines come from the reference, and the inker's decisions (pens, tones, blacks, cleanup)
> go on top, as in `examples/pool_page/`. Figures drawn without a reference, from coordinates alone, come
> out stiff and simplified, so they are not included as examples.

## House style: the published-manga look

Since 2026-11-29 the look to draw in is the one of published manga, and the references from now on are chosen
to match it. When a reference is coloured art, translate it the way an inker does, don't convert every shade:

- Weight in few places: one continuous outline round the figure, heavier than the inner lines; the upper lash
  band the heaviest mark on the face; a few solid blacks, only where the reference is black.
- Skin and light surfaces stay paper. Shading is left out except the shadow under the chin and the one the hair
  casts, and a few flat tone values for form, with a drawn line or a gradual blend where tones meet.
- Eyes: mostly paper iris with a dark gradient at the top, a small pupil, catch-light and sparkle dots
  (`face.manga_iris`); the lower lid a few dashes (`face.lid_dashes`). The nose is one stroke.
- A white gap (kuchinuki) separates the figure from a patterned background (`effects.halo`).
- Hair (from Michael's hair and head-angle sheets, 2026-11-30): a dark stipple tone in a few flat steps, darker
  toward the underside and the back, solid black only where the reference is black; thin strand lines along the
  flow; the light as short white slivers lying along the strands (`manga.hair`).
- Pure paper only where the reference is white; use the full contrast range (`manga.checks` measures it).
- Near-black is dense stipple, not solid black (Michael's references, 2026-12-04): where the reference is very
  dark but drawn as packed dots (wet asphalt, night walls, dark hair masses), lay `tone(kind='stipple')` at 0.85
  to 0.96 (`Frame.lay(..., kind='stipple')`); the dot screen stops at about 0.84 before it clogs. Solid black
  stays for what the reference fills solid. A solid black cut from a soft dark area takes that area's ragged
  edge with it (the city road's black read as a row of tombstones); a dense stipple keeps the soft ends.

**Going back to the old look.** The older colour-art look (every shade of the reference becomes tone) is kept, not
removed. Put `[look]` / `style = "cel"` in `manga/settings.local.toml` (see "Your own style settings"), or run a
script with `STYLE=cel`; `python -m manga` shows which look is in effect. Scripts read it with
`manga.settings.look()`. The branch `look-cel-v1` keeps the last commit where the old look was the default.

The expressions-grid, cherry-blossom, samurai-duel and neon-city examples draw this way by default (`STYLE=manga`).
Hair as flow (`manga.hair`), flat tone steps (`manga.flat`) and manner measurement (`manga.manner` / `tools.manner`)
are built. Older environment panels (forest path, rice field) still carry the earlier tone-by-value look and will need
a pass when new references arrive.

## Quick start

```python
from manga import Sheet, hatch, tone, effects

sh = Sheet(2056, 2912, px_per_mm=8, journal='page.jsonl')        # B4 manga page
rows = effects.layout(2056, 2912, [(1, [1]), (1, [1.5, 1])])        # panel polygons
p = rows[0][0]
with sh.clip(p):                                                    # everything inside is cut to the panel
    sh.stroke([(200, 300), (600, 260), (900, 320)], pen='g_pen', pressure=0.8)
    tone(sh, p, level=(0.3, 0.0, (0, 100), (0, 600)), lpi=32)       # gradient dot tone
    effects.focus_lines(sh, (1000, 500), (200, 120), (100, 100, 1950, 900))
effects.border(sh, p)
sh.png('page.png')
sh.close()
```

Replay larger for print: `python -m manga.replay page.jsonl --scale 3 --out page_print.png` (add `--bw` for pure 1-bit).

For a home or office laser printer, render for its resolution and print the PNG at 100 % ("actual size"):
`python -m manga.replay page.jsonl --dpi 600 --fit letter --bw --out page_600dpi.png`. `--dpi` snaps every
screen to a whole-pixel cell with a fixed threshold order, so all dots come out the same; an unsnapped 1-bit
screen has dots of slowly drifting shape, which a laser printer shows as a woven pattern. `--fit` (letter, a4,
b4, legal) shrinks the page to the paper; leave it out to print at the page's own size.

To see what your own printer does to the engine's lines and tones, print the test page and scan it back:
`python -m manga.printtest make --out printtest.png` (Letter, 600 dpi, 1-bit) holds blunt lines from 0.03 to
1.2 mm (horizontal, vertical, diagonal, and white lines in solid black), every pen at five pressures, dot tones at
42 to 70 lpi, line and noise tones in 13 steps, gradients, hatching, solid black and paper white, two overlapping
tones (moiré), pixel gratings and lettering sizes. Print it at 100 %, scan at 600 dpi grayscale with auto
corrections off, then `python -m manga.printtest analyze scan.png --out report` finds the four corner marks (any
way round on the glass), checks the print scale, and writes `report.txt` (tone gain, lines that vanish, white lines
that fill in, pen widths), `measurements.csv`, `curves.png` and file-against-scan `compare-*.png` crops.

## Your own style settings

Line thickness, hatching, screentone, hard or soft shadow edges, panel borders and paper colour all have defaults
in `manga/settings.default.toml`. So do line art traced from a reference (overall weight, thinnest line,
evenness), how much detail becomes line, how colours read as darkness, the tone palette, the eyes (solid black,
fade, pupil, sparkles, lid shadow), brows, closed eyes, blush, speed/focus/flash lines and lettering. Don't edit that file, since `git pull` replaces it. Instead create
`manga/settings.local.toml` (git ignores it, so a pull never touches it) and copy in only the lines you want to
change:

```toml
[lines]
width_scale = 1.3      # every pen 30 % heavier

[pens.g_pen]
max_mm = 1.1           # or change one pen

[hatch]
spacing_mm = 0.5       # denser hatching
layers = [[0.2, 0.0], [0.5, 90.0]]   # two directions at most

[tone]
soft_mm = 2.0          # soft shadows: tone fades out over 2 mm at its edge (0 = hard, knife-cut edges)
```

`python -m manga` lists the settings in effect and the files they came from. To keep several styles, put each in
its own file and pick one with `MANGA_SETTINGS=styles/noir.toml`, with `--settings styles/noir.toml` on any
script that imports manga, or with `manga.settings.use('styles/noir.toml')` in code. Files are laid on in that
order: defaults, local file, the environment variable, the flag, then code. Settings are only defaults, so a value
passed in a call (`hatch(..., spacing_mm=0.7)`) always wins. Journals store the values a page was drawn with, so
`manga.replay` redraws an old page exactly, whatever your settings are now. A misspelt name prints a warning.
`[tone] soft_mm` applies to every tone; for soft shadows only, pass `soft_mm=` in the shadow's own `tone()` call.

## Humanize: a hand draws the lines

Engine strokes are exact: each goes through its points as a perfect curve. `manga/humanize` (ported from the oil
engine's hand module, `движок/рука`) gives every ink line to a simulated hand instead. A stroke becomes a chain of
ballistic throws toward a few targets, swung around a wrist pivot. The line comes out with a slight arc, falls a
little short or overshoots, cuts a corner when the hand is fluent, and its pressure rocks (a pull toward you is
heavier). The hand warms up, tires, gets careful after a miss, and lays each line against the lines already
there, so hatching and outlines drawn in pieces drift together instead of apart.

It is **off by default**, and when it's off every page is byte for byte what it was. There are two ways to use it:

```python
sh.humanize()                                   # live: this sheet's strokes from here on (strength 0.15)
sh.humanize(strength=0.1, parts={'eyes': 0.1})  # per-sheet overrides
```

```
python -m manga.humanize page.jsonl hand.jsonl [--strength 0.15] [--person 2] [--part eyes=0.1] [--pen maru=0.5]
python -m manga.replay hand.jsonl --out page.png
python -m manga.humanize hand.jsonl back.jsonl --strip     # the original journal again, byte for byte
```

The journal patch and live drawing give the same page. A humanized journal holds the hand's points, so replay
needs no hand, and each stroke keeps its planned points in `humanize_from`, so you can patch it again at another
strength. To turn it on for every page, put `[humanize] enabled = true` in `settings.local.toml`.

**Strength.** 0 is off and 0.15 is a quiet hand. By 0.3 the whole shape of a line comes from the hand. A line moves
at most `max_drift_mm` x strength (0.3 mm at 0.15). `person` picks the hand: the same number is the same artist on
every page.

**Gentle where it matters.** Each part of a drawing gets a share of the strength (`[humanize.parts]`): eyes
0.25, face 0.5, hair 0.8, body and background 1, speed/focus/flash lines 0.3. It also sets how collected the hand
is there (`[humanize.interest]`). Parts are named in three ways, and the innermost one wins:
- `with sh.part('eyes'):` around the code that draws them.
- `sh.part_map({'eyes': mask, 'hair': mask, 'face': mask})`, by place. Use it for line art traced in one call
  (`trace.ink_line_art` draws eyes, jaw and hair together). Each stroke belongs to the part most of its points
  lie in. `examples/expressions_grid` does this.
- automatically, from `face` helpers (irises, eye whites and closed eyes are `eyes`; brows, mouths and blush are
  `face`) and from `effects` speed/focus/flash lines (`effects`).

Fineliner and border pens are never moved (`[humanize.pens]`), and neither are straight blunt-ended lines such as
panel rules (`ruled = 0`). Tone, fills and white-out masks are not strokes, so they stay where they are. At high
strength, lines can come off the edge of their tone, and outlines traced in many short pieces can split. Keep the default strength for finished pages.

## Tools

| Module | What it does |
|-|-|
| `Sheet` | One ink-coverage buffer on paper. `stroke`, `fill` (solid black), `apply` (a precomputed layer), `clip` (panels, nestable), `png`. `mode='white'` turns any of these into white-out. `only(box)` makes the sheet work inside one box alone, for quick tries. `reserve(mask)` marks an area a hand-drawn part owns, and `trace.ink_line_art` leaves it alone afterwards. |
| `pens` | `g_pen` (thin at rest, flares under pressure), `saji`, `maru` (hairline), `brush` (rough edge, runs dry at the tail), `fineliner`, `marker`, `white`. Widths are in mm, and the entry and exit taper is automatic. Make your own with `Pen(...)` or `PENS['g_pen'].with_(max_mm=1.2)`. |
| `hatch` | Hatching and cross-hatching driven by a darkness map. Layers add directions only where the tone gets darker. Lines are hand-length pen strokes with small gaps and overlaps. `field=` bends them along a direction map. |
| `tone` | Screentone: `kind='dot'`, `'line'`, `'noise'` (sand) or `'stipple'` (pen stipple: evenly spread blue-noise dots, `stipple_mm` = dot spacing, 0.2–0.35 mm; coverage matches the level). `level` is a number, an array, or a gradient tuple. The grid is fixed to the sheet, so pieces cut from the same tone line up. `lpi` is physical: 50–65 for print, 27–42 for screen-size drafts. `mode='white'` scratches tone away. |
| `effects` | `focus_lines`, `speed_lines`, `flash`, `layout` (panel grid with manga gutters and slanted edges), `border`, `caption` (`vertical=True` for Japanese *tategaki*), `balloon` (`oval`, `thought`, `shout`, `whisper` speech balloons with curved/bubble tails and horizontal or vertical Japanese lettering), `halo`, `ink_visible` (a line inked only where it lies on a visible region, split into runs, stubs dropped; `geom.visible_runs` gives the runs). |
| `geom` | Geometry helpers for strokes and contours: `catmull` (spline smoothing), `resample`, `arclen`, `normals`, `simplify`, `smooth_noise`, `visible_runs`. |
| `prep` | Measuring a reference photo: `darkness` (lightness, or `mode='value'` so red and blue read as mid-tones), `orientation`, `ink_outline` (inks a shape's contour, heavier on the side away from the light), `xdog_lines` (contour guides for figures), `colour_original` (the colour image a screened reference was made from, lined up with it; `align_offset` checks the fit), `fold_tone` (cloth folds as tone from smooth lightness: the flat lit cloth stays paper). |
| `prep.ink_contour` | Inks chosen stretches of a shape's edge as hand-length strokes: a ridge where sky meets mountain, a cloud's lit underside, the top of a grove. `keep=` picks the stretches, `style=` varies pen and weight per stretch. |
| `trace` | `thin`, `trace` (one-pixel skeleton to paths), `ink_line_art` (line mask to tapered pen strokes + beta fills, respecting `Sheet.reserve`), `area_tones` (closed areas to stock tone levels). |
| `flat` | Flat-step tone shading: `flat_levels` (paper, *n* tones and black from a reference by the black/white rules), `lay` (even tone steps with optional `blend_px`), `report`. |
| `Frame` | A reference image placed on the page. `P`/`pts` map reference px to page px, `to_ref` and `page_box` map back and boxes across, `up`/`upm` scale arrays and masks, `lay` lays tone from reference-sized masks and levels, `poly`/`disc`/`line` draw hand-placed shapes given in reference px. |
| `nature` | Drawn vegetation: `blade`, `edge_grass` (blades along a bank's edges, leaning outward), `tufts`, `seedlings` (plants in water, with reflections), `clump_edge` (a mask's edge made into a row of bumps: moss, bushes), `moss` (small bump marks, denser toward the shade), `scallops` (an outline drawn as small arcs), `canopy` (foliage from a lightness map: flat tone steps, clumpy lit masses with leaf arcs on their lower sides, single drawn leaves where near), `rock` (a rock from a mask: lit planes cut into flat steps, thin lines on the plane borders, heavy outline away from the light, cracks, ground shadow; `poly_mask` makes the mask). `depth(y)` sets size and density by distance. |
| `hair` | A dark hair mass drawn as flow: `flow` (strand direction from the reference with a structure tensor, spread into textureless parts), `radial_flow` (strands falling from a crown point, without a reference), `strands` (tapered strokes along streamlines; `mode='white'` scratches light strands), `highlights` (each bright blob becomes one white sliver along the flow, tapered at both ends), `draw` (all of it: flat stipple steps by value, black only where the reference is black, calm white strands in the black, slivers). See `examples/head_angles`. |
| `checks` | Measures a finished drawing against its reference: `value_report` (share of solid black and pure paper against the reference, where the drawing is blacker or whiter than it should be, contrast range used), `value_grid` (cell-by-cell value and local contrast), `blend_check` (bare cuts: sharp steps between two tones with no drawn line on them; pass `lines=checks.line_mask(journal)` for an exact answer), `outline_check`, and `moire_check`. `python -m manga.checks drawing.png ref.png x0 y0 x1 y1 --journal=page.jsonl` prints the notes and writes `checks-overlay.png` (red too black, blue too white, orange bare cuts). |
| `manner` | Measure an inked sample's manner (`python -m manga.manner sample.png` or `tools.manner(sample)`): line width, stroke length, direction, grey palette, nearest engine pen, and `manner.compare(sample, drawing)`. |
| `strokes` | Audit a journal's strokes against a human hand (`python -m manga.strokes page.jsonl`): stroke counts per cell, speck count (shorter than three widths), pen distribution. |
| `review` | One command per review round (`python -m manga.review panel.py --build --print 2`): builds, then writes `review/round-N/` with tiles, before/after, checks overlay, outline gaps, moiré, stroke stats, and `report.txt`. |
| `gallery` | Visual regression gallery (`python -m manga.gallery check\|accept\|sheet`): redraws fixed fragments against committed baselines in `manga/tests/gallery/` and writes diff strips to `gallery-diff/`. |
| `city` | Drawn cities: `ruled_lines` (a reference's building edges as vertical, horizontal and vanishing-point segments; `mode='line'` thin dark lines darker on both sides, `mode='dark'` anything darker than around it), `rule` (ink them ruler-straight), `glow` (tone thinning out round a light), `stars`, `rain` (white streaks over dark, hairlines over light). From a redrawn manga reference: `lines_filled` (the lightness with its thin dark lines filled in, so frames and mullions don't blur into thick tone bands, and the lines' mask), `frames` (window frames, mullions and floor seams as segments to rule thin, trimmed, rain streaks on walls dropped), `reflect` (a shape's copy in a wet road: mirrored, squashed, broken into streaks), `glyphs` (a sign's white strokes, grey outlines and face tone). See `examples/neon_city`. |
| `cache` | `@cache.disk` keeps a slow pure function's results on disk (`.manga-cache/`, keyed on the module's source and the arguments); `cache.Script(__file__, 'street.py')` does it for a drawing script's own analysis, keyed on those files and the environment switches they read. `MANGA_CACHE=0` turns it off. `city.ruled_lines`, `city.stars`, and stipple calibration use it. |
| `water` | Still water: `calm_level` (line tone without streaks from things standing in it), `fill_under` (no halos around them), `mirror` (reflections), `ripples`. Use `angle=water.HORIZONTAL` for line tone. |
| `tools` | Working aids: `gridcrop` (a reference crop with a labelled grid, for reading coordinates), `fragment` (draw functions on a sheet that works only inside a box: exactly what the page has there, without drawing the rest), `quick` (one area of a whole drawing script, by page or reference box), `trio` (previous drawing, new drawing and reference cut to one reference box), `tiles` (drawing and reference cut into matching tiles), `compare` (drawn area beside the reference), `pin` (the page round a review comment pinned at x%, y%, beside the same area of the reference), `cut_parts` (what a panel edge or cut takes off a figure: a sawn-off finger shows up as a small loss from a big piece). `layers` (reference, drawing and masks side by side), `before_after` (a review round on one sheet), `strip` (one part of every figure in a grid), `probe` (colour and classes along a line), `keep` (save a script's masks when `DUMP` is set), `owners` (which stroke, fill or tone drew at a point, with the script line). |
| `sketch` | The pencil layer: `Sheet.pencil` draws on it (shown in non-photo blue with `png(..., sketch=True)` or `'only'`, replay `--sketch on`; never in the page or print files), `Sheet.erase` rubs part of it out, `Sheet.clear_sketch` drops it. Construction helpers: `head` (Loomis construction in 3D: cranium ball with flat side planes, ears, jaw, centre and feature lines, from facing us to a full profile and looking up or down; returns the eye, brow, nose, mouth, chin, ear and jaw points for inking), `ellipse` (loose freehand laps), `line` (ruled guide), `curve` (gesture), `hand` (21 joints to a palm slab, thumb base, tapered finger cylinders and joint circles, parts ordered by depth for `hand.ink`), `figure` (stick-and-bean body; with `depth=` and `feet=` from `pose.body_pose` it is built in 3D: ribcage and pelvis that turn with the shoulders and hips, with a centre line, spine and a line across the front, limbs as tapered tubes with cross-contours that round as a limb points at us, a ball at each joint, wedge feet, and whatever a nearer part covers left out), `body` (a `pose.body_pose` result drawn whole: the 3D figure and its head in one depth order, a limb behind the head left out and the head's lines rubbed out under an arm in front of it), `perspective` (horizon and rays from vanishing points). See `examples/pencil_sketch`. |
| `pose` | Pose from a picture, for drawing hands, heads and whole bodies in poses you have no drawing of. `body_pose(name, at=, torso=, mirror=)` gives one of 52 whole-body poses from the body library (`manga/pose_library/bodies.json`, read from reference photos by DWPose and MediaPipe): `joints` and their depth `joint_z` (each bone kept at its true length) and `feet` for `sketch.figure`, the head ball `head_c`/`head_r` and its angles `head` for `sketch.head` (None for back views), every point with its depth; `body_poses()` lists them, `examples/pose_library/bodies.png` shows them. `detect_body` reads a body (18 joints in OpenPose order, with depth) from a photo with MediaPipe Pose. `detect_hand` (21 joints, MediaPipe order, with depth) and `detect_head` (face landmarks) try several crops and sizes and keep the most confident; `head_params` turns a face, or four points you mark (eye centres, nose tip, chin), into `turn`, `nod`, `tilt`, centre and radius for `sketch.head` by fitting the engine head itself (`level=` reads nods against a level face of the same artist); `hand_pose(name, centre, size, mirror=)` gives one of 24 right-hand poses from the hand library (`manga/pose_library/hands.json`, read from reference photos; `hand_poses()` lists them, `examples/pose_library/library.png` shows them); `head_pose(name, mirror=)` gives one of 21 head angles from the head library (`manga/pose_library/heads.json`: turn, nod and tilt for `sketch.head`, plus the four face points they were read from; `head_poses()` lists them, `examples/pose_library/heads.png` shows them); `curl` bends the fingers of a known hand in 3D into new poses; `from_openpose` reads DWPose/OpenPose JSON from ComfyUI; `place`, `save`/`load` (JSON you can correct by hand), `overlay` to check. CLI: `python -m manga.pose picture.png --hand --head --out check.png --json pose.json`. Detection needs `pip install mediapipe` (optional; models download on first use) and is hit and miss on drawings: check the overlay. See `examples/pose_construction`. |
| `hand` | `ink(sh, h)`: ink a hand built by `sketch.hand`, each part's outline where nothing nearer covers it, the outer edge heavier than the lines inside, short joint creases. Returns the silhouette mask. |
| `face` | The parts an expression is made of: `brow` (a tapered solid shape; `ribbon_of` measures one from a mask), `iris` (cel layers, rim, streaks, pupil, catch-lights), `eye_white` (the lid's shadow), `open_mouth` (black inside, toned tongue with a darker core, paper teeth with shaded corners, one lip line), `blush` (slanted hatching), `blush_tone` (a graded tone that fades out at its edge), `gloom` (vertical line tone for dread), `sweat`, `closed_eye`, `closed_smile`, `round_iris` (a round manga iris drawn whole: one true-circle rim, dark outer band, light crescent with streaks, tall pupil, catch-lights, fine screen) with `reserve_iris` (keeps traced lines off it). See `examples/expressions` and `examples/cherry_blossom`. |
| `replay` | `python -m manga.replay journal.jsonl --scale S --out file.png [--bw] [--until N]`, or `--dpi 600 [--fit letter] --bw` for a printer |
| `printtest` | `python -m manga.printtest make` draws a Letter pen/tone calibration page at 600 dpi; `analyze scan.png --out dir` measures a scan of the printed page (scale, tone gain, line widths, white-line fill-in, pens) against the file. |
| `build` | `python -m manga.build examples/x/panel.py --print 2` (or `--dpi 600 --fit letter --bw`): runs the script with a new journal, swaps it in only when the run succeeds, then replays the print from it. Use it instead of running the script and the replay by hand, so the print always matches the drawing. |
| `quick` | `python -m manga.quick examples/x/panel.py --ref-box x0 y0 x1 y1 --out try.png [--old panel.png]`: one area of the drawing, as the full build would draw it, in a fraction of the time; with `--old`, the previous drawing, the try and the reference side by side. `--fast` also scales the reference arrays up for that area alone (`frame.window`): 2-3x faster again, near-exact (a few rain streaks or outlines can move); judge with it, check without before a final. |
| `settings` | `python -m manga` shows the style settings in effect; see "Your own style settings" above. `tone(..., soft_mm=2)` gives one tone a soft edge |
| `animate` | `python -m manga.animate journal.jsonl --out drawing.mp4 [--gif drawing.gif] [--seconds 20] [--order lines]`: a film of the page being drawn, replayed from its journal in drawing order; `--order lines` shows the pen lines first on bare paper, then the tones and blacks filling in under them. Needs ffmpeg. |
| `marks` | `python -m manga.marks marked.png [--script panel.py] [--base unmarked.png]`: reads the coloured lines and boxes someone drew on a page or reference and prints them as coordinates (page px, and reference px through the script's `FR`). A line comes out as its centre line, ready for `geom.catmull`; a closed mark as a box. `marks.find` and `marks.to_ref` do the same in code. |
| `variants` | `python -m manga.variants panel.py --set NAME=0.3,0.45,0.6 --ref-box x0 y0 x1 y1 [--ref ref.png] --out v.png`: one area drawn once per value of a module constant, labelled, side by side (with the reference last), so "darker" or "lighter" is settled in one look. |
| `blossom` | Small cherry blossoms drawn one by one: `find` (where the reference has a small flower and no traced outline), `draw` (five notched petals, seams, stamens, a toned heart; front to back so clusters overlap; `far=` makes distant ones a thin outline). |
| `texture` | Drawn surface textures: `weave_rings` (woven straw as staggered dash rings round a centre, heavier in shade). |

## Workflow that has worked

Gathered from every example so far (pool page, rice field, both expression panels, the pencil bust and its
six-angle sheet, the forest path, the cherry-blossom girl, the samurai duel) and grouped by stage. The example a point came from is in brackets.

**Before drawing**

1. **Decide first, in writing.** Put the plan at the top of the script: what is primary, which pen and tone each
   part gets, what is drawn by hand. The rice-field plan is a good template. Work in `examples/<name>/` from the
   start, so there is nothing to copy over later.
2. **With a reference: map regions, then read coordinates.** Colour tests first (`prep.py` in each example),
   hand polygons for what colour can't separate (a sunlit slope as bright as the sky, a figure). Read points with
   `tools.gridcrop` at 4-6x and place shapes with `Frame.poly`/`Frame.line`. Fix in reference coordinates
   (`Frame`, `to_page`), never page pixels, so a fix survives a layout change. [pool, rice]
3. **Without a reference: pencil first.** Two or three pose thumbnails, pick one, construct it with
   `sketch.head`/`figure`, look at `png(..., sketch='only')`, then ink along the returned points and check
   `sketch=True` for where the ink wandered. [pencil]
4. **A character seen from more than one angle is built in 3D, part by part.** Hair, locks, torso and clothes go
   on the construction as 3D points or surfaces (head units: x across, y down, z toward us), projected with the
   head's own turn (`sketch.head` returns `project` and `facing`). Anything placed as a 2D shape for one pose
   breaks at another: a flat hair hem bulged out like an ear, a collar stuck out like horns. Clothes lie on the
   body's surface (the collar on stacked torso sections), so they wrap round it. [angles]

**Reading the reference**

5. **Ask colour once, then stop.** `tools.probe` samples a line across a feature; if the classes overlap there,
   no threshold will separate it. Make it point data in reference px and say so. [expressions]
6. **Shape before colour, and the reference's own borders.** A closed shape (iris, open mouth) is the hull of its
   pieces, split by position; `face.iris_to_rim` fills to the drawn rim. A shadow comes from the part that casts
   it only (`face.eye_white` takes the lash band). [expressions, grid]
7. **Try detection without drawing.** `tools.run_until(script, marker)` returns the masks in seconds; print a line
   of stats per detection, and gate on context (an amber core with an eye white beside it) rather than colour.
   Where two zones meet, decide the owner by what lies beside it. [grid]
8. **Hand shapes beat colour for structure; local contrast beats thresholds for small things.** Colour could not
   part dark trunks from dark canopy, nor find the light shafts: trunk rows and shafts read off `gridcrop` worked
   every time. Small features (sun flecks on bark) are found by "lighter and warmer than their surroundings"
   (`L > blur(L, 8) + 0.07`, `R > B`), not by a fixed lightness. [forest]
9. **Look at the reference before closing a gap or cutting a panel.** A tidy fill can hide something real (the
   deck between her legs); `tools.cut_parts` shows what a panel edge saws off (the thumb). [pool]

**Drawing**

10. **Put the weight in a few places.** Black for the few things that should hold the eye (too much makes the
   background jump forward); one continuous outline round the figure, heavier than inner lines; the upper lash
   band the heaviest mark on a face. Leave the colour art's shading out: skin stays white except the shadow under
   the chin and the one the hair casts; the nose is one stroke (`face.manga_iris`, `face.lid_dashes`, and
   `effects.halo` to cut a figure off a patterned background). An expression is brows, eyes and mouth, so check
   it at thumbnail size. [rice, pool, published page]
11. **Draw, don't trace, anything made of many small things** (grass, thatch, hair strands): one tapered stroke
    each (`nature`), and watch the count. A brow is one stroke, thick to thin (`face.brow_stroke`). Gradients are
    graded tone (`face.blush_tone`), not bands. [rice, grid, expressions]
12. **One visibility rule, for every part.** A part is drawn where its surface faces us (`facing(normal) > 0`) or
    stands clear of what is in front, and nothing of it past the outline of what hides it (the far eye stays
    inside the cheek; clip with an eroded face mask). Most bugs on the angles sheet were one part skipping this.
    [angles]
13. **Lines along an outline: ink only the visible runs.** `effects.ink_visible(sh, pts, visible, margin=...)`
    splits a line where it leaves the region, drops stubs, and never bridges a gap. `margin > 0` lets a strand
    taper out just inside a shape instead of stopping dead at its edge; `margin < 0` is a tolerance band for an
    edge that follows another shape's border. [angles]
14. **One owner per pixel; keep features as data.** When a helper draws a part, take its area out of the traced
    passes, and lay every paper ring before any ink. Keep hand-drawn features as point lists, so an expression
    change is a switch, not a redraw. [expressions, pool]
15. **Where two tones or patterns meet, ink a line or blend them; never leave a bare cut.** Solid black only where
    the reference is black (blurred lightness < 0.08); dark tone darkens continuously with the reference into it,
    not in flat steps (`dark()` in the forest example: a level array, blurred a few px). Where a line screen meets
    a dot screen (bark into moss), fade the second in over the first across a short band. Look hard at any mask
    edge made by a clip, an offset or a level (`np.clip(h, 15, 90)` gave a moss band a ruled top): it reads as a
    knife cut where the reference is soft or ragged. [forest]

**Testing and review**

16. **A test is cheap, the sheet is expensive.** Try each part with `tools.fragment`, or a few poses side by side
    in a small script (seconds), with two or three variants; only what works there goes onto the sheet. For a
    whole drawing script, `python -m manga.quick panel.py --ref-box ... --old panel.png` draws just that area,
    exactly as the full build would, and puts it between the previous drawing and the reference. [rice, angles,
    forest]
17. **Start every review round with the whole drawing in tiles.** `tools.tiles(panel, ref, FR)` cuts drawing and
    reference into matching tiles (3 x 2 for a wide panel); the weak areas show faster than on the full page.
    [forest]
18. **A fix to one instance can break another: look at all of them every round.** `tools.strip` (one part of
    every figure), `tools.boxes_of` + `tools.beside` (every detected piece beside the reference), the whole
    angles sheet plus close-ups. A pinned comment is usually one example of a class. [expressions, grid, angles]
19. **Open a comment with the right tool.** `tools.pin` turns "68% from the left" into the area beside the
    reference (with a `Frame`, `FR.to_ref` maps the pin to reference px); `tools.triptych` adds the colour
    classes, so you see whether detection or drawing is wrong. When the comment names a part ("the ears are in
    odd places"), ask `tools.owners(sh, [(x, y)])` which call drew there before fixing that part: it was the
    hair's hem. `tools.layers` shows reference, drawing and masks side by side (`tools.keep` + `DUMP=m.npz`).
    [pool, grid, expressions, angles]
20. **Send a before/after with every round** (`tools.before_after`, or `tools.trio` for previous, new and
    reference), and review area by area at print size, writing the weak spots down before calling it done.
    [pool, expressions, forest]
21. **Build the page and its print together.** `python -m manga.build panel.py --print 2` journals the drawing,
    swaps the journal in only when the run succeeds, then replays the print from it. Running the script without
    its journal, or rebuilding while a replay reads the journal, gave a stale print and a failed one. [forest]
22. **Ask before a convention that changes the character's look.** A manga shorthand that sounds structural (a
    nose tip breaking the far cheek) changed her design and was reverted. Fix the underlying shape first; offer
    the stylistic exaggeration as a choice. [angles]
23. **Run `manga.checks` before calling a round done.** The black/white rule and the blend-or-line rule are
    measured, not guessed: `python -m manga.checks panel.png ref.png x0 y0 x1 y1 --journal=page.jsonl` lists where
    the drawing has black the reference lacks, paper where the reference is only light, and tones meeting in a bare
    cut. Treat the overlay as a list of places to look at, not as a verdict. Without the journal the line detection
    is a guess and over-reports. For foliage and hard forms try `nature.canopy` and `nature.rock` on a fragment
    first. [forest, city]
24. **Say what you cannot draw, early.** When a part will not come out (a form with no reference for its
    structure, a texture you can only guess, a pose you have no view of), add a line to
    `manga/REFERENCES-WANTED.md` and tell Michael in that reply what reference would help, instead of
    spending rounds on a guess. [forest, city, angles]
25. **With a screened reference, ask for its colour original at the start.** The screen's dots blur into blotches;
    the colour image it was made from lines up with it exactly and has the same shapes as clean shading.
    `prep.colour_original` loads it lined up (and warns if it isn't the same framing); take fold and shade shapes
    from it (`prep.fold_tone`), and blacks and lines from the screened reference. [cherry blossom]
26. **When the reader marks a line or a box, use the marks, not a guess.** `python -m manga.marks marked.png
    --script panel.py` turns a marked-up copy into coordinates in reference px; a guessed path outline took two
    rounds, the marked one none. Trim a mark where it runs into something it should stop at. [cherry blossom]
27. **Parts drawn whole own their area: reserve it before tracing.** A drawn iris, blossom or weave and a traced
    line on the same spot fight (the traced rim bent the drawn circle). `face.reserve_iris` / `sh.reserve(mask)`
    before `trace.ink_line_art`; the helpers in `face`, `blossom` and `texture` are the drawn parts to reach for
    first. [cherry blossom]
28. **For "darker" or "lighter", send strengths side by side.** Make the number a module constant and run
    `python -m manga.variants panel.py --set NAME=a,b,c --ref-box ...`; the reader picks one in one look instead
    of one round per step. [cherry blossom]
29. **Measure a sample before the first stroke, and your drawing against it after.** `tools.manner(sample)` (or
    `python -m manga.manner sample.png`) gives line width, stroke length, direction and the grey levels in use,
    with the nearest engine pen; `manner.compare(sample, drawing)` says where the drawing departs from it.
30. **Shade with a few flat tone values.** `flat.flat_levels(ref, n=3)` reads paper, n tones and black from a
    reference as shapes (black and paper by the black and white rules); `flat.lay` lays each as one even tone, with
    `blend_px` to fade where two meet (the blend rule).
31. **Count strokes against a hand.** `python -m manga.strokes page.jsonl` reports strokes per area, how many are
    specks shorter than three widths, and whether one pen did the whole sheet: the "painting pixels" trap, caught
    from the journal. Traced line art is reported in its pieces, so read it as a prompt to look.
32. **End every round with one command.** `python -m manga.review panel.py --build --print 2` builds, then writes
    `review/round-N/` (tiles, before/after of what changed, checks overlay, outline gaps, moire, stroke report,
    report.txt with a weak-spots list to fill in). `manga.checks.outline_check` finds reference edges that no ink
    line carries (a silhouette gone invisible); `moire_check` looks for beating dot tones in the print.
33. **Keep rounds fast.** `python -m manga.build panel.py --cached` skips an unchanged build (engine, script folder
    and data hashed); `python -m manga.quick panel.py --ref-box ... --paste panel.png` redraws one area in place,
    exactly as the full drawing has it, and keeps `panel.before.png`.
34. **Run the regression gallery after changing a helper.** `python -m manga.gallery check` redraws seven fixed
    fragments (brow, closed eye, ear, ink-vs-tone edge, moss, windows, hatching) and says which moved; look at
    `gallery-diff/` and `accept` only what you meant to change.
35. **Audit the reference before the first stroke.** Count fingers, look at every face and hand at 6x, and check
    that a colour original is the same size as the screened reference (`ref.size`). The samurai duel's colour
    original was 2-3% smaller and needed an affine fit, and its hilt hand had a fifth finger that was only noticed
    in round 9. An error in the reference is fixed in the reference (inpaint that spot in ComfyUI and redraw from
    it), not by drawing over it in the engine: two hand-drawn fists over the traced arm were reverted. [samurai duel]
36. **Generate references for the hard parts in round 1.** List the parts a reference will not carry (far detail,
    dark masses, fine repeating structure), make a close-up of each in ComfyUI (Krea 2 + the manga pass) before the
    first draft, and keep them in project files. The pagoda, crown, spark and lantern close-ups gave the biggest
    gain of any round, but they came in round 4. [samurai duel]
37. **Name the thing before fixing it.** Look at the spot at 10x or more with `tools.gridcrop` and say what it is
    before planning a fix. The "far eye blob" was the nose turned away, and the "short lantern eave" was a stray
    line drawn across the roof: each cost a round of fixing the wrong thing. [samurai duel]
38. **End each round with a read at viewing size.** Crop reviews miss what a reader sees first. Look at the whole
    panel at print size and ask, for every small mark, what it reads as: a closed nose outline with two dots read
    as a second eye, a rim that followed only the dark sky looked broken, and the panel-wide tone easing made the
    pines look blurred. Each was caught by the reader, not by the review. [samurai duel]
39. **Keep a hand-drawn patch inside the part it fixes.** A paper fill or a redrawn shape over traced work is
    clipped to that part's outline (the face, the hand), and its strokes match the traced line weight round it.
    The nose patch ran past the face edge into the hair, and the redrawn fist's flat fill and even lines looked
    pasted on. For anatomy, trace a clean generated reference rather than writing coordinates by hand. [samurai duel]
40. **Smooth tone only where it beats.** Easing the tone level against moire (a gaussian over the whole level map)
    also blurs fine texture. Leave fine textures out of it (foliage, needles, tile rows) and draw their structure
    as strokes instead. [samurai duel]
41. **A check that fires on purpose every round is noise.** When a measured gap comes from a rule the reader
    chose (the night background's light tone instead of paper), say once how much of the gap it explains, write it
    in the example's README, and stop reporting it. Better, give the check that zone's own paper point. [samurai duel]
42. **Measure values in ink, not in screen pixels.** A rendered page has off-white paper (0.96) and grey ink (0.07),
    so read raw it never reaches white and its darkest tones look a step light. `manga.checks` now reads drawings as
    print values (`checks.ink_value`); measure your own numbers the same way, or from `1 - sheet.ink`. A whole city
    round went into "fixing" a dot screen that was within 0.03. `checks.value_grid` compares value and local
    contrast cell by cell: the check that kept that panel's tone honest. [neon city]
43. **Keep each reference's framing identical across its versions.** When a colour image and its manga redraw (or
    two redraws) differ by even 2-3% in framing, every hand-read coordinate has to be read twice and masks from
    one sit off the other (the city's sign masks from the colour image missed the redrawn glyphs). Generate the
    versions at one size from one image, and check with an overlay before drawing. Ask for a close-up of any busy
    small area (shop fronts, signs, far windows) at the start, not after rounds of guessing. [neon city]
44. **Split a script when it carries two references.** One file with switches for v1 and v2 grows to 1,300 lines
    where every change risks the other version; once the new reference wins, move the old one's code into its own
    file (or delete it, the history keeps it) and drop switches nobody uses. [neon city]

## Examples

- `examples/sampler.py`: every tool on one sheet.
- `examples/pool_page/`: a four-panel manga page drawn from a reference illustration (see its README). This is
  the recommended way to work: start from a reference image.
- `examples/expressions/`: eight expressions of one face as a single panel, drawn from a reference sheet. It shows
  how brows, eyes, mouths, blush, gloom and sweat are drawn with `manga.face` (see its README).
- `examples/expressions_grid/`: nine expressions of a boy in a 3 x 3 grid with a dark collar; irises layered by
  position and filled to their rim, brows as single tapered strokes, gritted teeth, a blush band (see its
  README). Its `review.py` has `--pin` and `--each`.
- `examples/pencil_sketch/`: a girl's bust drawn without a reference: two pose thumbnails, the pencil
  construction, then ink over it. Shows the sketch layer and `manga.sketch` (see its README).
- `examples/neon_city/`: a rainy neon street at night as one wide panel: ruled buildings, neon signs, wet road,
  crosswalk, wires, umbrellas and rain (see its README).
- `examples/forest_path/`: a wide panel with no figure, drawn from a reference image: trunks, light shafts,
  moss, roots and ferns (see its README).
- `examples/cherry_blossom/`: a tall panel from a reference already in the published-manga look (straw hat,
  black hair, freckles, cherry trees); the reference's lines and value redrawn with pens and one dot tone, eyes,
  freckles and the straw weave drawn by hand (see its README).
- `examples/head_angles/`: a bob-haired girl from six angles (front, three-quarter, profile, back, back from
  above, looking up), re-inked from Michael's reference sheet. Shows `manga.hair` and an eye pass for manga
  irises read from line art.
- `examples/hand_poses/`: six hand poses (open palm, relaxed, peace sign, pointing, fist, holding a pencil),
  re-inked from Michael's reference: the reference's lines as pen strokes, cast shadows as one stipple step.
- `examples/pose_library/`: the hand, head and body pose libraries. `demo.py` draws all 24 hand poses as construction plus ink (`library.png`), all 21 heads as construction (`heads.png`) and all 52 bodies as figure constructions (`bodies.png`), the sheets to pick a pose from; `build_bodies.py PHOTO_DIR` rebuilds `bodies.json` (DWPose joints, or hand-marked `BNN-marked.json`, checked against MediaPipe, which gives the depth); `build.py PHOTO_DIR` rebuilds `hands.json` from Krea reference photos (MediaPipe joints and depth, checked against DWPose; poses where the two disagree are left out); `build_heads.py PHOTO_DIR` rebuilds `heads.json` (DWPose and MediaPipe angles averaged; profiles set by eye, marked `by_eye`).
- `examples/pose_construction/`: hands and heads from joints and angles instead of tracing: one marked open hand
  bent into five poses (`pose.curl`, `sketch.hand`, `hand.ink`), and the head-angle sheet's faces read back as
  `sketch.head` angles from four marked points and from the detector (see its README).
- `examples/rice_field/`: a single landscape panel (paddies, village, mountains, a walker) drawn from a reference
  image. It shows line tone for water, dot tone for land, and hand-drawn seedlings and figure (see its README).

## Tests

`python3 -m pytest manga/tests -q` (a few seconds). They check that strokes land where they should at the right
width in mm, that flat tones cover the right share of paper, that clips and white-out work, and that a journal
replays to the same sheet at x1 and x2. Tests marked `slow` (a whole print test page drawn, scanned and measured
back) are skipped by default: `-m slow` runs only those, `-m "slow or not slow"` runs everything. GitHub runs
everything, slow ones included, on every push that touches `manga/`.

With `pip install pytest-xdist` the tests can run in parallel: `python3 -m pytest manga/tests -q -n auto` takes
about 5 s on four cores (about 9 s on one). The tests share no state, so any worker count works.

## What it can't do yet

- Real photos are not supported yet (planned for later).
- Figures traced from a reference are the weak point. Contours come from colour classes plus an XDoG line map, so faces and hands read as shapes, not as drawn anatomy. A real inker simplifies far more.
- Hatching follows straight rows, or a direction field without spacing control, so curved hatching can bunch up.
- Without a reference image, figures have to be built from hand-placed coordinates and come out stiff and
  simplified; detailed characters, hands and dynamic poses need a reference.
- Lettering supports captions and speech balloons (`effects.caption`, `effects.balloon`) with horizontal or
  vertical Japanese *tategaki*, but does not yet support furigana (ruby) annotations or auto-wrapping text to fit
  a fixed balloon shape; the bundled Noto JP faces cover JIS X 0208 only.
- Tone is laid flat. `checks.moire_check` flags beating between dot tones in a print, but it is a first pass: a
  steep tone gradient also ripples, so look at the worst tiles.
- The noise (sand) tone is only roughly scale-stable, because its grain size is rounded to whole pixels.
