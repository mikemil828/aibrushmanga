# Neon city street (single panel)

A rainy shopping street at night seen from above, drawn from `ref.png` (1920 x 1080, supplied by the fork's owner;
all rights reserved, see `REF-LICENSE.txt`). A test of the engine on an urban environmental scene.

    python3 prep.py      # zones.npz: sky + far city, neon signs and their tubes, lit windows, road, foreground
    python3 panel.py     # panel.png + page.jsonl from ref-manga.png (about 1 minute, 40 s with a warm cache)
    REF=ref-manga.png python3 review.py panel.png out/   # close-ups beside the reference

`panel.py` now draws only the v2 look (from `ref-manga.png`). The v1 drawing from the colour `ref.png` and the
round-by-round test switches below (`LSRC`, `GLYPHS`, `FRAMES`, `WALLKIND`, `ROADKIND`, ...) were removed in round 21;
read them with `git show dca082b:manga/examples/neon_city/panel.py` (run it without `LSRC` for v1). Switches left:
`FRAG`/`OUT`/`FAST` (draw one area), `NOINK` (skip the traced lines), `GRAIN` (stipple dot spacing, mm).
    python3 -m manga.replay manga/examples/neon_city/page.jsonl --scale 2 --out print.png

The plan is at the top of `panel.py`. Hand data (poles, lamps, signals, taxi, umbrellas, railings, crosswalk
stripes) is in `street.py`, in reference px.

What it shows:
- `city.ruled_lines`: building edges read off the reference as vertical, horizontal (with a few degrees of tilt)
  and vanishing-point lines, inked ruler-straight (`city.rule`). The same segments bound the tone areas
  (`trace.area_tones`), so each face gets one cut tone instead of a posterised blur.
- Neon as paper tubes on a toned face with a thin outline, and tone that thins out around the sign
  (`city.glow`). The glyphs are the reference's shapes; nothing readable is added.
- Lit windows filled out to whole panes, the furniture a light tone; black only where the reference is black,
  cut straight on building faces so the reference's rain streaks don't leave drips.
- Crosswalk stripes whose edges run to the vanishing point; wires hung as parabolas between poles; rain as short
  streaks, white over dark and hairline ink over light (`city.rain`); stars from the sky's local maxima
  (`city.stars`).

Round 2 (weak spots):
- Faces whose cut tone came out solid become black bounded by their ruled edges, so the black is straight instead
  of following the reference's streaks (the right tower top).
- Shop fronts at street level get their own three steps (paper, light, mid) instead of the face's cut tone.
- Awnings found by colour inside hand boxes and drawn as striped canvas with a G-pen edge; potted plants drawn.
- The near wet road in two values from the brightest channel smeared downward, so the neon reflections stand as
  light vertical streaks in the dark road.
- A denser starfield (lower contrast threshold, smaller dots); umbrellas drawn a little larger than in the reference.

Round 3:
- The end of the street drawn: a hand skyline of far towers (`street.TOWERS`) with their lit windows, dark at the
  top and dissolving into the glow; lane and stop lines as dashes that lighten as they recede; a light tone on the
  far road instead of blank paper.
- Reflections: the taxi mirrored and shortened (x0.7) in vertical line tone with headlight streaks; the two
  umbrellas on the crossing mirrored with the walkers' legs.
- The near left building drawn from hand shapes (wall, roof housing, parapet band, roof deck), its lit rims and
  panel seams scraped white, a heavy window frame and mullion, and a framed lightbox, instead of the colour
  art's ragged black.

Review comments on round 3:
- "The taxi looks like a 2d cutout": the car re-read at 5.7x and drawn as a solid. A broad lit roof plane, lit
  trunk and hood planes, black glass with one highlight per pane, the side in a dark tone with a lighter band
  along the doors, wheels in black arches, the shadow under it; one straight G-pen outline (no smoothing, which
  made it bulbous).
- "Save pure paper for where the reference is completely white": `paper_floor()` gives every place a least tone
  by the reference's lightness, 0 only above PAPER = 0.86. Paper fell from 26 % of the panel to 12 % (most of it
  sign faces, which get their own tone), so the tubes, the brightest windows and the heart of the glow are now
  the brightest things. The crosswalk stripes keep a near-paper cap, as the street's brightest marks.

- "The walkway extends onto the sidewalk and floats above the street": the side crossings re-read at 3x as
  parallelograms (`street.SIDE_CROSS_L/R`) with stripes stacked inside them, the gaps between the stripes and
  the strip under the curb set to dark road tone, and the curb drawn as a firm G-pen line the crossing starts
  from.

- "The light reflections should cover the walkway": the coloured reflections on the crossings are found by
  saturation (smeared downward, like the streaks they are). Inside them the stripes drop to a light tone and the
  gaps to a mid tone, and the stripe outlines stop at their edge (`geom.visible_runs`), so each reflection lies
  over the paint as one band.

Round 4:
- The near right building drawn from hand shapes like the left one (wall following its parapet and roof boxes,
  parapet band, lit rims and seams scraped white, heavy window frame with mullion).
- Lit windows on the near buildings read by their brightest channel (an orange room is a light, not mid-grey).
- Window frames: each lit window set in a dark face gets a thin outline and a mullion wherever the reference has
  a dark upright inside it; lit patches in the glow down the street are skipped.
- The left block's roof railing, lighter than the near ones.

Round 5:
- The two left awnings drawn from hand shapes (back edge, front edge, a valance with a scalloped hem) instead of
  the colour-found blobs with ragged tops.
- Left shop fronts re-read at 3x: a window frame with three mullions, the glass read by its brightest channel.
- Potted plants re-read (bigger) and drawn as a lumpy dark mass with lit leaf clumps on top and a G-pen edge.

Still weak: the small far signs between the towers are lost in the glow.

## v2: from the redrawn reference (2026-11-30)

`LSRC=manga python3 panel.py` draws the panel from `ref-manga.png` (the street redrawn in the published-manga look).
Tone comes from the reference's blurred dot screen, cut in stock steps close to its coverage; its drawn lines are
extracted (dark pixels surviving a 15 px line opening, dense dark places left to the black areas) and inked with
`trace.ink_line_art`; the sky is a gradation with the reference's clouds as paper. The taxi is rebuilt from
`taxi-sheet.png` (`taxi2`: lamp, glass areas, checkered door stripe, steel wheels). Hand data from v1 still fits the
layout. Without `LSRC` the v1 look is drawn. Review: `REF=ref-manga.png python3 review.py panel.png outdir`.

Weak spots of v2: much flatter than the reference (its line weight and dark crosshatch are lost, walls are one even
screen); the near buildings are still v1's hand shapes, blocky beside the reference's detail; the road is too light
in the far half; the extracted lines wobble and break on thin frames; sign glyphs are only outlined, not redrawn.

### v2 round 2 (2026-11-30)
With `LSRC=manga` the near corner buildings and every wall above street level now take their tone straight from the
reference's coverage (steps of 0.08, black only where it is black) instead of v1's hand shapes, hand railings,
awnings and plants (the extracted lines carry those). Still weak: the street-level shop fronts lost their frames and
plants, the mid walls are lighter and flatter than the reference, the far road is too light, glyphs only outlined.

### v2 round 3 (2026-12-01)
Street-level line pass: below y=560 between the near buildings the dark threshold for line extraction is 0.42 (paler,
thinner lines: shop frames, mullions), and the far road takes its tone from the reference's coverage. Still weak: the
far road is only partly dark (v1's road polygon no longer fits the redrawn road exactly), the crossing's stripes
break up (v1 hand stripes follow the old picture), poles and signals are v1 hand data and heavier than the reference.

### v2 round 4 (2026-12-01)
The crossing's stripes are the redrawn reference's own bright shapes inside the crossing quads (opening of L > 0.72),
no longer hand stripes; the road below the far crossing takes its tone from the reference (dark asphalt, reflections
as paper). Still weak: the two side crossings at the bottom break into blobs (their quads are v1's and the
reference's stripes there are fainter), poles and signals are v1 hand data and heavier, the mid walls are flat.

### v2 round 5 (2026-12-01)
Poles and signal arms drawn 25% slimmer with `LSRC=manga`. Tried replacing the hand poles, lamps, signals and wires
with the extracted lines alone: the poles vanished and the lamp arms became filled blobs, so the hand data stays.
Still weak: the hand poles and signal heads sit a little off the redrawn picture's (they were read from the coloured
one), the near crossing's stripes are broken by the vertical reflection streaks, the side crossings are blobby.

### v2 round 6 (2026-12-01)
Checked v1's poles, lamps and signals against the redrawn reference: they line up within a few px, so they stay.
The main crossing's stripes are hand quads again, refitted to the redrawn reference (rows 846 and 902 measured:
13 stripes, 34 px pitch, 21 px wide, edges to the vanishing point; `street.crosswalk_stripes` takes these as
arguments), with dark asphalt between them. Detection had merged the left stripes with the reflections.
Still weak: the side crossings at the bottom are blobby, the stripes lack the reference's thin outline, the taxi's
reflection is a hatched block, and the mid walls are flat.

### v2 round 7 (2026-12-01)
Side crossings: hand bars again (left 6 bars at 0.7 fill, right 7 at 0.68, measured on the redrawn reference) with
dark asphalt gaps, instead of detection blobs; `crosswalk_stripes(side_bars=...)`. The taxi's reflection is the v2
car mirrored at half height: dark tone, black glass, dark wheel rings, one headlight streak.
Still weak: the mid walls and sky are lighter and flatter than the reference, mirrored walker shapes from v1 sit on
the near road, the stripes have no thin outline, sign glyphs only outlined.

### v2 round 8 (2026-12-01)
Measured the panel against the redrawn reference in a 8x6 grid: mean value already within 0.01, but local contrast
20-30% low everywhere. Wall and sky tone now push each place from its 12 px surroundings (x0.6) before the steps are
cut (contrast 0.105 vs the reference's 0.104; black still decided on the unboosted value). Line pass: a 0.7 px blur
joins lines the dot screen breaks, threshold 0.36, weight 1.25, and the long building edges are ruled with a G-pen.
On the near buildings only straight lines over 33 px are traced, so the reference's rain streaks no longer turn
into outlined drips. Still weak: a few drips remain on the near left building, the reference's wall stipple has
more texture than an even dot screen, glyphs only outlined.

### v2 round 9 (2026-12-02)
The drips came from the line pass: opening a wide dark patch with a line kernel keeps the whole patch, so the rims
of the reference's rain streaks and reflections were traced as outlines. At street level (y > 560) only thin dark
is traced now (a 2.5 px blur of the dark mask under 0.55), and on the near buildings near-vertical runs are left to
the ruled edges. Above street level the line pass is as in round 8, which keeps the roof frame and railings.
Removed the stray `panel_v1.py` copy (v1 is drawn by running without `LSRC`).
Still weak: some shop-front detail at street level went with the drips, the wall stipple is an even dot screen,
sign glyphs only outlined.

### v2 round 10 (2026-12-03)
Street-level wide-dark cut is now `WIDE = 0.7` (was 0.55): compared 0.55 / 0.7 / 0.85 on one fragment; 0.7 brings
back the shop fronts' frames and mullions without the drips, 0.85 brings the drips back. The near buildings' tone
is the reference's coverage without the x0.95 and 0.76 cap (they read too light beside the reference).
Still weak: the near right building has lost its railing, window frame and box edges (the drip filter removes them
there and the ruled edges miss them), the walls are an even dot screen, sign glyphs only outlined.

### v2 round 11 (2026-12-03)
The near right building is drawn by hand again, this time read from the redrawn reference (`near_right2`, `NR_*`):
the lit parapet beam (light tone between two G-pen edges, white rim on top), the corner edge with a lit rim, the
roof railing behind and the slanted front railing, the two box outlines, and the window with its doubled frame and
mullion. Tone stays the reference's. Still weak: the near left building has no hand pass like this yet, the walls are
an even dot screen, sign glyphs only outlined.

### v2 round 12 (2026-12-03)
The near left building gets the same hand pass as the right (`near_left2`, `NL_*`, read from the redrawn reference):
lit parapet beam, corner edge with a lit rim, the roof railing behind and the slanted front railing, the box edge,
the drain pipe and the window with its doubled frame and mullion.
Still weak: the far street's centre glow is greyer than the reference's paper glow, the walls are an even dot screen,
sign glyphs only outlined, mirrored walkers from v1 on the near road.

### v2 round 13 (2026-12-03)
The glow down the street measured 0.04-0.07 darker than the reference near the vanishing point; with `LSRC=manga`
the tone there is thinned by up to 30% (within 200 px of it), now within 0.02. v1's mirrored walkers on the near road
(which sat beside the redrawn ones) are no longer drawn. Still weak: the walkers themselves are v1 hand shapes, pale
and stiff beside the reference's; the centre lane is grey where the reference has dark wet asphalt; walls an even dot
screen; sign glyphs only outlined.

### v2 round 14 (2026-12-03)
Umbrella walkers: the figures come from the raw redrawn reference (blur 1, < 0.38), trimmed to the middle of each
walker box and opened, so the largest solid figure is kept and the stripe gaps and reflections no longer join it;
the umbrellas are drawn at the reference's size as paper domes. The near wet road is black where the reference is
(value < 0.17 after a downward smear, so its edges are the reflections' streaks). Fixed an ordering bug that wiped
this black. Still weak: the centre lane between the crossings is lighter than the reference, the walkers have no
legs or reflections, walls an even dot screen, sign glyphs only outlined.

### v2 round 15 (2026-12-03)
The centre lane: the dot screen lays about 0.1 less ink than asked at the dark end (0.57 measured for 0.68), so the
road's darker steps are asked 18% higher (up to the 0.84 ceiling). Walkers get two legs below the coat and a dark
copy of themselves in the wet road (mirrored, 0.6 high, tone 0.62; on the crossing only over the paint).
Still weak: the walkers' reflections are faint, the walls are an even dot screen, sign glyphs only outlined; the
dot screen's undershoot at the dark end is an engine calibration issue worth fixing in `tone` itself.

### v2 round 16 (2026-12-03)
Fragment test for the walls: the reference's hand stipple vs the engine's dot screen vs its 'noise' tone (grain
0.05, 0.08, 0.12, 0.18). 'noise' is white noise: it clumps into white holes and reads as TV static at every grain,
so the dot screen stays (`WALLKIND=noise` keeps the test). A real stipple would need an even, blue-noise dot tone
in `manga.tone` (dots spaced apart, size by level). Project files: manga/city/v2r16/wall-tone-test.png.

### v2 round 17 (2026-12-03)
New engine tone `kind='stipple'` (manga/tone.py): one possible dot per cell of a jittered lattice fixed in mm, dots
switched on in blue-noise order (void-and-cluster 32x32 rank tile), so any level is evenly spread without the
clumps of 'noise'; past a mid level every dot is on and they grow until they merge. The level is mapped through a
coverage curve measured once per spacing, so coverage equals the level (within 0.001). Replays exactly; with print
snap it is thresholded to 1-bit. The city walls use it at 0.35 mm spacing (fragment test 0.25/0.30/0.35 in project
files manga/city/v2r17/stipple-test.png). Sky, road and signs keep the dot screen.
Still weak: the walls' floor bands and horizontal seams are thinner than the reference's, sign glyphs only outlined,
the walkers' reflections faint.

### v2 round 18 (2026-12-03)
Michael: 0.35 mm stipple looked too grainy. Tested 0.15 / 0.20 / 0.25 mm on the same wall fragment and as 1-bit at
600 dpi (coverage within 0.015 of the level at all three). 0.15 mm is under 2 px on the 8 px/mm screen draft and
shows a grid there; at 600 dpi its dots are about 2.5 px, near the printer's limit. 0.20 mm is now the default
(`GRAIN=0.15` to try the finer one).

### v2 round 19 (2026-12-04)
Weak-spot round (Michael: work on the weak spots).
- Window frames, mullions and floor seams on the two big mid-height buildings are found as straight thin dark
  lines (new `city.ruled_lines(..., mode='dark')`; `mode='line'` finds only lines darker on both sides) and ruled
  with a thin G-pen. Blurred into the tone they had come out as thick wobbly dark bands, so on the upper walls the
  tone is now read with those lines filled in from their surroundings. Short verticals stay only inside light
  windows (on the walls they were rain streaks). `FRAMES=0` / `TONEFILL=0` turn this off.
- The roof truss is redrawn from ref-manga as light bars on black (`TRUSS_BARS`, `TRUSS_BRACES`); v1's hand lattice no
  longer fit and the traced lines there were black blobs.
- Sign glyphs come from ref-manga: white strokes where it is near white, its own grey outlines inked, the face a
  light tone (at least 0.28) so the glyphs read. `GLYPHS=0` keeps v1's colour tubes.
- Walker reflections are broken into vertical streaks, and each umbrella gets a pale upside-down copy below its
  walker's reflection.
- The near road's dark asphalt is a dense stipple (level up to 0.96) instead of solid black; solid, its top edge
  read as a row of tombstones (`ROADKIND=black` for the old one).
- The "dot screen undershoots at the dark end" note was wrong: the screen lays within 0.03 of what is asked. The
  dark end looks lighter on screen because the preview paper is 0.96 and ink 0.07, and the tone stops at 0.84.
Still weak: street-level shop fronts are washed out (plants, awnings and shop windows of the reference missing), the
near buildings lack their panel joints, the right building's dark window row is black blobs, glyph strokes on the
big top-left sign are lumpy, the far blocks' small windows are soft.

### v2 round 20 (2026-12-04): faster tries, helpers moved into the engine
Michael picked the first two recommendations after round 19.
- Fast area previews. `FRAG=x0,y0,x1,y1 OUT=try.png` now draws only that area (tools.fragment), exactly as the full
  panel has it: 28 s instead of about 60. `FAST=1` (or `python -m manga.quick panel.py --ref-box ... --fast`) also
  scales the reference arrays up for the area alone: about 15 s, near-exact (a few rain streaks move). The slow
  reference analysis (ruled edges, stars, level map, line mask) is cached on disk (`manga.cache`), so a full
  render is 52 s instead of 72 once the cache is warm.
- This panel's round-19 tricks are now `city` helpers any city or interior can use: `lines_filled` (tone with the
  thin lines filled in), `frames` (frames, mullions and seams to rule), `reflect` (wet-road copies) and `glyphs`
  (sign lettering from a redrawn reference). The panel uses them; the result matches round 19 (0.09% of pixels
  differ, all in one sign's face tone).

### v2 round 21 (2026-12-04): script split
The v1 code (its hand walls, railings, lattice, taxi, window frames and the colour-reference path) and every test
switch whose test was settled are gone from `panel.py`: 953 lines instead of 1395, and the panel is pixel-identical
to round 20. v1 stays readable in git history (commit dca082b, see the top of this file).
