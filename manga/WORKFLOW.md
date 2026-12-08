# Workflow that has worked

Gathered from every example so far (pool page, rice field, both expression panels, the pencil bust and its six-angle
sheet, the forest path, the cherry-blossom girl, the samurai duel, and the neon city street) and grouped by stage.
The example a point came from is in brackets.

For the quick start, house style, and full module index, see [`README.md`](README.md).

## Before drawing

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

## Reading the reference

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

## Drawing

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

## Testing and review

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
34. **Run the regression gallery after changing a helper.** `python -m manga.gallery check [name ...]` redraws
    sixteen fixed fragments (brow, closed eye, ear, ink-vs-tone edge, moss, windows, hatching, curved hatching,
    stipple, manga iris, hair flow, hand, balloon & tategaki, focus lines & halo, cherry blossoms, rock & water)
    and says which moved; `python -m manga.gallery sheet out.png` renders all sixteen on one labeled sheet. Look
    at `gallery-diff/` and `accept` only what you meant to change.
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
    in the example's README, and stop reporting it. Better, give `value_report(..., zones=..., ignore=...)` that
    zone's own `paper`/`black` point or ignore flag (or define `CHECK_ZONES` / `CHECK_IGNORE` in the panel script
    for `review` and `checks --script=`). [samurai duel]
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
