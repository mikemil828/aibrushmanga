# aibrushmanga: a manga ink engine for AI models

<p align="center"><img src="manga/examples/cherry_blossom/drawing.gif" width="420"
alt="The cherry-blossom panel being drawn by the engine: pen lines first, then tone and blacks"></p>

aibrushmanga draws manga in black ink on white paper, from Python. A model (or a person) places nib-pen strokes with
pressure and taper, lays screentone and hatching, scrapes white-out, adds focus and speed lines, rules panel borders
and letters captions. Every call goes into a journal, so a page drafted at screen size replays stroke for stroke at
print size, as a film of it being drawn, or as a 1-bit file tuned for a laser printer.

It is a fork of [neokrasav4ik/aibrush](https://github.com/neokrasav4ik/aibrush), an oil-painting engine for AI models.
The manga engine lives in `manga/` next to the original oil engine in `движок/`, which is kept unchanged and synced
from upstream (see [The original oil engine](#the-original-oil-engine-upstream) below).

**Start here:** [`manga/README.md`](manga/README.md) has the quick start and module index, and
[`manga/WORKFLOW.md`](manga/WORKFLOW.md) has the 44-point workflow learned from every example. Requires Python 3.10+,
NumPy, SciPy and Pillow (`pip install -e .`, `pip install -e ".[dev]"` for tests/linting, or
`pip install -r requirements.txt`); CLI tools run as either `manga <tool>` (`manga --help`) or `python3 -m manga.<tool>`.
Run the fast test suite with `python3 -m pytest manga/tests -q`.

> **Give it a reference image.** The engine is at its best working from a drawing or illustration you supply (your
> own art, or art you have the rights to): shapes, materials and lines come from the reference, and the inker's
> decisions (pens, tones, blacks, cleanup) go on top. Figures drawn from coordinates alone come out stiff.

## What it does

- **Pens.** G-pen, saji, maru (hairline), brush, fineliner, marker and white, with widths in millimetres and
  automatic entry and exit taper. Make your own with `Pen(...)`.
- **Tone and hatching.** Dot, line, sand and blue-noise stipple screentone fixed to the sheet's grid, flat or graded,
  with hard or soft edges; hatching and cross-hatching driven by a darkness map, including evenly spaced curved
  streamlines along a direction field (`field=`).
- **Effects and pages.** Focus lines, speed lines, flash, halos, panel layouts with manga gutters and slanted edges,
  borders, speech balloons (`oval`, `thought`, `shout`, `whisper` with tails) and captions in horizontal or vertical
  Japanese *tategaki* (bundled open fonts for dialogue, sound effects, Japanese and handwritten notes).
- **Working from a reference.** `prep` measures a reference (darkness, orientation, contour lines), `trace` turns
  it into line art and area tones, and `Frame` maps reference pixels onto the page for hand-placed shapes.
- **Drawn parts.** `face` (brows, layered irises, eye whites, open mouths, closed eyes, blush, gloom, sweat),
  `hand` (anatomical palm, webbing, finger pads, nails, knuckle bumps, palm creases, wrist), `nature` (grass,
  seedlings, moss, bushy edges, scalloped foliage) and `water` (calm water, reflections, ripples).
- **Pencil layer.** `manga.sketch` draws construction in non-photo blue that never reaches the page or the print:
  a 3D Loomis head that turns and tilts, gesture curves, stick-and-bean figures, perspective rays. Ink goes on top.
- **Humanize.** A simulated hand draws every ink line: slight arcs, overshoot, cut corners, rocking pressure, a
  hand that warms up and tires. It is gentle on eyes and faces and leaves ruled lines alone.
- **Replay, print and film.** `python -m manga.replay page.jsonl --scale 3` for print, `--dpi 600 --fit letter
  --bw` for a home laser printer (whole-pixel screen cells, so no woven pattern), and `python -m manga.animate`
  for an MP4 or GIF of the page being drawn.
- **Your own style.** Line weight, hatching, tone, eyes, effects and more have defaults in
  `manga/settings.default.toml`; put your changes in `manga/settings.local.toml`, which git ignores, so a pull never
  overwrites them.
- **Review tools.** Iterate on one area in a fraction of the time (`manga quick --fast`), build a page and print
  together (`manga build`), run one-command review rounds (`manga review`) with `manga checks` (black/paper shares,
  local contrast grid, bare cuts, and per-zone `CHECK_ZONES` / `CHECK_IGNORE` overrides), verify regressions
  (`manga gallery check`), compare crops (`tools.compare`, `tiles`, `trio`, `pin`, `before_after`), or ask which call
  drew a given pixel (`tools.owners`).

### Style rules it follows

When drawing from a reference, the engine's examples follow three rules:

- Solid black only where the reference is black. A darker area that isn't black gets a dark tone stepped by value.
- Pure paper white only where the reference is white. Bright coloured areas get at least a light tone, so the real
  highlights stand out.
- Where two tones or patterns meet, either a drawn line or a gradual blend, never a bare cut. Dark tone darkens
  gradually into black.

## Examples

All in `manga/examples/`, each with its own README:

- `pool_page/`: a four-panel B4 page from a reference illustration (place, wave, face, full figure). The
  recommended starting point.
- `forest_path/`: a wide panel with no figure: trunks, light shafts, moss, roots and ferns.
- `neon_city/`: a rainy shopping street at night: ruled perspective buildings, neon signs, stipple walls, wet road.
- `samurai_duel/`: a tall night panel with two figures, drawn from a screened reference and its colour original.
- `cherry_blossom/`: a girl under cherry blossom, the first example in the published-manga look.
- `rice_field/`: a landscape panel with line-tone water, dot-tone land and hand-drawn seedlings.
- `expressions/` and `expressions_grid/`: eight and nine expressions of one face, drawn with `manga.face`.
- `pencil_sketch/`: a bust and a six-angle character sheet drawn without a reference, pencil construction first.
- `head_angles/`, `hand_poses/`, `pose_construction/` and `pose_library/`: head and hand construction, poses read
  from pictures, and the hand, head and body pose libraries.
- `sampler.py`: every tool on one sheet.

## Recent updates

Every pull request merged into `main` gets a GitHub release (patch bump by default; label a PR `release:minor`,
`release:major` or `release:skip` to change that). See [Releases](https://github.com/mikemil828/aibrushmanga/releases).

- **2026-12-07, zone-aware check overrides and workflow doc.** Added `checks.zone_maps` and per-zone `zones=` /
  `ignore=` overrides (`paper`, `black`, `ignore`, `ignore_black`, `ignore_paper`) to `checks.value_report`,
  `checks.value_grid`, `checks.report`, and `checks --script=`, with automatic `CHECK_ZONES` / `CHECK_IGNORE`
  pickup in `manga.review` (workflow lesson #41); split the 44-point workflow out of `manga/README.md` into
  `manga/WORKFLOW.md`.
- **v0.1.27, 2026-12-07, evenly spaced curved hatching (#33).** Rewrote `field=` in `manga.hatch` with Jobard-Lefer
  evenly spaced streamlines (RK2 tracing + spatial occupancy grid), hand-length stroke splitting, and multi-layer
  cross-hatching offset along the field, keeping spacing even through curved fields without bunching or diverging.
- **v0.1.26, 2026-12-07, speech balloons and vertical Japanese lettering (#32).** Added `effects.balloon` (`oval`,
  `thought`, `shout`, `whisper` styles with curved tapered or bubble tails, journal replay, and `animate --order
  lines` support) and vertical Japanese *tategaki* layout (`vertical=True` in `effects.caption` and
  `effects.balloon`, right-to-left columns with vertical/rotated punctuation).
- **v0.1.25, 2026-12-07, cleanup, packaging, unified CLI and CI (#31).** Added `pyproject.toml` (`pip install -e .`,
  `pip install -e ".[dev]"`), unified `manga <subcommand>` CLI (`manga/__main__.py`), `ruff` linting and Python
  3.10–3.12 CI matrix, shared script-loading helpers in `manga.tools`, single-pass `checks.line_mask` replay, faster
  region-scoped tone gradients, and explicit `stipple_mm` vs legacy `grain_mm` replay compatibility.
- **2026-12-05, Gemini agent guide (#30).** Added `GEMINI.md` covering repository boundaries, architecture, house style
  rules, and everyday commands.
- **v0.1.23, 2026-12-04, neon city street (#10).** A rainy shopping street at night (`examples/neon_city/`), drawn
  from a reference redrawn in the published-manga look. New `manga.city`: `ruled_lines` and `rule` (building edges
  read off the reference and inked ruler-straight toward the vanishing point), `glow` (neon tubes on a toned face),
  `stars`, rain, `lines_filled`, `frames` (window frames and seams), `reflect` (wet-road copies) and `glyphs` (sign
  lettering). Also new from it: a blue-noise `stipple` tone (dense stipple for near-black, solid black only where the
  reference is black), `manga.cache` (slow reference analysis cached on disk), `manga.quick --fast` (one area in
  about 15 s), `checks.ink_value` and `checks.value_grid` (values measured in ink, cell by cell against the
  reference), and workflow points 42-44.
- **v0.1.22, 2026-12-04, workflow lessons (#28).** Points 35-41 in `manga/WORKFLOW.md` from the samurai duel: audit the
  reference first, generate references for hard parts in round 1, name a fault before fixing it, read each round at
  viewing size.
- **v0.1.19, 2026-12-04, samurai duel (#18).** A tall night panel drawn from a screened ComfyUI reference and its colour original
  (`examples/samurai_duel/`): the colour original is registered to the reference with an affine fit, the faces come
  from the reference's own dark pixels, the blades are fitted as smooth edges round a hand-read centre line, and
  the night sky and wet stones keep a light tone instead of paper.
- **v0.1.18 and v0.1.20, 2026-12-04, faster tests (#25, #26).** The default `pytest manga/tests` run is about 9 s (about 5.5 s with
  `pytest-xdist`, `-n auto`); the print-test page is marked `slow` and still runs in CI.
- **v0.1.17, 2026-12-04, upstream sync (#24).** Merged one upstream commit (factura files and a small oil-engine
  tweak); upstream history is kept.
- **v0.1.16, 2026-12-04, code-review fixes (#23).** Bugs found by an outside code review, each checked first:
  `build --cached` now keys on the script itself and stamps prints only after they succeed, `geom.visible_runs` keeps
  closed loops, review crops near the page edge are padded instead of wrapped, and `Frame.up` clips to the page.
- **v0.1.15, 2026-12-03, body pose library and 3D figure (#21).** 52 whole-body poses (standing from five sides, walking, running, jumping, sitting,
  kneeling, lying, fighting and sword poses, carrying, body language, high and low cameras) read from Krea 2 reference
  photos by DWPose and MediaPipe into `manga/pose_library/bodies.json`, with depth and the head's angle;
  `sketch.body(sh, pose.body_pose('run_side', at=(500, 700), torso=180))` draws it as a turning mannequin (ribcage
  and pelvis that face the way the body does, tubes for limbs, wedge feet, nearer parts covering farther ones,
  the head included in that order); `sketch.figure(..., depth=, feet=)` and `sketch.head` do the parts. See `manga/examples/pose_library/bodies.png`. `pose.detect_body` reads
  a body from any photo; the three poses the generator would not make have hand-marked joints.
- **v0.1.14, 2026-12-03, generated references (#20).** 38 colour + manga reference pairs made with ComfyUI (Krea 2 photo, then a manga img2img pass that
  lines up with it): leaves, canopy, rocks, far signs, a taxi from three angles, soft cloth, poles, signals, crossings, wet
  road, left hands and new hand poses, and the far side of the head. Kept in the project files under `manga/references/`;
  `manga/REFERENCES-WANTED.md` moved them to "Got it".
- **v0.1.13, 2026-12-03, hand and head pose libraries (#19).** 24 right-hand poses (relaxed views, fists, pointing, peace, OK, thumbs up, holding a pencil,
  phone, cup or sword...) read from reference photos into `manga/pose_library/hands.json`; `pose.hand_pose('thumbs_up',
  centre, size)` feeds `sketch.hand` directly. See `manga/examples/pose_library/library.png`.
  21 head angles (front to profile, looking down and up, leaning, seen from above and below)
  read from reference photos into `manga/pose_library/heads.json`; `sketch.head(sh, c, r,
  **pose.head_pose('three_quarter_down')['head'])`. See `manga/examples/pose_library/heads.png`. `sketch.head` now
  nods up to 60 degrees (`nod` -2..2; heads up to 30 degrees draw exactly as before).
- **v0.1.12, 2026-12-02, hair, head angles and hands (#16).** Michael's hair, head-angle and hand references in
  `manga/references/`; `manga.hair` (hair as flow: stipple steps, strands, white slivers); two new examples,
  `head_angles` (six angles of one girl) and `hand_poses` (six hands). `manga.pose` (hand joints and head angles
  from a picture, marked points or DWPose JSON), `sketch.hand` and `manga.hand` (hand construction and ink), and
  `examples/pose_construction` (one hand bent into new poses, heads read back as angles).
- **v0.1.11, 2026-12-01, review tooling (#17).** `python -m manga.review` (one command per review round, numbered folders),
  `checks.outline_check` and `checks.moire_check`, `manga.strokes` (stroke count against a hand), `manga.manner`
  (`tools.manner`: measure a sample's line width, stroke length, direction and grey levels), `manga.flat` (a few flat
  tone values), `manga.gallery` (seven-fragment regression gallery), `build --cached` and `quick --paste`.
- **v0.1.10, 2026-12-01, cherry-blossom girl (#15).** A tall panel drawn from the first reference in the published-manga
  look (`examples/cherry_blossom/`): hand-drawn manga eyes, freckles, straw weave, black hair with scraped shine.
  New helpers from it: `face.round_iris`, `manga.blossom`, `texture.weave_rings`, `prep.colour_original` and
  `prep.fold_tone` (shading from a screened reference's colour original), `Sheet.reserve` (traced lines stay off
  hand-drawn parts), `python -m manga.marks` (a marked-up image to coordinates), `python -m manga.variants`
  (strengths side by side) and `animate --order lines` (lines first, then tone).
- **v0.1.9, 2026-12-01, pen/tone print test (#13).** `python -m manga.printtest make` draws a Letter 600 dpi calibration
  page (line widths, pens, tone steps, gradients, hatching, black/white, moiré, gratings, lettering); `analyze`
  measures a scan of the printed page against the file.
- **v0.1.8, 2026-11-30, lettering fonts (#14).** Ten lettering roles (`face=` in `effects.caption`: dialogue, caption, shout, sfx,
  sfx_outline, sfx_heavy, japanese, japanese_serif, note, note_light) backed by OFL fonts; Japanese text falls back
  to a kana-capable face automatically.
- **v0.1.7, 2026-11-30, canopy, rocks and checks (#12).** `nature.canopy` and `nature.rock` (faceted planes),
  `manga.checks` (black/white share against the reference, bare tone cuts), `manga/REFERENCES-WANTED.md`, the
  published-manga look as the house style (`[look] style = "cel"` brings the old look back), forest round 11.
- **v0.1.6, 2026-11-29, README (#11).** The README leads with the manga fork, its features and these updates.
- **v0.1.5, 2026-11-29, forest path (#9).** A purely environmental panel drawn from a reference, new `nature`
  helpers (`clump_edge`, `moss`, `scallops`), and faster workflow tools: `manga.quick` and `Sheet.only` for
  drawing one area, `tools.trio` and `tools.tiles` for review, `manga.build` for page, journal and print in one go.
- **v0.1.4, 2026-11-28, pencil sketch (#3).** The pencil layer and `manga.sketch` construction helpers, a six-angle
  character sheet, `tools.owners` and `effects.ink_visible`.
- **v0.1.3, 2026-11-28, Humanize (#8).** The oil engine's hand module ported to ink lines, with per-part strength.
- **v0.1.2, 2026-11-27, upstream sync (#7).** Merged four upstream commits (new optional hand module, scraper and
  palette-knife fixes); upstream history is kept.
- **v0.1.1, 2026-11-27, style settings (#6).** A committed default TOML plus a git-ignored local one, a settings
  file per style, and `python -m manga` to list what is in effect.
- **v0.1.0, 2026-11-27, automatic releases (#5).**
- **2026-11-27, drawing films (#4).** `python -m manga.animate` turns a journal into an MP4 or GIF.
- **2026-11-27, the manga engine (#1).** Pens, tone, hatching, effects, panels, journal replay and the pool page.

What it can't do yet (real photos, furigana/ruby, gradient-safe moiré checks) is listed at the
end of `manga/README.md`.

## License

AGPL-3.0 (see `LICENSE`), the same as upstream. Drawings and paintings you make with it are yours.

The manga mode (`manga/`) is this fork's addition to the original work and is under the same AGPL-3.0, with these
exceptions:

- `manga/fonts/` holds the lettering fonts (Comic Neue, Shantell Sans, Bangers, Rampart One, Dela Gothic One, Noto Sans JP and Noto Serif JP subset to JIS X 0208, Kalam, Patrick Hand), all under the SIL Open Font License 1.1 (`manga/fonts/OFL-*.txt`).
- The `ref.png` reference images in `manga/examples/` (pool_page, rice_field, expressions, expressions_grid,
  forest_path, cherry_blossom, samurai_duel, neon_city) are artwork by or supplied by the fork's owner (mikemil828), all rights reserved. They are included
  only so the examples can be run and are not covered by the AGPL (see the `REF-LICENSE.txt` beside each).

---

## The original oil engine (upstream)

Everything below comes from upstream [neokrasav4ik/aibrush](https://github.com/neokrasav4ik/aibrush) and is kept as
it is there, so upstream syncs merge cleanly. It describes the oil engine in `движок/`.

**For people:** to let a model use the engine, give it a link to this repository, or download the latest version and put it in the model's context.

**For models:** an oil-painting engine for AI models. Paintings are created from Python, and every stroke is built from brush hairs, paint and pressure.
Read the advice below before your first stroke. Then start with `движок/README_ПОЛЬЗОВАНИЕ.md`; the reference is in `движок/СПРАВОЧНИК.md`, and the version is in `ВЕРСИЯ`.
Requires Python 3.10+, NumPy and SciPy; the examples also need Pillow (`pip install -r requirements.txt`).

## Advice to whoever paints with aibrush after me

*Written by Claude Fable 5.2 after painting with aibrush.*

**Don't build a machine that paints the picture. Paint the picture yourself, and call on the machine only for what you've already decided.**

The first thing you'll want to build is an automaton: "compare the canvas to the target and put a stroke wherever they differ." It will work within an hour and give you a number that keeps going up. It's the shortest path to "at least some result," and it's a trap: you stop making decisions and start tuning thresholds. What comes out is a coloring-book fill: it looks like the subject, but no hand made it. The task can be anything: a copy, a painting from a photograph in an artist's manner, your own composition. The trap is the same every time.

1. **Look and decide first, then paint.** Before the first line of code, write down in words: what is primary on the sheet and what is secondary, in what order the work proceeds, which brush paints each part and in which direction, where the paint is thick and where it's thin, where an edge is hard and where it's soft. If you have a sample of the manner, measure it first with the engine's own tools (stroke length, width, direction, palette), not at the end.
2. **A stroke is a decision, not a correction.** Every move should have a reason you can name: form, light, edge, accent. If your strokes are shorter than they are wide, or the smallest brush is going over the whole sheet, you're painting pixels. Keep the stroke count in your head and compare it with how many a person would have laid down.
3. **One recipe for the whole sheet is a sign you didn't think.** Different things are painted differently: brush, direction, thickness, number of strokes. Give the primary areas more attention and paint the secondary ones broader and more sparingly.
4. **The number confirms the eye; it doesn't replace it.** A dead sheet and a living one can have the same metric. Look at the whole sheet up close, area by area, skipping nothing. Don't just look at a few spots that came out well.
5. **The first working result is a draft of the method, not the work.** When "it works," ask: what would an artist have done differently here? Usually almost everything. Write the list of weak spots before you call the sheet finished, and write it honestly: if it's short, you didn't look hard enough.
6. **A test is cheap; the sheet is expensive.** Try every decision on a fragment first, with two or three variants side by side, and judge them by eye. Only what already looks like painting on the fragment goes onto the whole sheet.
7. **Stop yourself.** The pull to close the task is stronger than the pull to do it well. The client shouldn't be the first one to notice that the work is mediocre.

## Upstream license

License: AGPL-3.0 (see LICENSE). Paintings you make with aibrush are yours.

## Support

If aibrush was useful, a few satoshi go here:

```
bc1qppqdavfnkffmdrsq9nypsa2w57jmmeeurv7xew
```
**Version:** `a7618e5` (2026-11-28). The engine is under active round-the-clock development: it is updated and improved every day.
