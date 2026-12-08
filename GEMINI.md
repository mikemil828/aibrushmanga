# aibrushmanga — Gemini Agent Guide

`aibrushmanga` is a fork of [neokrasav4ik/aibrush](https://github.com/neokrasav4ik/aibrush) that adds a black-ink-on-paper manga engine in `manga/` alongside the upstream oil-painting engine in `движок/`.

## Repository boundaries & upstream syncs

- **Work in `manga/`** (and root fork docs/workflows) unless the user explicitly asks to inspect or run the oil engine.
- **Leave `движок/`, `ВЕРСИЯ`, and `CLAUDE.md` untouched** so upstream syncs from `neokrasav4ik/aibrush` merge cleanly.
- **Reference images** (`manga/examples/*/ref*.png`, `manga/references/*.png`) are all-rights-reserved per their adjacent `REF-LICENSE.txt` files; do not redistribute or overwrite them unless asked.

## Read before drawing

1. Read the **"Advice to whoever paints with aibrush after me"** section in `CLAUDE.md`: decide first in writing, treat every stroke as an artistic decision (not pixel-matching error minimization), test on fragments first, and review honestly at viewing size.
2. Read **`manga/README.md`** for the full module index and house style, and **`manga/WORKFLOW.md`** for the 44-point workflow learned from existing examples.

## Core architecture

- **`manga/sheet.py` (`Sheet`)**: single float32 ink-coverage buffer over paper plus a non-photo-blue `sketch` layer (never printed). Coordinates are in *base pixels*; pen widths (`mm`) and screentones (`lpi`) are physical units scaled by `px_per_mm` and `scale`.
- **Journaling & replay (`manga/replay.py`, `manga/build.py`)**: every call logs to a `.jsonl` journal (raster masks/level maps in `<journal>.d/`). Pages drafted at screen size (e.g. 8 px/mm) must replay cleanly at print scale (`--scale 2`/`3`) and 600 DPI 1-bit (`--dpi 600 --fit letter --bw`).
- **Settings (`manga/settings.py`)**: style defaults live in `manga/settings.default.toml`. Never edit `settings.default.toml` for local/personal tweaks — use `manga/settings.local.toml` (git-ignored), `$MANGA_SETTINGS`, or `--settings FILE`. Run `python3 -m manga` to inspect active settings.
- **Humanize (`manga/humanize/`)**: simulated hand motion (off by default); keep journals reversible and respect per-part gentleness (`Sheet.part`, `Sheet.part_map`).

## House style & drawing rules

The default house style is the **published-manga look** (`STYLE=manga`; legacy cel shading is `STYLE=cel`). When drawing from a reference:

- **Decide in writing first**: put the inking plan at the top of the panel script (primary vs. secondary areas, pens, tones, hand-drawn parts).
- **Audit the reference first**: inspect faces/hands at 6x, check alignment between screened references and colour originals (`prep.colour_original`), and measure values in ink (`checks.ink_value` / `1 - sheet.ink`), not raw screen RGB.
- **Contrast & tone rules**:
  - **Solid black** only where the reference is truly black (blurred lightness < ~0.08).
  - **Near-black** (dark hair masses, wet asphalt, night walls) uses dense blue-noise `tone(..., kind='stipple')` (0.85–0.96), not solid black slabs.
  - **Pure paper** only where the reference is white.
  - **No bare tone cuts**: where two tones or patterns meet, either ink a line or blend gradually.
- **Hand-drawn parts own their pixels**: call `Sheet.reserve(mask)` (or helpers like `face.reserve_iris`) *before* `trace.ink_line_art` so traced lines never collide with drawn irises, blossoms, or textures.
- **Draw small repeating structure** (grass, hair strands, blossoms, straw weave, ruled city lines) with domain helpers (`nature`, `hair`, `blossom`, `texture`, `city`, `face`) rather than tracing blobs.
- **Work in reference coordinates** via `Frame`, never hardcoded page pixels.
- **Say what you cannot draw early**: log missing structural/pose/texture references in `manga/REFERENCES-WANTED.md` instead of spending rounds guessing.

## Everyday commands

Dependencies: Python 3.10+ (CI uses 3.12), `pip install -r requirements.txt` (`numpy`, `scipy`, `pillow`; optional `pytest`, `pytest-xdist`, `mediapipe` for `manga.pose`, `ffmpeg` for `manga.animate`).

```bash
# Inspect active style settings
python3 -m manga

# Fast test suite (~9s single core, ~5s with pytest-xdist)
python3 -m pytest manga/tests -q

# Full CI test suite (includes slow 600 DPI print-test calibration round-trip)
python3 -m pytest manga/tests -q -n auto -m "slow or not slow"

# Visual regression gallery (run after changing any drawing helper)
python3 -m manga.gallery check [name ...]
python3 -m manga.gallery sheet out.png
# Only after inspecting gallery-diff/ strips and confirming intentional changes:
python3 -m manga.gallery accept [name ...]

# Fast iteration on one region of a panel script
python3 -m manga.quick manga/examples/<name>/panel.py --ref-box x0 y0 x1 y1 --out try.png [--old panel.png] [--fast]

# Parameter sweep side-by-side against the reference
python3 -m manga.variants manga/examples/<name>/panel.py --set CONST=a,b,c --ref-box x0 y0 x1 y1 --out v.png

# Build page + journal + print file atomically (supports --cached)
python3 -m manga.build manga/examples/<name>/panel.py --print 2

# Full review bundle for a round (tiles, before/after, checks, outline gaps, moire, stroke stats)
python3 -m manga.review manga/examples/<name>/panel.py --build --print 2

# Standalone checks & stroke audit
python3 -m manga.checks panel.png ref.png x0 y0 x1 y1 --journal=page.jsonl
python3 -m manga.strokes page.jsonl
```

## Change checklist

- **Editing engine code in `manga/`**:
  - Preserve journal format backwards compatibility and scale-invariant replay (`--scale` and `--dpi --bw`).
  - Run `python3 -m pytest manga/tests -q` (and `-m "slow or not slow"` if touching `tone`, `sheet`, `replay`, or `printtest`).
  - Run `python3 -m manga.gallery check` if changing rendering, pens, tone, hatching, `face`, `hair`, `hand`, `effects`, `blossom`, `nature`, or `water`.
- **Drawing / iterating on a panel**:
  - Test changes on fragments (`tools.fragment` / `manga.quick`) before full builds.
  - End each round with `manga.review`, inspect tiles and viewing-size output, and write an honest weak-spots list.
  - Do not commit generated artifacts (`.manga-cache/`, `*.jsonl.d/`, `gallery-diff/`, `review/`).
