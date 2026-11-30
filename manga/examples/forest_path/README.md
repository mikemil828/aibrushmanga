# Forest-path panel

A single wide panel with no figure, drawn to test the engine on a purely environmental scene: tall trunks,
light shafts, mossy banks with roots, ferns, a path into a bright gap and a few white butterflies.

```
python3 manga/examples/forest_path/prep.py             # region map -> zones.npz (about 2 s)
python3 -m manga.build manga/examples/forest_path/panel.py --print 2   # panel.png + journal + panel_print.png
python3 -m manga.quick manga/examples/forest_path/panel.py --ref-box 700 800 1250 1080 \
    --old manga/examples/forest_path/panel.png --out try.png             # one area only, for a quick try
```

`ref.png` (1920 x 1080) was created by the fork owner and is all rights reserved, not under the AGPL; see `REF-LICENSE.txt`.

The decisions are written at the top of `panel.py`. Drawn by hand rather than taken from colour: every trunk
(`trunks.py`, rows of left and right edge read off `tools.gridcrop`), the ground line, the path, the light
shafts, the roots, the right-hand rock, the fern fronds and broadleaf plants, and the butterflies. Colour only
splits things inside a zone (lit bark from shaded bark, sunlit moss from shade, the canopy's lit leaves).

Lessons:
- Colour can't separate a dark trunk from dark canopy, and a directional filter can't find the shafts: both
  overlap the leaf texture. Hand shapes took less time than tuning thresholds.
- Depth by value: near trunks black with scraped bark flecks, mid trunks a dark tone, far ones tone only, all
  fading to paper toward the gap the path leads into.
- Moss reads as moss when its edge is clumpy (`nature.clump_edge`) and the marks thicken toward the shade
  (`nature.moss`); three flat tones with smooth edges read as camouflage.
- Mid trunks need something at their feet (an undergrowth band with a lumpy top), or they stand on a ruled line.
- Roots need the shadow they cast on the bank below them, and a rim of light on top when they lie in shade.
- The canopy is drawn with `nature.canopy` (`CANOPY=old` gives the round-10 canopy): the reference's lightness,
  lifted where it is yellow-green, split into four classes; the sunlit clumps a light tone (not paper: paper is
  kept for the sky showing through), leaf arcs on their lower sides, single leaves near the top, all thinned by
  the same haze and glow as the rest of the background.
- The rocks are drawn with `nature.rock` (`ROCK=old` gives the round-10 rocks). The right rock is ten flat facets
  with a thin white ridge where two dark planes meet, the sunlit band paper, and only its left edge outlined (the
  top is under the moss, the bottom in the plants). A rounded height field alone read as a pillow, not a rock.
- `python -m manga.checks panel.png ref.png 80 80 2832 1628 --journal=page.jsonl` lists the places that break the
  black/white rule or meet in a bare cut.
