# Neon city street (single panel)

A rainy shopping street at night seen from above, drawn from `ref.png` (1920 x 1080, supplied by the fork's owner;
all rights reserved, see `REF-LICENSE.txt`). A test of the engine on an urban environmental scene.

    python3 prep.py      # zones.npz: sky + far city, neon signs and their tubes, lit windows, road, foreground
    python3 panel.py     # panel.png + page.jsonl (about 1 minute)
    python3 review.py panel.png out/   # close-ups beside the reference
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

Weak spots after round 1: the lit shop fronts at street level are a patchy mix of paper and tone; the reference's
dense starfield and Milky Way come out sparse; the far street toward the vanishing point is mostly paper; the
black on the right tower top keeps the reference's ragged shapes; umbrellas are small and simple.
