# Head angles

A bob-haired girl from six angles, re-inked from `manga/references/head-angles.png` (Michael's reference, all
rights reserved; see `manga/references/REF-LICENSE.txt`). The decisions are at the top of `panel.py`.

    python3 manga/examples/head_angles/panel.py            # about 30 s
    python3 -m manga.build manga/examples/head_angles/panel.py --print 2

Since round 3 it also reads `head-angles-colour.png` (Michael's colour version of the same sheet, which lines
up with the B&W one after a resize): the hair silhouette and the skin and cloth shadow shapes come from its flat
colours, the tone values and lines still from the B&W sheet. `COLOUR=0` draws from the B&W sheet alone.

What it shows: `manga.hair.draw` (dark dot tone in flat steps, strands along the flow, calm white strands in
the solid black, white slivers for the light), the reference's line art as pen strokes, eyes cut out of the
fringe by hand-placed ellipses, skin and cloth shadows as slanted line tone with clean edges.

Weak spots (2026-11-30): the eyes are placed by hand (`EYES`), so a new sheet needs new numbers; the T-shirt
folds lose the reference's soft strokes and become small tone patches; the hair outline has a thin paper rim in
places; the back-of-head hair is flatter than the reference, whose black carries more visible strands.
