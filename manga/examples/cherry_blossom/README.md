# Cherry-blossom girl

A tall single panel drawn from Michael's first reference in the published-manga house style (made with his
QWEN-Manga ComfyUI workflow): a girl in a straw hat with long black hair, blunt bangs and freckles, a blouse and
a dark sheer skirt, under cherry trees with falling petals.

```
python3 manga/examples/cherry_blossom/prep.py                         # measures the reference -> parts.npz (6 s)
python3 -m manga.build manga/examples/cherry_blossom/panel.py --print 2   # panel.png + journal + print (about 1 min)
python3 manga/examples/cherry_blossom/review.py                       # tiles and close-ups beside the reference
python3 -m manga.quick manga/examples/cherry_blossom/panel.py --ref-box 400 460 740 640 --out try.png   # one area
```

`ref.png` (1184 x 1760) was supplied by the fork owner and is all rights reserved, not under the AGPL; see
`REF-LICENSE.txt`.

The decisions are at the top of `panel.py`. The reference is already a screened manga page, so the work is to
redraw it with pens and tone rather than translate colour:

- Its value, with the stochastic screen blurred away and its ink lines taken out first (so no grey halo forms
  beside a line), sets one 60 lpi dot tone. Paper where the reference is white or only lightly dotted (Michael, round 3), black only where it is black.
- Its ink lines are found as dark ridges at page scale and laid as pen strokes with their own widths
  (`trace.ink_line_art`). Inside the hair and skirt only long lines count, since the dark screen there makes
  short false ridges.
- Drawn, not traced: the eyes (lash band from the reference's black, `face.manga_iris`, the tall oval pupils and
  catch-lights read off at 6x), the nose tick, freckles as single dots at the reference's places, the straw
  brim as rings of short maru strokes round the crown. Since round 6 the irises are `face.round_iris` (reserved
  with `face.reserve_iris` before tracing) and the brim is `texture.weave_rings`.
- The hair is a black mass where the reference is black, with the shine scraped out as white strands (light
  ridges), as in Michael's hair sheet. The sheer skirt gets the same white streaks for its pleats.
- Small blossoms the traced lines miss (`manga.blossom`, round 2, from Michael's sakura sheet): found as a small
  dark heart ringed by white petals, each drawn as a five-petal flower with notched tips, seams, stamens with dot
  tips and a light heart tone, front to back so overlapping flowers read as one cluster.
- The straw brim (round 2, from Michael's hat sheet): rings of short dashes round the crown, each ring staggered
  against the last like plaited straw; the traced texture inside the brim is dropped, its scalloped edge kept.
- Fallen petals on the path: the small paper ovals of the reference, scraped out of the ground tone.

- `ref-colour.png` is the colour original the screened reference was made from (same framing, supplied by
  Michael in round 6). The blouse folds and the sheer skirt take their value from it: the screened reference's
  stochastic dots give a blotchy value there, the colour one is smooth (`prep.colour_original`, `prep.fold_tone`).
- `drawing.gif` is the drawing replayed from its journal, lines first (`python -m manga.animate page.jsonl --order lines --gif drawing.gif`).

Lessons:
- A stochastic screen gives a blotchy blurred value. Smooth it more for tone than for the black mask.
- Mixing a black mask with a near-black tone in hair makes ragged islands. Smooth the black's edge and let the
  shine strands carry the hair's structure.
- Eye boxes must not reach the hair beside the eye, or the hair's dark becomes part of the lash band.
