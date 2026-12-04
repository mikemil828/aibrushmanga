# Samurai duel

A tall single panel drawn from Michael's QWEN-Manga ComfyUI reference: two samurai at night, one in a black
robe shouting with his sword raised, one in a white robe blocking, blades crossed in a spark in front of the
moon, with pagodas, a pine, a cherry tree, a stone lantern and wet paving stones.

```
python3 manga/examples/samurai_duel/prep.py                              # measures the reference -> parts.npz (8 s)
python3 -m manga.build manga/examples/samurai_duel/panel.py --print 2    # panel.png + journal + print
python3 -m manga.review manga/examples/samurai_duel/panel.py            # tiles, checks, before/after
python3 -m manga.quick manga/examples/samurai_duel/panel.py --ref-box 440 380 820 720 --out try.png   # the faces
```

`ref.png` (1184 x 1760) and `ref-colour.png` were supplied by the fork owner and are all rights reserved, not
under the AGPL; see `REF-LICENSE.txt`.

The decisions are at the top of `panel.py`. In short:

- The reference is already a screened manga page: its value (screen blurred away, lines taken out first) sets
  one 60 lpi dot tone, black only where it is black, and its ink lines become pen strokes.
- **The colour original was not the same framing.** It came 1152 x 1728, 2-3% smaller, with a slightly
  different aspect. `prep.colour_original`'s shift search found it at correlation 0.72 only, so prep was done
  once by hand: SIFT points on both images, an affine fit with RANSAC (920 points, about 1 px left over),
  and the warped image saved as `ref-colour.png`. It is used for the white robe's fold shading.
- **Faces, hair, skin and the white robe take the reference's own dark pixels as lines** (blurred 0.7 px, under
  0.55, specks dropped), not the Hessian ridges the background uses: at this face size the ridge filter swelled
  the thin eye, nose and mouth lines into blobs and lost the profile. In the hair only near-black counts (the
  dark-stippled gaps between strands stay tone); in the robe only ridge-shaped dark counts (its fold shadows are
  stippled).
- Paper point: 0.85 on the figures (lightly dotted skin and cloth go to paper, Michael's rule), easing to 0.94
  in the background, so the night's light stipple (lit sky, wet stones) stays a light tone instead of paper. The
  two meet through a blur of a few mm, never a cut.
- The moon is a paper disc with one thin rim, inked only where sky surrounds it (not across the blade).
- The spark: the reference's own burst plus thin radial flash lines (`effects.flash`).
- The cherry tree's small flowers are drawn with `manga.blossom` at half the girl panel's size.

Round 3 (weak spots, no new references):
- The blades are fitted, not traced (`blades.py`). Their two edges are measured from the dark ridges in a corridor round a centre line read off by hand, fitted as smooth cubic offsets, and inked as one long stroke each: a thin back and a heavier cutting edge. The strokes stop inside the spark.
- The speed arcs are drawn as a white streak with a thin line on each side. Traced, each came out doubled.
- The lantern's lit window is paper with its frame and lattice ruled.
- The white robe's paper point is now 0.86, chosen from three variants side by side. The colour original's folds only add tone 0.18 darker than the lit cloth. The paper share now matches the reference.
- Pagodas: black only where the reference is near-black unblurred, with their tile rows kept as short white lines. Black specks smaller than 120 px are dropped (the stone lantern and ground had junk).
- The cherry crown's shaded clusters are outlined as rows of small arcs (`nature.scallops`). No flowers are drawn on the robe.

Round 4 (from references made with Krea 2 for these parts: a pagoda roof, a blossom crown, a katana clash and a lit
stone lantern; kept in project files, not in the repo; see `round4.py`):
- Pagoda roofs: each tiled band is ruled, not traced. Its ridge-side and eave curves are read by hand, and the tile
  rows run between them at a slant over a light tone. The left pagoda's eaves get a row of small paper tile ends.
  The right pagoda's tile ends were already in the value.
- Cherry crown: the big outlined flowers are gone. They read as stickers. Small paper five-petal silhouettes are
  packed over the crown on a light tone and over the black at its edge. The gaps between them make the clusters,
  and the branches are kept clear.
- The spark: white spikes cut out of the tone round a paper core, with a few thin lines outside. It was black
  radial lines before.
- The lantern: the panes are paper in a double frame of straight ruled sides with a lattice. The stone near them
  is lit. Inside the lantern only long traced lines are kept, so the black junk is gone.

Round 5 (the heads):
- Hair: only the near-black, line-shaped strands are black. Before, the whole dark mass was taken as ink and came
  out as one black slab. The dark stipple between strands is now a dark tone, and the light strands inside the
  dark are scraped out as white lines. The white samurai's rim-lit strands over the sky are found as light ridges
  next to the hair and kept as paper.
- The shouting samurai's near eye: its lower lid and pupil are drawn by hand. The traced lid broke up, and the
  pupil was lost.

Round 6:
- The shouting samurai's nose (turned away, nostrils showing) had filled in as a black blob; it is paper now, with
  its outline and two nostrils drawn by hand.
- The right pagoda's under-eave black gets a row of small paper rafter ends below the eave.
- About the paper-share check (10% drawn against 18%): 5.5 of the 8 points are the night background's light
  stipple, which keeps a light tone on purpose (paper point 0.94, Michael's choice). The rest is mostly the figures.

Round 7 (the lantern):
- Its block edges are ruled from the reference: the finial ball, cap block, roof slopes and eave, the firebox's
  lid, corner post and sill, and the platform. Before, it read as a soft blob.
- Its stone is a shade darker than the value gives (inside a hand-read outline, the window frames left out). It
  read pale and glowing all over, and now only the panes are lit. Blossom flowers are kept off it.

Round 8:
- Under the pagoda eaves the tone is capped at 0.8 and the reference's small light flecks are scraped out, so the
  dark is mottled the way the reference's is, not one flat black.
- The lantern roof's sweep was read again at 5x. It runs out to x 990, and the round 7 line that cut across the
  roof is gone.

Round 9 (Michael's notes on the panel):
- The nose: the closed outline with two nostrils read as a second eye. It is now open: the tip's underside, one
  nostril, and a short shadow edge from the brow.
- The moon: the disc was refitted at 4x (it was too small) and its rim goes all the way round, broken only where
  a blade is in front of it.
- The pine at left: drawn crisp. The tone is no longer eased there and is capped at a light value, the branches
  are black from the unblurred value, and the needles are short strokes, denser on the dark undersides, with tufted
  pad edges.
- The white samurai's hand on the hilt has five finger rolls in the reference (its error). Two hand-drawn
  four-finger versions did not work, so at Michael's word it stays as traced (FIST=1 brings the redraw back).
- The nostril sits on the reference's nostril, an oval tilted down to the right; the nose's paper patch and the
  brow line over it stop at the face edge.
