# References wanted

Things the engine or the AI has had trouble drawing, and the reference that would help most. Whoever draws, add a
line here **as soon as you hit something hard**, and say it to Michael in the reply, so he can supply a reference
before the next round instead of after it. Move a line to "Got it" when a reference arrives.

| What is hard | What went wrong | Reference that would help | Added |
|-|-|-|-|
| Hands without a reference | Since 2026-12-02 a hand can be built from 21 joints (`sketch.hand`, `pose.curl`), and as of 2026-12-07 shapes include finger pads, tapered tips, seamless webbing, wrist cuff, fingernails, knuckle bumps, palm creases and fist packing (`pose.curl(..., spread=, pack=)`). However, the detector still misreads most drawn hands, so joints are marked by hand and foreshortened poses rely on approximate 2D joint data | Hand pose keypoints (DWPose/OpenPose hand from ComfyUI) on 20-30 hand images; close-ups of extreme hooked/foreshortened poses; a hooked/bent index finger, which Krea will not make, and keypoints on many hands | 2026-12-02 (2026-12-03: left hands, point at viewer, reach, fist knuckles, cup, pen, book, hip, hair, clasped and katana grip arrived as generated pairs, see "Got it"; 2026-12-07: anatomical shapes/details added in `sketch.hand`/`hand.ink`; still wanted: a hooked/bent index finger and keypoints on drawn hands) |

## Got it

Arrived 2026-11-30 (hair sheet, head angles, hand poses, sakura sheet, straw-hat sheet, eye sheet):

| What is hard | What went wrong | Reference that would help | Added |
|-|-|-|-|
| Profile and extreme angles of a head | Far cheek straight, side lock a slab, eye too small | A turnaround sheet of the character (front, three-quarter, side, back) | 2026-11-29 |
| Hands | Traced hands read as shapes, not anatomy | Hands in a few poses (open, fist, holding a cup or pen) | 2026-11-29 |
| Hair as flow | Strands are uniform; no clumps or tapered locks | An inked hair sample at close range | 2026-11-29 |
| Cherry blossom clusters | Small flowers among the stippled ones lose their outlines and read as white blobs | A close-up of a blossom cluster inked in the same look (flowers at a few sizes) | 2026-11-30 |
| Straw-hat weave | Drawn as rings of short strokes; reads as scribble, not weave | A close-up of a straw brim in the same look | 2026-11-30 |

Arrived 2026-12-03, generated in ComfyUI (Krea 2 photo + JANK2AnimeKrea2Turbo manga pass, colour and manga versions line up).
Files in project files `manga/references/` (index in its README.md, all picks in contact-sheet.png):

| What is hard | What went wrong | Reference that would help | Added |
|-|-|-|-|
| Foliage and canopy | Reads as soft tone masses; leaves are blobs or generic ellipses | A close, sharp image of leaves in sunlight, plus one hand-inked foliage sample (any manga's tree line work, from your own drawing) | 2026-11-29 |
| Rocks and stone | Smooth tone blob with no planes or cracks | A rock close-up with clear light and shade, and an inked rock if you have one | 2026-11-29 |
| Small far signs and distant detail | Lost in glow or noise | A crop of the far signs at full size | 2026-11-29 |
| Vehicles | Drawn as flat cutouts; planes only after several rounds | A car from three angles (front, side, three-quarter) | 2026-11-29 |
| Soft cloth shading | Folds drawn as hard tone steps | A soft cloth-shading close-up (blouse, sitting pleated skirt, draped sheet) | 2026-12-01 |
| City street parts | Poles vanish, signals blob, side crossings blobby, reflection streaks weak | Utility pole with wires, traffic signal, crosswalk at a steep angle, wet road with neon reflections at night | 2026-12-01 |
| Far side of the head in profile | Far cheek, side lock and back hair have no real form | Lost profile (two), strict profile with side lock, back view, five-view turnaround | 2026-12-03 |
| Hands the library lacks | Only right hands, no foreshortened or holding poses beyond the 24 | Left hand back and fist, point at viewer, reach at viewer, hip, hair, book, cup, pen, clasped hands, two-hand katana grip | 2026-12-03 |

Used so far: the hair sheet in `manga.hair`, the head angles in `examples/head_angles`, the hand poses in
`examples/hand_poses` (with their colour versions, 2026-12-01).

Made 2026-12-03 with Krea 2 (JANK2AnimeKrea2Turbo_v10, Michael's krea2_basic_expandable workflow), used in the samurai duel's round 4:

| What is hard | What went wrong | Reference that would help | Added |
|-|-|-|-|
| Cherry tree crown at a distance (samurai duel) | The flower helper draws single flowers; a far crown of hundreds of tiny flowers comes out as a blank paper mass with a few flowers on it | A close crop of a blossoming crown about 3-5 m away, ideally one inked in the manga look | 2026-12-01 |
| Pagoda roofs (samurai duel) | The dark roofs become a black mass; tile rows and bracket sets are lost | A pagoda or temple roof close-up at night (tiles, eaves, bracket sets), clean and large | 2026-12-01 |
| Katana blades and a clash spark (samurai duel) | Blade edges come out bumpy from tracing; the spark is a generic flash | A sword close-up (blade, guard, wrapped hilt) and one inked sword-clash spark | 2026-12-01 |
| Lit stone lantern (samurai duel) | The glowing window with its lattice turns to paper with black junk | A stone lantern close-up with its window lit | 2026-12-01 |
