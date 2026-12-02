# References wanted

Things the engine or the AI has had trouble drawing, and the reference that would help most. Whoever draws, add a
line here **as soon as you hit something hard**, and say it to Michael in the reply, so he can supply a reference
before the next round instead of after it. Move a line to "Got it" when a reference arrives.

| What is hard | What went wrong | Reference that would help | Added |
|-|-|-|-|
| Foliage and canopy | Reads as soft tone masses; leaves are blobs or generic ellipses | A close, sharp image of leaves in sunlight, plus one hand-inked foliage sample (any manga's tree line work, from your own drawing) | 2026-11-29 |
| Rocks and stone | Smooth tone blob with no planes or cracks | A rock close-up with clear light and shade, and an inked rock if you have one | 2026-11-29 |
| Small far signs and distant detail | Lost in glow or noise | A crop of the far signs at full size | 2026-11-29 |
| Vehicles | Drawn as flat cutouts; planes only after several rounds | A car from three angles (front, side, three-quarter) | 2026-11-29 |
| Hands without a reference | Since 2026-12-02 a hand can be built from 21 joints (`sketch.hand`, `pose.curl`), but the shapes are cylinders and a slab: no knuckle bumps, finger pads, nails or palm creases, and a fist's fingers do not pack together. The detector misreads most drawn hands, so joints are marked by hand | Hand pose keypoints (DWPose/OpenPose hand from ComfyUI) on 20-30 hand images; a turnaround of one relaxed hand (palm, back, both sides, below); close-ups of a curled finger, fist knuckles and thumb in the published look; the poses needed most | 2026-12-02 |

## Got it

Arrived 2026-11-30 (hair sheet, head angles, hand poses, sakura sheet, straw-hat sheet, eye sheet):

| What is hard | What went wrong | Reference that would help | Added |
|-|-|-|-|
| Profile and extreme angles of a head | Far cheek straight, side lock a slab, eye too small | A turnaround sheet of the character (front, three-quarter, side, back) | 2026-11-29 |
| Hands | Traced hands read as shapes, not anatomy | Hands in a few poses (open, fist, holding a cup or pen) | 2026-11-29 |
| Hair as flow | Strands are uniform; no clumps or tapered locks | An inked hair sample at close range | 2026-11-29 |
| Cherry blossom clusters | Small flowers among the stippled ones lose their outlines and read as white blobs | A close-up of a blossom cluster inked in the same look (flowers at a few sizes) | 2026-11-30 |
| Straw-hat weave | Drawn as rings of short strokes; reads as scribble, not weave | A close-up of a straw brim in the same look | 2026-11-30 |

Used so far: the hair sheet in `manga.hair`, the head angles in `examples/head_angles`, the hand poses in
`examples/hand_poses` (with their colour versions, 2026-12-01).
