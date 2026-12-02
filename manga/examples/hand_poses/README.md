# Hand poses

Six hands (open palm, relaxed, peace sign, pointing, fist, holding a pencil), re-inked from
`manga/references/hand-poses.png` (Michael's reference, all rights reserved; see
`manga/references/REF-LICENSE.txt`). The decisions are at the top of `panel.py`.

    python3 manga/examples/hand_poses/panel.py             # about 6 s

Since round 6 it also reads `hand-poses-colour.png` (Michael's colour version, which lines up after a resize): the
cast shadows' shapes and the pencil's wood come from its flat colours. `COLOUR=0` draws from the B&W sheet alone.

What it shows: the reference's lines as pen strokes, each cast shadow as one stipple step with a smoothed hard
edge, a dark band too wide for a pen line (the pencil's shaded side) turned into tone, rounded ruled frames.

Weak spots (2026-11-30): this is a re-ink of the reference, not a hand built from construction, so it does not
yet help draw a hand in a new pose; the pencil's upper edge is soft and its tip a blob; the fist's inner contours
are wobblier than the reference; the handwritten labels are left off.
