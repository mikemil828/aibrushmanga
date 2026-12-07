"""A reference image placed on the page.

Every drawing from a reference needs the same plumbing: convert reference pixels to page pixels, scale masks and
tone levels up to the page, lay tone from a reference-sized level map, and fill small hand-placed polygons.
`Frame` holds it, so a page script can read coordinates off the reference and draw with them directly.

    fr = Frame.fit((W, H), ref.shape[1::-1], box=(80, 80, 1920, 2840))
    fr.lay(sh, sky_mask, sky_levels)                 # tone from reference-sized arrays
    sh.stroke(fr.pts([(612, 688), (640, 704)]))      # reference coordinates -> page
    sh.fill(fr.poly(HAT))                            # a hand-placed polygon (reference px), smoothed
"""
import contextlib

import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw

from . import geom
from .tone import tone


_WINDOW = None        # page box (x0, y0, x1, y1) that up() needs to fill, or None for the whole page


@contextlib.contextmanager
def window(box, margin=64):
    """While drawing only one area (tools.fragment), let every Frame scale reference arrays up for that area alone
    (plus `margin` page px, so contours traced from them close the same way) instead of the whole page. Outside
    it, up() returns zeros: draw nothing there that you keep."""
    global _WINDOW
    old = _WINDOW
    _WINDOW = None if box is None else (box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin)
    try:
        yield
    finally:
        _WINDOW = old


class Frame:
    def __init__(self, page_size, ref_size, origin=(0.0, 0.0), scale=1.0, lpi=60.0):
        self.W, self.H = int(page_size[0]), int(page_size[1])
        self.RW, self.RH = int(ref_size[0]), int(ref_size[1])
        self.ox, self.oy = float(origin[0]), float(origin[1])
        self.s = float(scale)
        self.lpi = float(lpi)

    @classmethod
    def fit(cls, page_size, ref_size, box, lpi=60.0):
        """Scale the reference to the box's width, top-left at the box's corner (the box's height should match the
        reference's aspect ratio; anything below the box is cut by the panel clip)."""
        x0, y0, x1, _ = box
        return cls(page_size, ref_size, (x0, y0), (x1 - x0) / ref_size[0], lpi)

    # ---- coordinates
    def P(self, x, y):
        """One reference point -> page point."""
        return (self.ox + self.s * x, self.oy + self.s * y)

    def pts(self, seq):
        """A sequence of (x, y) reference points -> list of page points."""
        return [self.P(x, y) for x, y in np.asarray(seq, float)[:, :2]]

    def to_page(self, x, y):
        return self.P(x, y)

    def to_ref(self, x, y):
        """One page point -> reference point (the inverse of P), e.g. for a pinned review comment."""
        return ((x - self.ox) / self.s, (y - self.oy) / self.s)

    def page_box(self, box):
        """A reference-px box (x0, y0, x1, y1) -> the same box in page px (ints)."""
        (x0, y0), (x1, y1) = self.P(box[0], box[1]), self.P(box[2], box[3])
        return (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))

    # ---- rasters
    def up(self, a):
        """A reference-sized float array scaled onto the page (zeros outside the frame). Inside frame.window(box)
        only that area is scaled (the same values, a fraction of the time)."""
        src = Image.fromarray(np.asarray(a, np.float32), 'F')
        sw, sh_ = round(self.RW * self.s), round(self.RH * self.s)
        out = np.zeros((self.H, self.W), np.float32)
        x0, y0 = int(round(self.ox)), int(round(self.oy))
        dx0, dy0 = max(x0, 0), max(y0, 0)                    # clip to the page: a negative origin must not wrap
        dx1, dy1 = min(x0 + sw, self.W), min(y0 + sh_, self.H)
        if _WINDOW is not None:
            dx0, dy0 = max(dx0, int(_WINDOW[0])), max(dy0, int(_WINDOW[1]))
            dx1, dy1 = min(dx1, int(_WINDOW[2])), min(dy1, int(_WINDOW[3]))
        if dx1 > dx0 and dy1 > dy0:
            # the resized image's pixels dx0-x0 .. dx1-x0 come from this box of the source (resize samples the same
            # points it would for the whole image, so the values match)
            kx, ky = src.width / sw, src.height / sh_
            box = ((dx0 - x0) * kx, (dy0 - y0) * ky, (dx1 - x0) * kx, (dy1 - y0) * ky)
            out[dy0:dy1, dx0:dx1] = np.asarray(src.resize((dx1 - dx0, dy1 - dy0), Image.BILINEAR, box=box))
        return out

    def upm(self, m, soft=0.0):
        """A reference-sized bool mask scaled onto the page. `soft` (ref px) rounds the mask's edge first, so a
        ragged or stair-stepped reference edge does not come out as visible steps once enlarged."""
        a = np.asarray(m, np.float32)
        if soft > 0:
            a = nd.gaussian_filter(a, soft)
        return self.up(a) > 0.5

    def cov(self, m, soft=0.8):
        """A reference-sized bool mask as page coverage (0..1) with a smooth, anti-aliased edge about one page px
        wide: for `Sheet.fill`, so a black or white shape's contour is not jagged."""
        a = nd.gaussian_filter(np.asarray(m, np.float32), max(soft, 0.3))
        g = max(soft, 0.3) * self.s * 2.5
        return np.clip((self.up(a) - 0.5) * g + 0.5, 0.0, 1.0)

    def lay(self, sh, mask, level, kind='dot', angle=45.0, lpi=None, grain_mm=None):
        """Tone over a reference mask; level is a number or a reference-sized array.
        For kind='line', angle=90 gives horizontal lines (still water), 0 vertical ones. For near-black
        (0.85-0.96) use kind='stipple' (grain_mm = dot spacing, 0.2 a good default): the dot screen clogs there."""
        m = self.upm(mask)
        lv = np.where(mask, level, 0) if np.ndim(level) else np.where(mask, float(level), 0.0)
        kw = {} if grain_mm is None else ({'stipple_mm': grain_mm} if kind == 'stipple' else {'grain_mm': grain_mm})
        tone(sh, m, level=self.up(lv), lpi=lpi or self.lpi, kind=kind, angle=angle, **kw)

    # ---- hand-placed shapes (reference px)
    def poly(self, pts, smooth=6):
        """Page mask of a closed polygon given in reference px; smooth > 0 rounds it through a Catmull-Rom spline."""
        p = np.asarray(pts, float)
        if smooth:
            p = geom.catmull(np.vstack([p, p[:1]]), smooth)
        im = Image.new('L', (self.W, self.H), 0)
        ImageDraw.Draw(im).polygon([self.P(x, y) for x, y in p[:, :2]], fill=1)
        return np.asarray(im, bool)

    def disc(self, c, r):
        """Page mask of a disc, centre and radius in reference px."""
        cx, cy = self.P(*c)
        R = r * self.s
        out = np.zeros((self.H, self.W), bool)
        x0, x1 = max(int(cx - R) - 1, 0), min(int(cx + R) + 2, self.W)
        y0, y1 = max(int(cy - R) - 1, 0), min(int(cy + R) + 2, self.H)
        if x1 > x0 and y1 > y0:                  # only the disc's own box: a page-sized grid per disc was slow
            yy, xx = np.mgrid[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = (xx - cx) ** 2 + (yy - cy) ** 2 < R ** 2
        return out

    def line(self, sh, pts, per=8, **kw):
        """A stroke through reference points, smoothed through a spline when it has more than two."""
        Q = geom.catmull(np.array(pts, float), per) if len(pts) > 2 else np.array(pts, float)
        sh.stroke(self.pts(Q), **kw)
