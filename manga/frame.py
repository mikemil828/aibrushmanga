"""A reference image placed on the page.

Every drawing from a reference needs the same plumbing: convert reference pixels to page pixels, scale masks and
tone levels up to the page, lay tone from a reference-sized level map, and fill small hand-placed polygons.
`Frame` holds it, so a page script can read coordinates off the reference and draw with them directly.

    fr = Frame.fit((W, H), ref.shape[1::-1], box=(80, 80, 1920, 2840))
    fr.lay(sh, sky_mask, sky_levels)                 # tone from reference-sized arrays
    sh.stroke(fr.pts([(612, 688), (640, 704)]))      # reference coordinates -> page
    sh.fill(fr.poly(HAT))                            # a hand-placed polygon (reference px), smoothed
"""
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw

from . import geom
from .tone import tone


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
        """A reference-sized float array scaled onto the page (zeros outside the frame)."""
        im = Image.fromarray(np.asarray(a, np.float32), 'F').resize((round(self.RW * self.s), round(self.RH * self.s)),
                                                                     Image.BILINEAR)
        out = np.zeros((self.H, self.W), np.float32)
        x0, y0 = int(round(self.ox)), int(round(self.oy))
        dx0, dy0 = max(x0, 0), max(y0, 0)                    # clip to the page: a negative origin must not wrap
        dx1, dy1 = min(x0 + im.width, self.W), min(y0 + im.height, self.H)
        if dx1 > dx0 and dy1 > dy0:
            out[dy0:dy1, dx0:dx1] = np.asarray(im)[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0]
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

    def lay(self, sh, mask, level, kind='dot', angle=45.0, lpi=None):
        """Tone over a reference mask; level is a number or a reference-sized array.
        For kind='line', angle=90 gives horizontal lines (still water), 0 vertical ones."""
        m = self.upm(mask)
        lv = np.where(mask, level, 0) if np.ndim(level) else np.where(mask, float(level), 0.0)
        tone(sh, m, level=self.up(lv), lpi=lpi or self.lpi, kind=kind, angle=angle)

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
        yy, xx = np.mgrid[:self.H, :self.W]
        cx, cy = self.P(*c)
        return (xx - cx) ** 2 + (yy - cy) ** 2 < (r * self.s) ** 2

    def line(self, sh, pts, per=8, **kw):
        """A stroke through reference points, smoothed through a spline when it has more than two."""
        Q = geom.catmull(np.array(pts, float), per) if len(pts) > 2 else np.array(pts, float)
        sh.stroke(self.pts(Q), **kw)
