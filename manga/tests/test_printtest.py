"""The print test page: drawn at a low dpi, a fake scan (turned, skewed, shrunk, blurred) is measured back."""
import re

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as nd

from manga import printtest


@pytest.mark.slow                 # a whole page drawn, scanned and measured: about 4-7 s
def test_make_and_analyze_fake_scan(tmp_path):
    dpi = 150
    sh = printtest.make(dpi, str(tmp_path / 'page.png'))
    assert (sh.W, sh.H) == (1275, 1650)
    ink = 1 - np.asarray(Image.open(tmp_path / 'page.png').convert('L'), np.float32) / 255
    refl = 0.88 - np.clip(nd.gaussian_filter(ink, 0.5) * 1.2, 0, 1) * 0.85
    a, s = np.deg2rad(0.7), 0.99
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) / s
    out = (1760, 1300)
    off = np.array(refl.shape) / 2 - M @ (np.array(out) / 2)
    img = nd.affine_transform(refl, M, offset=off, order=1, cval=0.9, output_shape=out)[::-1, ::-1]
    g = np.clip(img, 0, 1) ** (1 / 2.2) * 255
    Image.fromarray(g.astype(np.uint8)).save(tmp_path / 'scan.png', dpi=(dpi, dpi))
    lines = printtest.analyze(str(tmp_path / 'scan.png'), str(tmp_path / 'rep'), page_dpi=dpi)
    text = '\n'.join(lines)
    assert 'page turned 180 deg' in text
    sx, sy = map(float, re.search(r'across ([\d.]+)%, down ([\d.]+)%', text).groups())
    assert abs(sx - 99.0) < 0.2 and abs(sy - 99.0) < 0.2
    assert 'skew 0.7' in text
    for f in ['report.txt', 'measurements.csv', 'curves.png', 'compare-tones.png']:
        assert (tmp_path / 'rep' / f).exists()
