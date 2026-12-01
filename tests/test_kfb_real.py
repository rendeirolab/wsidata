"""Tests for the KFB reader on a fixture built from real slide pixels.

The fixture is built by ``scripts/make_test_kfb.py --real`` from the ADEL
dataset's visual reference for slide HER2_001 (Zenodo 10.5281/zenodo.15872690,
CC BY 4.0): a 1200 x 736 whole-slide image scanned on a KFB PRO 120 at 40x,
cut into three levels (downsample 1, 2, 4) and a 600 x 368 macro image. Its
container is written by that script, not by KFBio, so these tests exercise
real tissue and JPEG content rather than the vendor's exact file layout. The
statistics below are measured from that fixture; tolerances cover libjpeg
differences between platforms.
"""

import numpy as np
import pytest

from wsidata import open_wsi

kfbslide = pytest.importorskip("kfbslide")

FULL_MEAN = (223.3, 222.8, 223.2)
FULL_STD = 28.7
REGION = (200, 200, 128, 128)
REGION_MEAN = (215.4, 212.0, 208.9)
REGION_STD = 19.5


def open_kfb(test_real_kfb):
    return open_wsi(test_real_kfb, reader="kfbslide", store=None)


def test_real_kfb_is_detected(test_real_kfb):
    assert kfbslide.OpenSlide.detect_format(test_real_kfb) == "kfbio"


def test_real_kfb_auto_detected(test_real_kfb):
    wsi = open_wsi(test_real_kfb, store=None)
    assert wsi.reader.name == "kfbslide"
    wsi.close()


def test_real_kfb_properties(test_real_kfb):
    wsi = open_kfb(test_real_kfb)
    properties = wsi.properties

    assert properties.shape == [736, 1200]
    assert properties.n_level == 3
    assert properties.level_shape == [[736, 1200], [368, 600], [184, 300]]
    assert properties.level_downsample == [1.0, 2.0, 4.0]
    assert properties.mpp == pytest.approx(0.25)
    assert properties.magnification == pytest.approx(40)
    wsi.close()


def test_real_kfb_reads_the_whole_slide(test_real_kfb):
    """The three levels hold the real scan's tissue, not test colours."""
    wsi = open_kfb(test_real_kfb)

    image = wsi.read_region(0, 0, 1200, 736)
    assert image.shape == (736, 1200, 3)
    assert image.dtype == np.uint8
    np.testing.assert_allclose(image.mean(axis=(0, 1)), FULL_MEAN, atol=2.0)
    assert image.std() == pytest.approx(FULL_STD, abs=2.0)

    for level, deviation in [(1, 25.7), (2, 24.4)]:
        height, width = wsi.properties.level_shape[level]
        image = wsi.read_region(0, 0, width, height, level=level)
        assert image.shape == (height, width, 3)
        np.testing.assert_allclose(image.mean(axis=(0, 1)), FULL_MEAN, atol=2.0)
        assert image.std() == pytest.approx(deviation, abs=2.0)
    wsi.close()


def test_real_kfb_reads_a_tissue_region(test_real_kfb):
    wsi = open_kfb(test_real_kfb)
    x, y, width, height = REGION
    region = wsi.read_region(x, y, width, height)
    assert region.shape == (height, width, 3)
    np.testing.assert_allclose(region.mean(axis=(0, 1)), REGION_MEAN, atol=2.0)
    assert region.std() == pytest.approx(REGION_STD, abs=2.0)
    wsi.close()


def test_real_kfb_reads_partial_tiles_at_the_edge(test_real_kfb):
    """1200 x 736 is not a multiple of 256, so the last row and column are
    partial tiles; reading them keeps the requested size."""
    wsi = open_kfb(test_real_kfb)
    region = wsi.read_region(1100, 640, 100, 96)
    assert region.shape == (96, 100, 3)
    assert region.mean() == pytest.approx(246.0, abs=3.0)
    wsi.close()


def test_real_kfb_thumbnail(test_real_kfb):
    wsi = open_kfb(test_real_kfb)
    # The lowest pyramid level, 300 x 184, is below the default size of 500,
    # so it is returned unresized.
    thumbnail = wsi.get_thumbnail(as_array=True)
    assert thumbnail.shape == (184, 300, 3)
    assert thumbnail.mean() == pytest.approx(223.1, abs=2.0)

    # kfbslide ignores the size it is asked for; the reader fits it itself.
    small = wsi.get_thumbnail(as_array=True, size=100)
    assert max(small.shape[:2]) <= 100
    assert small.shape[0] / small.shape[1] == pytest.approx(736 / 1200, rel=0.1)
    wsi.close()


def test_real_kfb_macro(test_real_kfb):
    wsi = open_kfb(test_real_kfb)
    assert set(wsi.associated_images) == {"macro"}

    macro = wsi.associated_images["macro"]
    assert macro.shape == (368, 600, 3)
    np.testing.assert_allclose(macro.mean(axis=(0, 1)), FULL_MEAN, atol=2.0)
    assert macro.std() == pytest.approx(25.7, abs=2.0)
    wsi.close()
