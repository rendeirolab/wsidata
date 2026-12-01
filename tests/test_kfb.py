"""Tests for the KFB (KFBio) reader on the synthetic fixture.

The fixture is a small synthetic slide built by ``scripts/make_test_kfb.py``:
600 x 500 px at level 0 (40x), three levels (downsample 1, 2, 4), 256 px tiles,
and solid colour tiles whose colour identifies their level and position. No
real KFB file can be redistributed, so the colours are the ground truth here.
``tests/test_kfb_real.py`` covers the real-pixel fixture.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wsidata import open_wsi
from wsidata.reader import READERS

kfbslide = pytest.importorskip("kfbslide")

# Centres of level-0 tiles and the colour scripts/make_test_kfb.py paints them.
LEVEL0_TILES = [
    (128, 128, (220, 30, 30)),  # red
    (384, 128, (30, 180, 30)),  # green
    (556, 128, (30, 30, 220)),  # blue
    (128, 384, (230, 220, 30)),  # yellow
    (384, 384, (30, 200, 200)),  # cyan
    (556, 384, (220, 30, 200)),  # magenta
]

MACRO_COLOUR = (10, 120, 200)
LABEL_COLOUR = (240, 240, 240)

# JPEG rounding moves a solid colour by a pixel value or two, and libjpeg
# implementations differ slightly.
COLOUR_TOLERANCE = 8


def open_kfb(test_synthetic_kfb):
    return open_wsi(test_synthetic_kfb, reader="kfbslide", store=None)


def assert_colour(region, colour):
    np.testing.assert_allclose(
        region.reshape(-1, 3).mean(axis=0), colour, atol=COLOUR_TOLERANCE
    )


def test_kfbslide_is_registered():
    assert "kfbslide" in READERS

    READERS._ext_index = None
    READERS._build_ext_index()
    assert "kfbslide" in READERS._ext_index[".kfb"]


def test_kfb_file_is_detected(test_synthetic_kfb):
    assert kfbslide.OpenSlide.detect_format(test_synthetic_kfb) == "kfbio"


def test_kfb_auto_detected_by_extension(test_synthetic_kfb):
    wsi = open_wsi(test_synthetic_kfb, store=None)
    assert wsi.reader.name == "kfbslide"
    assert wsi.properties.n_level == 3
    wsi.close()


def test_kfb_auto_detected_without_extension(test_synthetic_kfb, tmp_path):
    """A .kfb under another name is still found by the reader priority list."""
    renamed = tmp_path / "slide.bin"
    renamed.write_bytes(Path(test_synthetic_kfb).read_bytes())

    wsi = open_wsi(renamed, store=None)
    assert wsi.reader.name == "kfbslide"
    wsi.close()


def test_kfbslide_properties(test_synthetic_kfb):
    wsi = open_kfb(test_synthetic_kfb)
    properties = wsi.properties

    assert properties.shape == [500, 600]
    assert properties.n_level == 3
    assert properties.level_shape == [[500, 600], [250, 300], [125, 150]]
    assert properties.level_downsample == [1.0, 2.0, 4.0]
    assert properties.mpp == pytest.approx(0.25)
    assert properties.magnification == pytest.approx(40)
    assert properties.bounds == [0, 0, 600, 500]
    assert wsi.reader.translate_level(-1) == 2
    wsi.close()


@pytest.mark.parametrize("x, y, colour", LEVEL0_TILES)
def test_kfbslide_reads_each_level0_tile(test_synthetic_kfb, x, y, colour):
    wsi = open_kfb(test_synthetic_kfb)
    region = wsi.read_region(x - 4, y - 4, 8, 8)
    assert region.shape == (8, 8, 3)
    assert_colour(region, colour)
    wsi.close()


@pytest.mark.parametrize(
    "level, x, y, colour",
    [
        # Level 1 is 300 x 250: tile 0 is orange, the 44 px edge tile purple.
        (1, 256, 250, (240, 140, 20)),
        (1, 556, 250, (120, 60, 180)),
        # Level 2 is 150 x 125 and fits in one tile.
        (2, 300, 248, (100, 110, 120)),
    ],
)
def test_kfbslide_reads_downsampled_levels(test_synthetic_kfb, level, x, y, colour):
    """x and y are level-0 coordinates; the size is at the requested level."""
    wsi = open_kfb(test_synthetic_kfb)
    region = wsi.read_region(x, y, 8, 8, level=level)
    assert region.shape == (8, 8, 3)
    assert_colour(region, colour)
    wsi.close()


def test_kfbslide_region_spans_tiles(test_synthetic_kfb):
    """A region crossing a tile boundary stitches both tiles in place, so a
    width and height that are swapped between reader and index would show."""
    wsi = open_kfb(test_synthetic_kfb)
    region = wsi.read_region(200, 200, 200, 200)
    assert region.shape == (200, 200, 3)

    # The boundary is at x = y = 256, i.e. column and row 56 of this region.
    # Stay a few pixels clear of the JPEG blocks at the seam.
    assert_colour(region[:50, :50], (220, 30, 30))  # red
    assert_colour(region[:50, 62:], (30, 180, 30))  # green
    assert_colour(region[62:, :50], (230, 220, 30))  # yellow
    assert_colour(region[62:, 62:], (30, 200, 200))  # cyan
    wsi.close()


def test_kfbslide_reads_across_the_chunk_boundary(tmp_path):
    """A level wider than OpenSlide's 4096 px read chunk, at a fractional
    downsample, must not show a seam. kfbslide maps a level-0 offset with
    int(x / ds), so OpenSlide's chunk offsets would land a pixel off."""
    spec = importlib.util.spec_from_file_location(
        "make_test_kfb", Path(__file__).parents[1] / "scripts" / "make_test_kfb.py"
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)

    width, height = 5000, 32
    columns = (np.arange(width) % 251).astype(np.uint8)
    base = np.tile(columns[None, :, None], (height, 1, 3))
    image = Image.fromarray(base)
    level = image.resize((1625, 10), Image.Resampling.LANCZOS)
    data = builder._build_kfb(
        [(40.0, image), (13.0, level)],
        Image.new("RGB", (32, 16)),
        None,
        base_width=width,
        base_height=height,
    )
    path = tmp_path / "wide.kfb"
    path.write_bytes(data)

    wsi = open_kfb(path)
    region = wsi.read_region(0, 0, 1625, 10, level=1)
    reference = wsi.reader.reader.read_region((0, 0), 1, (1625, 10)).convert("RGB")
    np.testing.assert_array_equal(region, np.asarray(reference))
    wsi.close()


def test_kfbslide_pads_regions_outside_the_slide(test_synthetic_kfb):
    """Like the other readers, a read past the slide edge keeps the requested
    size, with black outside."""
    wsi = open_kfb(test_synthetic_kfb)

    outside = wsi.read_region(600, 500, 16, 16)
    assert outside.shape == (16, 16, 3)
    assert outside.max() == 0

    corner = wsi.read_region(592, 492, 16, 16)
    assert corner.shape == (16, 16, 3)
    assert corner[:8, :8].min() > 0  # magenta tile
    assert corner[8:, :].max() == 0
    assert corner[:, 8:].max() == 0

    negative = wsi.read_region(-32, -32, 64, 64)
    assert negative.shape == (64, 64, 3)
    assert negative[:32, :32].max() == 0
    assert negative[32:, 32:].min() > 0  # red tile
    wsi.close()


def test_kfbslide_thumbnail(test_synthetic_kfb):
    wsi = open_kfb(test_synthetic_kfb)

    thumbnail = wsi.get_thumbnail(as_array=True)
    # The lowest pyramid level, 150 x 125, is below the default size of 500,
    # so it is returned unresized.
    assert thumbnail.shape == (125, 150, 3)
    assert wsi.thumbnail.size == (150, 125)

    # kfbslide ignores the size it is asked for; the reader fits it itself.
    small = wsi.get_thumbnail(as_array=True, size=50)
    assert max(small.shape[:2]) <= 50
    assert small.shape[0] / small.shape[1] == pytest.approx(500 / 600, rel=0.1)
    wsi.close()


def test_kfbslide_associated_images(test_synthetic_kfb):
    wsi = open_kfb(test_synthetic_kfb)
    assert set(wsi.associated_images) == {"macro", "label"}

    macro = wsi.associated_images["macro"]
    assert macro.shape == (90, 120, 3)
    assert_colour(macro, MACRO_COLOUR)

    label = wsi.associated_images["label"]
    assert label.shape == (75, 100, 3)
    assert_colour(label, LABEL_COLOUR)
    wsi.close()


def test_kfbslide_is_single_scene(test_synthetic_kfb):
    with pytest.raises(ValueError, match="does not support scene selection"):
        open_wsi(test_synthetic_kfb, reader="kfbslide", scene=1, store=None)
