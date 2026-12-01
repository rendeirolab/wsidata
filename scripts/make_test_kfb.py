"""Build the two small KFB slides used by the test suite.

A genuine KFB file cannot be redistributed: KFBio slides are patient data, the
vendor publishes no sample, and OpenSlide has asked for a CC0 KFB file for
years without getting one. So this script writes two small KFBs that follow
the layout read by `kfbslide`, the reader wsidata uses for the format:

    section 0x01   file header (magic, pyramid shape, tile table location)
    section 0x02   macro image description + its JPEG
    section 0x03   label image description + its JPEG (optional)
    tile index     one 64-byte record per tile
    tile data      back-to-back JPEG tiles, in tile-index order

The two fixtures test different things:

* **synthetic.kfb** is 600 x 500 px with solid colour tiles whose colour
  identifies their level and position. It is the ground truth for coordinate,
  level and edge tests, down to exact pixel values.
* **real.kfb** is built from the actual pixels of a real KFBio-scanned slide:
  the 1200 x 736 visual reference PNG of slide HER2_001 from the ADEL dataset
  (Zenodo 10.5281/zenodo.15872690, CC BY 4.0), scanned on a KFB PRO 120 at
  40x. Its three levels are downsampled views of that whole slide, so the
  reader is exercised on real tissue, real JPEG content and a whole-slide
  macro image rather than solid colours.

Usage
-----
    python scripts/make_test_kfb.py tests/data/synthetic.kfb
    python scripts/make_test_kfb.py tests/data/real.kfb --real

For ``--real``, the source PNG is fetched from Zenodo if ``--source`` is not
given. The generated files are uploaded to the Hugging Face dataset
``RendeiroLab/LazySlide-data`` and downloaded by the ``test_kfb`` and
``test_real_kfb`` fixtures in ``tests/conftest.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import struct
import urllib.request
import zlib
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image

# Header constants
SECTION_1_START = b"\xf1\x01\xee\xee"
SECTION_1_END = b"\xff\x01\xee\xee"
SECTION_2_START = b"\xf1\x02\xee\xee"
SECTION_2_END = b"\xff\x02\xee\xee"
SECTION_3_START = b"\xf1\x03\xee\xee"
SECTION_3_END = b"\xff\x03\xee\xee"
HEADER_LENGTH = 96
ASSOC_SECTION_LENGTH = 52

# Slide parameters common to both fixtures: a 40x scan with three levels.
SCAN_SCALE = 40
TILE_SIZE = 256
LEVEL_SCALES = (40.0, 20.0, 10.0)  # downsample 1, 2, 4
MPP = 0.25

# Synthetic slide geometry
SYNTHETIC_WIDTH = 600
SYNTHETIC_HEIGHT = 500

# One solid colour per tile, keyed by (level, tile column, tile row). Colours
# are kept away from 0 and 255 so JPEG rounding cannot turn two tiles equal.
TILE_COLOURS = {
    (0, 0, 0): (220, 30, 30),  # red
    (0, 1, 0): (30, 180, 30),  # green
    (0, 2, 0): (30, 30, 220),  # blue
    (0, 0, 1): (230, 220, 30),  # yellow
    (0, 1, 1): (30, 200, 200),  # cyan
    (0, 2, 1): (220, 30, 200),  # magenta
    (1, 0, 0): (240, 140, 20),  # orange
    (1, 1, 0): (120, 60, 180),  # purple
    (2, 0, 0): (100, 110, 120),  # grey
}

MACRO_COLOUR = (10, 120, 200)  # blue-ish
LABEL_COLOUR = (240, 240, 240)  # almost white

# Real slide source: the ADEL dataset's visual reference for HER2_001.
ADEL_DOI = "10.5281/zenodo.15872690"
ADEL_ZIP_URL = "https://zenodo.org/api/records/15872690/files/her2_dataset.zip/content"
ADEL_PNG = "her2_dataset/images/HER2_001.png"


def _jpeg(image: Image.Image, quality: int = 95) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0)
    return buffer.getvalue()


def _solid(width: int, height: int, colour: tuple[int, int, int]) -> Image.Image:
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    pixels[...] = colour
    return Image.fromarray(pixels, mode="RGB")


def _level_size(scale: float, width: int, height: int) -> tuple[int, int]:
    """Level (width, height), computed as kfbslide does."""
    downsample = SCAN_SCALE / scale
    return int(width / downsample), int(height / downsample)


def _synthetic_level(level: int, scale: float, width: int, height: int) -> Image.Image:
    """A solid colour mosaic whose tiles identify their level and position."""
    level_width, level_height = _level_size(scale, width, height)
    pixels = np.empty((level_height, level_width, 3), dtype=np.uint8)
    for row in range(ceil(level_height / TILE_SIZE)):
        for column in range(ceil(level_width / TILE_SIZE)):
            colour = TILE_COLOURS[(level, column, row)]
            y = row * TILE_SIZE
            x = column * TILE_SIZE
            pixels[y : y + TILE_SIZE, x : x + TILE_SIZE] = colour
    return Image.fromarray(pixels, mode="RGB")


def _header(
    tile_count: int,
    base_width: int,
    base_height: int,
    section_2_offset: int,
    section_3_offset: int,
    tile_index_start: int,
    tile_index_end: int,
) -> bytes:
    """Section 0x01: the fields kfbslide reads, at its offsets."""
    header = bytearray()
    header += SECTION_1_START  # 0
    header += b"KFB\x00"  # 4: magic
    header += b"\x00" * 4  # 8: unused
    header += struct.pack("<f", 1.6)  # 12: version
    header += struct.pack("<I", tile_count)  # 16
    header += struct.pack("<I", base_height)  # 20
    header += struct.pack("<I", base_width)  # 24
    header += struct.pack("<I", SCAN_SCALE)  # 28
    header += b"JPEG\x00\x00\x00\x00"  # 32: compression
    header += struct.pack("<I", 0)  # 40: scan duration
    header += struct.pack("<q", 0)  # 44: scan timestamp
    header += struct.pack("<I", section_2_offset)  # 52
    header += struct.pack("<I", section_3_offset)  # 56
    header += struct.pack("<Q", tile_index_end)  # 60
    header += struct.pack("<Q", tile_index_start)  # 68
    header += struct.pack("<f", MPP)  # 76
    header += b"\x00" * 8  # 80: unused
    header += struct.pack("<I", TILE_SIZE)  # 88
    header += SECTION_1_END  # 92
    assert len(header) == HEADER_LENGTH
    return bytes(header)


def _associated_section(
    start: bytes,
    width: int,
    height: int,
    data_length: int,
) -> bytes:
    """Describe an associated image whose JPEG follows this 52-byte section.

    kfbslide reads the description at fixed offsets from the section start:
    height at +8, width at +12, JPEG length at +20, and the JPEG at +24
    (relative to the section start, i.e. immediately after these 52 bytes).
    """
    section = bytearray()
    section += start  # 0
    section += b"\x00" * 4  # 4: unused
    section += struct.pack("<I", height)  # 8
    section += struct.pack("<I", width)  # 12
    section += struct.pack("<I", 3)  # 16: samples per pixel
    section += struct.pack("<I", data_length)  # 20
    section += struct.pack("<I", ASSOC_SECTION_LENGTH)  # 24: JPEG offset
    section += b"\x00" * (ASSOC_SECTION_LENGTH - len(section))
    assert len(section) == ASSOC_SECTION_LENGTH
    return bytes(section)


def _tile_record(
    x: int,
    y: int,
    width: int,
    height: int,
    scale: float,
    data_length: int,
) -> bytes:
    """One 64-byte tile-table record, as kfbslide unpacks it."""
    return struct.pack("<4xIIIIf8xI28x", x, y, width, height, scale, data_length)


def _build_kfb(
    levels: list[tuple[float, Image.Image]],
    macro: Image.Image,
    label: Image.Image | None,
    *,
    base_width: int,
    base_height: int,
    quality: int = 90,
) -> bytes:
    """Assemble a KFB from per-level images and optional macro/label images."""
    tile_records = []
    tile_jpegs = []
    for scale, image in levels:
        width, height = image.size
        for row in range(ceil(height / TILE_SIZE)):
            for column in range(ceil(width / TILE_SIZE)):
                x = column * TILE_SIZE
                y = row * TILE_SIZE
                tile_width = min(TILE_SIZE, width - x)
                tile_height = min(TILE_SIZE, height - y)
                tile = image.crop((x, y, x + tile_width, y + tile_height))
                jpeg = _jpeg(tile, quality)
                tile_jpegs.append(jpeg)
                tile_records.append((x, y, tile_width, tile_height, scale, len(jpeg)))

    macro_jpeg = _jpeg(macro, quality)
    label_jpeg = _jpeg(label, quality) if label is not None else None

    section_2_offset = HEADER_LENGTH
    section_3_offset = 0
    tile_index_start = (
        section_2_offset + ASSOC_SECTION_LENGTH + len(macro_jpeg) + len(SECTION_2_END)
    )
    if label_jpeg is not None:
        section_3_offset = tile_index_start
        tile_index_start += ASSOC_SECTION_LENGTH + len(label_jpeg) + len(SECTION_3_END)

    tile_index = b"".join(_tile_record(*record) for record in tile_records)
    tile_index_end = tile_index_start + len(tile_index)

    contents = [
        _header(
            len(tile_records),
            base_width,
            base_height,
            section_2_offset,
            section_3_offset,
            tile_index_start,
            tile_index_end,
        ),
        _associated_section(
            SECTION_2_START, macro.width, macro.height, len(macro_jpeg)
        ),
        macro_jpeg,
        SECTION_2_END,
    ]
    if label_jpeg is not None:
        contents += [
            _associated_section(
                SECTION_3_START, label.width, label.height, len(label_jpeg)
            ),
            label_jpeg,
            SECTION_3_END,
        ]
    contents += [tile_index, *tile_jpegs]
    return b"".join(contents)


def build_synthetic_kfb() -> bytes:
    """Solid colour tiles at three levels, with macro and label images."""
    levels = [
        (
            scale,
            _synthetic_level(level, scale, SYNTHETIC_WIDTH, SYNTHETIC_HEIGHT),
        )
        for level, scale in enumerate(LEVEL_SCALES)
    ]
    return _build_kfb(
        levels,
        _solid(120, 90, MACRO_COLOUR),
        _solid(100, 75, LABEL_COLOUR),
        base_width=SYNTHETIC_WIDTH,
        base_height=SYNTHETIC_HEIGHT,
        quality=95,
    )


def _range(url: str, start: int, end: int | None = None) -> bytes:
    if start < 0:
        header = f"bytes={start}"
    else:
        header = f"bytes={start}-{end}"
    request = urllib.request.Request(
        url,
        headers={
            "Range": header,
            "Accept-Encoding": "identity",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def fetch_adel_png(destination: Path) -> Path:
    """Extract the ADEL visual reference PNG from its Zenodo zip.

    The zip is 497 MB; the central directory gives the one member's compressed
    bytes, so only that member (1.5 MB) is fetched.
    """
    if destination.exists():
        return destination

    tail = _range(ADEL_ZIP_URL, -65536)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("Zenodo zip: end of central directory not found")
    central_size, central_offset = struct.unpack("<II", tail[eocd + 12 : eocd + 20])
    central = _range(ADEL_ZIP_URL, central_offset, central_offset + central_size - 1)

    position = 0
    while position < len(central) - 4:
        if central[position : position + 4] != b"PK\x01\x02":
            raise RuntimeError("Zenodo zip: corrupt central directory")
        method = struct.unpack("<H", central[position + 10 : position + 12])[0]
        compressed_size = struct.unpack("<I", central[position + 20 : position + 24])[0]
        name_length, extra_length, comment_length = struct.unpack(
            "<HHH", central[position + 28 : position + 34]
        )
        local_offset = struct.unpack("<I", central[position + 42 : position + 46])[0]
        name = central[position + 46 : position + 46 + name_length].decode(
            "utf-8", "replace"
        )
        if name == ADEL_PNG:
            local = _range(ADEL_ZIP_URL, local_offset, local_offset + 1023)
            local_name_length, local_extra_length = struct.unpack("<HH", local[26:30])
            data_offset = local_offset + 30 + local_name_length + local_extra_length
            compressed = _range(
                ADEL_ZIP_URL,
                data_offset,
                data_offset + compressed_size - 1,
            )
            if method == 8:
                contents = zlib.decompress(compressed, -15)
            else:
                contents = compressed
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(contents)
            return destination
        position += 46 + name_length + extra_length + comment_length

    raise RuntimeError(f"Zenodo zip: member {ADEL_PNG} not found")


def build_real_kfb(source: Image.Image) -> bytes:
    """Three levels of a real KFBio-scanned slide, plus its macro image."""
    source = source.convert("RGB")
    base_width, base_height = source.size
    levels = []
    for scale in LEVEL_SCALES:
        width, height = _level_size(scale, base_width, base_height)
        if (width, height) == source.size:
            level = source
        else:
            level = source.resize((width, height), Image.Resampling.LANCZOS)
        levels.append((scale, level))
    # A macro image is the scan's overview of the slide.
    macro_width, macro_height = _level_size(LEVEL_SCALES[1], base_width, base_height)
    macro = source.resize((macro_width, macro_height), Image.Resampling.LANCZOS)
    return _build_kfb(
        levels,
        macro,
        None,
        base_width=base_width,
        base_height=base_height,
        quality=85,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Where to write the .kfb file")
    parser.add_argument(
        "--real",
        action="store_true",
        help="Build the real-slide fixture instead of the synthetic one",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="Real slide PNG (default: fetch the ADEL reference PNG)",
    )
    args = parser.parse_args()

    if args.real:
        source_path = args.source or args.output.with_name("HER2_001.png")
        if not source_path.exists():
            print(f"fetching {ADEL_PNG} from Zenodo ({ADEL_DOI})")
            fetch_adel_png(source_path)
        data = build_real_kfb(Image.open(source_path))
    else:
        data = build_synthetic_kfb()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"wrote {args.output} ({len(data)} bytes, sha256 {digest})")


if __name__ == "__main__":
    main()
