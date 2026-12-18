"""Decode a restricted, bounded APNG subset for offline discovery replay."""
from io import BytesIO
from struct import unpack
from zlib import crc32

from PIL import Image

MAX_APNG_BYTES = 16 * 1024 * 1024
MAX_APNG_CHUNKS = 4096
_CANVAS_FIELDS = (b"\x08\x02\0\0\0", b"\x08\x06\0\0\0")
_COLOR_CHUNKS = {b"sRGB": 1, b"gAMA": 4, b"cHRM": 32, b"pHYs": 9}


def inspect_apng(raw, *, max_frames):
    """Bound the stream's structure before handing it to Pillow.

    Only plain opaque-output RGB/RGBA animations with no extra poster are
    supported. Avoid compressed ancillary metadata altogether.
    """
    if not 8 < len(raw) <= MAX_APNG_BYTES:
        raise ValueError("APNG exceeds encoded byte budget or is empty")
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Input is not an APNG")
    data = memoryview(raw)
    pos = 8
    canvas = count = None
    frames = seq = data_bytes = 0
    metadata = set()
    for chunk_index in range(MAX_APNG_CHUNKS):
        if pos + 12 > len(data):
            raise ValueError("Incomplete APNG")
        length, kind = unpack(">I4s", data[pos:pos + 8])
        end = pos + 8 + length
        if end + 4 > len(data):
            raise ValueError("Incomplete APNG chunk")
        if crc32(data[pos + 4:end]) != unpack(">I", data[end:end + 4])[0]:
            raise ValueError("APNG chunk checksum mismatch")
        body = data[pos + 8:end]
        pos = end + 4
        if chunk_index == 0:
            if kind != b"IHDR" or length != 13 or bytes(body[8:]) not in _CANVAS_FIELDS:
                raise ValueError("Use an 8-bit noninterlaced RGB or RGBA APNG")
            canvas = unpack(">II", body[:8])
        elif kind in _COLOR_CHUNKS and frames == 0:
            if length != _COLOR_CHUNKS[kind] or kind in metadata:
                raise ValueError("Invalid APNG color metadata")
            metadata.add(kind)
        elif kind == b"acTL" and frames == 0 and count is None and length == 8:
            count, _ = unpack(">II", body)
            if not 2 <= count <= max_frames:
                raise ValueError("APNG frame count outside replay budget")
        elif kind == b"fcTL" and count is not None and length == 26 and (frames == 0 or data_bytes):
            number, w, h, x, y = unpack(">IIIII", body[:20])
            disposal, blend = body[24:]
            if (number != seq or frames >= count or not w or not h or
                    x + w > canvas[0] or y + h > canvas[1] or disposal > 2 or blend > 1 or
                    (frames == 0 and ((w, h) != canvas or x or y))):
                raise ValueError("Invalid APNG frame control")
            frames += 1
            seq += 1
            data_bytes = 0
        elif kind == b"IDAT" and frames == 1:
            data_bytes += length
        elif kind == b"fdAT" and frames > 1 and length >= 4:
            if unpack(">I", body[:4])[0] != seq:
                raise ValueError("Invalid APNG sequence number")
            seq += 1
            data_bytes += length - 4
        elif kind == b"IEND" and length == 0 and frames == count and data_bytes and pos == len(data):
            return canvas, count
        else:
            raise ValueError("Unsupported or misordered APNG chunk (no separate poster or extra metadata)")
    raise ValueError("APNG exceeds chunk budget")


def decode_frames(raw, *, canvas, count):
    """Yield derived static RGB PNGs, not an assertion of original PNG bytes."""
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as source:
            if source.size != canvas or source.n_frames != count or source.default_image:
                raise ValueError("APNG decoder disagrees with clip canvas or frame count")
            for ordinal in range(count):
                source.seek(ordinal)
                source.load()
                if source.mode == "RGBA" and source.getextrema()[3] != (255, 255):
                    raise ValueError("APNG replay requires an opaque displayed canvas")
                with source.convert("RGB") as image, BytesIO() as png:
                    # No untrusted metadata, and a single static PNG per sample.
                    image.info.clear()
                    image.save(png, format="PNG", compress_level=1)
                    encoded = png.getvalue()
                yield encoded, None
    except (OSError, EOFError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid APNG frame data") from exc
