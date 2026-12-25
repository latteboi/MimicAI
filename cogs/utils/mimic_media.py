"""The optional native media library, `native/mimic_media` (Rust): an animated GIF or WebP
as one PNG sheet of its frames, for a model to read; a PNG too large to post as a JPEG; and
the colour an avatar reads as.

Loaded once, at import, with stdlib ctypes -- `CDLL`, never `PyDLL`: only `CDLL` releases
the GIL for the call. Not built, failing to load, or built for another ABI version, it is
off (`LIB is None`): every GIF goes to a model as it was uploaded and an oversized picture
is refused, as before it existed.
A WebP that is not animated is left alone either way: every provider reads one.
"""
import contextlib
import ctypes
import mmap
import os
import platform
import struct
import tempfile
import threading
import zlib
from typing import NamedTuple, Optional, Tuple

from .constants import LIMIT_GIF_FRAME_PIXELS

#: The library's own `ABI_VERSION`. ctypes checks no signatures: a library built from older
#: source and called with these argument lists is memory corruption, not an error. 2: WebP. 3: png_to_jpeg. 4: dominant_colour.
ABI_VERSION = 4
LIBRARY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "native", "mimic_media", "target", "release",
    {"Darwin": "libmimic_media.dylib", "Windows": "mimic_media.dll"}.get(platform.system(), "libmimic_media.so"))

#: Up to 4 frames, each at most 256 px on its long side: a 2x2 sheet of at most 512x512,
#: one upload and one image's tokens. First frame only takes the sheet's whole size.
SHEET_FRAMES, SHEET_TILE, FIRST_TILE = 4, 256, 512
_SHEET_BYTES = FIRST_TILE * FIRST_TILE * 3
_U32 = ctypes.c_uint32
_U32P = ctypes.POINTER(_U32)
#: `gif_sheet_distinct`'s stats[0] when distinct frames were over budget.
_OVER_BUDGET = 0xFFFFFFFF
#: 4.4 MB for a 4K picture in 0.6 s on the e2-micro; lossy WebP took 1.7 s for the same size.
JPEG_QUALITY = 95
#: One conversion at a time: each is a burst of CPU on a 0.25 vCPU host.
_ONE_AT_A_TIME = threading.Lock()


def _load():
    if not os.path.exists(LIBRARY):
        print("mimic_media is not built: GIFs go as uploaded, oversized pictures are refused (Rust is optional).")
        return None
    try:
        lib = ctypes.CDLL(LIBRARY)
        lib.mimic_abi_version.argtypes, lib.mimic_abi_version.restype = [], _U32
        version = lib.mimic_abi_version()
        if version != ABI_VERSION:
            print(f"mimic_media is ABI {version}, this code expects {ABI_VERSION}: off until it is rebuilt.")
            return None
        vp, sz, u64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64
        lib.gif_info.argtypes = [vp, sz, _U32P, _U32P, _U32P]
        lib.gif_sheet.argtypes = [vp, sz, _U32, _U32, u64, vp, sz, _U32P, _U32P, _U32P]
        lib.gif_sheet_distinct.argtypes = [vp, sz, _U32, _U32, u64, vp, sz, _U32P, _U32P, _U32P, _U32P, _U32P]
        lib.gif_frame.argtypes = [vp, sz, _U32, vp, sz]
        lib.png_to_jpeg.argtypes = [vp, sz, ctypes.c_char_p, sz, _U32]
        lib.dominant_colour.argtypes = [ctypes.c_char_p, sz, _U32P, _U32P]
        for f in (lib.gif_info, lib.gif_sheet, lib.gif_sheet_distinct, lib.gif_frame, lib.png_to_jpeg,
                  lib.dominant_colour):
            f.restype = ctypes.c_int32
        return lib
    except (OSError, AttributeError) as e:  # AttributeError: a library from before the handshake
        print(f"mimic_media did not load ({type(e).__name__}: {e}): off.")
        return None


LIB = _load()


class Sheet(NamedTuple):
    path: str        # the PNG: the caller's to delete
    frames: int      # the GIF's own frame count
    shown: int       # frames on the sheet
    distinct: bool   # chosen because they differ; False when evenly timed or the first frame


@contextlib.contextmanager
def _mapped(path: str):
    """(address, length) of the file at `path`, or None if it will not open.

    Memory-mapped rather than read, so a large file is never a Python bytes object.
    `ACCESS_COPY`, because `from_buffer` refuses a read-only map; and the ctypes view goes
    before the map closes, or `close()` raises BufferError.
    """
    try:
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    except (OSError, ValueError):  # ValueError: an empty file
        yield None
        return
    try:
        view = ctypes.c_char.from_buffer(mm)
        try:
            yield ctypes.addressof(view), len(mm)
        finally:
            del view
    finally:
        mm.close()


def gif_sheet(path: str, first_only: bool = False) -> Optional[Sheet]:
    """The GIF or animated WebP at `path` as a PNG sheet of its frames, or None: no library,
    a file it cannot read, one over LIMIT_GIF_FRAME_PIXELS even as its first frame, or a
    WebP that does not move. Blocking: run it in a thread.
    """
    if LIB is None:
        return None
    with _ONE_AT_A_TIME, _mapped(path) as mapped:
        return _sheet(LIB, *mapped, first_only) if mapped else None


def png_to_jpeg(path: str) -> Optional[str]:
    """The PNG at `path` as a new JPEG file, the caller's to delete, or None: no library,
    not a PNG it can read, see-through pixels, or too many of them. Blocking: run it in a
    thread.
    """
    if LIB is None:
        return None
    with _ONE_AT_A_TIME, _mapped(path) as mapped:
        if mapped is None:
            return None
        fd, jpeg_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        out = os.fsencode(jpeg_path)
        rc = LIB.png_to_jpeg(*mapped, out, len(out), JPEG_QUALITY)
    if rc != 0:
        os.remove(jpeg_path)
        print(f"JPEG: none for an oversized picture (code {rc}).")
        return None
    return jpeg_path


def dominant_colour(data: bytes) -> Optional[Tuple[int, bool]]:
    """(0xRRGGBB, has a hue) for the PNG, GIF or WebP in `data`, or None: no library, or a
    picture it cannot read (a JPEG among them). Blocking: run it in a thread."""
    if LIB is None:
        return None
    rgb, chromatic = _U32(), _U32()
    with _ONE_AT_A_TIME:
        rc = LIB.dominant_colour(data, len(data), ctypes.byref(rgb), ctypes.byref(chromatic))
    return (rgb.value, bool(chromatic.value)) if rc == 0 else None


def _sheet(lib, data: int, size: int, first_only: bool) -> Optional[Sheet]:
    cw, ch, n = _U32(), _U32(), _U32()
    if lib.gif_info(data, size, ctypes.byref(cw), ctypes.byref(ch), ctypes.byref(n)) != 0:
        return None
    if n.value < 2 and ctypes.string_at(data, 4) == b"RIFF":
        return None  # a still WebP: sent as it is, not turned into a bigger PNG
    out = ctypes.create_string_buffer(_SHEET_BYTES)
    w, h, k = _U32(), _U32(), _U32()
    dims = (ctypes.byref(w), ctypes.byref(h), ctypes.byref(k))
    if first_only:
        rc = lib.gif_sheet(data, size, 1, FIRST_TILE, LIMIT_GIF_FRAME_PIXELS, out, len(out), *dims)
        distinct = False
    else:
        pk, stats = (_U32 * SHEET_FRAMES)(), (_U32 * (4 + SHEET_FRAMES))()
        rc = lib.gif_sheet_distinct(data, size, SHEET_FRAMES, SHEET_TILE, LIMIT_GIF_FRAME_PIXELS,
                                    out, len(out), *dims, pk, stats)
        distinct = stats[0] != _OVER_BUDGET
    if rc != 0:
        # Numbers only, never a name.
        print(f"GIF sheet: none for {cw.value}x{ch.value}, {n.value} frames (code {rc}); sent as uploaded.")
        return None
    fd, sheet_path = tempfile.mkstemp(suffix=".png")
    try:
        with os.fdopen(fd, "wb") as f:
            _write_png(f, out, w.value, h.value)
    except BaseException:  # a full disk, which a part-written sheet left behind keeps full
        os.remove(sheet_path)
        raise
    return Sheet(sheet_path, n.value, k.value, distinct)


def _write_png(f, raw, w: int, h: int) -> None:
    """Raw RGB as a PNG, stdlib only. zlib level 0: level 1 cost 12x the CPU on the
    e2-micro (151 vs 13 ms) for a file half the size."""
    stride, mv = w * 3, memoryview(raw).cast("B")
    rows = b"".join(p for y in range(h) for p in (b"\0", mv[y * stride:(y + 1) * stride]))

    def chunk(tag: bytes, body: bytes) -> None:
        f.write(struct.pack(">I", len(body)) + tag)
        f.write(body)
        f.write(struct.pack(">I", zlib.crc32(body, zlib.crc32(tag))))

    f.write(b"\x89PNG\r\n\x1a\n")
    chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    chunk(b"IDAT", zlib.compress(rows, 0))
    chunk(b"IEND", b"")
