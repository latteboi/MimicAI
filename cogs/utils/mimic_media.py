"""The optional native media library, `native/mimic_media` (Rust): an animated GIF or WebP
as one PNG sheet of its frames, for a model to read.

Loaded once, at import, with stdlib ctypes -- `CDLL`, never `PyDLL`: only `CDLL` releases
the GIL for the call. Not built, failing to load, or built for another ABI version, it is
off (`LIB is None`) and every GIF goes to a model as it was uploaded, as before it existed.
A WebP that is not animated is left alone either way: every provider reads one.
"""
import ctypes
import mmap
import os
import platform
import struct
import tempfile
import threading
import time
import zlib
from typing import NamedTuple, Optional

from .constants import LIMIT_GIF_FRAME_PIXELS

#: The library's own `ABI_VERSION`. ctypes checks no signatures: a library built from older
#: source and called with these argument lists is memory corruption, not an error. 2: WebP.
ABI_VERSION = 2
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
#: One conversion at a time: each is a burst of CPU on a 0.25 vCPU host.
_ONE_AT_A_TIME = threading.Lock()


def _load():
    if not os.path.exists(LIBRARY):
        print("mimic_media is not built: animated GIFs go to models as uploaded (Rust is optional).")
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
        for f in (lib.gif_info, lib.gif_sheet, lib.gif_sheet_distinct, lib.gif_frame):
            f.restype = ctypes.c_int32
        return lib
    except (OSError, AttributeError) as e:  # AttributeError: a library from before the handshake
        print(f"mimic_media did not load ({type(e).__name__}: {e}): animated GIFs go to models as uploaded.")
        return None


LIB = _load()


class Sheet(NamedTuple):
    path: str        # the PNG: the caller's to delete
    frames: int      # the GIF's own frame count
    shown: int       # frames on the sheet
    distinct: bool   # chosen because they differ; False when evenly timed or the first frame


def gif_sheet(path: str, first_only: bool = False) -> Optional[Sheet]:
    """The GIF or animated WebP at `path` as a PNG sheet of its frames, or None: no library,
    a file it cannot read, one over LIMIT_GIF_FRAME_PIXELS even as its first frame, or a
    WebP that does not move. Blocking: run it in a thread.

    Memory-mapped rather than read, so a large GIF is never a Python bytes object.
    `ACCESS_COPY`, because `from_buffer` refuses a read-only map; and the ctypes view goes
    before the map closes, or `close()` raises BufferError.
    """
    if LIB is None:
        return None
    with _ONE_AT_A_TIME:
        try:
            with open(path, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        except (OSError, ValueError):  # ValueError: an empty file
            return None
        try:
            view = ctypes.c_char.from_buffer(mm)
            try:
                return _sheet(LIB, ctypes.addressof(view), len(mm), first_only)
            finally:
                del view
        finally:
            mm.close()


def _sheet(lib, data: int, size: int, first_only: bool) -> Optional[Sheet]:
    started = time.perf_counter()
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
        picks, distinct = [0], False
    else:
        pk, stats = (_U32 * SHEET_FRAMES)(), (_U32 * (4 + SHEET_FRAMES))()
        rc = lib.gif_sheet_distinct(data, size, SHEET_FRAMES, SHEET_TILE, LIMIT_GIF_FRAME_PIXELS,
                                    out, len(out), *dims, pk, stats)
        picks, distinct = list(pk)[:k.value], stats[0] != _OVER_BUDGET
    # Numbers only, never a name: what a retune of the distinct thresholds needs.
    shape = f"{cw.value}x{ch.value}, {n.value} frames"
    if rc != 0:
        print(f"GIF sheet: none for {shape} (code {rc}); sent as uploaded.")
        return None
    fd, sheet_path = tempfile.mkstemp(suffix=".png")
    with os.fdopen(fd, "wb") as f:
        _write_png(f, out, w.value, h.value)
    how = "first frame" if first_only else "distinct" if distinct else "over budget, evenly timed"
    print(f"GIF sheet: {shape} -> frames {picks} ({how}) in {(time.perf_counter() - started) * 1000:.0f} ms")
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
