"""A profile's accent colour: the colour its avatar reads as, for the stripe of its embeds and
panels. Worked out once, when the avatar is set, and stored beside the URL it was read from
(`config["avatar_accent"] = [url, 0xRRGGBB]`): a stamp, so an avatar changed by any path
that does not work one out shows the fallback, never another picture's colour.
"""
import asyncio
import colorsys
import zlib
from typing import Any, Dict, Optional

from . import mimic_media
from .discord_cdn import is_discord_attachment, is_web_url, signed_attachment_url
from .helpers import DEFAULT_AVATAR_COUNT
from .http_client import get_capped, get_shared_client

#: Relative luminance kept between these: 3:1 (WCAG, for a shape) against both the dark
#: theme's embed grey #2B2D31 (0.026) and the light theme's #F2F3F5 (0.89).
LUMINANCE_BAND = (0.18, 0.26)
#: HLS saturation a coloured avatar is lifted to, so the stripe reads as a colour.
MIN_SATURATION = 0.4
#: A non-Discord avatar is fetched whole, so it is capped; Discord's is shrunk to 32 px first.
_MAX_AVATAR_BYTES = 2 * 1024 * 1024
#: Discord's six default avatars, in `default_profile_avatar_url`'s order, so a profile with
#: no picture of its own takes the colour of the face it speaks with.
_DEFAULT_AVATAR_COLOURS = (0x5865F2, 0x757E8A, 0x3BA55C, 0xFAA61A, 0xED4245, 0xEB459F)
assert len(_DEFAULT_AVATAR_COLOURS) == DEFAULT_AVATAR_COUNT


def _luminance(r: float, g: float, b: float) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def settle(rgb: int, chromatic: bool) -> int:
    """`rgb` with its saturation lifted (a grey one stays grey) and its lightness moved
    into LUMINANCE_BAND. Never 0, which Discord reads as no colour."""
    h, l, s = colorsys.rgb_to_hls(*(((rgb >> shift) & 255) / 255 for shift in (16, 8, 0)))
    s = max(s, MIN_SATURATION) if chromatic else 0.0

    def lum(light: float) -> float:
        return _luminance(*colorsys.hls_to_rgb(h, light, s))

    low, high = LUMINANCE_BAND
    if lum(l) < low:      # luminance rises with HLS lightness: bisect up to the band
        lo, hi = l, 1.0
        for _ in range(24):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if lum(mid) < low else (lo, mid)
        l = hi
    elif lum(l) > high:
        lo, hi = 0.0, l
        for _ in range(24):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if lum(mid) > high else (mid, hi)
        l = lo
    r, g, b = (round(c * 255) for c in colorsys.hls_to_rgb(h, l, s))
    return (r << 16) | (g << 8) | b


def name_accent(name: str) -> int:
    """The accent of a profile with no worked-out colour: its default avatar's, settled."""
    rgb = _DEFAULT_AVATAR_COLOURS[zlib.crc32(str(name).encode("utf-8")) % DEFAULT_AVATAR_COUNT]
    return settle(rgb, rgb != 0x757E8A)


def stored(config: Dict[str, Any]) -> Optional[int]:
    """The accent stored for the avatar the config has now, or None. Checked, since a
    `.mimic` or a copy carries the field as it came."""
    stamp = config.get("avatar_accent")
    if (isinstance(stamp, list) and len(stamp) == 2 and stamp[0] == config.get("custom_avatar_url")
            and isinstance(stamp[1], int) and 0 < stamp[1] <= 0xFFFFFF):
        return stamp[1]
    return None


async def avatar_accent(http: Any, url: Optional[str]) -> Optional[int]:
    """The settled accent of the avatar at `url`, or None: no URL, no `mimic_media`, a
    download that failed, or a picture it cannot read (a JPEG off Discord). `http` is the
    bot's `discord.http.HTTPClient`, to re-sign an expired attachment link."""
    if url is None or not is_web_url(url) or mimic_media.LIB is None:
        return None
    if is_discord_attachment(url):
        # The media proxy shrinks and converts it: ~1 KB of PNG, whatever was uploaded.
        signed = await signed_attachment_url(http, url)
        url = (signed.replace("https://cdn.discordapp.com/", "https://media.discordapp.net/", 1)
               + ("&" if "?" in signed else "?") + "format=png&width=32&height=32")
    try:
        response = await get_capped(get_shared_client(), url, _MAX_AVATAR_BYTES, timeout=10.0, guarded=True)
    except Exception as e:
        print(f"Accent: avatar not fetched ({type(e).__name__}).")
        return None
    if not response.content:
        return None
    picked = await asyncio.to_thread(mimic_media.dominant_colour, response.content)
    return settle(*picked) if picked else None
