import os
import uuid
import asyncio
import discord
import datetime
import dataclasses
import unicodedata
from collections import OrderedDict
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple
from urllib.parse import unquote, urlsplit

from ...utils.helpers import (
    _format_history_entry, _get_user_hash, attachment_mime, attachment_tag, CUSTOM_EMOJI_PATTERN,
    image_command_prefix, image_command_prompt, is_gif_link, is_media_attachment, links_to_read,
    strip_history_envelope, URL_FETCH_PATTERN,
)
from ...utils.attachment_limits import over_attachment_limit, skipped_attachment_note
from ...utils.http_client import get_shared_client
from ...utils import mimic_media
from ...utils.memory_tuning import low_memory
from ..api.streaming import DownloadTooLarge, _stream_to_tempfile
from ...managers.session_manager import feature_allowed, intern_turn, log_user_turn
from ...managers.session_history import reply_quote
from ...managers.ignored_users import IGNORED
from ...utils.constants import (
    defaultConfig, DISCORD_NOTICE_TAG, GIF_COPIES_MAX_BYTES, GIF_PREVIEW_WAIT_SECONDS, GIF_SHEET_LABELS,
    GIF_STILL_MAX_BYTES, GIF_STILLS_KEPT, GIF_TAG, IMAGE_SUFFIX_MIMES, MEDIA_CONTEXT_MAX_CHARS,
    ROUND_EMOJI_MAX, ROUND_MEDIA_MAX, ROUND_MEDIA_SKIPPED_NOTE, ROUND_URL_MESSAGES_MAX, STICKER_TAG,
    is_guild_admin,
)
from ...utils.discord_cdn import unsigned_attachment_url
from ...utils.signatures import unsign
from ...managers.session_state import Session


def said(message: Any) -> str:
    """What a message says, as its turn records it and wakewords are looked for in.

    What was typed, with each custom emoji as `:name:` -- what Server Context calls it, and
    what a character writes to use it -- then the name of any sticker sent with it. A
    notice Discord posts in
    someone's name -- a pin, a join, a boost -- has nothing typed: it says Discord's own
    line for it, tagged as Discord's. Read as typed, it reached the cast as an empty
    message from that person, replying to nothing they could see.

    Without any message signature: ours, on a profile's message replied to, and one
    pasted into a person's, which a character would otherwise read and repeat.
    """
    if message.type in (discord.MessageType.default, discord.MessageType.reply):
        text = unsign(message.clean_content)
    else:
        try:
            notice = message.system_content
        except AttributeError:  # a `guild_stream` notice reads an activity the member may not have
            notice = None
        # discord.py words it with the username; the turn's header has the display name.
        text = DISCORD_NOTICE_TAG.format(
            text=notice.replace(message.author.name, message.author.display_name)) if notice else ""
    text = CUSTOM_EMOJI_PATTERN.sub(r":\1:", text)
    return "\n".join(part for part in (text, sticker_tags(message)) if part)


def sticker_tags(message: Any) -> str:
    """Every sticker a message carries, by name: shown or not, the cast is told of it."""
    return " ".join(STICKER_TAG.format(name=s.name) for s in getattr(message, "stickers", ()))


def sticker_files(message: Any) -> List[Dict[str, Any]]:
    """A message's stickers as the attachment dicts a round sends a model, for those with
    a picture. Discord's own default stickers are vector animations its client draws
    (Lottie), with nothing a model can view, so they stay a name (`sticker_tags`).
    `label` is what the message says to name it: no file tag repeats it (`attachment_tag`),
    and the picture is sent after it (`labelled`).
    """
    return [{"url": s.url, "filename": f"{s.name}.{s.format.file_extension}",
             "content_type": f"image/{s.format.file_extension}", "label": STICKER_TAG.format(name=s.name)}
            for s in getattr(message, "stickers", ()) if s.format is not discord.StickerFormatType.lottie]


#: A GIF preview's still, typed by its file's extension. Google uploads a picture under the
#: type it is handed, so a still whose type cannot be told is left out, never guessed. A
#: `.gif` one (Tenor's) goes to `animated_parts` like an upload: a sheet, or its first frame.
_GIF_STILL_MIMES = {**IMAGE_SUFFIX_MIMES, ".gif": "image/gif"}
#: Tenor names a rendition by a code ending the file's folder: AAAAC, what Discord links, is the
#: full GIF (498 px, often over GIF_STILL_MAX_BYTES); AAAAM the tiny one (220 px, ~1/20 the
#: bytes, every other frame or so), which still fills a sheet's 256 px tile.
_TENOR_FULL_GIF = "AAAAC/"


def gif_files(message: Any) -> List[Dict[str, Any]]:
    """The preview Discord made for each GIF a message links (a `gifv` preview: Tenor, Klipy,
    Giphy), as the attachment dicts a round sends a model, labelled as a sticker is.

    A picture, never the GIF site's page: Klipy's answers anything but a browser with a 403
    (`helpers.links_to_read`). Where the picture moves (Tenor's GIF, Klipy's WebP),
    `animated_parts` makes it a sheet of frames; the MP4 Discord holds goes nowhere, since
    most providers cannot read video.
    """
    files = []
    for embed in getattr(message, "embeds", ()):
        if embed.type != "gifv":
            continue
        source = embed.thumbnail.url or ""
        path = urlsplit(source).path
        ext = os.path.splitext(path)[1].lower()
        site = embed.provider.name or urlsplit(embed.url or source).hostname or "a link"
        mime = _GIF_STILL_MIMES.get(ext)
        if not mime:
            # Which sites' stills are lost, and why: the only way to see it from here.
            print(f"GIF preview from {site} left out: its still is {ext or 'untyped'}, not PNG, JPEG, WebP or GIF.")
            continue
        proxied = embed.thumbnail.proxy_url or source
        host = urlsplit(source).hostname or ""
        if (host == "tenor.com" or host.endswith(".tenor.com")) and _TENOR_FULL_GIF in path:
            url, fallback = source.replace(_TENOR_FULL_GIF, "AAAAM/"), None  # the animation, at a size the cap allows
        elif ext == ".webp":
            # The site's own file: Discord flattens its copy of a WebP to one frame, where
            # Klipy's is the whole animation. Discord's still if the site will not serve it.
            url, fallback = source, (proxied if proxied != source else None)
        else:
            url, fallback = proxied, None
        files.append({"url": url, "filename": os.path.basename(path), "content_type": mime,
                      "label": GIF_TAG.format(source=site), "gif_still": True, "fallback": fallback})
    return files


async def gif_previews(message: Any) -> List[Dict[str, Any]]:
    """`gif_files`, waiting once for a preview Discord has yet to attach, each still on the
    bot's own copy (`fetched_stills`).

    Discord adds a link's preview a moment after the message, and with no message cache
    (`max_messages=None`) the bot never sees it land: a GIF link that arrived without one is
    fetched again after GIF_PREVIEW_WAIT_SECONDS. Still without one, the cast reads the link.
    """
    files = gif_files(message)
    if not files and any(is_gif_link(url) for url in URL_FETCH_PATTERN.findall(getattr(message, "content", None) or "")):
        await asyncio.sleep(GIF_PREVIEW_WAIT_SECONDS)
        try:
            files = gif_files(await message.channel.fetch_message(message.id))
        except Exception:
            files = []
    return await fetched_stills(files)


#: The copies the bot made for a model, oldest first: a GIF still by Discord's proxy address,
#: a GIF's sheet by (its address unsigned, or a `.gif` still's local copy, and the session's
#: mode). The files are this cache's
#: own: one falling out is deleted. `_GIF_PENDING` holds the ones being made, so two rounds
#: asking for the same one at once wait on one fetch or conversion.
# ponytail: files from before a restart stay in the temp dir until the OS clears it.
_GIF_STILLS: "OrderedDict[Any, _Copy]" = OrderedDict()
_GIF_PENDING: Dict[Any, "asyncio.Future"] = {}


class _Copy(NamedTuple):
    path: Optional[str]           # None: tried, and it cannot be made (a GIF the library refused)
    label: Optional[str] = None   # what the part is called, when the copy decides it
    size: int = 0


def _discard(path: Optional[str]) -> None:
    try:
        if path:
            os.remove(path)
    except OSError:
        pass


async def _cached_copy(key: Any, make) -> Optional[_Copy]:
    """The copy under `key`, made by `make()` once however many rounds ask at the same time.

    `make` answers a `_Copy`, or None for a failure worth trying again next time (a fetch
    that failed, low memory); a `_Copy` with no path is a failure kept, so a GIF the
    library cannot read is not downloaded again for every character in the round.
    """
    copy = _GIF_STILLS.get(key)
    if copy and (copy.path is None or os.path.exists(copy.path)):
        _GIF_STILLS.move_to_end(key)
        return copy
    task = _GIF_PENDING.get(key)
    if task is None:
        task = _GIF_PENDING[key] = asyncio.ensure_future(_keep(key, make))
        task.add_done_callback(lambda _done: _GIF_PENDING.pop(key, None))
    # Shielded: a round cancelled while it waits must not cancel another round's copy.
    return await asyncio.shield(task)


async def _keep(key: Any, make) -> Optional[_Copy]:
    copy = await make()
    if copy is None:
        return None
    _GIF_STILLS[key] = copy
    _GIF_STILLS.move_to_end(key)  # newest, even when it replaces a copy whose file went missing
    while len(_GIF_STILLS) > GIF_STILLS_KEPT or (
            len(_GIF_STILLS) > 1 and sum(c.size for c in _GIF_STILLS.values()) > GIF_COPIES_MAX_BYTES):
        _discard(_GIF_STILLS.popitem(last=False)[1].path)
    return copy


async def _local_still(url: str, fallback: Optional[str] = None) -> Optional[str]:
    """The bot's own copy of a GIF preview, fetched once, or None when it cannot be had:
    from `url`, else from `fallback` (Discord's still of a site's file).

    A provider is never handed the address: Discord's media proxy answered OpenRouter's
    servers with a 403, which failed the whole reply. Fetched here, whose servers Discord
    will talk to stops mattering, and every adapter already takes a local file.
    """
    async def fetch() -> Optional[_Copy]:
        for address in filter(None, (url, fallback)):
            try:
                path = await _stream_to_tempfile(address, get_shared_client(), max_bytes=GIF_STILL_MAX_BYTES)
            except Exception as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                then = "Discord's still instead" if address == url and fallback else "left out"
                # A GIF over the cap is the sender's file, not a fault: only a refusal or an
                # outage (the Klipy 403) is the journal's.
                if not isinstance(e, DownloadTooLarge):
                    print(f"GIF preview not fetched ({type(e).__name__}{f' {status}' if status else ''}); {then}.")
                continue
            return _Copy(path, size=os.path.getsize(path))
        return None
    copy = await _cached_copy(url, fetch)
    return copy.path if copy else None


async def fetched_stills(files: Sequence[Any]) -> List[Any]:
    """`files` with each GIF still on the bot's own copy, and one it could not fetch left
    out: the reply goes ahead without the picture rather than failing on it."""
    out = []
    for f in files:
        if isinstance(f, dict) and f.get("gif_still"):
            path = await _local_still(f["url"], f.get("fallback"))
            if path is None:
                continue
            f = {**{k: v for k, v in f.items() if k != "fallback"}, "url": path}
        out.append(f)
    return out


def _may_move(part: Any) -> bool:
    """A GIF, or a WebP, which may be animated: the library says which (`mimic_media`)."""
    return isinstance(part, dict) and str(part.get("mime_type", "")).split(";", 1)[0].strip().lower() in (
        "image/gif", "image/webp")


async def gif_sheet_part(part: Dict[str, Any], first_only: bool = False) -> Optional[Dict[str, Any]]:
    """`part`, a GIF or WebP someone sent, as a PNG sheet of its frames (`mimic_media`),
    labelled so the model reads it as one animation; or None when it cannot be one -- no
    library, low memory, a download that failed, a file the library cannot read or afford,
    or a WebP that does not move.

    Converted once per GIF and mode, whichever round or character asks: the cache is keyed
    by the mode because the setting is per session, and a GIF converted for a First frame
    only session must not reach another as its 4-frame sheet. The download is deleted once
    converted; the cache keeps the sheet.
    """
    url = part.get("url")
    if mimic_media.LIB is None or not url:
        return None
    # A picker GIF's still is already the bot's own copy (`fetched_stills`): read in place,
    # and left for its cache to delete.
    local = os.path.isabs(url)

    async def convert() -> Optional[_Copy]:
        if low_memory():
            return None
        try:
            # Under the attachment cap, through `safe_stream`: the address is someone's upload or link.
            path = url if local else await _stream_to_tempfile(url, get_shared_client())
        except Exception as e:
            print(f"GIF not fetched for its sheet ({type(e).__name__}); sent as uploaded.")
            return None
        try:
            sheet = await asyncio.to_thread(mimic_media.gif_sheet, path, first_only)
        except Exception as e:  # a full temp disk, say: no sheet, never a failed turn
            print(f"GIF sheet failed ({type(e).__name__}); sent as uploaded.")
            return None
        finally:
            if not local:
                _discard(path)
        if sheet is None:
            return _Copy(None)
        # A picker GIF goes by its label ("GIF from Tenor"): its file name is a temp file's.
        name = (part.get("label") or "").strip("[]") or unquote(urlsplit(url).path.rsplit("/", 1)[-1]) or "GIF"
        # A GIF of one frame is a picture: no animation wording (`GIF_SHEET_LABELS`).
        kind = (None if sheet.frames < 2 else "frames" if sheet.shown > 1
                else "still" if sheet.distinct else "first")
        label = GIF_SHEET_LABELS[kind].format(name=name, shown=sheet.shown, frames=sheet.frames) if kind else None
        return _Copy(sheet.path, label, os.path.getsize(sheet.path))

    copy = await _cached_copy((unsigned_attachment_url(url), "first" if first_only else "frames"), convert)
    if copy is None or copy.path is None:
        return None
    converted = {**part, "url": copy.path, "mime_type": "image/png"}
    if copy.label:
        converted["label"] = copy.label
    return converted


async def animated_parts(media: Sequence[Any], mode: Optional[str] = None) -> List[Any]:
    """`media` with each GIF and animated WebP as a sheet of its frames, in the session's
    mode (Scene -> Animated Images, `session["animated_images"]`). One that cannot be
    converted goes as it is: without the library, the bot sends what it always sent.

    The one conversion step: every path sending a round's media to a model comes through
    here -- the participant loop, the image round's references and a regeneration.
    """
    if mimic_media.LIB is None or not any(_may_move(p) for p in media):
        return list(media)
    return [(await gif_sheet_part(p, mode == "first")) or p if _may_move(p) else p for p in media]


def emoji_files(message: Any) -> List[Dict[str, Any]]:
    """A message's custom emojis, once each, as the attachment dicts a round sends a model.

    A still PNG even for an animated one: the CDN serves its first frame, and not every
    provider takes a GIF. Unicode emojis are text a model reads already. Labelled with the
    `:name:` the message says (`said`), and marked `emoji` for their own allowance (`_round_media`).
    """
    files: Dict[str, Dict[str, Any]] = {}
    for name, emoji_id in CUSTOM_EMOJI_PATTERN.findall(getattr(message, "content", None) or ""):
        files.setdefault(emoji_id, {"url": f"https://cdn.discordapp.com/emojis/{emoji_id}.png",
                                    "filename": f"{name}.png", "content_type": "image/png",
                                    "label": f":{name}:", "emoji": True})
    return list(files.values())


def media_part(attachment: Any) -> Dict[str, Any]:
    """The part a model is sent for one attachment, a `discord.Attachment` or a dict."""
    url = attachment.get("url") if isinstance(attachment, dict) else attachment.url
    # The bare type, without Discord's `; charset=` parameters: it goes on the wire as a
    # part's mimeType, and every provider matches it against a fixed table.
    part = {"url": url, "mime_type": attachment_mime(attachment)}
    if isinstance(attachment, dict):
        part.update((key, attachment[key]) for key in ("emoji", "label") if attachment.get(key))
    return part


def labelled(media: List[Dict[str, Any]]) -> List[Any]:
    """Round media as a model is sent it: each sticker and emoji after the text naming it.

    The pictures go at the end of the turn and the names are in the transcript, so a round
    with two emojis and a sticker was three unnamed pictures to pair with names by order.
    """
    return [item for part in media for item in ((part["label"], part) if part.get("label") else (part,))]


def media_context(lines: Sequence[str]) -> str:
    """What a round's people wrote, for a describer to read their attachments by.

    The lines are the round's turns as the log holds them, wrapped in `<Name> [ID: pid]
    [time]:`; that envelope is for the character and means nothing to a describer, which
    is shown the words alone. The newest are kept: the question is usually the last thing
    said, and a long scene is not what it is being asked about.
    """
    text = "\n".join(line for line in (strip_history_envelope(raw or "") for raw in lines) if line)
    return text[-MEDIA_CONTEXT_MAX_CHARS:].strip()


def reply_snapshot(message: Any) -> Dict[str, Any]:
    """The message a reply points at, as plain data: what a child bot's payload carries,
    and what `reply_record` reads, whichever way the reply arrived."""
    return {
        "id": message.id,
        "author_id": message.author.id,
        "author_name": message.author.display_name,
        "author_is_bot": bool(getattr(message.author, "bot", False)),
        "content": said(message),
        "created_at": message.created_at.isoformat(),
        "attachments": [{"url": a.url, "filename": a.filename, "content_type": a.content_type,
                         "size": a.size} for a in message.attachments]
                       + sticker_files(message) + emoji_files(message) + gif_files(message),
    }


async def referenced_message(message: Any) -> Optional[Dict[str, Any]]:
    """What `message` replies to, None when it is not a reply, and `{"missing": True}`
    when what it replied to cannot be loaded.

    The gateway delivers the replied-to message with the reply, and the client caches
    recent ones: a REST fetch is the last resort, not the first. It used to be the only
    one -- a round trip on the round's critical path for every reply, one after another.
    """
    reference = getattr(message, "reference", None)
    # A forward carries a reference too, to a message usually in another channel: it is
    # not a reply, and fetching it here would report it missing.
    if (not reference or not reference.message_id
            or getattr(reference, "type", None) == discord.MessageReferenceType.forward):
        return None
    target = reference.resolved or reference.cached_message
    if target is None:
        try:
            target = await message.channel.fetch_message(reference.message_id)
        except Exception:
            target = None
    # Someone who asked to be ignored (/data) is not quoted by another's reply either.
    if (target is None or isinstance(target, discord.DeletedReferencedMessage)
            or target.author.id in IGNORED):
        return {"id": reference.message_id, "missing": True}
    snapshot = reply_snapshot(target)
    snapshot["attachments"] = await fetched_stills(snapshot["attachments"])
    return snapshot


def mentioned_seat(profiles: Sequence[Dict[str, Any]], mentioned_ids: Sequence[int]
                   ) -> Optional[Dict[str, Any]]:
    """The seat of the first child bot `mentioned_ids` names, or None.

    Fed `message.raw_mentions`: the mentions typed, in the order typed. `message.mentions`
    also carries the author of a message being replied to, so a reply to one child bot
    would be read as an @ of it. A profile seated as a webhook is not its child bot's
    seat -- that account is not the one speaking in this channel.
    """
    for uid in mentioned_ids:
        for seat in profiles:
            if seat.get('method') == 'child_bot' and str(seat.get('bot_id')) == str(uid):
                return seat
    return None


#: Scripts written without spaces between words: a name in one runs straight into the
#: next word (アリスさん), so it needs no gap there to count as a whole word.
_UNSPACED_SCRIPTS = ("CJK", "HIRAGANA", "KATAKANA", "THAI", "LAO", "KHMER", "MYANMAR")


def _spaced_letter(char: str) -> bool:
    return char.isalnum() and not unicodedata.name(char, "").startswith(_UNSPACED_SCRIPTS)


def wakeword_position(words: Sequence[str], text_lower: str) -> Optional[int]:
    """Where the earliest of `words` appears in `text_lower` as a whole word, or None.

    Whole words, because a character's name is a wakeword too: found inside longer words,
    "Sam" fired on "same" and "Max" on "maximum". Only two letters of spaced scripts
    side by side join a word -- "Aliceさん" and "アリスさん" both hold a name.
    """
    best = None
    for word in words:
        word = word.strip().lower()
        if not word:
            continue
        start = text_lower.find(word)
        while start != -1 and (best is None or start < best):
            end = start + len(word)
            if not ((start and _spaced_letter(word[0]) and _spaced_letter(text_lower[start - 1]))
                    or (end < len(text_lower) and _spaced_letter(word[-1])
                        and _spaced_letter(text_lower[end]))):
                best = start
                break
            start = text_lower.find(word, start + 1)
    return best


class BatchedMessage(NamedTuple):
    """What the mid-round intake reads off a batched trigger, whichever shape it came in."""
    typed: str
    attachments: Sequence[Any]
    author_id: int
    author_name: str
    guild_id: int
    message_id: int
    created_at: datetime.datetime
    reply_ref: Optional[Dict[str, Any]]


def log_system_note(session: Session, content: str, new_round_turn_data: list) -> None:
    """A note nobody said -- the AI Director's -- as a SYSTEM turn the round reads. No
    name or timestamp header: it is not a line of the conversation."""
    system_content = f"<system_note>\n{content}\n</system_note>"
    session.unified_log.append(intern_turn({
        "turn_id": str(uuid.uuid4()),
        "is_user": False,
        "speaker_pid": "SYSTEM",
        "message_ids": [],
        "content": system_content,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }))
    new_round_turn_data.append((system_content, None, []))


def round_notes(triggers: Sequence[Any]) -> List[str]:
    """This round's `/continue note:`s, as `<system_note>` blocks for each speaker's final
    turn. Read off the triggers, never the log: a note is for the round it was given to."""
    return [f"<system_note>\n{t[1]}\n</system_note>" for t in triggers
            if isinstance(t, tuple) and t[0] == 'cue' and t[1]]


async def batched_message(trigger: Any) -> Optional[BatchedMessage]:
    """The message a trigger batched mid-round carries, or None for one that carries none.

    A message, or a child bot's payload -- the same message, taken whole by its
    listener. The intake used to read a discord.Message alone, so a payload batched
    mid-round was answered by nobody and never reached the log. Keyed on the tuple's
    kind, not on its holding a dict: a game beat carries one too, with no author.
    """
    if isinstance(trigger, tuple) and len(trigger) > 1 and trigger[0] == 'child_mention':
        p = trigger[1]
        return BatchedMessage(p['content'], p['attachments'], p['author_id'], p['author_name'],
                              p['guild_id'], p['id'], datetime.datetime.fromisoformat(p['timestamp']),
                              p.get('replied_to'))
    if not isinstance(trigger, discord.Message):
        return None
    return BatchedMessage(said(trigger), [*trigger.attachments, *sticker_files(trigger), *emoji_files(trigger),
                                          *(await gif_previews(trigger))],
                          trigger.author.id,
                          trigger.author.display_name, trigger.guild.id, trigger.id,
                          trigger.created_at, await referenced_message(trigger))


def reply_record(unified_log: List[Dict[str, Any]], ref: Optional[Dict[str, Any]]
                 ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, str]]]:
    """What a turn stores about the message it replies to, and that message's media to
    send with this round.

    A reply to a turn in the log stores its `turn_id` and nothing of its text: the
    history builder names it for a reader who has it in view and quotes it, from the
    log, for one who has not (`render_reply`). Anything else -- chat from before the
    session, another bot -- is a snapshot: who, when, and the start of what it said.

    The media goes out with this round because the log keeps none: a reply to a picture
    asks about the picture. Every file, not the first, and tagged in the reply so the
    character knows which message it came from.
    """
    if not ref:
        return None, []
    if ref.get("missing"):
        return {"missing": True}, []
    reply_media = []
    files = []
    for attachment in ref.get("attachments") or ():
        if not is_media_attachment(attachment):
            continue
        if over_attachment_limit(attachment):
            files.append(skipped_attachment_note(attachment))
            continue
        reply_media.append(media_part(attachment))
        if tag := attachment_tag(attachment):
            files.append(tag)
    record: Dict[str, Any] = {"files": files} if files else {}
    target = next((t for t in reversed(unified_log) if ref["id"] in (t.get("message_ids") or ())), None)
    if target is not None and not target.get("type") and target.get("turn_id"):
        record["turn_id"] = target["turn_id"]
    else:
        # A person as their turns name them; a bot has no id a header would carry.
        record["speaker"] = (ref["author_name"] if ref.get("author_is_bot")
                             else f"{ref['author_name']} [ID: {_get_user_hash(ref['author_id'])}]")
        record["at"] = ref["created_at"]
        if not ref.get("author_is_bot"):
            record["author_id"] = str(ref["author_id"])   # whose words, for a memory's `who`
        record["quote"] = reply_quote(ref.get("content") or "")
    return record, reply_media


class UserTurn(NamedTuple):
    """What one user message contributes to a round.

    `text_attachments` is already inside `content` and is handed back separately for the
    one caller that needs it on its own: an `!image` prompt, which is built from the
    message before the turn is, and which reads a .txt because Discord caps a message at
    2,000 characters. Returned rather than re-read, so the file is downloaded once.
    """
    content: str
    media_parts: List[Dict[str, str]]
    text_attachments: str


class ReadMessage(NamedTuple):
    """One user message with everything it needed the network for."""
    typed: str
    reply_ref: Optional[Dict[str, Any]]
    turn: UserTurn


@dataclasses.dataclass(slots=True)
class LookAhead:
    """What a round starts on while the channel settles (`_look_ahead`), so the wait is not
    spent idle. Tasks its intake and its fetches pick up; `stop` ends whatever they did not."""
    #: The batch it was started on: the search answers these messages and no others.
    triggers: List[Any]
    #: By message id.
    reads: Dict[int, "asyncio.Task[ReadMessage]"] = dataclasses.field(default_factory=dict)
    #: By the text the links were typed in.
    links: Dict[str, asyncio.Task] = dataclasses.field(default_factory=dict)
    search: Optional[asyncio.Task] = None
    #: The one starting the rest.
    task: Optional[asyncio.Task] = None

    def drop_search(self) -> None:
        for task in (self.task, self.search):
            if task is not None:
                task.cancel()
        self.search = None

    def stop(self) -> None:
        self.drop_search()
        for task in (*self.reads.values(), *self.links.values()):
            task.cancel()


class TriggerIntakeMixin:
    """Turns the raw triggers batched for one multi-profile round -- messages,
    reactions, replies, proactive kicks -- into the round's user-side history.
    """

    def _may_draw(self, session, channel_id: int, author_id: int) -> bool:
        """Whether this author's `!image` draws here (Scene -> Image Generation). Refused, the
        message is an ordinary turn: it cannot be answered privately, and the cast still
        hears what was said."""
        guild = getattr(self.cog.bot.get_channel(channel_id), "guild", None)
        member = guild.get_member(int(author_id)) if guild else None
        return feature_allowed(session, "images", is_guild_admin(member))

    async def log_unanswered(self, session, session_type, channel_id, triggers) -> None:
        """Write the messages among `triggers` to the log with no round to answer them.

        What /cancel leaves behind. A message is logged when a round reads it, so one the
        worker had taken off the queue, or /cancel emptied from it, was in no history at all:
        the next round never saw it and /purge had no turn to delete. Whatever the log
        already holds is skipped, so a round cancelled after its intake adds nothing.
        """
        messages = [t for t in triggers if isinstance(t, discord.Message)
                    or (isinstance(t, tuple) and t[0] in ('reply', 'child_mention'))]
        if not messages:
            return
        seen = [i for turn in session.unified_log for i in turn.get("message_ids") or ()]
        # The round's own intake, its results thrown away: reactions, notes and the rest of
        # what a batch can hold are not messages, and are the ones left out above.
        await self._collect_round_triggers(
            session, session_type, channel_id, messages, [], [], seen,
            False, "", None, "A user", session.config.owner_id, len(session.unified_log))
        await self.cog.session_manager.flush_session((channel_id, None, None), session_type)

    async def _read_message(self, message: Any) -> ReadMessage:
        """A round's message, or a child bot's payload of one, with what it replies to
        looked up and its text files read."""
        if isinstance(message, dict):
            # Taken whole by the child bot's listener, the snapshot of its reply included.
            typed, reply_ref, attachments = message['content'], message.get('replied_to'), message['attachments']
        else:
            typed, reply_ref = said(message), await referenced_message(message)
            attachments = [*message.attachments, *sticker_files(message), *emoji_files(message),
                           *(await gif_previews(message))]
        return ReadMessage(typed, reply_ref, await self._compose_user_turn(typed, attachments))

    def _look_ahead(self, session, session_type, channel, triggers, seat, override, cast_size,
                    recent_ids) -> LookAhead:
        """Starts on a round's reading, links and web search while the channel settles.

        The round's own intake, run early on a copy of the session: the search reads the
        log with these messages in it, and nothing may be written to the real one yet -- a
        message can still be deleted or cancelled, and a follow-up join it. The intake
        proper then runs as it always did and finds the reading done.
        """
        ahead = LookAhead(list(triggers))
        # Not a press batched behind the message: the intake takes it off its message, and
        # until the round has it, it can still be pulled back.
        triggers = [t for t in triggers
                    if not (isinstance(t, tuple) and t[0] in ('reaction', 'reaction_single'))]
        for trigger in triggers:
            message = trigger[1] if isinstance(trigger, tuple) and trigger[0] in ('reply', 'child_mention') else trigger
            message_id = message.get('id') if isinstance(message, dict) else getattr(message, 'id', None)
            if message_id and message_id not in ahead.reads and message_id not in recent_ids:
                ahead.reads[message_id] = asyncio.create_task(self._read_message(message))

        async def start():
            draft = dataclasses.replace(session, unified_log=list(session.unified_log))
            turn_data, links = [], []
            try:
                drawing, prompt, called, *_ = await self._collect_round_triggers(
                    draft, session_type, channel.id, triggers, turn_data, links, list(recent_ids),
                    False, "", override, "A user", session.config.owner_id, len(draft.unified_log),
                    reads=ahead.reads)
                for link in self._round_links(links)[0]:
                    if link["content"] not in ahead.links:
                        ahead.links[link["content"]] = asyncio.create_task(self._open_links(link))
                search = self._round_search(
                    draft, channel, called or seat, cast_size, prompt if drawing else None,
                    "\n".join(t[0] for t in turn_data))
                ahead.search = asyncio.create_task(search) if search else None
            except Exception as e:
                # The round does all of it again, and reports what is really wrong.
                print(f"Early reading failed in channel {channel.id}: {e}")
        ahead.task = asyncio.create_task(start())
        return ahead

    def _open_links(self, link: Dict[str, Any]):
        return self.cog.tools_service._process_urls_in_content(
            link["content"], link["guild_id"], {"url_fetching_enabled": True})

    async def _compose_user_turn(self, typed: str, attachments: Sequence[Any], *,
                                 edited: bool = False) -> UserTurn:
        """A user message's turn content, and the media parts to send with it.

        The one builder for what a user's message says in `unified_log`: a new message, one
        batched mid-round and an edited one all come through here. Each used to build it by
        hand, and they drifted -- an edit rebuilt the turn from the message text alone, which
        dropped any text file the message carried from the log, and so from every later
        turn and regeneration; a batched message never read its text files at all.

        `attachments` are discord.Attachment objects, or the dicts a child bot's payload
        carries. `typed` is only what the person wrote: URL Context reads links from that
        and nothing folded in here. What it replies to is not folded in either: it is the
        turn's `reply_to`, rendered per reader (`reply_record`).
        """
        content = f"{typed}\n(edited)" if edited else typed

        # Shared client: _process_text_attachments sets its own
        # per-request timeout, so nothing is lost by not owning one.
        text_att_content = await self.cog.media_service._process_text_attachments(
            attachments, get_shared_client())
        if text_att_content:
            content = f"{content}\n\n{text_att_content}"

        media_parts = []
        att_tags = []
        for attachment in attachments:
            if not is_media_attachment(attachment):
                continue
            if over_attachment_limit(attachment):
                att_tags.append(skipped_attachment_note(attachment))
                continue
            media_parts.append(media_part(attachment))
            if tag := attachment_tag(attachment):
                att_tags.append(tag)

        if att_tags:
            content = f"{' '.join(att_tags)}\n{content}".strip()
        return UserTurn(content, media_parts, text_att_content)

    @staticmethod
    def _extend_image_prompt(typed: str, text_attachments: str) -> str:
        """An `!image` prompt with the text file attached to it folded in.

        Discord caps a message at 2,000 characters for anyone without Nitro, which is not
        much of a scene description, so a .txt stands in for the rest. It *appends* rather
        than replaces: `!image in watercolour` plus a file of scene notes has to keep the
        steer as well as the detail, and silently dropping what someone typed is the
        worse failure of the two.

        Capped at `LIMIT_IMAGE_PROMPT_CHARS`. The file itself is read to 40,000
        characters, which is sized for a character to *read*; an image model attends to a
        fraction of that and bills for all of it.
        """
        if not text_attachments:
            return typed
        joined = "\n\n".join(part for part in (typed, text_attachments) if part)
        return joined[:defaultConfig.LIMIT_IMAGE_PROMPT_CHARS]

    @staticmethod
    def _round_media(new_round_turn_data, links: bool = True,
                     emojis: bool = True) -> Tuple[List[Dict[str, str]], Optional[str]]:
        """The round's attachments to send with a character's turn, and a note for any left out.

        Every attachment in the round used to go to every character: up to ten a message,
        across however many messages the round took in. The newest ROUND_MEDIA_MAX go.
        The rest are counted in the note, because their messages still say something was
        attached.

        `links` False leaves out images fetched off a posted link -- a profile with URL
        Context off sees nothing a link brought in, as grounding off sees no search.

        Custom emojis have an allowance of their own, the newest ROUND_EMOJI_MAX, so a
        message full of them pushes no photo out; the rest are left as their `:name:`, with
        no note. `emojis` False -- Server Context off -- sends none.
        """
        # Once each: a reply to a picture posted in the same round carries it again.
        media, seen = [], set()
        for _text, _url, turn_media in new_round_turn_data:
            for part in turn_media:
                if (not links and part.get("from_link")) or (not emojis and part.get("emoji")):
                    continue
                key = unsigned_attachment_url(part.get("url"))
                if key and key in seen:
                    continue
                seen.add(key)
                media.append(part)
        files = [part for part in media if not part.get("emoji")]
        keep = {id(part) for part in files[-ROUND_MEDIA_MAX:]}
        keep.update(id(part) for part in [p for p in media if p.get("emoji")][-ROUND_EMOJI_MAX:])
        note = (ROUND_MEDIA_SKIPPED_NOTE.format(limit=ROUND_MEDIA_MAX, count=len(files) - ROUND_MEDIA_MAX)
                if len(files) > ROUND_MEDIA_MAX else None)
        return [part for part in media if id(part) in keep], note

    @staticmethod
    def _round_links(linked: List[Any]) -> Tuple[List[Any], int]:
        """The newest ROUND_URL_MESSAGES_MAX of an intake's linked messages, and how many
        were left out.

        Each opens up to two pages and an intake's open together, so a burst of linked
        messages was that many fetches in flight at once. The rest still show their links,
        so the count goes to the character as ROUND_URLS_SKIPPED_NOTE.
        """
        kept = linked[-ROUND_URL_MESSAGES_MAX:]
        return kept, len(linked) - len(kept)

    async def _collect_round_triggers(
        self, session, session_type, channel_id, all_triggers_for_round,
        new_round_turn_data, pending_url_fetches, recent_processed_ids,
        is_image_gen_round, image_gen_prompt, starting_profile_override,
        round_author_name, triggering_user_id, batch_start_index, reads=None,
    ):
        """Normalises the round's batched triggers into history turns.

        Appends to new_round_turn_data, pending_url_fetches and recent_processed_ids in
        place, and returns the six round-scoped values a trigger can change:
        (is_image_gen_round, image_gen_prompt, starting_profile_override,
        round_author_name, triggering_user_id, batch_start_index). They are passed in as
        well as returned so a round whose triggers set none of them keeps the caller's
        values.

        Runs twice for a round that settles, first on a copy of the session (`_look_ahead`):
        anything it does beyond the session's log and the lists handed in happens twice.
        `reads` holds messages already being read (`LookAhead.reads`); the rest are read here.

        The long parameter list is the real coupling this step has to the round, not a
        shape worth hiding: it was previously all ambient locals in the worker frame.
        """
        for i, trigger in enumerate(all_triggers_for_round):
            if not trigger:
                continue

            message_trigger, reaction_trigger, message_payload = None, None, None

            # A game beat is neither a message nor a reaction: nobody said it, the table
            # did. It contributes the round's system note and, at index 0, the seat that
            # has to answer it -- and it is handled ahead of the index-0 branch below
            # because the batch branch would otherwise read its payload dict as a child
            # bot's message and go looking for an author.
            #
            # Deliberately not appended to `unified_log`. The mechanical record already
            # lives in `<game_context>`; a log carrying bracketed stage directions would
            # have every later round reading them back as things that were said.
            if isinstance(trigger, tuple) and trigger[0] == 'game_beat':
                payload = trigger[1]
                if i == 0:
                    starting_profile_override = trigger[2]
                content = payload.get('content')
                if content:
                    new_round_turn_data.append((content, None, []))
                continue

            # `/continue`'s arguments. Its note is read wherever it lands in the batch -- a
            # bare string is read at index 0 alone, and someone typing first would drop it.
            # Never logged: the note is for this round, so the worker hands it to each
            # speaker's final turn (`round_notes`). In the log, every later round read it
            # again, and each retry of a round nobody answered stacked another copy.
            # Here only for recall and grounding, which query the round's text.
            if isinstance(trigger, tuple) and trigger[0] == 'cue':
                if i == 0 and trigger[2] is not None:
                    starting_profile_override = trigger[2]
                if trigger[1]:
                    new_round_turn_data.append((trigger[1], None, []))
                continue

            # Every press the round takes comes off its message, not only the one that
            # opened it: one batched behind a message would sit there reading as still
            # waiting, and, out of the queue, pulling it back could withdraw nothing.
            if isinstance(trigger, tuple) and trigger[0] in ('reaction', 'reaction_single'):
                try:
                    ch = self.cog.bot.get_channel(trigger[1].channel_id)
                    msg_obj = await ch.fetch_message(trigger[1].message_id)
                    await msg_obj.clear_reaction(trigger[1].emoji)
                except Exception: pass

            if i == 0:
                if isinstance(trigger, tuple):
                    if trigger[0] == 'reply':
                        _, message_trigger, starting_profile_override = trigger
                    elif trigger[0] in ('reaction', 'reaction_single'):
                        _, reaction_trigger, starting_profile_override = trigger
                    elif trigger[0] == 'child_mention': _, message_payload, starting_profile_override = trigger
                elif isinstance(trigger, discord.RawReactionActionEvent): reaction_trigger = trigger
                elif isinstance(trigger, str):
                    log_system_note(session, trigger, new_round_turn_data)
                else: message_trigger = trigger
            else:
                # [UPDATED] Unpack structured tuples in batches to prevent lost replies/mentions/child bots
                if isinstance(trigger, discord.Message):
                    message_trigger = trigger
                elif isinstance(trigger, tuple) and len(trigger) > 1:
                    if isinstance(trigger[1], discord.Message):
                        message_trigger = trigger[1]
                    elif isinstance(trigger[1], dict):
                        message_payload = trigger[1]

            # --- Deduplication Check ---
            check_id = None
            if message_trigger: check_id = message_trigger.id
            elif message_payload: check_id = message_payload.get('id')

            if check_id:
                if check_id in recent_processed_ids:
                    continue # Skip duplicate trigger
                recent_processed_ids.append(check_id)
            # ---------------------------

            # Whether this trigger is the one that opened the image round, so the text file
            # it carried can be folded into the prompt once `_compose_user_turn` below has
            # read it. Reset per trigger: only the first `!image` in a batch starts a round.
            image_prompt_from_this_trigger = False

            if (message_trigger or message_payload) and not is_image_gen_round:
                trigger_content = message_payload['content'] if message_payload else said(message_trigger)

                # Detection is prefix-based only. The round opens on the prefix rather
                # than on the prompt because a prompt this message does not carry may
                # still arrive in a text file attached to it, folded in below -- which is
                # also where a round that turns out to have nothing to draw is closed.
                author_id = message_payload['author_id'] if message_payload else message_trigger.author.id
                if image_command_prefix(trigger_content) and self._may_draw(session, channel_id, author_id):
                    is_image_gen_round = True
                    image_gen_prompt = image_command_prompt(trigger_content) or ""
                    image_prompt_from_this_trigger = True

            if message_trigger or message_payload:
                is_child_mention = message_payload is not None
                trigger_obj = message_payload if is_child_mention else message_trigger

                triggering_user_id = trigger_obj['author_id'] if is_child_mention else trigger_obj.author.id
                author_name = trigger_obj['author_name'] if is_child_mention else trigger_obj.author.display_name
                if round_author_name == "A user": round_author_name = author_name

                # Shielded: the early pass and the round wait on the same task, and either
                # one cancelled must not take it from the other.
                early = (reads or {}).get(check_id)
                read = await (asyncio.shield(early) if early else self._read_message(trigger_obj))
                reply_to, reply_media = reply_record(session.unified_log, read.reply_ref)

                # What the person typed, before text files and the quoted reply are folded
                # in. URL Context reads links from this alone: a link inside an attached file
                # or someone else's quoted message is not one they asked the profile to
                # open, and the quote is cut at 150 characters, so its link can be half a URL.
                typed_text, user_turn = read.typed, read.turn
                content, own_media_parts = user_turn.content, user_turn.media_parts

                if image_prompt_from_this_trigger:
                    image_gen_prompt = self._extend_image_prompt(
                        image_gen_prompt, user_turn.text_attachments)
                    if not image_gen_prompt:
                        # `!image` with nothing after it and no text file to fold in. An
                        # empty prompt is a schema error on OpenRouter's Image API and
                        # then the same empty prompt again on the fallback model, so no
                        # image round opens and the message is an ordinary turn.
                        is_image_gen_round = False
                        image_prompt_from_this_trigger = False

                # [NEW] URL Context Logic: Enforce Profile Setting & Separation
                any_url_enabled = False
                any_url_rag = False
                for p in session.profiles:
                    p_index = self.cog.profile_manager._get_user_index(p['owner_id'])
                    p_is_b = p['profile_name'] in p_index.get("borrowed", [])
                    p_settings = self.cog.profile_manager._get_profile_config(p['owner_id'], p['profile_name'], p_is_b) or {}

                    u_mode = p_settings.get("url_mode", "off")
                    if "url_mode" not in p_settings:
                        u_mode = "rag" if p_settings.get("url_fetching_enabled", False) else "off"

                    if u_mode != "off":
                        any_url_enabled = True
                    if u_mode == "rag":
                        any_url_rag = True

                url_text_content = None
                trigger_media_parts = []

                # Only a message with a link: each one queued counts against
                # ROUND_URL_MESSAGES_MAX, and a linkless one would push out one that has.
                if any_url_enabled and any_url_rag and links_to_read(typed_text):
                    # Defer URL fetching until after placeholder is sent
                    pending_url_fetches.append({
                        "content": typed_text,
                        "guild_id": trigger_obj['guild_id'] if is_child_mention else trigger_obj.guild.id,
                        "turn_data_index": len(new_round_turn_data)
                    })

                # The user's own clock, from `/settings` -> About Me. This used to
                # resolve the user's active profile in the channel and read the
                # timezone off that character's config -- so your timestamps followed
                # whoever you last activated here, and a user with no active profile
                # silently got UTC. _get_profile_config caches nothing, so it also
                # cost a decrypt per message to read one string.
                author_tz = self.cog.user_settings.user_timezone(triggering_user_id)
                user_hash = _get_user_hash(triggering_user_id)

                created_at = datetime.datetime.now(datetime.timezone.utc) if is_child_mention else trigger_obj.created_at
                user_line = _format_history_entry(author_name, created_at, content, author_tz, entity_id=user_hash)

                turn_id = str(uuid.uuid4())
                trigger_id = trigger_obj['id'] if is_child_mention else trigger_obj.id

                turn_object = {
                    "turn_id": turn_id, 
                    "is_user": True,
                    "speaker_pid": str(triggering_user_id),
                    "message_ids": [trigger_id],
                    "content": user_line
                }
                if reply_to:
                    turn_object["reply_to"] = reply_to
                # Where the channel shows it, which for a message sent while the previous
                # round's last character was still generating is above that reply, not
                # below it. The reserve has to follow it back, or the round's own user
                # message is the one turn the STM window may drop.
                insert_index = log_user_turn(session, turn_object, created_at)
                batch_start_index = min(batch_start_index, insert_index)

                if pending_url_fetches and pending_url_fetches[-1]["turn_data_index"] == len(new_round_turn_data):
                    pending_url_fetches[-1]["turn_object"] = turn_object

                # [NEW] Immediate persistence for user turns
                # Appends only, and the round-end flush is moments away -- see
                # SessionManager.mark_session_dirty.
                self.cog.session_manager.mark_session_dirty((channel_id, None, None), session_type)

                # The replied-to message's media first, then the message's own: the order
                # they had when the reply scanner fetched the first of them here.
                trigger_media_parts.extend(reply_media + own_media_parts)

                # Store raw components for gating logic
                new_round_turn_data.append((user_line, url_text_content, trigger_media_parts))

            elif reaction_trigger and i == 0:
                triggering_user_id = reaction_trigger.user_id
                user_obj = self.cog.bot.get_user(triggering_user_id)
                if user_obj:
                    round_author_name = user_obj.display_name

        return (is_image_gen_round, image_gen_prompt, starting_profile_override,
                round_author_name, triggering_user_id, batch_start_index)
