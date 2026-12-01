import os
import sys
import gzip
import zstandard as zstd
import uuid
import heapq
import shutil
import asyncio
import random
import time
import contextlib
import re
from discord.ext import tasks
import pathlib
import datetime
import collections
import discord
from typing import Callable, Dict, List, Any, Optional, Set, Union, Tuple
import orjson as json

from ..utils.constants import (
    USERS_DIR, SERVERS_DIR, SESSIONS_GLOBAL_DIR, defaultConfig,
    PRIMARY_MODEL_NAME, FALLBACK_MODEL_NAME,
    DEFAULT_CAST_POLICY, DELIVERY_GUARD_SECONDS,
    ROUND_EXEMPT_USER_TURNS, ROUND_EXEMPT_USER_CHARS, SESSION_BUSY_FLAGS,
    PATTERN_SPEAKER_CLOSE, REPLY_IN_VIEW, REPLY_QUOTE_CHARS, REPLY_UNAVAILABLE,
    ROUND_SETTLE_SECONDS, ROUND_SETTLE_MAX_SECONDS, ROUND_SETTLE_TYPING_SECONDS,
    FOLLOW_UP_QUIET_SECONDS, FEATURE_ACCESS_LABELS, SESSION_FEATURES, FEATURE_DEFAULT_ACCESS,
    REACTION_LINES_MAX, REACTION_NAMES_SHOWN,
)
from ..utils import follow_ups
from ..utils.discord_cdn import unsigned_attachment_url
from ..utils.helpers import (TURN_TIME_FORMAT, _resolve_zoneinfo, always_reads_synopsis,
                             resolve_grounding_mode, resolve_url_mode, restamp_turn,
                             split_turn, turn_posted_at)
from ..services.generation.turn_deletion import branch_log
from .storage_manager import (UNDECODABLE, IOManager, _atomic_write, _delete_file_shard,
                              _get_compressor, _get_decompressor, quarantine, seal_blob,
                              unseal_blob)
from ..gui.base_components import text_embed

# Turns allowed to accumulate in the tail sidecar before the next flush re-seals the
# whole log into the cold segment. Sized so the common case -- a round appending a
# handful of turns -- never rewrites the 264 KiB cold file, while the tail itself stays
# small enough that writing it is cheap on the e2-micro.
SESSION_HOT_TAIL_MAX = 250

# How often the coalescing flusher drains the dirty set. Every operation that ends a
# turn, deletes history, or evicts a session still flushes immediately; this interval
# only bounds how long a mid-round append can sit in memory.
SESSION_FLUSH_INTERVAL_SECONDS = 5.0

# A session created from here on starts with the rolling synopsis on. Only the switch is
# written: the other fields resolve to today's defaults in resolve_compaction_settings.
# Existing sessions are deliberately left as they were -- see compaction_enabled.
NEW_SESSION_COMPACTION = {"enabled": True}

# Repeated verbatim on every turn of a session's log: interning them means one string
# object per session instead of one per turn.
_INTERNED_TURN_FIELDS = ("speaker_pid", "target_pid", "profile_name", "role", "type", "speaker_name")


def blueprint_settings(blueprint: Dict[str, Any]) -> Dict[str, Any]:
    """A session's settings as its blueprint stores them, each one absent at its default.

    The one reading of a blueprint. Boot, hydration, the `/session config` shell and a
    branch each listed these by hand once, and a setting one of them left out saved,
    showed and worked, then reverted on the next restart.

    A copy, as `_blueprint` is: shared with the cached server index, a setting edited in
    place (`proactivity`, `compaction`, `settle`) changed the index too, so the save saw no
    difference and wrote nothing. `tests/test_session_persistence.py`.
    """
    return json.loads(json.dumps({
        "type": "multi",
        "owner_id": blueprint.get("owner_id"),
        "session_prompt": blueprint.get("session_prompt"),
        "session_mode": blueprint.get("session_mode", "sequential"),
        "proactivity": blueprint.get("proactivity", {}),
        "compaction": blueprint.get("compaction", {}),
        "critic": blueprint.get("critic", {}),
        # Absent means CLOSED: a blueprint written before this field existed keeps the
        # admin-only access it was configured under.
        "cast_policy": blueprint.get("cast_policy", DEFAULT_CAST_POLICY),
        "started": blueprint.get("started", True),
        "audio_mode": blueprint.get("audio_mode", "off"),
        "max_responses": blueprint.get("max_responses", 10),
        "settle": blueprint.get("settle", {}),
        "name_wakewords": blueprint.get("name_wakewords", True),
        "server_context": blueprint.get("server_context", True),
        # Sparse: None is unset, read as ANIMATED_IMAGE_MODES' first.
        "animated_images": blueprint.get("animated_images"),
        "content_policy": blueprint.get("content_policy", True),
        "features": blueprint.get("features", {}),
    }))


def feature_access(session: Optional[Dict[str, Any]], key: str) -> str:
    """Who may use `SESSION_FEATURES[key]` here: "off", "admins" or "everyone". Absent is the
    feature's own default (`FEATURE_DEFAULT_ACCESS`, else "admins"), so a session that never
    set it follows whatever default ships next."""
    return ((session or {}).get("features") or {}).get(key, FEATURE_DEFAULT_ACCESS.get(key, "admins"))


def feature_allowed(session: Optional[Dict[str, Any]], key: str, is_admin: bool) -> bool:
    """Whether someone may use a session feature. Disabled holds administrators too.

    A reaction's removal asks this as well as its add: pulling a refused press back off
    raises a removal for that member, which would otherwise withdraw or undo someone
    else's press on the same message.
    """
    access = feature_access(session, key)
    return access == "everyone" or (access == "admins" and is_admin)


def feature_refusal(session: Optional[Dict[str, Any]], key: str) -> str:
    """What someone refused a feature is told, and where it is changed."""
    access = FEATURE_ACCESS_LABELS[feature_access(session, key)]
    return (f"**{SESSION_FEATURES[key][0]}**: {access} in this session. An administrator can "
            f"change that in `/session config` → Config → Features.")


def may_mute(turn: Dict[str, Any], user_id: int, is_admin: bool) -> bool:
    """A member mutes a character's turn or their own message, never another member's:
    nothing in the channel says who did it, so it would quietly write them out of the scene."""
    return is_admin or turn.get("is_user") is not True or turn.get("speaker_pid") == str(user_id)


def session_from_blueprint(blueprint: Dict[str, Any], profiles: List[Dict]) -> Dict[str, Any]:
    """A dehydrated session restored from `blueprint`, seating `profiles`. Its first
    trigger loads the log (`_ensure_session_hydrated`)."""
    return {
        "profiles": profiles, "unified_log": [], "is_hydrated": False,
        "last_bot_message_id": None, "is_running": False,
        "task_queue": asyncio.Queue(), "worker_task": None,
        **blueprint_settings(blueprint),
    }


def intern_turn(turn: Dict[str, Any]) -> Dict[str, Any]:
    """Collapse a turn's repeated field values onto shared string objects, in place.

    A 1000-turn log carries 1000 copies of the same handful of pids, profile names and
    role tags -- roughly 10% of the log's ~1 MB resident footprint for data with a
    handful of distinct values. Returns the same dict so it can wrap an append.
    """
    for field in _INTERNED_TURN_FIELDS:
        value = turn.get(field)
        if type(value) is str:
            turn[field] = sys.intern(value)
    return turn


def pin_grounding(unified_log: List[Dict[str, Any]], context: str) -> None:
    """Make `context` the one search summary the log carries, on its newest user message.

    The history builder is its only reader, this round and every later one. Sent on the
    round's last user turn as well, a grounded participant read it twice. On a user
    message because a model turn renders as its author's own words and carries no
    context: pinned to the newest turn, often a reply, it never reached that reply's author.
    """
    for turn in unified_log:
        turn.pop("grounding_context", None)
    anchor = next((t for t in reversed(unified_log)
                   if t.get("is_user") and not t.get("type")), None)
    if anchor is not None:
        anchor["grounding_context"] = context


def keep_url_context(unified_log: List[Dict[str, Any]], keep: List[Dict[str, Any]]) -> bool:
    """Clear fetched page text from every turn but `keep`, the round's own. True if any
    went, which the caller saves as structural: the cleared turns may be sealed.

    The history builder is the text's only reader, so every page a round fetched has to
    stay on its message -- a second link clearing the first lost it for the whole round.
    """
    purged = False
    for turn in unified_log:
        if "url_context" in turn and not any(turn is k for k in keep):
            del turn["url_context"]
            purged = True
    return purged


def log_user_turn(session: Dict[str, Any], turn: Dict[str, Any],
                  posted_at: Optional[datetime.datetime]) -> int:
    """Put a user's turn in the log where the channel shows it. Returns its index.

    A profile's turn is written the moment its generation finishes, but its message is
    only posted afterwards -- speech synthesis, chunking, a child bot's round trip --
    while a message someone sends during that generation waits on the task queue and is
    only written at the next intake. Appending both left the log claiming the reply came
    first, against the clock each turn carries in its own content line, and against what
    the channel plainly showed. A regeneration then answered the turn's position rather
    than the message sitting directly above it on screen.

    So the turn steps back over any reply that had not been posted yet when it was sent.
    Only over a turn that posted a message, though: that is the one kind whose moment is
    a moment in the channel. A reply whose delivery failed has nothing to compare, and
    hopping it would reorder history on a guess; a synopsis records when it was *written*,
    which is round end and so later than any interjection -- dating it that way would file
    every one of them above the synopsis and into the history it stands in for. Another
    user's turn is a wall too: those are already in the order they were queued.
    """
    unified_log = session.setdefault("unified_log", [])
    index = len(unified_log)
    if posted_at is not None:
        while index > 0:
            previous = unified_log[index - 1]
            if previous.get("is_user") is True or not previous.get("message_ids"):
                break
            was = turn_posted_at(previous)
            if was is None or was <= posted_at:
                break
            index -= 1

    if index < len(unified_log):
        # How many replies were already being written when it was sent. None of them read
        # it, and kickstart_note has to know that of a round ending on the last of them.
        turn["sent_during"] = len(unified_log) - index
    unified_log.insert(index, intern_turn(turn))

    # An insert below the boundary would leave the sealed cold segment no longer a
    # prefix of the log. Pulling the boundary back to it restores that -- the turns
    # past it stay in the cold file and are ignored on the next load, which reads
    # cold[:cold_len] + tail -- and keeps this a tail write. A full rewrite instead
    # would be the round's whole log re-serialised, compressed and encrypted, on an
    # e2-micro, every time somebody typed while a character was thinking.
    cold_len = session.get("_log_cold_len", 0)
    if isinstance(cold_len, int) and index < cold_len:
        session["_log_cold_len"] = index
    return index


# --- Read Reactions (`tests/REACTIONS.md`) ---------------------------------------------
# `session["pending_reactions"]` maps (message id, user id, emoji) -> display name: caught
# by the listener, never written to disk. `commit_reactions` turns them into one typed turn,
# {"type": "reaction", "reactions": [[target turn_id, emoji, [names], [user ids]], ...]}, which
# the history builder renders per reader. It has no content, speaker, is_user or message_ids.

def commit_reactions(session: Dict[str, Any], start: int) -> bool:
    """The pending reactions, as one turn just above the round's first message at `start`.
    True if one was written: the caller marks the session dirty, a tail write.

    Above the round's first message, not after it: after it, an Unanswered round answers
    the 😂 instead of the question. `start` at the log's end appends -- a round nobody's
    message opened (🍿, the cast carrying on), or the next seat's turn -- and `kickstart_note`
    reads past a history ending on it. Holding them for a message instead, a scene with
    nobody typing never read one. A reaction on one of the round's own messages waits a round,
    so every target sits above its reaction turn and a later edit of it rewrites nothing
    already cached. Only a public turn in the log is a target; anything else is dropped.
    """
    pending = session.get("pending_reactions")
    log = session.get("unified_log", [])
    if not pending:
        return False
    above = {mid: t["turn_id"] for t in log[:start] if not t.get("type") and t.get("turn_id")
             for mid in t.get("message_ids") or ()}
    this_round = {mid for t in log[start:] for mid in t.get("message_ids") or ()}
    # By person within a target, so a reply posted in chunks names one reaction once.
    grouped: Dict[Tuple[str, str], Dict[int, str]] = {}
    for (mid, uid, emoji), name in pending.items():
        if mid not in this_round and (tid := above.get(mid)):
            grouped.setdefault((tid, emoji), {})[uid] = name
    session["pending_reactions"] = {k: v for k, v in pending.items() if k[0] in this_round}
    if not grouped:
        return False
    # The ids beside the names, so taking a reaction off after the commit finds its person.
    entries = [[tid, emoji, list(names.values()), list(names)] for (tid, emoji), names in grouped.items()]
    log.insert(start, intern_turn({
        "turn_id": str(uuid.uuid4()), "type": "reaction",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reactions": entries[-REACTION_LINES_MAX:]}))
    # A flush while the round's messages were logged can seal past `start`: pulled back as
    # log_user_turn does, so the insert stays a tail write.
    if start < session.get("_log_cold_len", 0):
        session["_log_cold_len"] = start
    return True


def drop_reaction_turns(session: Dict[str, Any]) -> bool:
    """Read Reactions set to Disabled: every reaction turn leaves the log, the ones already
    read included. True if any went, which the caller saves as structural, once."""
    log = session.get("unified_log") or []
    if not any(t.get("type") == "reaction" for t in log):
        return False
    session["unified_log"] = [t for t in log if t.get("type") != "reaction"]
    session["_log_cold_len"] = 0
    return True


def drop_reactions_to(session: Dict[str, Any], turn_id: str, message_ids) -> None:
    """A regenerated turn's reactions, committed and pending, go: a 😂 on the old reply is not
    one on the new. A reaction turn left empty stays and renders nothing, since removing it
    would shift the indices a regeneration holds. Rides on the regeneration's own save: a
    reaction turn sits below its target, so it is sealed only if the target is."""
    for t in session.get("unified_log") or ():
        if t.get("type") == "reaction" and any(e[0] == turn_id for e in t.get("reactions") or ()):
            t["reactions"] = [e for e in t["reactions"] if e[0] != turn_id]
    pending = session.get("pending_reactions")
    if pending:
        gone = set(message_ids or ())
        for key in [k for k in pending if k[0] in gone]:
            del pending[key]


def retract_reaction(session: Dict[str, Any], message_id: int, user_id: Optional[int] = None,
                     emoji: Optional[str] = None) -> bool:
    """A reaction taken off after a round read it: its person leaves the line, and a line left
    with nobody goes. No `user_id` is a moderator's clear: everyone's `emoji`, or with no
    `emoji`, every line on the message. True if anything changed, which the caller saves as structural: the
    reaction turn may be sealed. Re-bills each reader from that turn on, once, as an edit does.
    A reaction turn left empty stays and renders nothing, as in `drop_reactions_to`."""
    log = session.get("unified_log") or ()
    tid = next((t["turn_id"] for t in log if not t.get("type") and t.get("turn_id")
                and message_id in (t.get("message_ids") or ())), None)
    changed = False
    for t in log:
        if tid is None or t.get("type") != "reaction":
            continue
        hit = False
        for e in t.get("reactions") or ():
            # ponytail: one person's emoji on two chunks of a reply is one entry, so taking it
            # off either chunk retracts it; tracking it per message is the upgrade if that bites.
            if e[0] != tid or emoji not in (None, e[1]):
                continue
            if user_id is None:
                del e[2][:]
                hit = True
            elif len(e) > 3 and user_id in e[3]:
                n = e[3].index(user_id)
                del e[2][n], e[3][n]
                hit = True
        if hit:
            t["reactions"] = [e for e in t["reactions"] if e[2]]
            changed = True
    return changed


def reactors(names: List[str]) -> str:
    """`Ibby, Sam` or `Jo, Ash, Kim and 4 others`, the same from the same list every time."""
    extra = len(names) - REACTION_NAMES_SHOWN
    shown = ", ".join(names[:REACTION_NAMES_SHOWN])
    return f"{shown} and {extra} other{'s' if extra > 1 else ''}" if extra > 0 else shown


def reaction_lines(turn: Dict[str, Any], tags: Dict[str, int]) -> List[str]:
    """A reaction turn's lines, each naming its target by its `#n` in `tags`. A target `tags`
    does not hold -- out of view, muted, folded, gone -- drops its line: never quoted."""
    return [f"{reactors(names)} reacted {emoji} to #{tags[tid]}"
            for tid, emoji, names, *_ in turn.get("reactions") or () if tid in tags]


def _written_after(turn: Dict[str, Any], at: Optional[datetime.datetime]) -> bool:
    """Whether `turn` was written after `at`; never when either moment is unknown."""
    posted = turn_posted_at(turn) if at else None
    return bool(posted and posted > at)


def round_reserve(earlier: List[Dict[str, Any]], speaker_pid: str) -> int:
    """How many of `earlier`'s trailing turns the round that wrote the next turn had in it:
    a regeneration's `reserved_tail`, so it sees what the live round exempted from STM.

    The log does not record rounds, so this reads one off it. A round's replies are
    consecutive and one per seat, after whatever triggered it -- user messages, a
    director's note. Walking back, a repeat speaker (the regenerating profile included),
    or a reply above a trigger, belongs to an earlier round. It reserved everything since
    the last user message, so a scene run on 🍿 -- or a log with no user turn at all --
    was regenerated with its whole history and no STM.
    """
    speakers = {speaker_pid}
    start = len(earlier)
    triggered = False
    for index in range(len(earlier) - 1, -1, -1):
        turn = earlier[index]
        if turn.get("type"):
            continue  # whispers and synopses: not the round's; the builder decides who sees them
        if turn.get("is_user") is True or turn.get("speaker_pid") == "SYSTEM":
            triggered = True
        elif triggered or turn.get("speaker_pid") in speakers:
            break
        else:
            speakers.add(turn.get("speaker_pid"))
        start = index
    return len(earlier) - start


def rotated_cast(session: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The cast from the seat after the last speaker: a sequential round's order before
    its roll, and what the turn-order dashboards show for the next round. The cast as
    seated while nobody has spoken, or the last speaker has left it."""
    profiles = session.get('profiles') or []
    last_key = session.get('last_speaker_key')
    last = next((n for n, p in enumerate(profiles)
                 if (p['owner_id'], p['profile_name']) == last_key), None)
    return profiles if last is None else profiles[last + 1:] + profiles[:last + 1]


#: A stored turn's identity, `<Name> [ID: x]`, as its header shows it to the model.
def director_enabled(proactivity: Optional[Dict[str, Any]]) -> bool:
    """Whether the AI Director writes a note for a proactive round.

    `director_enabled` is the switch once the Director Model screen has written it. Before
    that the model field was the switch -- "off", or absent -- and a session that never
    opened the screen still reads that way.
    """
    pro = proactivity or {}
    if "director_enabled" in pro:
        return bool(pro["director_enabled"])
    return str(pro.get("director_model") or "off").strip().lower() != "off"


def director_model_config(proactivity: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The Director's choice, None where it made none, for `model_chain(this, "director_model",
    ...)`: unchosen, its own shipped chain under the session owner's preference. "on" and
    "off" are switches from before the screen, not models, so neither is one. A Primary and
    a Fallback, never a third model."""
    pro = proactivity or {}
    chosen = str(pro.get("director_model") or "").strip()
    return {"director_model": None if chosen.lower() in ("", "on", "off") else chosen,
            "director_fallback_model": pro.get("director_fallback_model") or None}


def _wrap_private(content: str, tag: str) -> str:
    """A whisper or private reply with `tag` around its words, inside the speaker's own
    tags. Split at the first newline instead, `</Name>` stayed in the body and closed
    ahead of `</tag>`, so the model read (and could echo) crossed tags."""
    header, body, close = split_turn(content) or ("", content, "\n")
    return f"{header}<{tag}>\n{body.strip()}\n</{tag}>{close}"


_TURN_IDENTITY = re.compile(r'<([^>\r\n]+)> \[ID: ([^\]\r\n]+)\]')


def turn_lookup(unified_log: List[Dict[str, Any]]) -> Callable[[str], Optional[Dict[str, Any]]]:
    """`turn_id` -> turn, indexed on first use: most prompts hold no reply to an older turn."""
    index = None

    def find(turn_id: str) -> Optional[Dict[str, Any]]:
        nonlocal index
        if index is None:
            index = {t["turn_id"]: t for t in unified_log if t.get("turn_id")}
        return index.get(turn_id)
    return find


def reply_quote(text: str) -> str:
    """The start of what a reply points at, on one line and cut at a word."""
    text = " ".join(text.split())
    if len(text) <= REPLY_QUOTE_CHARS:
        return text
    cut = text.rfind(" ", 0, REPLY_QUOTE_CHARS)
    return text[:cut if cut > 0 else REPLY_QUOTE_CHARS] + "…"


def has_header(content: str) -> bool:
    """Whether a turn opens on the speaker header `with_reply` tags. The one test for both
    sides of a number: a turn numbered without a header to show it on -- a SYSTEM note --
    shifted every number after it, and a reply naming it pointed at nothing. Asked of
    every turn in the log per prompt, so it copies nothing: `partition` copied each body."""
    end = content.find("\n")
    return end > 0 and content.endswith(":", 0, end)


def turn_numbers(unified_log: List[Dict[str, Any]]) -> Dict[str, int]:
    """Every public turn's `#n`, counted from the log's start -- why, in
    `_build_history_for_participant`. Typed turns take none."""
    numbered = (t for t in unified_log if not t.get("type") and t.get("turn_id")
                and has_header(t.get("content") or ""))
    return {t["turn_id"]: n for n, t in enumerate(numbered, 1)}


def reply_tags(turns: List[Dict[str, Any]]) -> Dict[str, int]:
    """`turn_id` -> `n` for the turns a later turn in `turns` replies to, numbered in the
    order they appear. `turns` is what one prompt shows, oldest first.

    For that prompt only, never stored: the tag is `[#n]` on the replied-to turn's header
    and `#n` in the reply, which names the turn exactly where a name and a time to the
    second can still match two -- and costs a few tokens where repeating the header, id
    and date cost thirty. A turn nothing in view replies to carries no tag.

    For the one-off prompts, compaction and memory capture. A session prompt numbers every
    turn from the log's start instead (`_build_history_for_participant`), so a reply
    rewrites nothing cached.
    """
    seen: Set[str] = set()
    targets: Set[str] = set()
    for turn in turns:
        target = (turn.get("reply_to") or {}).get("turn_id")
        if target in seen:
            targets.add(target)
        if turn.get("turn_id"):
            seen.add(turn["turn_id"])
    ordered = [turn["turn_id"] for turn in turns
               if turn.get("turn_id") in targets and has_header(turn.get("content") or "")]
    return {turn_id: n for n, turn_id in enumerate(ordered, 1)}


def render_reply(reply: Dict[str, Any], clock, tags: Dict[str, int], find) -> str:
    """A turn's `reply_to` as its reader sees it.

    A replied-to turn in view is named by its tag, and not quoted:
    the model is already reading it. Out of view -- folded, or older than the window --
    it is quoted, with who said it and when on the reader's clock. A turn since deleted
    or muted is not quoted from a snapshot, because it is read from the log each time:
    the reply stops carrying what was withdrawn.
    """
    if reply.get("missing"):
        return REPLY_UNAVAILABLE
    files = list(reply.get("files") or ())
    turn_id = reply.get("turn_id")
    quote = None
    if turn_id:
        target = find(turn_id)
        if target is None or target.get("is_hidden"):
            return REPLY_UNAVAILABLE
        content = target.get("content") or ""
        match = _TURN_IDENTITY.match(content)
        if turn_id in tags:
            name = match.group(1) if match else "Unknown"
            return (f"<reply_context to='{name} #{tags[turn_id]}'>\n"
                    f"{chr(10).join(files) or REPLY_IN_VIEW}\n</reply_context>")
        speaker = f"{match.group(1)} [ID: {match.group(2)}]" if match else "Unknown"
        moment = turn_posted_at(target)
        quote = reply_quote(PATTERN_SPEAKER_CLOSE.sub("", content.partition("\n")[2]))
    else:
        speaker = reply.get("speaker") or "Unknown"
        try:
            moment = datetime.datetime.fromisoformat(reply["at"])
        except (KeyError, TypeError, ValueError):
            moment = None
        quote = reply.get("quote")
    to = f"{speaker} [{moment.astimezone(clock).strftime(TURN_TIME_FORMAT)}]" if moment else speaker
    lines = [f for f in files if not quote or f not in quote] + ([quote] if quote else [])
    return f"<reply_context to='{to}'>\n{chr(10).join(lines)}\n</reply_context>"


def with_reply(content: str, turn: Dict[str, Any], clock, tags: Dict[str, int], find) -> str:
    """`content` as one prompt shows it: its header tagged if `tags` numbers it, and the
    reply it makes, if any, inside its own block under the header."""
    header, sep, rest = content.partition("\n")
    if not sep:
        return content
    tag = tags.get(turn.get("turn_id"))
    if tag and header.endswith(":"):
        header = f"{header[:-1]} [#{tag}]:"
    reply = turn.get("reply_to")
    if reply:
        header = f"{header}\n{render_reply(reply, clock, tags, find)}"
    return f"{header}\n{rest}"


class SessionManager:
    """Owns chat session state: history hydration/dehydration to disk, multi-profile
    channel memory tracking, and the inactive-session eviction sweep.

    Holds a back-reference to the parent cog for state/logic not yet migrated
    (bot, manager_queue, in-memory caches, and profile/server-index lookups),
    per the transitional Dependency Injection pattern in CLAUDE.md.
    """

    def __init__(self, cog):
        self.cog = cog

    def _get_session_dir_path(self, session_key: Any, session_type: str) -> pathlib.Path:
        if session_type == 'global_chat':
            _, user_id, _ = session_key
            return pathlib.Path(SESSIONS_GLOBAL_DIR) / str(user_id)

        channel_id, _, _ = session_key
        # An archived thread is not cached, but its log is filed under the same server
        # as its blueprint -- which is how a deleted channel's log is found to remove.
        server_id = self._session_server(channel_id)
        if not server_id:
            raise ValueError("Sessions are not supported in Direct Messages.")
        return pathlib.Path(SERVERS_DIR) / server_id / "sessions" / str(channel_id) / session_type

    def _session_server(self, channel_id: int) -> Optional[str]:
        """The server a session's channel is filed under, or None.

        Off the cached channel, else remembered on the session: discord.py drops an
        archived thread from its cache, and `_blueprint_homes` -- a walk of every server
        index -- then ran on every save and every flush of it. A channel never changes
        server, so a home once found holds for the session's life.
        """
        session = self.cog.multi_profile_channels.get(channel_id)
        channel = self.cog.bot.get_channel(channel_id)
        if channel is not None and getattr(channel, "guild", None):
            home = str(channel.guild.id)
        else:
            home = (session or {}).get("_home") or self._blueprint_homes().get(str(channel_id))
        if home and session is not None:
            session["_home"] = home
        return home

    def _get_session_path(self, session_key: Any, session_type: str) -> Optional[pathlib.Path]:
        """None for a Global Chat whose name resolves to no profile. Soft, a stale name
        wrote `profiles/<name>/global_chat.json.gz` -- see `_get_shard_path`."""
        if session_type == 'global_chat':
            _, user_id, profile_name = session_key
            pid = self.cog.profile_manager._get_pid_from_name(user_id, profile_name)
            if not pid:
                return None
            return pathlib.Path(USERS_DIR) / str(user_id) / "profiles" / pid / "global_chat.json.gz"

        dir_path = self._get_session_dir_path(session_key, session_type)
        # All other session types use a unified log
        return dir_path / "session_log.json.gz"

    def _get_session_hot_path(self, session_key: Any, session_type: str) -> Optional[pathlib.Path]:
        """Sidecar holding the unsealed tail of a channel session's unified_log.

        None for global_chat, which is already capped at STM_LIMIT_MAX * 2 turns and
        is not worth segmenting.
        """
        if session_type == 'global_chat':
            return None
        return self._get_session_dir_path(session_key, session_type) / "session_log.hot.json.gz"

    def _encode_session_bytes(self, payload: Any) -> bytes:
        """orjson -> zstd -> AES-GCM, the on-disk format for every session file.

        Only ever called from inside asyncio.to_thread, so it goes through
        _get_compressor() rather than building a ZstdCompressor per call -- see the
        thread-safety note at the top of storage_manager. seal_blob is the same
        encryption IOManager writes, and the same reason: a 250-turn log is the
        largest thing written on the hot path and base64 was a fifth of the cost.
        """
        serialized_bytes = json.dumps(payload, option=json.OPT_SERIALIZE_NUMPY | json.OPT_NON_STR_KEYS)
        return seal_blob(_get_compressor().compress(serialized_bytes), self.cog.fernet)

    @staticmethod
    def _atomic_write(path: pathlib.Path, blob: bytes) -> None:
        _atomic_write(str(path), blob)

    def _get_live_session(self, session_key: Any, session_type: str) -> Optional[Dict]:
        """The in-memory session dict a save/flush refers to, or None if it is gone."""
        if session_type == 'global_chat':
            return self.cog.global_chat_sessions.get(session_key)
        channel_id, _, _ = session_key
        return self.cog.multi_profile_channels.get(channel_id)

    def _note_cold_length(self, session_key: Any, session_type: str, saved_log: Any, length: int) -> None:
        """Record how much of unified_log the cold segment now holds.

        The tail flush is only correct while `cold file == unified_log[:_log_cold_len]`.
        Every caller that saves a channel session passes session['unified_log'] itself,
        so identity is a reliable test that the invariant holds; anything else resets the
        counter to 0, which costs one full flush rather than writing a tail that does not
        line up with its cold segment.
        """
        if session_type == 'global_chat':
            return
        session = self._get_live_session(session_key, session_type)
        if session is None:
            return
        session['_log_cold_len'] = length if session.get('unified_log') is saved_log else 0

    async def _save_session_tail_to_disk(self, session_key: Any, session_type: str, session: Dict) -> bool:
        """Persist only the turns appended since the last full flush.

        A channel session's log is append-mostly, but every writer used to rewrite the
        whole file: a 1000-turn log is 264 KiB on disk and ~1.6 ms of orjson/zstd/encrypt
        per save, and a four-participant round did that six or more times. This writes a
        second file holding just unified_log[_log_cold_len:], so a round's flush is
        proportional to the turns it actually added.

        Returns False when the tail has grown past SESSION_HOT_TAIL_MAX (or the invariant
        cannot be trusted), meaning the caller should fall back to a full flush -- which
        re-seals everything into the cold segment and starts a fresh tail.
        """
        unified_log = session.get('unified_log')
        if unified_log is None:
            return True

        cold_len = session.get('_log_cold_len', 0)
        if not isinstance(cold_len, int) or cold_len <= 0 or cold_len > len(unified_log):
            return False

        tail = unified_log[cold_len:]
        if len(tail) > SESSION_HOT_TAIL_MAX:
            return False
        if not tail:
            return True

        hot_path = self._get_session_hot_path(session_key, session_type)
        if hot_path is None:
            return False

        channel_id, _, _ = session_key
        channel = self.cog.bot.get_channel(channel_id)
        if not channel or not getattr(channel, 'guild', None):
            return True

        payload = {"cold_len": cold_len, "turns": tail}
        try:
            await asyncio.to_thread(
                lambda: self._atomic_write(hot_path, self._encode_session_bytes(payload))
            )
        except Exception as e:
            print(f"Error saving session tail for key {session_key}: {e}")
            return False
        return True

    async def _save_session_to_disk(self, session_key: Any, session_type: str, session_data: Union[List[Dict], Dict]):
        if not session_data:
            await self._delete_session_from_disk(session_key, session_type)
            return

        if session_type != 'global_chat':
            channel_id, _, _ = session_key
            channel = self.cog.bot.get_channel(channel_id)
            if not channel or not getattr(channel, 'guild', None):
                return

        data_to_save = session_data

        if session_type == 'global_chat':
            if isinstance(session_data, dict):
                if 'unified_log' in session_data:
                    if not session_data['unified_log']:
                        await self._delete_session_from_disk(session_key, session_type)
                        return
                    data_to_save = session_data['unified_log']
                else:
                    return
            elif hasattr(session_data, 'history'):
                 log = []
                 for content in session_data.history:
                     parts_text = "".join(p if isinstance(p, str) else p.get('text', '') for p in content.get('parts', []))
                     log.append({
                         "turn_id": str(uuid.uuid4()), "role": content.get('role', 'user'), "content": parts_text,
                         "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
                     })
                 data_to_save = log

        if hasattr(data_to_save, 'history') and not data_to_save.history:
             await self._delete_session_from_disk(session_key, session_type)
             return

        try:
            path = self._get_session_path(session_key, session_type)
            if path is None:
                print(f"Session save skipped: {session_key} resolves to no profile.")
                return
            hot_path = self._get_session_hot_path(session_key, session_type)
            data_copy = list(data_to_save) if isinstance(data_to_save, list) else data_to_save.copy()

            def _thread_save():
                self._atomic_write(path, self._encode_session_bytes(data_copy))
                if hot_path is not None:
                    # A full flush seals the whole log into the cold segment, so the tail
                    # sidecar is now redundant. Written first, deleted second: a crash in
                    # between leaves a stale tail that _load_session_from_disk reconciles
                    # back to the pre-flush state rather than to a torn one.
                    try:
                        os.unlink(hot_path)
                    except FileNotFoundError:
                        pass

            await asyncio.to_thread(_thread_save)
            self._note_cold_length(session_key, session_type, data_to_save, len(data_copy))
            # The log on disk is now current, so any queued flush is satisfied.
            self.cog.dirty_sessions.pop(session_key, None)
        except Exception as e:
            print(f"Error saving session for key {session_key}: {e}")

    def _decode_session_file(self, path: pathlib.Path) -> Any:
        """Read one session file. Runs inside asyncio.to_thread."""
        with open(path, 'rb') as f:
            encrypted_compressed_bytes = f.read()
        decrypted_compressed_bytes = unseal_blob(encrypted_compressed_bytes, self.cog.fernet)
        try:
            json_bytes = _get_decompressor().decompress(decrypted_compressed_bytes)
        except zstd.ZstdError:
            json_bytes = gzip.decompress(decrypted_compressed_bytes)
        if not json_bytes:
            return None
        return json.loads(json_bytes)

    @staticmethod
    def _reconcile_log_segments(cold: Any, hot: Any) -> Tuple[Any, int]:
        """Splice a cold segment and its tail sidecar back into one log.

        Returns (log, cold_len). A session written before segmentation existed has no
        sidecar and loads as-is, which is what keeps the format backward compatible.

        The tail records the cold length it was written against. Anything else means a
        crash landed between the two writes of a full flush: the tail is either stale
        (its cold_len is behind, so the prefix it names still reconstructs the log the
        session had before that flush) or orphaned ahead of a cold segment that never
        landed, in which case the only self-consistent state is the cold segment alone.
        """
        if not isinstance(cold, list):
            return cold, 0
        if not isinstance(hot, dict):
            return cold, len(cold)

        cold_len = hot.get("cold_len")
        turns = hot.get("turns")
        if not isinstance(cold_len, int) or not isinstance(turns, list) or not (0 <= cold_len <= len(cold)):
            return cold, len(cold)
        return cold[:cold_len] + turns, cold_len

    async def _load_session_from_disk(self, session_key: Any, session_type: str) -> Optional[Union[List[Dict], Dict]]:
        data, _ = await self._load_session_segments(session_key, session_type)
        return data

    async def _load_session_segments(self, session_key: Any, session_type: str) -> Tuple[Optional[Union[List[Dict], Dict]], int]:
        """_load_session_from_disk, plus how much of the returned log is already sealed.

        Only _ensure_session_hydrated needs the second value, and only when it actually
        adopts the disk log -- if it keeps a longer in-memory log instead, the disk
        segment boundary does not describe it and the counter must stay 0.
        """
        try:
            path = self._get_session_path(session_key, session_type)
            if path is None or not path.exists():
                return None, 0
            hot_path = self._get_session_hot_path(session_key, session_type)

            def _thread_load():
                cold = self._decode_session_file(path)
                hot = None
                if hot_path is not None and hot_path.exists():
                    try:
                        hot = self._decode_session_file(hot_path)
                    except Exception as e:
                        # A tail we cannot read is recoverable -- the cold segment is a
                        # complete log as of the last full flush. Only the unsealed turns
                        # are lost, so fall through rather than failing the whole load.
                        print(f"Warning: unreadable session tail at {hot_path}: {e}. Using cold segment only.")
                return self._reconcile_log_segments(cold, hot)

            data, cold_len = await asyncio.to_thread(_thread_load)

            if not data:
                await self._delete_session_from_disk(session_key, session_type)
                return None, 0

            if session_type == 'global_chat':
                if data and isinstance(data, list) and 'parts' in data[0]:
                    unified_log = []
                    for item in data:
                        role = item.get('role')
                        parts = item.get('parts', [])
                        content = "".join(p.get('text', '') for p in parts)
                        log_item = {
                            "turn_id": str(uuid.uuid4()),
                            "role": role,
                            "content": content,
                            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
                        }
                        unified_log.append(intern_turn(log_item))

                    return {'unified_log': unified_log}, 0

                elif data and isinstance(data, list) and 'turn_id' in data[0]:
                    for item in data:
                        intern_turn(item)
                    return {'unified_log': data}, 0

                return None, 0

            else:
                if isinstance(data, list):
                    # One pass at hydration collapses the log's repeated pid/name/role
                    # strings onto shared objects for as long as the session stays
                    # resident; appends afterwards intern as they arrive.
                    for item in data:
                        intern_turn(item)
                return data, cold_len
        except UNDECODABLE as e:
            # The cold segment (an unreadable tail is absorbed above). Moved aside rather
            # than deleted: it is the only copy of the history. The tail goes with the
            # rest -- without its cold segment nothing can line it up.
            await asyncio.to_thread(quarantine, str(path), e)
            await self._delete_session_from_disk(session_key, session_type)
        except Exception as e:
            print(f"Error loading session for key {session_key}: {e}")
        return None, 0

    async def _delete_session_from_disk(self, session_key: Any, session_type: str):
        try:
            # Filed under no server there is no directory to find: a left server's tree
            # went whole in cleanup step 5, and step 8 sweeps a live server's orphans.
            if session_type == 'global_chat' or self._session_server(session_key[0]):
                path = self._get_session_path(session_key, session_type)
                if path is not None:
                    await asyncio.to_thread(_delete_file_shard, str(path))
                hot_path = self._get_session_hot_path(session_key, session_type)
                if hot_path is not None:
                    await asyncio.to_thread(_delete_file_shard, str(hot_path))
            self._note_cold_length(session_key, session_type, None, 0)
            # A queued flush predates the delete, so honouring it would write the file
            # back -- with whatever the delete was meant to remove still in it.
            self.cog.dirty_sessions.pop(session_key, None)
        except Exception as e:
            print(f"Error deleting session file for key {session_key}: {e}")

    async def suspend_channel_session(self, channel_id: int) -> bool:
        """Tear one channel's session down -- the body of `/suspend`.

        Pops the session, clears its per-profile LTM counters and recall penalties,
        tells child bot participants to drop the channel and stop typing, deletes the
        log from disk and cancels the worker. Returns False if there was no session.

        Does *not* persist the blueprint index: a caller suspending many channels
        calls `_save_multi_profile_sessions` once at the end instead of per channel,
        since that rewrites every server index each time.
        """
        # A live game outlives the session unless it is explicitly stopped -- the game
        # cache is keyed by channel and holds no reference to the session at all, so a
        # suspended channel would otherwise keep a table running against a cast that
        # no longer exists. Done before the early return so it also covers a game left
        # behind by a session that was already gone.
        game_service = getattr(self.cog, "game_service", None)
        if game_service:
            game_service.teardown_channel(channel_id)

        session = self.cog.multi_profile_channels.pop(channel_id, None)
        if not session:
            return False

        for participant in session.get("profiles", []):
            if participant.get("method") == "child_bot":
                bot_id = participant.get("bot_id")
                if bot_id:
                    await self.cog.manager_queue.put({
                        "action": "send_to_child", "bot_id": bot_id,
                        "payload": {"action": "session_update_remove", "channel_id": channel_id}
                    })
                    await self.cog.manager_queue.put({
                        "action": "send_to_child", "bot_id": bot_id,
                        "payload": {"action": "stop_typing", "channel_id": channel_id}
                    })

        session_type = session.get("type", "multi")
        await self._delete_session_from_disk((channel_id, None, None), session_type)

        if session.get('worker_task'):
            self._safe_cancel_task(session['worker_task'])

        self.cog.session_last_accessed.pop(channel_id, None)
        return True

    async def suspend_all_sessions(self) -> Tuple[int, int, int]:
        """Suspend every session on this instance.

        Returns (channels suspended, guilds touched, leftover session dirs swept).
        """
        guild_ids = set()
        suspended = 0

        for channel_id in list(self.cog.multi_profile_channels.keys()):
            channel = self.cog.bot.get_channel(channel_id)
            guild = getattr(channel, "guild", None)
            if await self.suspend_channel_session(channel_id):
                suspended += 1
                if guild:
                    guild_ids.add(guild.id)
            # 0.25 vCPU baseline: each channel deletes two files and may queue child
            # bot traffic, so yield between them rather than holding the loop for the
            # whole instance.
            await asyncio.sleep(0)

        # Clearing the dict is what empties every server index, so this has to land
        # even when no channel was live.
        self._save_multi_profile_sessions()

        swept = await asyncio.to_thread(self._sweep_orphaned_session_dirs)
        return suspended, len(guild_ids), swept

    def _sweep_orphaned_session_dirs(self) -> int:
        """Delete every `<server>/sessions/` tree left on disk. Returns the count.

        `_delete_session_from_disk` resolves a channel's directory through
        `bot.get_channel`, or else the server its blueprint is filed under, so a session
        with neither -- its channel gone and its blueprint already dropped -- keeps its log
        no matter how many times it is suspended. Those are precisely the logs a global
        wipe exists to reach, so the sweep goes by path rather than by live channel.
        Nothing but session logs lives under `sessions/`; profiles, memories and the
        server index sit elsewhere.
        """
        removed = 0
        servers_path = pathlib.Path(SERVERS_DIR)
        if not servers_path.is_dir():
            return 0

        for server_dir in list(servers_path.iterdir()):
            sessions_dir = server_dir / "sessions"
            if not sessions_dir.is_dir():
                continue
            for channel_dir in list(sessions_dir.iterdir()):
                if not channel_dir.is_dir():
                    continue
                try:
                    shutil.rmtree(channel_dir)
                    removed += 1
                except OSError as e:
                    print(f"Error removing session directory {channel_dir}: {e}")
        return removed

    def mark_session_dirty(self, session_key: Any, session_type: str, structural: bool = False) -> None:
        """Queue a session's log for the next coalesced flush.

        The turn path used to persist synchronously after every append, so a four-
        participant round rewrote the whole log six or more times to reach a state only
        the last of those writes described. Marking instead collapses a round into a
        single write, and the tail segmentation keeps that write proportional to the
        turns the round added rather than to the length of the log.

        Only for changes that a later flush is guaranteed to supersede. Anything that
        finishes an operation -- a delivered turn's message_ids, a whisper landing, a
        regeneration, an edit, any deletion, eviction -- flushes immediately instead, so
        the coalescing window can never swallow a completed turn or resurrect deleted
        history.

        Pass structural=True when the change touched turns that may already be sealed
        into the cold segment -- an in-place edit, a filtered log, anything that is not
        an append. A tail write only rewrites unified_log[_log_cold_len:], so without
        this the change would never reach disk.
        """
        existing = self.cog.dirty_sessions.get(session_key)
        if existing is not None:
            structural = structural or existing[1]
        self.cog.dirty_sessions[session_key] = (session_type, structural)
        # Every turn a channel's session logs comes through here, so this is where its
        # quiet starts over. Global Chat's keys are not a channel's.
        if isinstance(session_key, tuple) and isinstance(session_key[0], int):
            self.arm_proactivity(session_key[0])

    async def flush_session(self, session_key: Any, session_type: str, structural: bool = False) -> None:
        """Write one session now, preferring the tail sidecar over a full rewrite."""
        pending = self.cog.dirty_sessions.pop(session_key, None)
        if pending is not None:
            structural = structural or pending[1]

        session = self._get_live_session(session_key, session_type)
        if session is None:
            return

        if session_type == 'global_chat':
            await self._save_session_to_disk(session_key, session_type, session)
            return

        # Dehydrated between the mark and now: eviction already wrote the log out and
        # dropped it, so there is nothing left to persist.
        if not session.get("is_hydrated") or session.get("unified_log") is None:
            return

        if not structural and await self._save_session_tail_to_disk(session_key, session_type, session):
            return
        await self._save_session_to_disk(session_key, session_type, session["unified_log"])

    async def flush_all_dirty(self) -> None:
        """Drain the dirty set. Used by the periodic task and by shutdown."""
        for session_key, (session_type, structural) in list(self.cog.dirty_sessions.items()):
            try:
                await self.flush_session(session_key, session_type, structural=structural)
            except Exception as e:
                print(f"Error flushing session {session_key}: {e}")
                self.cog.dirty_sessions.pop(session_key, None)

    @tasks.loop(seconds=SESSION_FLUSH_INTERVAL_SECONDS)
    async def flush_dirty_sessions_task(self):
        if not self.cog.has_lock:
            return
        await self.flush_all_dirty()

    def _get_mapping_path(self, mapping_key: Any) -> pathlib.Path:
        session_type, key_id = mapping_key
        if session_type == 'global_chat':
            user_id = key_id
            dummy_session_key = (None, user_id, None)
            dir_path = self._get_session_dir_path(dummy_session_key, session_type)
        elif session_type in ['multi', 'freewill']:
            channel_id = key_id
            dummy_session_key = (channel_id, None, None)
            dir_path = self._get_session_dir_path(dummy_session_key, session_type)
        else:
            raise ValueError(f"Unknown mapping key type: {session_type}")

        return dir_path / "_mappings.json.gz"

    def _load_mapping_from_disk(self, mapping_key: Any) -> Dict[str, Any]:
        try:
            path = self._get_mapping_path(mapping_key)
            if path.exists():
                data = IOManager.read_json_gzip(str(path), self.cog.fernet) or {}
                return data
        except Exception as e:
            print(f"Error loading mapping for key {mapping_key}: {e}")
        return {}

    def _save_mapping_to_disk(self, mapping_key: Any, data: Dict[str, Any]):
        try:
            path = self._get_mapping_path(mapping_key)
            if not data:
                _delete_file_shard(str(path))
            else:
                IOManager.write_json_gzip(data, str(path), self.cog.fernet)
        except Exception as e:
            print(f"Error saving mapping for key {mapping_key}: {e}")

    def _get_mapping_key_for_session(self, session_key: Any, session_type: str) -> Any:
        if session_type == 'global_chat':
            _, user_id, _ = session_key
            return ('global_chat', user_id)

        # All other session types are keyed by channel_id
        elif session_type in ['multi']:
            channel_id, _, _ = session_key
            return (session_type, channel_id)
        return None

    def cast_policy_for_channel(self, guild_id: int, channel_id: int) -> str:
        """This channel's cast policy, without waking or creating a session.

        The `/session config` gate has to answer this *before* `_ensure_session_shell`
        runs, or the act of checking whether a member may open the editor would create
        the session that decides it -- and a channel that has never had one would then
        answer with a freshly minted default instead of "no".

        Live session first, then the saved blueprint, then CLOSED. Absent means closed
        at every step: a blueprint written before the field existed keeps the
        admin-only access it was configured under.
        """
        session = self.cog.multi_profile_channels.get(channel_id)
        if session:
            return session.get("cast_policy") or DEFAULT_CAST_POLICY

        try:
            server_index = self.cog.server_manager._get_server_index(str(guild_id))
            active = server_index.get("active_sessions", {})
            if not isinstance(active, dict):
                return DEFAULT_CAST_POLICY
            blueprint = (active.get("regular", {}) or {}).get(str(channel_id))
            if blueprint:
                return blueprint.get("cast_policy") or DEFAULT_CAST_POLICY
        except Exception:
            # A gate that cannot read its own setting refuses rather than opens.
            return DEFAULT_CAST_POLICY

        return DEFAULT_CAST_POLICY

    def participant_identity(self, participant: Dict) -> Tuple[int, str]:
        """Canonical identity of a seated participant: `(owner_id, pid)`.

        One function because there were three comparisons -- the cast editor's
        `_participant_key`, `/session swap`'s inline `owner_id`/`profile_name` test,
        and the removal filters -- and a rename made them disagree about whether a
        character was already seated. `method` is deliberately not part of it: a child
        bot and a webhook are two voices for one profile, not two characters.

        Falls back to `_get_pid_from_name_any` (the *soft* resolver) for an entry
        seated before PIDs were stamped, so a legacy participant whose name no longer
        resolves still gets a token unique to that name and stays individually
        comparable, where a strict None would collide every unresolvable entry into
        one identity.
        """
        owner_id = int(participant["owner_id"])
        pid = participant.get("pid") or self.cog.profile_manager._get_pid_from_name_any(
            owner_id, participant.get("profile_name") or "")
        return (owner_id, pid)

    def turn_speaker(self, turn: Dict) -> Optional[Tuple[int, str]]:
        """(owner_id, current name) of the profile that spoke `turn`, by its `speaker_pid`.

        None when that profile is gone. The turn's `owner_id`/`profile_name` are a
        snapshot of the day it was spoken: rebuilt from them, a reply to a profile
        renamed since spoke under a name that named nothing -- an empty persona -- and,
        once the name was reused, as somebody else.

        `authored_by` is tried second for `/speak` turns written before it filed a
        borrow's turn under the borrower: the PID is the borrow's, the owner its source's.
        """
        pid = turn.get("speaker_pid")
        if not pid:
            return None
        for owner in dict.fromkeys(o for o in (turn.get("owner_id"), turn.get("authored_by")) if o):
            name = self.cog.profile_manager._get_name_from_pid(int(owner), pid, include_borrowed=True)
            if name:
                return int(owner), name
        return None

    def _repair_participant_identity(self, participants: List[Dict]) -> bool:
        """Stamp a missing PID and re-spell a stale name, in place. True if changed.

        A blueprint has always recorded both the PID and the name for every seated
        participant, but only the name was ever read back. That made the name the de
        facto identity of a cast entry, and a name is a label the owner can change:
        `_rename_profile` hot-swaps `profile_name` across live sessions but never
        persists the swap, so a restart in that window restored a cast naming a
        profile that no longer exists -- and `_get_pid_from_name_any` then answered
        with the dead name itself, which stopped matching the `speaker_pid` on the
        profile's own logged turns.

        The PID is the half that survives a rename, so it wins: the name is
        re-derived from it here, on every load, which makes the repair idempotent and
        self-healing rather than dependent on a save landing. Entries written before
        PIDs were stamped carry only a name, so they are resolved forward once and
        stamped -- strictly, because a name-shaped PID is exactly what this exists to
        stop being written.

        A PID that resolves to nothing is left alone: the profile was deleted, and
        removing the participant is the hydration sweep's job, not this one's.
        """
        pm = self.cog.profile_manager
        changed = False

        for p in participants:
            owner_id = p.get("owner_id")
            if owner_id is None:
                continue
            owner_id = int(owner_id)

            pid = p.get("pid")
            if not pid:
                resolved = pm._get_pid_from_name(owner_id, p.get("profile_name") or "")
                if resolved:
                    p["pid"] = resolved
                    changed = True
                continue

            # include_borrowed: a seated borrow's local name is the borrower's own, and
            # re-spelling it here is not re-sharing anything.
            current = pm._get_name_from_pid(owner_id, pid, include_borrowed=True)
            if current and current != p.get("profile_name"):
                p["profile_name"] = current
                changed = True

        return changed

    async def _load_multi_profile_sessions(self):
        await self.cog.bot.wait_until_ready()

        # Set by the identity repair below. Persisted once, after every server has been
        # walked, rather than per session -- _save_multi_profile_sessions rewrites all
        # of them anyway, so calling it inside the loop would be O(servers) full saves.
        repaired_any = False
        #: Restored sessions whose channel is not cached, in a guild that is up.
        uncached = []

        servers_dir = SERVERS_DIR
        if not os.path.isdir(servers_dir):
            return

        for server_id_str in os.listdir(servers_dir):
            if not server_id_str.isdigit():
                continue
            guild = self.cog.bot.get_guild(int(server_id_str))

            server_index = self.cog.server_manager._get_server_index(server_id_str)
            active_sessions = server_index.get("active_sessions", {})
            if isinstance(active_sessions, list):
                continue

            # Combine regular and legacy freewill for memory loading
            all_sessions = {**active_sessions.get("regular", {}), **active_sessions.get("freewill", {})}

            for ch_id_str, session_data in all_sessions.items():
                try:
                    channel_id = int(ch_id_str)
                    channel = self.cog.bot.get_channel(channel_id)
                    # An archived thread drops out of discord.py's cache, and a guild in an
                    # outage has no channels. Skipping those erased them, since the next save
                    # rebuilds every index from memory: restored while the bot is still in
                    # the guild, and suspended only once Discord reports the channel deleted.
                    if channel is None and guild is None:
                        continue
                    if channel is not None and not channel.guild:
                        continue

                    owner_id = session_data.get("owner_id")
                    # Copies, not the cached index's own entries. Sharing them meant a
                    # skip, a chance edit or this repair also changed the cached index,
                    # so _save_multi_profile_sessions compared the two, saw no
                    # difference and wrote nothing -- lost on the next restart.
                    profiles_data = json.loads(json.dumps(session_data.get("profiles", [])))
                    if self._repair_participant_identity(profiles_data):
                        repaired_any = True

                    # An empty cast is a valid session -- the master prompt,
                    # proactivity and compaction settings are still worth restoring,
                    # and the user may simply not have seated anyone yet. Only a
                    # session that is both empty AND unstarted is discarded, and
                    # _save_multi_profile_sessions never writes one of those.
                    if not owner_id or not (profiles_data or session_data.get("started")):
                        continue

                    self.cog.multi_profile_channels[channel_id] = session_from_blueprint(
                        session_data, profiles_data)
                    if channel is None and not guild.unavailable:
                        uncached.append(channel_id)
                except Exception as e:
                    print(f"Unexpected error reloading multi-profile sessions for server {server_id_str}, channel {ch_id_str}: {e}")

        # Ahead of the save below: memory now holds every blueprint, so a save is safe.
        self.cog.sessions_loaded = True

        if repaired_any:
            self._save_multi_profile_sessions()

        if uncached:
            # In the background: it is a request per channel, and boot has child bots to
            # start. A guild still in an outage is not asked; the next boot asks for it.
            task = asyncio.create_task(self._drop_deleted_channel_sessions(uncached))
            self.cog.background_tasks.add(task)
            task.add_done_callback(self.cog.background_tasks.discard)

    async def _drop_deleted_channel_sessions(self, channel_ids: List[int]) -> None:
        """Suspends each restored session whose channel Discord reports deleted.

        Boot restores a session whose channel is not cached, because that is also what an
        archived thread looks like, and only asking Discord tells the two apart. Only a 404
        counts: a thread that still exists, a channel the bot has lost access to and a
        request that failed all keep the session.
        """
        dropped = False
        for channel_id in channel_ids:
            if channel_id not in self.cog.multi_profile_channels or self.cog.bot.get_channel(channel_id):
                continue
            try:
                await self.cog.bot.fetch_channel(channel_id)
                continue
            except discord.NotFound:
                pass
            except Exception:
                continue
            if await self.suspend_channel_session(channel_id):
                dropped = True
                print(f"Suspended the session in channel {channel_id}: Discord reports the channel deleted.")
        if dropped:
            self._save_multi_profile_sessions()

    def _blueprint_homes(self) -> Dict[str, str]:
        """Channel id -> the server whose index files its blueprint, for every blueprint.

        A session's server is read off its cached channel, but an archived thread drops out
        of discord.py's cache and a guild in an outage has no channels -- while the session's
        blueprint and log stay filed under that server. Walks every server index, so it is
        for the uncached case only.
        """
        homes = {}
        if not os.path.isdir(SERVERS_DIR):
            return homes
        for server_id_str in os.listdir(SERVERS_DIR):
            if not server_id_str.isdigit():
                continue
            active_sessions = self.cog.server_manager._get_server_index(server_id_str).get("active_sessions")
            if not isinstance(active_sessions, dict):
                continue
            for category in active_sessions.values():
                if isinstance(category, dict):
                    for ch_id_str in category:
                        homes.setdefault(ch_id_str, server_id_str)
        return homes

    def _blueprint(self, session_data: Dict) -> Dict[str, Any]:
        """What a session saves of itself: its settings and its cast. Read back by
        `blueprint_settings`. A copy, sharing nothing with the live session: the cached
        server index holds it, and a shared dict edited in place would match itself."""
        profiles_to_save = []
        for p in session_data.get("profiles", []):
            # The stamped PID wins. Re-resolving from the name would overwrite a
            # good PID with a name-shaped one during the window where a rename
            # has landed in the index but not yet in this cast entry.
            pid = p.get("pid") or self.cog.profile_manager._get_pid_from_name_any(
                p["owner_id"], p["profile_name"])
            entry = {
                "pid": pid,
                "profile_name": p["profile_name"],
                "owner_id": p["owner_id"],
                "method": p.get("method", "webhook"),
                "bot_id": p.get("bot_id"),
                "ephemeral": p.get("ephemeral", False),
                "chance": p.get("chance", 100),
                "wakewords": p.get("wakewords", [])
            }
            # The turn its last memory read up to, and that turn's moment
            # (LtmCaptureMixin). Lost, the next memory reads the newest turns
            # instead, and can repeat itself.
            for key in ("ltm_read_through", "ltm_read_through_id"):
                if p.get(key):
                    entry[key] = p[key]
            # Sparse, so an unskipped cast writes exactly what it always has. Kept
            # across a restart because the ❌ that did it stays on its message.
            if p.get("is_skipped"):
                entry["is_skipped"] = True
                if p.get("skip_reaction"):
                    entry["skip_reaction"] = list(p["skip_reaction"])
            profiles_to_save.append(entry)

        return json.loads(json.dumps({
            "owner_id": session_data.get("owner_id"),
            "profiles": profiles_to_save,
            "session_prompt": session_data.get("session_prompt"),
            "session_mode": session_data.get("session_mode", "sequential"),
            "type": "multi",
            "proactivity": session_data.get("proactivity", {}),
            "compaction": session_data.get("compaction", {}),
            "critic": session_data.get("critic", {}),
            "cast_policy": session_data.get("cast_policy", DEFAULT_CAST_POLICY),
            "started": bool(session_data.get("started", True)),
            "audio_mode": session_data.get("audio_mode", "off"),
            "max_responses": session_data.get("max_responses", 10),
            "settle": session_data.get("settle", {}),
            "name_wakewords": bool(session_data.get("name_wakewords", True)),
            "server_context": bool(session_data.get("server_context", True)),
            "animated_images": session_data.get("animated_images"),
            "content_policy": bool(session_data.get("content_policy", True)),
            "features": session_data.get("features", {}),
        }))

    def branch_of(self, session: Dict, through: int) -> Tuple[Dict[str, Any], List[Dict]]:
        """A branch of `session` at `unified_log[through]`: the blueprint and log it starts
        from. Taken without an await, so the round still writing the original can't move
        the cut. `open_branch` starts it.

        Every seat's memory bookmark moves to the cut. Left without one, a seat reads the
        whole copied past as new and memorises it again; left with the original's, both
        sessions memorise whatever came between it and the cut. A ❌ skip stays behind:
        its reaction is on a message the branch doesn't have, so nothing there could undo it.
        """
        log = branch_log(session.get("unified_log") or [], through)
        blueprint = self._blueprint(session)
        blueprint["started"] = True
        cut = log[-1]
        moment = turn_posted_at(cut)
        for seat in blueprint["profiles"]:
            seat.pop("is_skipped", None)
            seat.pop("skip_reaction", None)
            if moment:
                seat["ltm_read_through"] = moment.isoformat()
            if cut.get("turn_id"):
                seat["ltm_read_through_id"] = cut["turn_id"]
            else:
                seat.pop("ltm_read_through_id", None)
        return blueprint, log

    async def open_branch(self, channel_id: int, blueprint: Dict[str, Any], log: List[Dict]) -> None:
        """Starts `branch_of`'s session in `channel_id`, a channel the bot has cached --
        `_save_session_to_disk` skips one it hasn't.

        Live, log and all, before anything is written: Discord's own Create Thread posts
        its first message straight after the thread, and a session not there yet lets it
        pass unanswered. Then the log goes to disk before the blueprint, so a crash in
        between leaves a log nothing restores, never a branch restored with no past.
        """
        session = session_from_blueprint(blueprint, blueprint["profiles"])
        session.update(unified_log=log, is_hydrated=True)
        self._recompute_pending_whispers(session, force=True)
        self.cog.multi_profile_channels[channel_id] = session
        self._mark_session_accessed(channel_id)
        await self._save_session_to_disk((channel_id, None, None), "multi", log)
        self._save_multi_profile_sessions()

    def _save_multi_profile_sessions(self):
        # This rebuilds every server's map from memory, and until boot has loaded the
        # blueprints memory holds none: a save then -- a command, a listener, the
        # eviction sweep -- writes every guild's sessions away.
        if not self.cog.sessions_loaded:
            return
        try:
            current_server_sessions = collections.defaultdict(lambda: {"regular": {}})

            for channel_id, session_data in self.cog.multi_profile_channels.items():
                # A shell opened by `/session config` and abandoned before anyone was
                # seated is not a session, and writing it would put a blueprint in
                # every server index for every channel the editor was ever opened in.
                if not session_data.get("profiles") and not session_data.get("started"):
                    continue

                # Not cached -- an archived thread, or a guild in an outage -- it stays
                # where it is filed. Filing it under "dm" wrote it nowhere, so the save
                # dropped it from its guild's index and the next restart lost the
                # session. One never filed has nowhere to go.
                server_id_str = self._session_server(channel_id)
                if server_id_str is None:
                    continue

                current_server_sessions[server_id_str]["regular"][str(channel_id)] = self._blueprint(session_data)

            servers_dir = SERVERS_DIR
            if os.path.exists(servers_dir):
                for s_dir in os.listdir(servers_dir):
                    if os.path.isdir(os.path.join(servers_dir, s_dir)) and s_dir not in current_server_sessions:
                        current_server_sessions[s_dir] = {"regular": {}}

            for server_id_str, sessions_for_server in current_server_sessions.items():
                server_index = self.cog.server_manager._get_server_index(server_id_str)

                # Only write the servers whose blueprints actually moved.
                #
                # This function rebuilds every server's session map from
                # multi_profile_channels, and it used to write every one of them --
                # so a single dropdown press in `/session config` cost one
                # serialise-and-replace per guild the bot is in, from any of the ~29
                # call sites. Almost all of those writes are byte-identical to what
                # is already there.
                #
                # The comparison ignores an empty legacy `freewill` key, which
                # _get_server_index adds on load and this function has never written
                # back: without that, every server would differ on every call and
                # nothing would ever be skipped. A freewill map with anything in it
                # still counts as a difference, so it is written away exactly as
                # before rather than being preserved by the skip.
                existing = server_index.get("active_sessions")
                comparable = None
                if isinstance(existing, dict):
                    comparable = {k: v for k, v in existing.items()
                                  if v or k in sessions_for_server}

                if comparable != sessions_for_server:
                    server_index["active_sessions"] = sessions_for_server
                    self.cog.server_manager._save_server_index(server_id_str, server_index)

                # Housekeeping: Delete legacy file if it exists
                old_file = os.path.join(servers_dir, server_id_str, "sessions.json.gz")
                if os.path.exists(old_file):
                    _delete_file_shard(old_file)

        except Exception as e:
            print(f"Error saving sharded multi-profile sessions to index: {e}")

    def _get_user_profile_for_model(self, user_id: int, channel_id: int, profile_name_override: Optional[str] = None) -> Tuple[Dict[str, List[str]], str, bool, float, float, int, int, float, str, str]:
        active_profile_name = profile_name_override if profile_name_override else self._get_active_user_profile_name_for_channel(user_id, channel_id)

        if not active_profile_name:
            return {}, "", False, defaultConfig.GEMINI_TEMPERATURE, defaultConfig.GEMINI_TOP_P, defaultConfig.GEMINI_TOP_K, defaultConfig.TRAINING_CONTEXT_SIZE, defaultConfig.TRAINING_RELEVANCE_THRESHOLD, PRIMARY_MODEL_NAME, FALLBACK_MODEL_NAME

        index = self.cog.profile_manager._get_user_index(user_id)
        is_borrowed = active_profile_name in index.get("borrowed", [])

        config = self.cog.profile_manager._get_profile_config(user_id, active_profile_name, is_borrowed)
        if not config:
            return {}, "", False, defaultConfig.GEMINI_TEMPERATURE, defaultConfig.GEMINI_TOP_P, defaultConfig.GEMINI_TOP_K, defaultConfig.TRAINING_CONTEXT_SIZE, defaultConfig.TRAINING_RELEVANCE_THRESHOLD, PRIMARY_MODEL_NAME, FALLBACK_MODEL_NAME

        source_owner_id, source_profile_name = self.cog.profile_manager._resolve_effective_profile(user_id, active_profile_name)

        prompts = self.cog.profile_manager._get_profile_prompts(source_owner_id, source_profile_name) or {}

        persona = prompts.get("persona", {})
        ai_instructions = prompts.get("ai_instructions", "")

        training_context_size = config.get("training_context_size", defaultConfig.TRAINING_CONTEXT_SIZE)
        training_relevance_threshold = config.get("training_relevance_threshold", defaultConfig.TRAINING_RELEVANCE_THRESHOLD)
        temperature = config.get("temperature", defaultConfig.GEMINI_TEMPERATURE)
        top_p = config.get("top_p", defaultConfig.GEMINI_TOP_P)
        top_k = config.get("top_k", defaultConfig.GEMINI_TOP_K)
        primary_model = config.get("primary_model", PRIMARY_MODEL_NAME)
        fallback_model = config.get("fallback_model", FALLBACK_MODEL_NAME)
        grounding_enabled = config.get("grounding_enabled", False)

        return (persona, ai_instructions, grounding_enabled, float(temperature), float(top_p), int(top_k), int(training_context_size), float(training_relevance_threshold), primary_model, fallback_model)

    def _active_profile_name(self, user_id: int, stored: Optional[str]) -> Optional[str]:
        """The current name of the profile a `user_active_profiles` entry points at, or None.

        Entries are written as PIDs and read back through the user's index, so renaming a
        profile leaves it active wherever it was: stored as the name, a rename left every
        such channel pointing at a profile that no longer existed, which answered with an
        empty persona. A PID the index no longer holds -- the profile was deleted -- is
        None, and the caller falls back to the user's first profile. An entry written as
        a name before this is returned as it is; names are lower case, so none reads as a PID.
        """
        if not stored:
            return None
        if not self.cog.profile_manager._is_pid(stored):
            return stored
        return self.cog.profile_manager._get_name_from_pid(user_id, stored, include_borrowed=True)

    def _get_active_user_profile_name_for_channel(self, user_id: int, channel_id: int) -> Optional[str]:
        channel = self.cog.bot.get_channel(channel_id)
        server_id_str = str(channel.guild.id) if channel and getattr(channel, 'guild', None) else "dm"
        server_index = self.cog.server_manager._get_server_index(server_id_str)
        active = self._active_profile_name(
            user_id, server_index.get("user_active_profiles", {}).get(str(user_id), {}).get(str(channel_id)))
        if active: return active

        index = self.cog.profile_manager._get_user_index(user_id)
        personal = index.get("personal", [])
        if personal:
            return next(iter(personal))
        borrowed = index.get("borrowed", [])
        if borrowed:
            return next(iter(borrowed))
        return None

    def _get_active_user_profile_data(self, user_id: int, channel_id: int) -> Optional[Dict[str, Any]]:
        active_profile_name = self._get_active_user_profile_name_for_channel(user_id, channel_id)
        if not active_profile_name: return None
        index = self.cog.profile_manager._get_user_index(user_id)

        is_borrowed = active_profile_name in index.get("borrowed", [])
        config = self.cog.profile_manager._get_profile_config(user_id, active_profile_name, is_borrowed)

        if config:
            config.setdefault("grounding_enabled", False)
            config.setdefault("temperature", defaultConfig.GEMINI_TEMPERATURE)
            config.setdefault("top_p", defaultConfig.GEMINI_TOP_P)
            config.setdefault("top_k", defaultConfig.GEMINI_TOP_K)
            config.setdefault("training_context_size", defaultConfig.TRAINING_CONTEXT_SIZE)
            config.setdefault("training_relevance_threshold", defaultConfig.TRAINING_RELEVANCE_THRESHOLD)
            config.setdefault("primary_model", PRIMARY_MODEL_NAME)
            config.setdefault("fallback_model", FALLBACK_MODEL_NAME)
        return config

    async def _set_active_user_profile_for_channel(self, user_id: int, channel_id: int, profile_name: str, interaction_for_feedback=None) -> bool:
        profile_name = profile_name.lower().strip()
        channel = self.cog.bot.get_channel(channel_id)
        server_id_str = str(channel.guild.id) if channel and getattr(channel, 'guild', None) else "dm"

        def _sync_switch():
            index = self.cog.profile_manager._get_user_index(user_id)
            is_borrowed = profile_name in index.get("borrowed", [])

            if not is_borrowed and profile_name not in index.get("personal", []):
                return None

            server_index = self.cog.server_manager._get_server_index(server_id_str)
            old_profile_name = self._active_profile_name(
                user_id, server_index.get("user_active_profiles", {}).get(str(user_id), {}).get(str(channel_id)))
            # The PID, not the name -- see _active_profile_name. The name is in the index
            # (checked above), so it has one.
            stored = self.cog.profile_manager._get_pid_from_name(user_id, profile_name)
            server_index.setdefault("user_active_profiles", {}).setdefault(str(user_id), {})[str(channel_id)] = stored
            self.cog.server_manager._save_server_index(server_id_str, server_index)

            effective_owner_id = user_id
            effective_profile_name = profile_name
            active_appearance = None
            if interaction_for_feedback:
                if is_borrowed:
                    effective_owner_id, effective_profile_name = \
                        self.cog.profile_manager._resolve_effective_profile(user_id, profile_name)

                owner_config = self.cog.profile_manager._get_profile_config(effective_owner_id, effective_profile_name)
                if owner_config and (owner_config.get("custom_display_name") or owner_config.get("custom_avatar_url")):
                    active_appearance = owner_config

            return old_profile_name, active_appearance

        result = await asyncio.to_thread(_sync_switch)
        if result is None:
            if interaction_for_feedback:
                await interaction_for_feedback.followup.send(embed=text_embed(f"Your profile '{profile_name}' not found. Cannot activate."), ephemeral=True)
            return False

        old_profile_name, active_appearance = result

        if interaction_for_feedback and interaction_for_feedback.guild:
            warning_key_to_clear = (user_id, interaction_for_feedback.guild.id, old_profile_name)
            self.cog.model_override_warnings_sent.discard(warning_key_to_clear)

        # channel_models is keyed (channel_id, profile_owner_id, profile_name) — see
        # APIService.get_or_create_model. This used to build a 2-tuple, so all three
        # evictions silently matched nothing and a profile switch left the previous
        # profile's model cached. Drop every entry for this (channel, user) pair, which
        # covers both the old and the new profile name.
        stale_keys = [
            k for k in self.cog.channel_models
            if isinstance(k, tuple) and len(k) == 3 and k[0] == channel_id and k[1] == user_id
        ]
        for k in stale_keys:
            self.cog.channel_models.pop(k, None)
            self.cog.channel_model_last_profile_key.pop(k, None)

        if interaction_for_feedback:
            channel_mention = f"<#{channel_id}>" if interaction_for_feedback.guild else "this DM"

            embed_title = f"Your Profile Preference Swapped to: '{profile_name}'"
            embed_desc = f"Your individual preferred profile in {channel_mention} is now '{profile_name}'."

            embed = discord.Embed(title=embed_title, description=embed_desc, color=discord.Color.green())

            app_name = self.cog.bot.user.name if self.cog.bot.user else "Bot"
            app_avatar_url = self.cog.bot.user.display_avatar.url if self.cog.bot.user else None

            if active_appearance:
                app_name = active_appearance.get("custom_display_name") or app_name
                app_avatar_url = unsigned_attachment_url(active_appearance.get("custom_avatar_url")) or app_avatar_url

            embed.add_field(name="Linked Appearance", value=f"Name: {app_name}", inline=False)
            if app_avatar_url:
                embed.set_thumbnail(url=app_avatar_url)

            await interaction_for_feedback.followup.send(embed=embed, ephemeral=True)
        return True

    async def _drop_missing_seats(self, channel_id: int, session: Dict) -> bool:
        """Takes every seat whose profile no longer exists out of the cast, telling a child
        bot it has left. True if any went: the caller saves."""
        seats = session.get("profiles") or []
        kept = []
        for p in seats:
            # By PID where the seat has one: by name, a profile deleted and another
            # made under its name kept the seat, and spoke as the stranger.
            p_owner_id = p["owner_id"]
            p_index = self.cog.profile_manager._get_user_index(p_owner_id)
            exists = (self.cog.profile_manager._get_name_from_pid(p_owner_id, p["pid"], include_borrowed=True)
                      is not None if p.get("pid") else
                      any(p["profile_name"] in p_index.get(c, {}) for c in ("personal", "borrowed", "system")))
            if exists:
                kept.append(p)
            elif p.get("method") == "child_bot" and p.get("bot_id"):
                await self.cog.manager_queue.put({
                    "action": "send_to_child", "bot_id": p["bot_id"],
                    "payload": {"action": "session_update_remove", "channel_id": channel_id}
                })
        if len(kept) == len(seats):
            return False
        # An emptied cast stays a session: /suspend ends one. This used to delete the
        # channel's whole log when its last character was deleted.
        session["profiles"] = kept
        return True

    async def drop_missing_seats(self, owner_ids) -> None:
        """The seat check, now, in every live session seating a profile of these users: for
        profiles that just went, which otherwise held their seats until the channel's next
        message. Every path that removes a profile, its own or a borrower's, ends here."""
        owners = {int(o) for o in owner_ids}
        changed = False
        for channel_id, session in list(self.cog.multi_profile_channels.items()):
            if any(int(p["owner_id"]) in owners for p in session.get("profiles") or ()):
                changed = await self._drop_missing_seats(channel_id, session) or changed
        if changed:
            self._save_multi_profile_sessions()

    async def _ensure_session_hydrated(self, channel_id: int, session_type: str) -> Optional[Dict]:
        """Checks if a session is in memory and hydrated. If not, loads it from disk."""
        session = self.cog.multi_profile_channels.get(channel_id)

        # Every call, as a backstop: a path that removes a profile drops its seats itself.
        if session and await self._drop_missing_seats(channel_id, session):
            self._save_multi_profile_sessions()

        if session and session.get("is_hydrated"):
            return session

        # Resolve Guild ID for pathing
        guild_id_str = None
        channel = self.cog.bot.get_channel(channel_id)
        if channel and hasattr(channel, 'guild'):
            guild_id_str = str(channel.guild.id)
        else:
            for guild in self.cog.bot.guilds:
                if guild.get_channel(channel_id):
                    guild_id_str = str(guild.id); break

        if not guild_id_str: return None

        if not session or not session.get("profiles"):
            server_index = self.cog.server_manager._get_server_index(guild_id_str)
            active_sessions = server_index.get("active_sessions", {})
            if isinstance(active_sessions, dict):
                session_config = active_sessions.get("regular", {}).get(str(channel_id))
                if not session_config:
                    session_config = active_sessions.get("freewill", {}).get(str(channel_id))

                if session_config:
                    # A copy, for the reason the boot path gives.
                    profiles = json.loads(json.dumps(session_config.get("profiles", [])))
                    # Same repair as the boot path: this branch restores a blueprint
                    # that has been on disk, so its names are exactly as stale.
                    self._repair_participant_identity(profiles)

                    if not session:
                        session = session_from_blueprint(session_config, profiles)
                        self.cog.multi_profile_channels[channel_id] = session
                    else:
                        # Update the existing dehydrated shell with index data. `started`
                        # stays as the shell has it: only a new session reads it.
                        settings = blueprint_settings(session_config)
                        del settings["started"]
                        session.update(settings, profiles=profiles)

        if not session: return None

        # 2. Load History Log
        dummy_session_key = (channel_id, None, None)
        disk_log, disk_cold_len = await self._load_session_segments(dummy_session_key, session_type)
        disk_log = disk_log or []

        current_mem_log = session.get("unified_log", [])
        if not disk_log and current_mem_log:
            session["unified_log"] = current_mem_log
            await self._save_session_to_disk(dummy_session_key, session_type, current_mem_log)
            unified_log = current_mem_log
        elif current_mem_log and len(current_mem_log) >= len(disk_log):
            unified_log = current_mem_log
            # The in-memory log won, so the segment boundary just read off disk does not
            # describe it. Zero forces the next flush to be a full one, which re-seals.
            session["_log_cold_len"] = 0
        else:
            unified_log = disk_log
            session["_log_cold_len"] = disk_cold_len

        session["unified_log"] = unified_log

        # 3. Synchronise Memory for all current participants
        self._recompute_pending_whispers(session, force=True)

        # Borrows whose source is gone, once per hydration and distinct owner, in a thread:
        # the scan reads every borrow the owner has, and ran on the loop on every message.
        # A live session needs no re-scan -- a deleted source cascades to its borrows -- and
        # the seat check above, on every call, drops a seat this clears.
        for owner_id in {p["owner_id"] for p in session.get("profiles") or ()}:
            await asyncio.to_thread(self.cog.sharing._validate_and_clean_borrowed_profiles, owner_id)

        session["is_hydrated"] = True
        return session

    def _recompute_pending_whispers(self, session: Dict, force: bool = False) -> None:
        """Re-derives session['pending_whispers'] from unified_log, in place.

        This is the *only* state a session rebuild derives. Everything else in
        _ensure_session_hydrated is either unconditional (the participant
        validation above the is_hydrated check) or dead for an engaged session
        (the server-index branch, gated on an empty profile list). So the paths
        that mutate unified_log and then flush it call this directly, instead of
        forcing an is_hydrated=False + rehydrate round-trip. That round-trip
        re-read, decrypted, decompressed and re-parsed the whole session log to
        arrive back at the log it already held correctly in memory -- measured at
        2.4 ms and ~15 MB of immediately-discarded allocation for a 1000-turn log,
        GIL-held inside orjson -- and its "no disk log, but a memory log" branch
        re-wrote session files the caller had just deleted.

        No-op while a round is in flight, on purpose. _multi_profile_worker pops a
        participant's whispers when it builds that participant's prompt, but the
        bot's own turn -- which this derivation reads as the signal that a whisper
        has been answered -- does not reach unified_log until the response lands.
        Recomputing inside that window marks consumed whispers pending again and
        re-injects them on the participant's next turn. Deferring is safe, and is
        also what recovers them: a round cancelled mid-flight never writes its
        turn, so the whispers stay derivable from the log and come back on the
        next rebuild. Hydration passes force=True -- it is establishing initial
        state, and at that point nothing has been popped.
        """
        if not force and (session.get('is_running') or session.get('is_regenerating')):
            return

        unified_log = session.get("unified_log", [])
        pending_map = {}

        for p_data in session.get("profiles", []):
            p_key = (p_data['owner_id'], p_data['profile_name'])
            bot_pid = self.cog.profile_manager._get_pid_from_name_any(p_data['owner_id'], p_data['profile_name'])

            pending = self._get_pending_whispers_for_participant(unified_log, bot_pid)
            if pending:
                pending_map[p_key] = pending

        session["pending_whispers"] = pending_map

    async def _wait_for_session_flags(self, session: Dict, flags: Tuple[str, ...], timeout: float) -> bool:
        """Spin until none of `flags` is set on the session. True if it cleared, False on timeout.

        Bounded on purpose. Every one of these flags is cleared in a finally, but a worker
        that dies in the wrong place still leaks one, and an unbounded spin then blocks the
        channel for the life of the process -- which is exactly what /purge's wait used to
        do (see PURGE_BUSY_WAIT_TIMEOUT_SECONDS). A caller that times out must decide for
        itself whether to proceed or abandon; this only reports which happened.

        A caller claiming the channel must assign its own flag *synchronously* on the True
        return, with no await in between. The event loop is single-threaded and this returns
        without yielding, so check-then-set is atomic only for as long as that holds.
        """
        deadline = time.monotonic() + timeout
        while any(session.get(flag) for flag in flags):
            if time.monotonic() > deadline:
                return False
            await asyncio.sleep(0.5)
        return True

    @contextlib.asynccontextmanager
    async def regeneration_turn(self, session: Dict, timeout: float):
        """Wait for this 🔄's turn at the channel, in the order the presses arrived.

        Yields True once every earlier regeneration has finished and the channel is idle,
        False if that took longer than `timeout` -- and holds the place in line for the
        whole body, so the next press cannot start until this one's work is over.

        Each press used to poll the busy flags on its own 0.5 s timer, so when one
        regeneration finished, the next to run was whichever timer fired first: press A,
        B, C and C could run before B. Only the front of the line may claim now. A ticket
        rather than an `asyncio.Lock`: on 3.10, `wait_for(lock.acquire())` can time out
        holding the lock. The body inherits `_wait_for_session_flags`' contract: claim
        the channel before the first await.
        """
        line = session.setdefault('regen_line', collections.deque())
        ticket = object()
        line.append(ticket)
        try:
            deadline = time.monotonic() + timeout
            while line[0] is not ticket or any(session.get(flag) for flag in SESSION_BUSY_FLAGS):
                if time.monotonic() > deadline:
                    yield False
                    return
                await asyncio.sleep(0.5)
            yield True
        finally:
            line.remove(ticket)

    def _mark_session_accessed(self, key):
        ts = time.time()
        self.cog.session_last_accessed[key] = ts
        heapq.heappush(self.cog.eviction_heap, (ts, key))

    async def _evict_inactive_sessions(self):
        now = time.time()
        # 5 minutes. A hydrated session holds its whole unified_log as live Python
        # objects (~0.28 MB at LOG_TRIM_TARGET, ~1.1 MB at the old 1000-turn cap), and
        # on a 1 GB box the hydrated set is the largest thing that scales with
        # concurrent users. Rehydration is one shard read; idling on RAM is not free.
        inactive_threshold = 300

        # Only the heap is read below, and most hydration paths (/session config, an
        # edit or delete in the channel, a reaction) never mark access: such a session
        # sat hydrated until restart. Queue any hydrated session the heap has never seen.
        for key, session in self.cog.multi_profile_channels.items():
            if session.get("is_hydrated") and key not in self.cog.session_last_accessed:
                self._mark_session_accessed(key)

        keys_to_evict = set()
        # Popped but not evicted yet: pushed back once the walk is done, so a later tick
        # looks again. Dropped, the session stayed hydrated until something touched it.
        deferred = []

        # O(1) Heap Peek: Only evaluate sessions that have officially expired
        while self.cog.eviction_heap and now - self.cog.eviction_heap[0][0] > inactive_threshold:
            ts, key = heapq.heappop(self.cog.eviction_heap)

            # Lazy Deletion: Ensure this wasn't updated recently
            if self.cog.session_last_accessed.get(key) == ts:
                if isinstance(key, int):
                    session = self.cog.multi_profile_channels.get(key)
                    # whisper_waiting counts as busy as well: a queued whisper holds a
                    # reference to this session dict and reads its unified_log the moment it
                    # claims the channel, and dehydrating underneath it would have the
                    # profile answer with no history at all.
                    if session and (any(session.get(flag) for flag in SESSION_BUSY_FLAGS)
                                    or session.get('whisper_waiting')):
                        deferred.append((ts, key))
                        continue
                    # Quiet and still in memory: the cheapest moment to fold it. Evicted
                    # on a later tick, once the fold has released the channel.
                    if (session and self.cog.has_lock
                            and self.cog.generation_service.start_idle_compaction(key, session)):
                        deferred.append((ts, key))
                        continue
                keys_to_evict.add(key)
        for entry in deferred:
            heapq.heappush(self.cog.eviction_heap, entry)

        for key in keys_to_evict:
            # Handle multi-profile sessions (key is channel_id int)
            if isinstance(key, int):
                session_to_evict = self.cog.multi_profile_channels.get(key)
                if session_to_evict and session_to_evict.get("is_hydrated"):
                    session_type = session_to_evict.get("type", "multi")
                    unified_log = session_to_evict.get("unified_log")

                    if unified_log is not None:
                        dummy_session_key = (key, None, None)
                        # Full flush, not a tail one: the log is about to leave memory,
                        # so the cold segment has to be complete on its own.
                        self.cog.dirty_sessions.pop(dummy_session_key, None)
                        await self._save_session_to_disk(dummy_session_key, session_type, unified_log)

                    # Use safe cancel to prevent "Task destroyed but pending"
                    if session_to_evict.get('worker_task'):
                        self._safe_cancel_task(session_to_evict['worker_task'])
                        session_to_evict['worker_task'] = None

                    # Aggressively dehydrate the session to release memory.
                    session_to_evict['is_hydrated'] = False

                    # Clear the large data structures from the in-memory dictionary.
                    if 'unified_log' in session_to_evict:
                        del session_to_evict['unified_log']
                    # Meaningless without the log it indexes, and stale if the session
                    # rehydrates from a file another process has since rewritten.
                    session_to_evict.pop('_log_cold_len', None)
                    # Both are re-derived on the next hydration (pending_whispers from
                    # the log, cancellations only matter for a queued trigger), and
                    # dropping the cancellation set is what bounds it for a session
                    # that is abandoned before its worker next drains the queue.
                    session_to_evict.pop('cancelled_reaction_triggers', None)
                    session_to_evict.pop('deleted_unlogged_messages', None)
                    session_to_evict.pop('pending_whispers', None)

                    # A draft nobody was seated in goes entirely. A started empty cast is a
                    # session: popped, /suspend finds nothing and the next save erases it.
                    if not session_to_evict.get("profiles") and not self.is_started(session_to_evict):
                        self.cog.multi_profile_channels.pop(key, None)

            # Handle global chat sessions (key is a tuple)
            elif isinstance(key, tuple):
                session_to_save = self.cog.global_chat_sessions.get(key)
                if session_to_save:
                    self.cog.dirty_sessions.pop(key, None)
                    await self._save_session_to_disk(key, 'global_chat', session_to_save)

                self.cog.global_chat_sessions.pop(key, None)

            # Remove from tracking dict after processing
            self.cog.session_last_accessed.pop(key, None)

    def arm_proactivity(self, channel_id: int, session: Optional[Dict] = None) -> None:
        """Starts this channel's proactivity clock over: one roll of its chance once
        `cooldown` seconds pass with nothing logged, and another every `cooldown` after.

        The Director exists to break a silence, so anything the session logs restarts the
        wait (`mark_session_dirty`) -- a round nobody asked for never lands in the middle of
        a conversation. A timer per session rather than a loop's tick, so a roll comes when
        the cooldown is up and not up to a tick later. Off, unstarted or gone: no clock --
        bar a follow-up waiting with Follow-ups on, which needs the clock but not the chance,
        and keeps its own time: its due moment, once the channel has had a minute's quiet.
        """
        handle = self.cog.proactive_timers.pop(channel_id, None)
        if handle is not None:
            handle.cancel()
        if session is None:
            session = self.cog.multi_profile_channels.get(channel_id)
        pro = (session or {}).get("proactivity") or {}
        waiting = follow_ups.enabled(session) and pro.get("follow_up_at")
        if session is None or not (pro.get("enabled") or waiting) or not self.is_started(session):
            return
        delay = max(60.0, float(pro.get("cooldown", 300))) if pro.get("enabled") else float("inf")
        if waiting:
            # A second over, so the roll finds it due by the wall clock.
            delay = min(delay, max(FOLLOW_UP_QUIET_SECONDS, waiting - time.time() + 1))
        self.cog.proactive_timers[channel_id] = self.cog.bot.loop.call_later(
            delay, self._proactive_roll, channel_id)

    def _proactive_roll(self, channel_id: int) -> None:
        """A proactive session's quiet has lasted its cooldown: the next roll is set, and
        this one queues a round on its chance."""
        session = self.cog.multi_profile_channels.get(channel_id)
        self.arm_proactivity(channel_id, session)
        if channel_id not in self.cog.proactive_timers or not self.cog.has_lock:
            return
        # A round in progress is the opposite of quiet. Queued now, it would be dropped at
        # the next handoff, or run straight after the round with no quiet at all; the
        # round's own replies re-arm the clock, so it comes a cooldown after them instead.
        if session.get('is_running'):
            return
        # A live game means the channel is anything but silent, and with the cast seated
        # the round it queues would find nobody to speak -- so it would spend a director
        # model call to produce nothing. Skip the channel until the table clears.
        game_service = getattr(self.cog, "game_service", None)
        if game_service and game_service.has_live_game(channel_id):
            return
        # A follow-up past due skips the chance: the character meant to come back then.
        # Read off the hint, since the log may not be in memory; the worker checks the log.
        pro = session["proactivity"]
        follow_up = follow_ups.enabled(session) and 0 < (pro.get("follow_up_at") or 0) <= time.time()
        if not follow_up and (not pro.get("enabled") or random.random() >= pro.get("chance", 10) / 100.0):
            return
        session['task_queue'].put_nowait(('proactive_trigger', 'follow_up' if follow_up else None))
        if not session.get('is_running') and (not session.get('worker_task') or session['worker_task'].done()):
            task = self.cog.bot.loop.create_task(self.cog.generation_service._multi_profile_worker(channel_id))
            session['worker_task'] = task
            self.cog.background_tasks.add(task)

    @tasks.loop(seconds=60.0)
    async def proactive_session_task(self):
        """Arms the clock of a proactive session that has none: every one at boot, and one
        switched on by a path that does not arm it itself. The rolls are the clocks'."""
        for channel_id, session in list(self.cog.multi_profile_channels.items()):
            if channel_id not in self.cog.proactive_timers:
                self.arm_proactivity(channel_id, session)

    @tasks.loop(seconds=60.0)
    async def evict_inactive_sessions_task(self):
        await self._evict_inactive_sessions()

    def _get_pending_whispers_for_participant(self, log_list: List[Dict], bot_pid: str) -> List[Dict]:
        """Whisper turns aimed at bot_pid that it has not spoken since -- the turns, not
        their text, so `whisper_recap` can restamp them to the reader's clock.

        Scanned backwards and stopped at the participant's own last ordinary turn: that
        turn is what clears the list, so nothing before it can contribute. The forward
        version walked the entire log to build a list it then discarded most of, once
        per participant -- 0.47 ms per hydration for a six-cast, 1000-turn session,
        against a handful of turns here.
        """
        pending = []
        for turn in reversed(log_list):
            if turn.get("is_hidden", False): continue
            turn_type = turn.get("type")
            if not turn_type:
                if turn.get("speaker_pid") == bot_pid:
                    break
            elif turn_type == "whisper":
                if turn.get("target_pid") == bot_pid:
                    pending.append(turn)
        pending.reverse()
        return pending

    @staticmethod
    def settle_window(session: Optional[Dict]) -> Tuple[float, float, float]:
        """(quiet gap, maximum wait, typing wait) in seconds, as the round settle reads them.

        `session['settle']` is sparse: a value the Settle Window never set reads the shipped
        constant, so changing that constant still reaches every session that left it alone.
        """
        settle = (session or {}).get("settle") or {}
        return (float(settle.get("quiet", ROUND_SETTLE_SECONDS)),
                float(settle.get("max", ROUND_SETTLE_MAX_SECONDS)),
                float(settle.get("typing", ROUND_SETTLE_TYPING_SECONDS)))

    @staticmethod
    def compaction_enabled(session: Optional[Dict]) -> bool:
        """Whether this session's rolling synopsis is on.

        Absent means off. Sessions created since new ones started with it on are written
        with an explicit True (`NEW_SESSION_COMPACTION`); every older one stored either an
        explicit False or nothing at all, and both keep the setting they had. Defaulting
        this to True would switch the synopsis on for all of them at once.
        """
        return bool(((session or {}).get("compaction") or {}).get("enabled", False))

    @staticmethod
    def get_latest_synopsis(session: Optional[Dict],
                            at: Optional[datetime.datetime] = None) -> Optional[str]:
        """The synopsis to send with this session's replies, or None.

        None while the rolling synopsis is off. Turning it off brings the folded turns
        back into history, and sending the synopsis as well would hand the model the
        same events twice.

        `at` is a regeneration's moment: a synopsis written since summarises what came
        after the turn, so the one before it stands (`log_as_of`).

        Read by _construct_system_instructions on every turn, so it walks backwards and
        stops at the first hit rather than scanning the log.
        """
        if not SessionManager.compaction_enabled(session):
            return None
        for turn in reversed(session.get("unified_log") or []):
            if turn.get("type") == "synopsis" and not _written_after(turn, at):
                return (turn.get("content") or "").strip() or None
        return None

    @staticmethod
    def log_as_of(full_log: List[Dict], end: int, at: Optional[datetime.datetime]) -> List[Dict]:
        """`full_log[:end]` as it read at `at`, for a regeneration: a synopsis written since
        is dropped and the turns it folded are live again (as copies).

        A fold's synopsis sits just below the last turn it covers, so a folded turn
        belongs to the first synopsis under it. Read as it is now, a fold landing after
        the turn hid every turn above it: the regeneration got the synopsis alone, which
        also told it what came next.
        """
        view, late = [], False
        for index in range(len(full_log) - 1, -1, -1):
            turn = full_log[index]
            if turn.get("type") == "synopsis":
                late = _written_after(turn, at)
                if late:
                    continue
            if index < end:
                view.append({**turn, "compacted": False} if late and turn.get("compacted") else turn)
        view.reverse()
        return view

    @staticmethod
    def _select_history_window(full_log: List[Dict], window: int, hide_folded: bool,
                               step: int = 1, *, reader: str) -> List[Dict]:
        """The trailing slice of `full_log` holding `window` turns that `reader` will
        actually be shown -- which counts folded turns only while `hide_folded` is off,
        and a whisper or private response only for the character it belongs to.

        Counting raw turns instead would let muted and compacted turns eat the window:
        `full_log[-40:]` on a log whose oldest 25 turns were compacted yields 40 turns
        of which only 35 survive the emit loop -- so compacting a session, which exists
        to give a profile *more* usable context, silently gave it less. A whisper counted
        for everyone took two slots from every other character and showed them nothing.

        Walks backwards and stops as soon as the quota is met; only `step` then reads
        the turns above it.

        `step` rounds the start down to a multiple of itself, counted in untyped turns,
        so it holds still while the conversation grows that many turns -- see
        `_build_history_for_participant`. Not in the log's own index: every typed turn
        (a whisper, a synopsis) moved every character's start towards its next step, a
        full re-bill, including the characters it shows nothing. Typed turns take no
        `#n` for the same reason. `tests/test_round_limits.py`.
        """
        if window <= 0:
            return []
        kept = 0
        for index in range(len(full_log) - 1, -1, -1):
            turn = full_log[index]
            kind = turn.get("type")
            if (turn.get("is_hidden") or (hide_folded and turn.get("compacted"))
                    or kind in ("synopsis", "reaction")
                    or (kind == "whisper" and turn.get("target_pid") != reader)
                    or (kind == "private_response" and turn.get("speaker_pid") != reader)):
                continue
            kept += 1
            if kept >= window:
                break
        else:
            return list(full_log)
        # Rounded from the untyped turn at or above the oldest kept, so the start never
        # passes a whisper that is the oldest turn this reader sees.
        untyped = [i for i in range(index + 1) if not full_log[i].get("type")] if step > 1 else ()
        if untyped:
            n = len(untyped) - 1
            index = untyped[n - n % step]
        return full_log[index:]

    @staticmethod
    def _bound_reserved_tail(full_log: List[Dict], reserved_tail: int) -> int:
        """`reserved_tail`, cut short once the round's user messages pass either bound.

        The exemption used to be the whole round. A burst of forty messages, each able to
        carry two text files of 40,000 characters, went out on top of STM once per
        character in the round. Counted newest first: past ROUND_EXEMPT_USER_TURNS or
        ROUND_EXEMPT_USER_CHARS the older messages come under STM like any other turn,
        still in the log. The newest is always exempt, however long, since it is what the
        round answers. Replies in the tail count towards neither bound: the next character
        has to see what was just said.
        """
        reserved_tail = min(max(0, reserved_tail), len(full_log))
        users = chars = 0
        for kept in range(reserved_tail):
            turn = full_log[len(full_log) - 1 - kept]
            if not turn.get("is_user"):
                continue
            users += 1
            chars += len(turn.get("content") or "")
            if users > 1 and (users > ROUND_EXEMPT_USER_TURNS or chars > ROUND_EXEMPT_USER_CHARS):
                return kept
        return reserved_tail

    def _build_history_for_participant(self, full_log: List[Dict], bot_pid: str, p_settings: Dict[str, Any], num_participants: int = 1, reserved_tail: int = 0, *, hide_folded: bool, stepped: bool = True) -> List[Dict]:
        """This participant's view of the log: the last `stm_length` turns, with other
        participants' private exchanges hidden and its own rewritten into their XML tags.

        `reserved_tail` exempts that many trailing turns from the window -- the turns a
        round has just added, which the participant is being asked to respond to. STM
        governs how far back it remembers, not how much of the present it is allowed to
        see, so a busy round must not push the conversation out of its own prompt. How
        many messages that exempts is bounded by `_bound_reserved_tail`.

        Callers used to express that by pre-slicing `past[-stm:] + batch` and passing the
        result here, which then re-sliced it to `stm` and dropped the oldest `len(batch)`
        turns of history to make room -- so a profile's memory silently shortened in
        proportion to how many people spoke at once. Windowing lives here now; pass the
        whole log and say how much of its tail is the current round.

        `hide_folded` is `compaction_enabled(session)`, and has no default so that no
        caller can leave it out. A folded turn is hidden only because a synopsis stands in
        for it; with the rolling synopsis off that synopsis is not sent, so the turns come
        back rather than being missing from both.

        `stepped=False` is for a one-off prompt whose tail length is tuned (`/speak`): it
        gains nothing from the cache and would lose what the tuning bought.
        """
        stm_length = int(p_settings.get("stm_length", defaultConfig.CHATBOT_MEMORY_LENGTH))
        effective_stm = max(stm_length, num_participants) if stm_length > 0 else 0
        # stm_length 0 means "no memory", but the current round is still in front of it.
        window = effective_stm + self._bound_reserved_tail(full_log, reserved_tail)
        # The start moves in steps of half the STM, not a turn at a time. Providers cache on
        # a shared prefix, and a window that drops its oldest turn for every new one changes
        # the transcript's first message on every call, so none of it ever cached. Held
        # still, one prefix serves the next STM/2 turns; the price is up to STM/2 - 1 older
        # turns in each prompt, billed at the cached rate when they hit.
        step = max(1, effective_stm // 2) if stepped else 1
        log_slice = self._select_history_window(full_log, window, hide_folded, step, reader=bot_pid)
        # Every turn on this character's own clock, the one its <current_time> reads.
        clock, _ = _resolve_zoneinfo(p_settings.get("timezone"))

        participant_history = []
        # Every public turn numbered from the log's start, and a reply names the number
        # rather than quoting its turn again. Not `reply_tags`, which tags only a turn
        # something replies to: that rewrote the target's header the moment someone did,
        # inside the cached prefix, and everything after it re-billed. Not from the
        # window's start either: each character's window starts in its own place, so one
        # turn was #5 to one reader and #12 to the next, and every step renumbered the lot.
        # From the log, a number moves only on the trim or a deleted round; the trim keeps
        # it under LOG_TRIM_HIGH_WATER. A hidden or folded turn keeps its number, or a mute
        # or a compaction would renumber the whole window and re-bill it. Typed turns take
        # none: a synopsis is inserted mid-log, and a gap would show a whisper happened.
        # `tags` holds only what is shown -- `render_reply` reads it as "in view".
        shown = {t.get("turn_id") for t in log_slice if not t.get("is_hidden")
                 and not (hide_folded and t.get("compacted"))}
        tags = {tid: n for tid, n in turn_numbers(full_log).items() if tid in shown}
        find = turn_lookup(full_log)
        # A profile that does not always read the synopsis reads it here instead, where it
        # was written, while the window still reaches it. The newest only: each carries
        # the last forward, and the folded turns between them take no slots, so a window
        # can reach every one. The newest overall if any is in the slice: it is a suffix.
        inline_synopsis = None
        if hide_folded and not always_reads_synopsis(p_settings):
            inline_synopsis = next((t for t in reversed(log_slice) if t.get("type") == "synopsis"), None)
        for turn in log_slice:
            if turn.get("is_hidden") or (hide_folded and turn.get("compacted")): continue
            content = restamp_turn(turn.get("content") or "", turn_posted_at(turn), clock)

            turn_type = turn.get("type")
            # Not conversation. By default a synopsis is standing context injected into
            # the system instruction by _construct_system_instructions, for the same reason
            # <archive_context> is: it summarises turns that have left the window, so
            # placing it *in* the window means a session with more live turns than
            # stm_length never sees it -- which is every session compaction is for. That
            # is exactly what a profile with Always Read Synopsis off has asked for.
            if turn_type == "synopsis":
                synopsis = (turn.get("content") or "").strip() if turn is inline_synopsis else ""
                if synopsis:
                    block = f"<session_synopsis>\n{synopsis}\n</session_synopsis>"
                    if participant_history and participant_history[-1]['role'] == 'user':
                        participant_history[-1]['parts'].append(block)
                    else:
                        participant_history.append({'role': 'user', 'parts': [block]})
                continue
            if not turn_type:
                role = 'model' if turn.get("speaker_pid") == bot_pid else 'user'
                parts = [with_reply(content, turn, clock, tags, find)]
                
                if role == 'user':
                    if turn.get("url_context") and resolve_url_mode(p_settings) != "off":
                        parts.append(f"\n<document_context>\n{turn.get('url_context')}\n</document_context>")
                    if turn.get("grounding_context") and resolve_grounding_mode(p_settings) != "off":
                        parts.append(f"\n{turn.get('grounding_context')}")
                
                if participant_history and participant_history[-1]['role'] == role:
                    participant_history[-1]['parts'].extend(parts)
                else:
                    content_obj = {'role': role, 'parts': parts}
                    participant_history.append(content_obj)
                    
            elif turn_type == "whisper":
                if turn.get("target_pid") == bot_pid:
                    wrapped = _wrap_private(content, "private_whisper")
                    if participant_history and participant_history[-1]['role'] == 'user':
                        participant_history[-1]['parts'].append(wrapped)
                    else:
                        participant_history.append({'role': 'user', 'parts': [wrapped]})
                        
            elif turn_type == "private_response":
                if turn.get("speaker_pid") == bot_pid:
                    wrapped = _wrap_private(content, "private_response")
                    if participant_history and participant_history[-1]['role'] == 'model':
                        participant_history[-1]['parts'].append(wrapped)
                    else:
                        obj = {'role': 'model', 'parts': [wrapped]}
                        participant_history.append(obj)

            # Read Reactions. In the same user message as the round's first message, which
            # follows it, so the model still reads what it answers last. Nothing at all once
            # every target has left this reader's view: no empty block.
            elif turn_type == "reaction":
                lines = reaction_lines(turn, tags)
                if lines:
                    block = "<reactions>\n" + "\n".join(lines) + "\n</reactions>"
                    if participant_history and participant_history[-1]['role'] == 'user':
                        participant_history[-1]['parts'].append(block)
                    else:
                        participant_history.append({'role': 'user', 'parts': [block]})

        return participant_history

    @staticmethod
    def is_started(session: Optional[Dict]) -> bool:
        """Whether this channel's session has actually been started.

        Seating a profile is not the same as starting the session it sits in. The cast
        dropdown applies and saves the moment a name is chosen -- it has to, or the
        Reactivity tab would have nobody to edit -- so `Start / Update Session` is what
        makes the channel live. Every path that would run a round asks this first.

        Absent means started, and that is load-bearing: `_ensure_session_shell` is now
        the only path that deliberately seats without starting, and with a child bot's
        standalone answer (`handle_child_bot_event`, which seats nobody) the only writers
        of False. (`/session swap` used to be another: creating a session that way
        starts it, because naming the first profile for an empty channel says what it
        means.) A blueprint saved before this flag existed, and every session an older
        code path built, keeps running untouched.
        """
        return bool(session) and bool(session.get("started", True))

    @staticmethod
    def next_reaction_speaker(session: Dict, reacted_to: Optional[Dict]) -> Optional[Dict]:
        """Who a 🍿 or ▶️ hands the floor to, or None when nobody is seated. (⏯️ hands it to
        the message's own author, in the listener.)

        `reacted_to` is the seated participant who wrote the message, or None when that
        profile has since left the cast. The press still asks the scene to carry on, so
        it carries on from the last speaker, exactly as a press on the last speaker's own
        message does. It used to do nothing and leave the reaction on the message, and
        pulling it off to try again then withdrew a trigger nobody had queued.
        """
        profiles = session.get('profiles') or []
        if not profiles:
            return None
        last_key = session.get('last_speaker_key')
        if reacted_to is not None and (reacted_to['owner_id'], reacted_to['profile_name']) != last_key:
            # An earlier speaker's message: the floor goes to the seat after them.
            return profiles[(profiles.index(reacted_to) + 1) % len(profiles)]

        if session.get("session_mode", "sequential") == 'sequential':
            last_index = next((i for i, p in enumerate(profiles)
                               if (p['owner_id'], p['profile_name']) == last_key), None)
            return profiles[0] if last_index is None else profiles[(last_index + 1) % len(profiles)]

        # Random passes over whoever just spoke -- unless nobody else is seated, where
        # excluding them used to leave nobody and the press did nothing.
        others = [p for p in profiles if (p['owner_id'], p['profile_name']) != last_key]
        return random.choice(others or profiles)

    @staticmethod
    def is_skip_reaction(participant: Dict, message_id: int, user_id: int) -> bool:
        """Whether pulling this ❌ off unskips `participant`.

        Only the ❌ that did the skipping undoes it, recorded as `skip_reaction`
        ([message_id, user_id]). Any other is one the listener took back off, and its
        removal event arrives here too: matching on the message alone would let another
        administrator's pulled-back ❌ unskip. A participant with none recorded is not
        skipped, so removing a stray ❌ just takes the bot's copy off.
        """
        anchor = participant.get("skip_reaction")
        return anchor is None or list(anchor) == [message_id, user_id]

    @staticmethod
    def release_skips(session: Optional[Dict], message_ids: Set[int]) -> int:
        """Unskips every participant whose ❌ was on one of these deleted messages.

        The reaction went with its message, so nothing left in the channel shows the
        skip or can undo it. Returns how many were released.
        """
        released = 0
        for p in (session or {}).get("profiles") or []:
            anchor = p.get("skip_reaction")
            if anchor and anchor[0] in message_ids:
                p["is_skipped"] = False
                p.pop("skip_reaction", None)
                released += 1
        return released

    @staticmethod
    def note_reaction_queued(session: Dict, key: Tuple[int, str]) -> None:
        """Record a 🍿, ▶️ or ⏯️ trigger as waiting in the queue, keyed `(message_id, emoji)`."""
        session.setdefault('queued_reaction_triggers', set()).add(key)

    @staticmethod
    def replace_queued_reaction(session: Dict, key: Tuple[int, str]) -> List[Tuple[int, str]]:
        """Withdraw whatever press is waiting so this one waits alone; returns those on another message or emoji.

        One 🍿, ▶️ or ⏯️ waits per session, and the latest wins. Each picks its speaker when
        pressed, so a stack ran against a cast order that had moved on -- two ▶️ on one
        character's messages gave the same seat two turns running -- and each was a paid
        round. The caller takes the returned presses' reactions off; the same key needs
        no clearing, since it is pressed again.
        """
        waiting = list(session.get('queued_reaction_triggers') or ())
        for k in waiting:
            SessionManager.cancel_queued_reaction(session, k)
        return [k for k in waiting if k != key]

    @staticmethod
    def cancel_queued_reaction(session: Dict, key: Tuple[int, str]) -> bool:
        """Withdraw a waiting reaction trigger whose reaction was pulled back. True if one was.

        Only a trigger that is actually waiting can be withdrawn. Pulling back any 🍿 or
        ⏯️ used to record a cancellation whether or not anything was queued, and the next
        drain then swallowed the *next* press of that emoji on that message -- so retrying
        a reaction that had done nothing did nothing either, and the one after that worked.
        """
        queued = session.get('queued_reaction_triggers')
        if not queued or key not in queued:
            return False
        queued.discard(key)
        session.setdefault('cancelled_reaction_triggers', set()).add(key)
        return True

    @staticmethod
    def withdraw_cancelled_triggers(session: Dict, triggers: List[Any]) -> List[Any]:
        """The drained batch minus the reactions withdrawn and the messages deleted while they waited.

        Every reaction trigger in the batch stops counting as queued here, run or not. One
        cancellation withdraws one trigger, so the same emoji pressed again after it still
        runs. Anything left in either set afterwards is cleared: the worker drains the
        whole queue with no await before this call, so no queued trigger is left for it
        to match.

        A message deleted before its turn was written has nothing in the log for the
        delete listener to remove (`on_turn_messages_deleted` notes it instead), and
        discord.py marks nothing on the object the queue holds, so without this the round
        logged it and answered a message nobody could see.
        """
        queued = session.get('queued_reaction_triggers')
        cancelled = session.get('cancelled_reaction_triggers')
        deleted = session.pop('deleted_unlogged_messages', None)
        surviving = []
        for trigger in triggers:
            if deleted:
                # A message, or the message inside a reply / child_mention tuple, whose
                # payload is a dict. No other trigger shape carries an id.
                message = trigger[1] if isinstance(trigger, tuple) and trigger[0] in ('reply', 'child_mention') else trigger
                message_id = message.get('id') if isinstance(message, dict) else getattr(message, 'id', None)
                if message_id in deleted:
                    continue
            if isinstance(trigger, tuple) and trigger[0] in ('reaction', 'reaction_single'):
                key = (trigger[1].message_id, str(trigger[1].emoji))
                if queued:
                    queued.discard(key)
                if cancelled and key in cancelled:
                    cancelled.discard(key)
                    continue
            surviving.append(trigger)
        if cancelled:
            cancelled.clear()
        return surviving

    @staticmethod
    def forget_queued_reactions(session: Dict) -> None:
        """For a queue emptied without a round: nothing it held can be withdrawn any more."""
        session.pop('queued_reaction_triggers', None)
        session.pop('cancelled_reaction_triggers', None)
        session.pop('deleted_unlogged_messages', None)

    @staticmethod
    def register_in_flight(session: Dict, state_container: Dict) -> None:
        """Publish a live operation's heartbeat state so /cancel can see its phase.

        The container is what knows whether generation has returned: `sending_task` is
        set by _update_sending_placeholder and cleared by _stop_sending_heartbeat, so
        its presence is exactly the window the placeholder reads "Sending...".

        The registering task is stamped on the container. A round's teardown sweeps the
        containers it abandoned, and a regeneration can be registered here at the same
        time -- without the stamp the sweep would tear down a live operation belonging
        to somebody else.
        """
        try:
            state_container["owner_task"] = asyncio.current_task()
        except RuntimeError:
            state_container["owner_task"] = None
        session.setdefault("in_flight", []).append(state_container)

    @staticmethod
    def release_in_flight(session: Dict, state_container: Dict) -> None:
        containers = session.get("in_flight")
        if not containers:
            return
        # Identity, not equality: two participants in a round can hold containers that
        # compare equal while only one of them is finishing.
        session["in_flight"] = [c for c in containers if c is not state_container]

    @staticmethod
    def is_delivering(session: Dict) -> bool:
        """True once a model has returned and the turn is being built and sent.

        Cancelling here is the one case that cannot be made safe: the response exists,
        the placeholder is mid-edit, TTS may be part-way through a synthesis, and for a
        regeneration the original message has already been overwritten. Everything
        before this point either has nothing to undo or can be put back.

        Two things stop this becoming a permanent refusal, which is what it used to be.
        A `sending_task` that has finished is not a delivery, and neither is one still
        running DELIVERY_GUARD_SECONDS later -- by then it is wedged, and refusing the
        one command that could clear it is the worse answer. `/cancel` tears the
        container down, so opening the guard is what lets the channel recover.
        """
        now = time.monotonic()
        for c in session.get("in_flight", ()):
            task = c.get("sending_task")
            if not task or task.done():
                continue
            started = c.get("sending_started")
            if started is not None and (now - started) >= DELIVERY_GUARD_SECONDS:
                continue
            return True
        return False

    def _safe_cancel_task(self, task: asyncio.Task):
        if task and not task.done():
            task.cancel()
            self.cog.background_tasks.add(task)
            task.add_done_callback(self.cog.background_tasks.discard)

    async def cancel_channel_operations(self, channel_id: int):
        """Forcefully cancels all active generation, workers, typing, and queued tasks for a channel."""
        session = self.cog.multi_profile_channels.get(channel_id)
        if session:
            session['is_running'] = False
            session['is_regenerating'] = False
            session['is_purging'] = False
            session['is_whispering'] = False
            session['is_memorising'] = False
            # Not is_compacting: /compact runs in its own interaction, which this cannot
            # stop, and a round let in under it would read shifted positions.

            # Drain task queue completely
            q = session.get('task_queue')
            if q:
                while not q.empty():
                    try:
                        q.get_nowait()
                        q.task_done()
                    except (asyncio.QueueEmpty, ValueError):
                        break
            self.forget_queued_reactions(session)

            # Cancel running session worker task
            worker_task = session.get('worker_task')
            if worker_task and not worker_task.done():
                self._safe_cancel_task(worker_task)
                session['worker_task'] = None

            # Cancel any in-flight regeneration tasks
            for msg_id, r_task in list(session.get('regen_tasks', {}).items()):
                if r_task and not r_task.done():
                    r_task.cancel()
            session.get('regen_tasks', {}).clear()

        # Stop active child bot typing tasks in this channel
        for bot_id in list(self.cog.child_bots.keys()):
            await self.cog.child_bot_manager.stop_typing(bot_id, channel_id)

        # Purge pending image generation requests
        self.cog.media_service._purge_channel_image_requests(channel_id)
