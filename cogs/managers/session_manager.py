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
import traceback
from discord.ext import tasks
import pathlib
import datetime
import collections
import discord
from typing import Dict, List, Any, Optional, Set, Union, Tuple
import orjson as json

from ..utils.constants import (
    USERS_DIR, SERVERS_DIR, SESSIONS_GLOBAL_DIR, defaultConfig,
    PRIMARY_MODEL_NAME, FALLBACK_MODEL_NAME,
    DEFAULT_CAST_POLICY, DELIVERY_GUARD_SECONDS,
    ROUND_SETTLE_SECONDS, ROUND_SETTLE_MAX_SECONDS, ROUND_SETTLE_TYPING_SECONDS,
    FOLLOW_UP_QUIET_SECONDS, FEATURE_ACCESS_LABELS, SESSION_FEATURES, FEATURE_DEFAULT_ACCESS, REACTION_FEATURE_KEYS,
    REACTION_LINES_MAX,
)
from ..utils import follow_ups
from ..utils.discord_cdn import unsigned_attachment_url
from ..utils.helpers import turn_posted_at
from .session_history import pending_whispers_for_participant
from .session_state import GlobalChatSession, Session, SessionConfig, session_from_blueprint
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
# Existing sessions are deliberately left as they were -- see
# session_history.compaction_enabled.
NEW_SESSION_COMPACTION = {"enabled": True}

# Repeated verbatim on every turn of a session's log: interning them means one string
# object per session instead of one per turn.
_INTERNED_TURN_FIELDS = ("speaker_pid", "target_pid", "profile_name", "role", "type", "speaker_name")


def feature_access(session: Optional[Session], key: str) -> str:
    """Who may use `SESSION_FEATURES[key]` here: "off", "admins" or "everyone". Absent is the
    feature's own default (`FEATURE_DEFAULT_ACCESS`, else "admins"), so a session that never
    set it follows whatever default ships next."""
    return (session.config.features if session else {}).get(key, FEATURE_DEFAULT_ACCESS.get(key, "admins"))


def feature_allowed(session: Optional[Session], key: str, is_admin: bool) -> bool:
    """Whether someone may use a session feature. Disabled holds administrators too.

    A reaction's removal asks this as well as its add: pulling a refused press back off
    raises a removal for that member, which would otherwise withdraw or undo someone
    else's press on the same message.
    """
    access = feature_access(session, key)
    return access == "everyone" or (access == "admins" and is_admin)


def feature_refusal(session: Optional[Session], key: str) -> str:
    """What someone refused a feature is told, and where it is changed."""
    access = FEATURE_ACCESS_LABELS[feature_access(session, key)]
    where = "Reaction Triggers" if key in REACTION_FEATURE_KEYS else "Scene"
    return (f"**{SESSION_FEATURES[key][0]}**: {access} in this session. An administrator can "
            f"change that in `/session` → {where}.")


def may_mute(turn: Dict[str, Any], user_id: int, is_admin: bool) -> bool:
    """A member mutes a character's turn or their own message, never another member's:
    nothing in the channel says who did it, so it would quietly write them out of the scene."""
    return is_admin or turn.get("is_user") is not True or turn.get("speaker_pid") == str(user_id)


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


def log_user_turn(session: Session, turn: Dict[str, Any],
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
    unified_log = session.unified_log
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
    cold_len = session.log_cold_len
    if isinstance(cold_len, int) and index < cold_len:
        session.log_cold_len = index
    return index


# --- Read Reactions (`tests/REACTIONS.md`) ---------------------------------------------
# `session.runtime.pending_reactions` maps (message id, user id, emoji) -> display name: caught
# by the listener, never written to disk. `commit_reactions` turns them into one typed turn,
# {"type": "reaction", "reactions": [[target turn_id, emoji, [names], [user ids]], ...]}, which
# the history builder renders per reader. It has no content, speaker, is_user or message_ids.

def commit_reactions(session: Session, start: int) -> bool:
    """The pending reactions, as one turn just above the round's first message at `start`.
    True if one was written: the caller marks the session dirty, a tail write.

    Above the round's first message, not after it: after it, an Unanswered round answers
    the 😂 instead of the question. `start` at the log's end appends -- a round nobody's
    message opened (🍿, the cast carrying on), or the next seat's turn -- and `kickstart_note`
    reads past a history ending on it. Holding them for a message instead, a scene with
    nobody typing never read one. A reaction on one of the round's own messages waits a round,
    so every target sits above its reaction turn and a later edit of it rewrites nothing
    already cached. Only a public turn in the log is a target. A message newer than the last
    user turn may be waiting to be read into it, so its reactions wait too; the rest are dropped.
    """
    pending = session.runtime.pending_reactions
    log = session.unified_log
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
    # User turns alone: a reply posted since would put a message sent as it was written behind it.
    newest = max((mid for t in log if t.get("is_user") is True and not t.get("type")
                  for mid in t.get("message_ids") or ()), default=0)
    session.runtime.pending_reactions = {
        k: v for k, v in pending.items() if k[0] in this_round or (k[0] > newest and k[0] not in above)}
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
    if start < session.log_cold_len:
        session.log_cold_len = start
    return True


def drop_reaction_turns(session: Session) -> bool:
    """Read Reactions set to Disabled: every reaction turn leaves the log, the ones already
    read included. True if any went, which the caller saves as structural, once."""
    log = session.unified_log or []
    if not any(t.get("type") == "reaction" for t in log):
        return False
    session.unified_log = [t for t in log if t.get("type") != "reaction"]
    session.log_cold_len = 0
    return True


def forget_reactions(session: Session, message_ids, user_id: Optional[int] = None,
                     emoji: Optional[str] = None) -> bool:
    """Reactions on these messages no round has read yet go. True if any did. No `user_id` is
    everyone's, no `emoji` every one of them."""
    pending = session.runtime.pending_reactions
    gone = [k for k in pending if k[0] in message_ids and user_id in (None, k[1]) and emoji in (None, k[2])]
    for k in gone:
        del pending[k]
    return bool(gone)


def retract_reactions(session: Session, message_ids, user_id: Optional[int] = None,
                      emoji: Optional[str] = None) -> Optional[int]:
    """`forget_reactions` for those a round has read: each person leaves the line, and a line
    left with nobody goes. Taken off, cleared by a moderator, or left on a reply since
    regenerated: a 😂 on the old one is not one on the new.

    Returns where the first changed reaction turn is, None when nothing did: sealed or not
    decides how the caller saves it. Re-bills each reader from that turn on, once, as an edit
    does. A reaction turn left empty stays and renders nothing, since removing it would shift
    the indices a regeneration holds."""
    log = session.unified_log or ()
    targets = {t["turn_id"] for t in log if not t.get("type") and t.get("turn_id")
               and any(mid in message_ids for mid in t.get("message_ids") or ())}
    first = None
    for index, t in enumerate(log):
        if t.get("type") != "reaction":
            continue
        hit = False
        for e in t.get("reactions") or ():
            # ponytail: one person's emoji on two chunks of a reply is one entry, so taking it
            # off either chunk retracts it; tracking it per message is the upgrade if that bites.
            if e[0] not in targets or emoji not in (None, e[1]):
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
            first = index if first is None else first
    return first


def rotated_cast(session: Session) -> List[Dict[str, Any]]:
    """The cast from the seat after the last speaker: a sequential round's order before
    its roll, and what the turn-order dashboards show for the next round. The cast as
    seated while nobody has spoken, or the last speaker has left it."""
    profiles = session.profiles or []
    last_key = session.runtime.last_speaker_key
    last = next((n for n, p in enumerate(profiles)
                 if (p['owner_id'], p['profile_name']) == last_key), None)
    return profiles if last is None else profiles[last + 1:] + profiles[:last + 1]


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


class SessionManager:
    """Owns chat session state: history hydration/dehydration to disk, multi-profile
    channel memory tracking, the inactive-session eviction sweep and proactivity clocks.
    What a reader is shown of a log is `session_history`'s.

    The shared state it works on (bot, manager_queue, the session caches, profile and
    server-index lookups) is the cog's: `MimicCog` owns shared state, managers persisted.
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
            home = (session.home if session else None) or self._blueprint_homes().get(str(channel_id))
        if home and session is not None:
            session.home = home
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

    def _get_live_session(self, session_key: Any, session_type: str) -> Optional[Union[Session, GlobalChatSession]]:
        """The in-memory session a save/flush refers to, or None if it is gone."""
        if session_type == 'global_chat':
            return self.cog.global_chat_sessions.get(session_key)
        channel_id, _, _ = session_key
        return self.cog.multi_profile_channels.get(channel_id)

    def _note_cold_length(self, session_key: Any, session_type: str, saved_log: Any, length: int) -> None:
        """Record how much of unified_log the cold segment now holds.

        The tail flush is only correct while `cold file == unified_log[:_log_cold_len]`.
        Every caller that saves a channel session passes session.unified_log itself,
        so identity is a reliable test that the invariant holds; anything else resets the
        counter to 0, which costs one full flush rather than writing a tail that does not
        line up with its cold segment.
        """
        if session_type == 'global_chat':
            return
        session = self._get_live_session(session_key, session_type)
        if session is None:
            return
        session.log_cold_len = length if session.unified_log is saved_log else 0

    async def _save_session_tail_to_disk(self, session_key: Any, session_type: str, session: Session) -> bool:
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
        unified_log = session.unified_log
        cold_len = session.log_cold_len
        if not isinstance(cold_len, int) or cold_len <= 0 or cold_len > len(unified_log):
            return False

        tail = unified_log[cold_len:]
        if len(tail) > SESSION_HOT_TAIL_MAX:
            return False
        if not tail:
            return True

        # Resolved through `_session_server`, so an archived thread -- out of discord.py's
        # cache -- is still written. A `get_channel` test here reported success unwritten.
        hot_path = self._get_session_hot_path(session_key, session_type)
        if hot_path is None:
            return False

        payload = {"cold_len": cold_len, "turns": tail}
        try:
            await asyncio.to_thread(
                lambda: self._atomic_write(hot_path, self._encode_session_bytes(payload))
            )
        except Exception as e:
            print(f"Error saving session tail for key {session_key}: {e}")
            traceback.print_exc()
            return False
        return True

    async def _save_session_to_disk(self, session_key: Any, session_type: str,
                                   session_data: Union[List[Dict], GlobalChatSession]):
        if not session_data:
            await self._delete_session_from_disk(session_key, session_type)
            return

        # The server it is filed under, not the cached channel: an archived thread drops
        # out of discord.py's cache, and skipping it here let eviction drop unwritten turns.
        if session_type != 'global_chat' and not self._session_server(session_key[0]):
            return

        data_to_save = session_data
        if session_type == 'global_chat':
            if not session_data.unified_log:
                await self._delete_session_from_disk(session_key, session_type)
                return
            data_to_save = session_data.unified_log

        try:
            path = self._get_session_path(session_key, session_type)
            if path is None:
                print(f"Session save skipped: {session_key} resolves to no profile.")
                return
            hot_path = self._get_session_hot_path(session_key, session_type)
            data_copy = list(data_to_save)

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
            traceback.print_exc()
            # The caller popped the flag before calling: put it back, whole-log, so the
            # periodic flush retries and eviction keeps the log rather than dropping it.
            # Not `mark_session_dirty`, which would restart the Director's quiet clock.
            self.cog.dirty_sessions[session_key] = (session_type, True)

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

    async def _load_session_from_disk(self, session_key: Any, session_type: str) -> Optional[Union[List[Dict], GlobalChatSession]]:
        data, _ = await self._load_session_segments(session_key, session_type)
        return data

    async def _load_session_segments(self, session_key: Any, session_type: str) -> Tuple[Optional[Union[List[Dict], GlobalChatSession]], int]:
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

                    return GlobalChatSession(unified_log=unified_log), 0

                elif data and isinstance(data, list) and 'turn_id' in data[0]:
                    for item in data:
                        intern_turn(item)
                    return GlobalChatSession(unified_log=data), 0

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
            traceback.print_exc()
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
        """Tear one channel's session down -- the body of `/end`.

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

        for participant in session.profiles:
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

        session_type = session.config.type
        await self._delete_session_from_disk((channel_id, None, None), session_type)

        if session.runtime.worker_task:
            self._safe_cancel_task(session.runtime.worker_task)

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
        if not session.is_hydrated:
            return

        if not structural and await self._save_session_tail_to_disk(session_key, session_type, session):
            return
        await self._save_session_to_disk(session_key, session_type, session.unified_log)

    async def flush_all_dirty(self) -> None:
        """Drain the dirty set. Used by the periodic task and by shutdown."""
        for session_key, (session_type, structural) in list(self.cog.dirty_sessions.items()):
            try:
                await self.flush_session(session_key, session_type, structural=structural)
            except Exception as e:
                print(f"Error flushing session {session_key}: {e}")
                traceback.print_exc()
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

        The `/session` gate has to answer this *before* `_ensure_session_shell`
        runs, or the act of checking whether a member may open the editor would create
        the session that decides it -- and a channel that has never had one would then
        answer with a freshly minted default instead of "no".

        Live session first, then the saved blueprint, then CLOSED. Absent means closed
        at every step: a blueprint written before the field existed keeps the
        admin-only access it was configured under.
        """
        session = self.cog.multi_profile_channels.get(channel_id)
        if session:
            return session.config.cast_policy or DEFAULT_CAST_POLICY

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
        `_participant_key`, `/swap`'s inline `owner_id`/`profile_name` test,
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
                    traceback.print_exc()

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

    def _blueprint(self, session_data: Session) -> Dict[str, Any]:
        """What a session saves of itself: its settings and its cast. Read back by
        `SessionConfig.from_blueprint`. A copy, sharing nothing with the live session: the cached
        server index holds it, and a shared dict edited in place would match itself."""
        profiles_to_save = []
        for p in session_data.profiles:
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

        return json.loads(json.dumps({**session_data.config.to_blueprint(), "profiles": profiles_to_save}))

    def branch_of(self, session: Session, through: int) -> Tuple[Dict[str, Any], List[Dict]]:
        """A branch of `session` at `unified_log[through]`: the blueprint and log it starts
        from. Taken without an await, so the round still writing the original can't move
        the cut. `open_branch` starts it.

        Every seat's memory bookmark moves to the cut. Left without one, a seat reads the
        whole copied past as new and memorises it again; left with the original's, both
        sessions memorise whatever came between it and the cut. A ❌ skip stays behind:
        its reaction is on a message the branch doesn't have, so nothing there could undo it.
        """
        log = branch_log(session.unified_log or [], through)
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

    def saved_setup(self, guild_id: int) -> Optional[Dict[str, Any]]:
        """The one setup `/end` kept for this server (`keep_setup`), or None."""
        return self.cog.server_manager._get_server_index(str(guild_id)).get("saved_setup") or None

    def keep_setup(self, guild_id: int, session: Session) -> None:
        """Files `session`'s settings and cast as the server's saved setup, replacing any other.

        A blueprint without what belongs to the conversation it came from: the log-position
        bookmarks and ❌ skips point at turns and messages that `/end` is deleting, and the
        starter and the `started` flag are the applier's to set. A seat still names its profile
        by PID. Taken before the session is torn down, with no await between.
        """
        setup = self._blueprint(session)
        setup.pop("owner_id", None)
        setup.pop("started", None)
        for seat in setup["profiles"]:
            for key in ("ltm_read_through", "ltm_read_through_id", "is_skipped", "skip_reaction"):
                seat.pop(key, None)
        index = self.cog.server_manager._get_server_index(str(guild_id))
        index["saved_setup"] = setup
        self.cog.server_manager._save_server_index(str(guild_id), index)

    def use_setup(self, setup: Dict[str, Any], session: Session, user_id: int, guild: discord.Guild,
                  channel) -> List[Tuple[str, str]]:
        """Puts a saved setup over `session`, a draft with nobody seated, which stays a draft.

        Returns (name, why) for each seat left out. Seating follows the cast editor's own
        reach: the applier's profiles and System ones, never another member's, and not one that
        is gone (by PID, so a rename follows), held for its rating or barred here. A child bot
        no longer in this server seats as a webhook, which any profile may.
        """
        system_owner = int(defaultConfig.DISCORD_OWNER_ID)
        profiles = self.cog.profile_manager
        seats, left_out = [], []
        for saved in setup.get("profiles", []):
            owner, name = int(saved["owner_id"]), saved["profile_name"]
            if owner not in (user_id, system_owner):
                left_out.append((name, "belongs to another member, who can seat it again."))
                continue
            current = (profiles._get_name_from_pid(owner, saved["pid"], include_borrowed=True)
                       if saved.get("pid") else None)
            if current is None:
                left_out.append((name, "no longer exists."))
                continue
            refusal = self.cog.content_rating.seat_refusal(owner, current, channel)
            if refusal:
                left_out.append((current, refusal))
                continue
            seat = {**saved, "profile_name": current}
            bot = self.cog.child_bot_manager.clients.get(saved.get("bot_id"))
            if saved.get("method") == "child_bot" and not (bot and bot.get_guild(guild.id)):
                seat["method"], seat["bot_id"] = "webhook", None
            seats.append(seat)
        session.config = SessionConfig.from_blueprint({**setup, "owner_id": user_id, "started": False})
        session.profiles = seats
        return left_out

    def drop_owner_from_setups(self, owner_id: int) -> None:
        """Takes a deleted account's seats out of every server's saved setup: each names its
        owner and profile, in a file the account's own tree does not hold."""
        for server_id in os.listdir(SERVERS_DIR):
            if not server_id.isdigit():
                continue  # a stray file, such as Finder's .DS_Store
            index = self.cog.server_manager._get_server_index(server_id)
            setup = index.get("saved_setup") or {}
            kept = [p for p in setup.get("profiles", []) if int(p["owner_id"]) != int(owner_id)]
            if len(kept) != len(setup.get("profiles", [])):
                setup["profiles"] = kept
                self.cog.server_manager._save_server_index(server_id, index)

    async def open_branch(self, channel_id: int, blueprint: Dict[str, Any], log: List[Dict]) -> None:
        """Starts `branch_of`'s session in `channel_id`, a channel the bot has cached --
        with no blueprint filed yet, `_save_session_to_disk` cannot place one it hasn't.

        Live, log and all, before anything is written: Discord's own Create Thread posts
        its first message straight after the thread, and a session not there yet lets it
        pass unanswered. Then the log goes to disk before the blueprint, so a crash in
        between leaves a log nothing restores, never a branch restored with no past.
        """
        session = session_from_blueprint(blueprint, blueprint["profiles"])
        session.unified_log, session.is_hydrated = log, True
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
                # A shell opened by `/session` and abandoned before anyone was
                # seated is not a session, and writing it would put a blueprint in
                # every server index for every channel the editor was ever opened in.
                if not session_data.profiles and not session_data.config.started:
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
                # so a single dropdown press in `/session` cost one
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

    async def _drop_missing_seats(self, channel_id: int, session: Session) -> bool:
        """Takes every seat whose profile no longer exists out of the cast, telling a child
        bot it has left. True if any went: the caller saves."""
        seats = session.profiles or []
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
        # An emptied cast stays a session: /end ends one. This used to delete the
        # channel's whole log when its last character was deleted.
        session.profiles = kept
        return True

    async def drop_missing_seats(self, owner_ids) -> None:
        """The seat check, now, in every live session seating a profile of these users: for
        profiles that just went, which otherwise held their seats until the channel's next
        message. Every path that removes a profile, its own or a borrower's, ends here."""
        owners = {int(o) for o in owner_ids}
        changed = False
        for channel_id, session in list(self.cog.multi_profile_channels.items()):
            if any(int(p["owner_id"]) in owners for p in session.profiles or ()):
                changed = await self._drop_missing_seats(channel_id, session) or changed
        if changed:
            self._save_multi_profile_sessions()

    async def _ensure_session_hydrated(self, channel_id: int, session_type: str) -> Optional[Session]:
        """Checks if a session is in memory and hydrated. If not, loads it from disk."""
        session = self.cog.multi_profile_channels.get(channel_id)

        # Every call, as a backstop: a path that removes a profile drops its seats itself.
        if session and await self._drop_missing_seats(channel_id, session):
            self._save_multi_profile_sessions()

        if session and session.is_hydrated:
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

        if not session or not session.profiles:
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
                        config = SessionConfig.from_blueprint(session_config)
                        config.started = session.config.started
                        session.config, session.profiles = config, profiles

        if not session: return None

        # 2. Load History Log
        dummy_session_key = (channel_id, None, None)
        disk_log, disk_cold_len = await self._load_session_segments(dummy_session_key, session_type)
        disk_log = disk_log or []

        current_mem_log = session.unified_log
        if not disk_log and current_mem_log:
            session.unified_log = current_mem_log
            await self._save_session_to_disk(dummy_session_key, session_type, current_mem_log)
            unified_log = current_mem_log
        elif current_mem_log and len(current_mem_log) >= len(disk_log):
            unified_log = current_mem_log
            # The in-memory log won, so the segment boundary just read off disk does not
            # describe it. Zero forces the next flush to be a full one, which re-seals.
            session.log_cold_len = 0
        else:
            unified_log = disk_log
            session.log_cold_len = disk_cold_len

        session.unified_log = unified_log

        # 3. Synchronise Memory for all current participants
        self._recompute_pending_whispers(session, force=True)

        # Borrows whose source is gone, once per hydration and distinct owner, in a thread:
        # the scan reads every borrow the owner has, and ran on the loop on every message.
        # A live session needs no re-scan -- a deleted source cascades to its borrows -- and
        # the seat check above, on every call, drops a seat this clears.
        for owner_id in {p["owner_id"] for p in session.profiles or ()}:
            await asyncio.to_thread(self.cog.sharing._validate_and_clean_borrowed_profiles, owner_id)

        session.is_hydrated = True
        return session

    def _recompute_pending_whispers(self, session: Session, force: bool = False) -> None:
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
        if not force and (session.runtime.is_running or session.runtime.is_regenerating):
            return

        unified_log = session.unified_log
        pending_map = {}

        for p_data in session.profiles:
            p_key = (p_data['owner_id'], p_data['profile_name'])
            bot_pid = self.cog.profile_manager._get_pid_from_name_any(p_data['owner_id'], p_data['profile_name'])

            pending = pending_whispers_for_participant(unified_log, bot_pid)
            if pending:
                pending_map[p_key] = pending

        session.pending_whispers = pending_map

    async def _wait_for_session_flags(self, session: Session, flags: Tuple[str, ...], timeout: float) -> bool:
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
        while any(getattr(session.runtime, flag) for flag in flags):
            if time.monotonic() > deadline:
                return False
            await asyncio.sleep(0.5)
        return True

    @contextlib.asynccontextmanager
    async def regeneration_turn(self, session: Session, timeout: float):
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
        if session.runtime.regen_line is None:
            session.runtime.regen_line = collections.deque()
        line = session.runtime.regen_line
        ticket = object()
        line.append(ticket)
        try:
            deadline = time.monotonic() + timeout
            while line[0] is not ticket or session.runtime.busy():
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

        # Only the heap is read below, and most hydration paths (/session, an
        # edit or delete in the channel, a reaction) never mark access: such a session
        # sat hydrated until restart. Queue any hydrated session the heap has never seen.
        for key, session in self.cog.multi_profile_channels.items():
            if session.is_hydrated and key not in self.cog.session_last_accessed:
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
                    if session and (session.runtime.busy() or session.runtime.fold_task
                                    or session.runtime.whisper_waiting):
                        deferred.append((ts, key))
                        continue
                    # Quiet and still in memory: the cheapest moment to fold it. Evicted
                    # on a later tick, once the fold is in the log.
                    if (session and self.cog.has_lock
                            and self.cog.generation_service.start_compaction(key, session, idle=True)):
                        deferred.append((ts, key))
                        continue
                keys_to_evict.add(key)
        for entry in deferred:
            heapq.heappush(self.cog.eviction_heap, entry)

        for key in keys_to_evict:
            # Handle multi-profile sessions (key is channel_id int)
            if isinstance(key, int):
                session_to_evict = self.cog.multi_profile_channels.get(key)
                if session_to_evict and session_to_evict.is_hydrated:
                    dummy_session_key = (key, None, None)
                    # Full flush, not a tail one: the log is about to leave memory,
                    # so the cold segment has to be complete on its own.
                    self.cog.dirty_sessions.pop(dummy_session_key, None)
                    await self._save_session_to_disk(
                        dummy_session_key, session_to_evict.config.type, session_to_evict.unified_log)
                    # Dirty again: the save failed (it re-marks) or a turn landed while
                    # it ran. Dropping the log now loses those turns; look next pass.
                    if dummy_session_key in self.cog.dirty_sessions:
                        self._mark_session_accessed(key)
                        continue

                    # Use safe cancel to prevent "Task destroyed but pending"
                    if session_to_evict.runtime.worker_task:
                        self._safe_cancel_task(session_to_evict.runtime.worker_task)
                        session_to_evict.runtime.worker_task = None

                    session_to_evict.dehydrate()

                    # A draft nobody was seated in goes entirely. A started empty cast is a
                    # session: popped, /end finds nothing and the next save erases it.
                    if not session_to_evict.profiles and not self.is_started(session_to_evict):
                        self.cog.multi_profile_channels.pop(key, None)

            # Handle global chat sessions (key is a tuple)
            elif isinstance(key, tuple):
                session_to_save = self.cog.global_chat_sessions.get(key)
                if session_to_save:
                    self.cog.dirty_sessions.pop(key, None)
                    await self._save_session_to_disk(key, 'global_chat', session_to_save)
                    if key in self.cog.dirty_sessions:
                        self._mark_session_accessed(key)
                        continue

                self.cog.global_chat_sessions.pop(key, None)

            # Remove from tracking dict after processing
            self.cog.session_last_accessed.pop(key, None)

    def arm_proactivity(self, channel_id: int, session: Optional[Session] = None) -> None:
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
        pro = session.config.proactivity if session else {}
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
        if session.runtime.is_running:
            return
        # A live game means the channel is anything but silent, and with the cast seated
        # the round it queues would find nobody to speak -- so it would spend a director
        # model call to produce nothing. Skip the channel until the table clears.
        game_service = getattr(self.cog, "game_service", None)
        if game_service and game_service.has_live_game(channel_id):
            return
        # A follow-up past due skips the chance: the character meant to come back then.
        # Read off the hint, since the log may not be in memory; the worker checks the log.
        pro = session.config.proactivity
        follow_up = follow_ups.enabled(session) and 0 < (pro.get("follow_up_at") or 0) <= time.time()
        if not follow_up and (not pro.get("enabled") or random.random() >= pro.get("chance", 10) / 100.0):
            return
        session.runtime.task_queue.put_nowait(('proactive_trigger', 'follow_up' if follow_up else None))
        if not session.runtime.is_running and (not session.runtime.worker_task or session.runtime.worker_task.done()):
            task = self.cog.bot.loop.create_task(self.cog.generation_service._multi_profile_worker(channel_id))
            session.runtime.worker_task = task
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

    @staticmethod
    def settle_window(session: Optional[Session]) -> Tuple[float, float, float]:
        """(quiet gap, maximum wait, typing wait) in seconds, as the round settle reads them."""
        return SessionManager.settle_values(session.config.settle if session else {})

    @staticmethod
    def settle_values(settle: Dict[str, Any]) -> Tuple[float, float, float]:
        """`settle_window` of a stored `settle`, or of one the Settle Window is checking.

        Sparse: a value the Settle Window never set reads the shipped constant, so changing
        that constant still reaches every session that left it alone.
        """
        return (float(settle.get("quiet", ROUND_SETTLE_SECONDS)),
                float(settle.get("max", ROUND_SETTLE_MAX_SECONDS)),
                float(settle.get("typing", ROUND_SETTLE_TYPING_SECONDS)))

    @staticmethod
    def is_started(session: Optional[Session]) -> bool:
        """Whether this channel's session has actually been started.

        Seating a profile is not the same as starting the session it sits in. The cast
        dropdown applies and saves the moment a name is chosen -- it has to, or the
        Reactivity category would have nobody to edit -- so `Start / Update Session` is what
        makes the channel live. Every path that would run a round asks this first.

        Absent means started, and that is load-bearing: `_ensure_session_shell` is now
        the only path that deliberately seats without starting, and with a child bot's
        standalone answer (`handle_child_bot_event`, which seats nobody) the only writers
        of False. (`/swap` used to be another: creating a session that way
        starts it, because naming the first profile for an empty channel says what it
        means.) A blueprint saved before this flag existed, and every session an older
        code path built, keeps running untouched.
        """
        return bool(session) and bool(session.config.started)

    @staticmethod
    def next_reaction_speaker(session: Session, reacted_to: Optional[Dict]) -> Optional[Dict]:
        """Who a 🍿 or ▶️ hands the floor to, or None when nobody is seated. (⏯️ hands it to
        the message's own author, in the listener.)

        `reacted_to` is the seated participant who wrote the message, or None when that
        profile has since left the cast. The press still asks the scene to carry on, so
        it carries on from the last speaker, exactly as a press on the last speaker's own
        message does. It used to do nothing and leave the reaction on the message, and
        pulling it off to try again then withdrew a trigger nobody had queued.
        """
        profiles = session.profiles or []
        if not profiles:
            return None
        last_key = session.runtime.last_speaker_key
        if reacted_to is not None and (reacted_to['owner_id'], reacted_to['profile_name']) != last_key:
            # An earlier speaker's message: the floor goes to the seat after them.
            return profiles[(profiles.index(reacted_to) + 1) % len(profiles)]

        if session.config.session_mode == 'sequential':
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
    def release_skips(session: Optional[Session], message_ids: Set[int]) -> int:
        """Unskips every participant whose ❌ was on one of these deleted messages.

        The reaction went with its message, so nothing left in the channel shows the
        skip or can undo it. Returns how many were released.
        """
        released = 0
        for p in (session.profiles if session else []):
            anchor = p.get("skip_reaction")
            if anchor and anchor[0] in message_ids:
                p["is_skipped"] = False
                p.pop("skip_reaction", None)
                released += 1
        return released

    @staticmethod
    def note_reaction_queued(session: Session, key: Tuple[int, str]) -> None:
        """Record a 🍿, ▶️ or ⏯️ trigger as waiting in the queue, keyed `(message_id, emoji)`."""
        session.runtime.queued_reaction_triggers.add(key)

    @staticmethod
    def replace_queued_reaction(session: Session, key: Tuple[int, str]) -> List[Tuple[int, str]]:
        """Withdraw whatever press is waiting so this one waits alone; returns those on another message or emoji.

        One 🍿, ▶️ or ⏯️ waits per session, and the latest wins. Each picks its speaker when
        pressed, so a stack ran against a cast order that had moved on -- two ▶️ on one
        character's messages gave the same seat two turns running -- and each was a paid
        round. The caller takes the returned presses' reactions off; the same key needs
        no clearing, since it is pressed again.
        """
        waiting = list(session.runtime.queued_reaction_triggers or ())
        for k in waiting:
            SessionManager.cancel_queued_reaction(session, k)
        return [k for k in waiting if k != key]

    @staticmethod
    def cancel_queued_reaction(session: Session, key: Tuple[int, str]) -> bool:
        """Withdraw a waiting reaction trigger whose reaction was pulled back. True if one was.

        Only a trigger that is actually waiting can be withdrawn. Pulling back any 🍿 or
        ⏯️ used to record a cancellation whether or not anything was queued, and the next
        drain then swallowed the *next* press of that emoji on that message -- so retrying
        a reaction that had done nothing did nothing either, and the one after that worked.
        """
        queued = session.runtime.queued_reaction_triggers
        if not queued or key not in queued:
            return False
        queued.discard(key)
        session.cancelled_reaction_triggers.add(key)
        return True

    @staticmethod
    def withdraw_cancelled_triggers(session: Session, triggers: List[Any]) -> List[Any]:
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
        queued = session.runtime.queued_reaction_triggers
        cancelled = session.cancelled_reaction_triggers
        deleted, session.deleted_unlogged_messages = session.deleted_unlogged_messages, set()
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
        # Every drain passes here, so this is where /cancel's record of them is kept.
        session.runtime.in_hand.extend(surviving)
        return surviving

    @staticmethod
    def forget_queued_reactions(session: Session) -> None:
        """For a queue emptied without a round: nothing it held can be withdrawn any more."""
        session.runtime.queued_reaction_triggers = set()
        session.cancelled_reaction_triggers = set()
        session.deleted_unlogged_messages = set()

    @staticmethod
    def register_in_flight(session: Session, state_container: Dict) -> None:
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
        session.runtime.in_flight.append(state_container)

    @staticmethod
    def release_in_flight(session: Session, state_container: Dict) -> None:
        containers = session.runtime.in_flight
        if not containers:
            return
        # Identity, not equality: two participants in a round can hold containers that
        # compare equal while only one of them is finishing.
        session.runtime.in_flight = [c for c in containers if c is not state_container]

    @staticmethod
    def is_delivering(session: Session) -> bool:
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
        for c in session.runtime.in_flight:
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
            session.runtime.is_running = False
            session.runtime.is_regenerating = False
            session.runtime.is_purging = False
            session.runtime.is_whispering = False
            session.runtime.is_memorising = False
            # Not is_compacting: /compact runs in its own interaction, which this cannot
            # stop, and a round let in under it would read shifted positions.

            # Drain task queue completely
            q = session.runtime.task_queue
            if q:
                while not q.empty():
                    try:
                        q.get_nowait()
                        q.task_done()
                    except (asyncio.QueueEmpty, ValueError):
                        break
            self.forget_queued_reactions(session)

            # Cancel running session worker task
            worker_task = session.runtime.worker_task
            if worker_task and not worker_task.done():
                self._safe_cancel_task(worker_task)
                session.runtime.worker_task = None

            # Cancel any in-flight regeneration tasks
            for msg_id, r_task in list(session.runtime.regen_tasks.items()):
                if r_task and not r_task.done():
                    r_task.cancel()
            session.runtime.regen_tasks.clear()

        # Stop active child bot typing tasks in this channel
        for bot_id in list(self.cog.child_bots.keys()):
            await self.cog.child_bot_manager.stop_typing(bot_id, channel_id)

        # Purge pending image generation requests
        self.cog.media_service._purge_channel_image_requests(channel_id)
