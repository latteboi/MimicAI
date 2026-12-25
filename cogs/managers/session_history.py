"""A session's log as one reader sees it: the history projection.

Pure functions of a log (and, for the synopsis, of the session holding it): which turns
a participant's prompt shows, how a reply, a reaction, a whisper or a synopsis reads in
it, and what a regeneration saw. Nothing here writes the log or reaches the cog.
"""
import datetime
import re
from typing import Any, Callable, Dict, List, Optional, Set

from ..utils.constants import (
    defaultConfig, PATTERN_SPEAKER_CLOSE, REACTION_NAMES_SHOWN,
    REPLY_QUOTE_CHARS, REPLY_UNAVAILABLE, ROUND_EXEMPT_USER_CHARS, ROUND_EXEMPT_USER_TURNS,
)
from ..utils.helpers import (CUSTOM_EMOJI_PATTERN, TURN_TIME_FORMAT, _resolve_zoneinfo, always_reads_synopsis,
                             resolve_grounding_mode, resolve_url_mode, restamp_turn,
                             split_turn, turn_posted_at)
from .session_state import Session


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


def _wrap_private(content: str, tag: str) -> str:
    """A whisper or private reply with `tag` around its words, inside the speaker's own
    tags. Split at the first newline instead, `</Name>` stayed in the body and closed
    ahead of `</tag>`, so the model read (and could echo) crossed tags."""
    header, body, close = split_turn(content) or ("", content, "\n")
    return f"{header}<{tag}>\n{body.strip()}\n</{tag}>{close}"


#: A stored turn's identity, `<Name> [ID: x]`, as its header shows it to the model.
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
    `build_history_for_participant`. Typed turns take none."""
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
    turn from the log's start instead (`build_history_for_participant`), so a reply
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
            to = f"{name} #{tags[turn_id]}"
            return (f"<reply_context to='{to}'>{chr(10).join(files)}</reply_context>" if files
                    else f"<reply_context to='{to}'/>")
        speaker = f"{match.group(1)} [ID: {match.group(2)}]" if match else "Unknown"
        moment = turn_posted_at(target)
        quote = reply_quote(CUSTOM_EMOJI_PATTERN.sub(
            r":\1:", PATTERN_SPEAKER_CLOSE.sub("", content.partition("\n")[2])))
    else:
        speaker = reply.get("speaker") or "Unknown"
        try:
            moment = datetime.datetime.fromisoformat(reply["at"])
        except (KeyError, TypeError, ValueError):
            moment = None
        quote = reply.get("quote")
    to = f"{speaker} [{moment.astimezone(clock).strftime(TURN_TIME_FORMAT)}]" if moment and clock else speaker
    lines = [f for f in files if not quote or f not in quote] + ([quote] if quote else [])
    return f"<reply_context to='{to}'>{chr(10).join(lines)}</reply_context>"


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


def pending_whispers_for_participant(log_list: List[Dict], bot_pid: str) -> List[Dict]:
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


def timestamps_shown(session: Optional[Session]) -> bool:
    """Whether readers in `session` see times (Scene → Timestamps). No session -- Global
    Chat, a child bot's standalone answer -- always does."""
    return session is None or bool(session.config.timestamps)


def reader_clock(session: Optional[Session], timezone: Optional[str]):
    """The clock a reader in `session` sees turns on, or None when the session hides time:
    `restamp_turn` then takes the time out of each header, and `render_reply` out of a quote."""
    return _resolve_zoneinfo(timezone)[0] if timestamps_shown(session) else None


def compaction_enabled(session: Optional[Session]) -> bool:
    """Whether this session's rolling synopsis is on.

    Absent means off. Sessions created since new ones started with it on are written
    with an explicit True (`NEW_SESSION_COMPACTION`); every older one stored either an
    explicit False or nothing at all, and both keep the setting they had. Defaulting
    this to True would switch the synopsis on for all of them at once.
    """
    return bool(session and session.config.compaction.get("enabled", False))

def get_latest_synopsis(session: Optional[Session],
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
    if not compaction_enabled(session):
        return None
    for turn in reversed(session.unified_log or []):
        if turn.get("type") == "synopsis" and not _written_after(turn, at):
            return (turn.get("content") or "").strip() or None
    return None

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

def select_history_window(full_log: List[Dict], window: int, hide_folded: bool,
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
    `build_history_for_participant`. Not in the log's own index: every typed turn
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

def bound_reserved_tail(full_log: List[Dict], reserved_tail: int) -> int:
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

def build_history_for_participant(full_log: List[Dict], bot_pid: str, p_settings: Dict[str, Any], num_participants: int = 1, reserved_tail: int = 0, *, hide_folded: bool, stepped: bool = True, timestamps: bool = True) -> List[Dict]:
    """This participant's view of the log: the last `stm_length` turns, with other
    participants' private exchanges hidden and its own rewritten into their XML tags.

    `reserved_tail` exempts that many trailing turns from the window -- the turns a
    round has just added, which the participant is being asked to respond to. STM
    governs how far back it remembers, not how much of the present it is allowed to
    see, so a busy round must not push the conversation out of its own prompt. How
    many messages that exempts is bounded by `bound_reserved_tail`.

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

    `timestamps` is `timestamps_shown(session)`; False shows every turn without its time.
    """
    stm_length = int(p_settings.get("stm_length", defaultConfig.CHATBOT_MEMORY_LENGTH))
    effective_stm = max(stm_length, num_participants) if stm_length > 0 else 0
    # stm_length 0 means "no memory", but the current round is still in front of it.
    window = effective_stm + bound_reserved_tail(full_log, reserved_tail)
    # The start moves in steps of half the STM, not a turn at a time. Providers cache on
    # a shared prefix, and a window that drops its oldest turn for every new one changes
    # the transcript's first message on every call, so none of it ever cached. Held
    # still, one prefix serves the next STM/2 turns; the price is up to STM/2 - 1 older
    # turns in each prompt, billed at the cached rate when they hit.
    step = max(1, effective_stm // 2) if stepped else 1
    log_slice = select_history_window(full_log, window, hide_folded, step, reader=bot_pid)
    # Every turn on this character's own clock, the one its <current_time> reads.
    clock = _resolve_zoneinfo(p_settings.get("timezone"))[0] if timestamps else None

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
        # A reply is logged as posted (`<a:name:id>`), but read as Server Context writes it,
        # `:name:`, as people's turns already are: shown the markup, a model copies its ID.
        content = CUSTOM_EMOJI_PATTERN.sub(r":\1:", restamp_turn(turn.get("content") or "",
                                                                 turn_posted_at(turn), clock))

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
