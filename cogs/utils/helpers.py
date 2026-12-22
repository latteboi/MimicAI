import os
import re
import zlib
import unicodedata
import hashlib
import hmac
import base64
import asyncio
import platform
import discord
import signal
import functools
import datetime
import time
from zoneinfo import ZoneInfo
from typing import Callable, Iterable, List, Dict, Tuple, Any, Optional, Union
from urllib.parse import urlsplit
import orjson as json
from .constants import (
    defaultConfig, GUIDE_PROFILE, ATTACHMENT_TAG, ATTACHMENT_TAG_DEFAULT, ATTACHMENT_TAG_KINDS,
    DOCUMENT_MIME_TYPES, TEXT_ATTACHMENT_EXTENSIONS,
    DISCORD_MAX_MESSAGE_LENGTH, API_ERROR_MAPPINGS, ERR_REASON_OPENROUTER_CREDITS,
    VOICE_SAMPLE_SLOTS, VOICE_SAMPLE_TYPES,
    PATTERN_SYSTEM_XML_OPEN, PATTERN_SYSTEM_XML_ORPHANS,
    PATTERN_REASONING_OPEN, PATTERN_REASONING_ORPHANS, PATTERN_SYSTEM_HEADER,
    PATTERN_TIMESTAMP_HEADER, PATTERN_METADATA, PATTERN_MESSAGE_LINK,
    PATTERN_SPEAKER_CLOSE, PATTERN_STRAY_WRAPPERS, PATTERN_BARE_TURN_TAG,
    PATTERN_WHITESPACE_CLEANUP, NO_FALLBACK, SYSTEM_MODEL_DEFAULTS,
    SYSTEM_MODEL_DEFAULTS_BY_PROVIDER, AUTO_MODEL_PREFIX, AUTO_SLOT_PAIRS, AUTO_TIER_KEYS,
    AUTO_ENDPOINTS_KEY, AUTO_TIER_TABS,
    SUBSCRIPTION_MODELS, SUBSCRIPTION_SETTINGS_KEY, SUBSCRIPTION_TEXT_MODELS,
    NEURO_AXES, NEURO_DEFAULT_STATE, NEURO_HALF_LIFE_HOURS, MOOD_AVATAR_THRESHOLD, MOOD_AVATAR_MARGIN,
    IMAGE_COMMAND_PREFIXES, IMAGE_MODEL_CAPS, IMAGE_MODEL_CAPS_DEFAULT, IMAGE_THINKING_LEVELS,
    OPENROUTER_IMAGE_CAPS_UNKNOWN, IMAGE_MIME_SUFFIXES, IMAGE_SUFFIX_MIMES,
    IMAGE_GROUNDING_TOOL_MODES, DEFAULT_TYPING_CURSOR,
    CRITIC_MODES, CRITIC_SCOPES, CRITIC_STRICTNESS_LEVELS, CRITIC_STRICTNESS_MIN_GRAM,
    DEFAULT_CRITIC_MODE, DEFAULT_CRITIC_SCOPE, DEFAULT_CRITIC_STRICTNESS,
    DEFAULT_CRITIC_LOOKBACK, DEFAULT_CRITIC_PERSISTENCE,
    CRITIC_LOOKBACK_MIN, CRITIC_LOOKBACK_MAX,
    CRITIC_PERSISTENCE_MIN, CRITIC_PERSISTENCE_MAX,
    THINKING_LEVELS, THINKING_SLOT_KEYS, THINKING_SLOT_DEFAULTS, SYSTEM_THINKING_SLOTS,
    SESSION_THINKING_SLOTS,
    THINKING_SLOT_MODELS,
    THINKING_LEVELS_TO_GOOGLE, THINKING_LEVELS_TO_GOOGLE_BINARY,
    MEDIA_RESOLUTION_VALUES, MEDIA_RESOLUTION_TO_OPENROUTER_DETAIL, MEDIA_RESOLUTION_TO_OPENROUTER_REQUEST,
    GROUNDING_MODE_LABELS, GROUNDING_TIMING_LABELS, OPENROUTER_RESEARCH_SEARCH,
    RESEARCH_SEARCH_ENGINES,
    DEFAULT_KICKSTART_CONTINUE, DEFAULT_KICKSTART_IDLE, DEFAULT_KICKSTART_UNANSWERED,
    DEFAULT_WHISPER_RECAP,
    SUPERSEDED_LTM_SUMMARIZATION_HASHES,
    GOOGLE_SERVICE_TIER_VALUES,
    UNREADABLE_MEDIA_DEFAULT, UNREADABLE_MEDIA_KEYS, UNREADABLE_MEDIA_LABELS,
    UNREADABLE_MEDIA_VALUES,
    GOOGLE_VOICE_PREFIX, PROSE_DIRECTED_TTS_MODELS, TTS_VOICE_LOOKUP,
    LIMIT_SERVER_EMOJIS, SERVER_TOPIC_MAX_CHARS,
)
from .constants import GIF_LINK_HOSTS
from ..managers.session_state import Session


#: Discord serves six default avatars at this path. A profile with no avatar of its
#: own gets one of them rather than the bot's face, so an unconfigured character still
#: reads as its own speaker in a channel full of them.
DEFAULT_AVATAR_COUNT = 6


def default_profile_avatar_url(name: str) -> str:
    """A stable default avatar for a profile that has none of its own.

    `crc32`, not `hash()`: str hashing is salted per interpreter, so the previous
    `hash(name) % 6` handed the same character a different face after every restart
    -- and every child bot and webhook in a channel restarted together, so a whole
    cast reshuffled at once.
    """
    index = zlib.crc32(str(name).encode("utf-8")) % DEFAULT_AVATAR_COUNT
    return f"https://cdn.discordapp.com/embed/avatars/{index}.png"


#: Words whose full stop ends no sentence. Read by Realistic Typing's units too.
ABBREVIATIONS = frozenset({
    'mr.', 'mrs.', 'ms.', 'dr.', 'prof.', 'rev.', 'hon.', 'st.', 'sr.', 'jr.', 'capt.', 'sgt.', 'col.', 'gen.',
    'etc.', 'vs.', 'i.e.', 'e.g.', 'cf.', 'et al.', 'viz.',
    'ave.', 'blvd.', 'rd.',
    'a.m.', 'p.m.', 'in.', 'ft.', 'yd.', 'mi.',
    'approx.', 'apt.', 'assn.', 'asst.', 'bldg.', 'co.', 'corp.', 'dept.', 'est.', 'inc.', 'ltd.', 'mfg.', 'vol.'
})


def _split_into_sentences_with_abbreviations(text: str) -> List[str]:
    abbreviations = ABBREVIATIONS

    potential_sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    if not potential_sentences:
        return []

    merged_sentences = []
    for s in potential_sentences:
        if not merged_sentences:
            merged_sentences.append(s)
            continue

        last_sentence = merged_sentences[-1]
        words = last_sentence.split()
        if words and words[-1].lower() in abbreviations:
            merged_sentences[-1] += " " + s
        else:
            merged_sentences.append(s)

    return merged_sentences

def _yield_message_chunks(content: str, max_length: int = DISCORD_MAX_MESSAGE_LENGTH):
    """Generator that splits strings precisely to fit Discord limits without breaking paragraphs/sentences."""
    remaining = content
    while remaining:
        if len(remaining) <= max_length:
            yield remaining
            break

        split_pos = -1
        para_break = remaining.rfind('\n\n', 0, max_length)
        if para_break != -1:
            split_pos = para_break + 2
        else:
            sent_break = remaining.rfind('. ', 0, max_length)
            if sent_break != -1:
                split_pos = sent_break + 2
            else:
                split_pos = max_length

        yield remaining[:split_pos]
        remaining = remaining[split_pos:]

# Try importing native Rust/C extension if compiled into the environment
try:
    import mimic_core  # type: ignore
    _HAS_NATIVE_CORE = True
except ImportError:
    _HAS_NATIVE_CORE = False

def _estimate_text_tokens(text: str) -> int:
    """High-throughput token estimation with native BPE fast-path."""
    if not text: return 0
    
    if _HAS_NATIVE_CORE and hasattr(mimic_core, "count_tokens"):
        return mimic_core.count_tokens(text)

    # Optimised heuristic based on cl100k / gemini average token byte lengths
    length = len(text)
    if length < 16:
        return max(1, len(text.split()))
    return int(length / 3.75) + 1

def _fast_repetition_scan(recent_turns: List[str], min_gram: int = 4, max_gram: int = 8) -> Tuple[bool, Optional[str]]:
    """Zero-allocation rolling n-gram and sentence overlap scanner.
    Quickly detects repetitive phrases and linguistic loops across conversation turns.
    """
    if len(recent_turns) < 2:
        return False, None

    if _HAS_NATIVE_CORE and hasattr(mimic_core, "scan_repetition"):
        return mimic_core.scan_repetition(recent_turns, min_gram, max_gram)

    def extract_ngrams(words: List[str], n: int) -> set:
        return set(" ".join(words[i:i+n]) for i in range(len(words) - n + 1))

    tokenised_turns = []
    for turn in recent_turns:
        clean = re.sub(r'[^\w\s]', '', turn.lower()).split()
        if clean:
            tokenised_turns.append(clean)

    if len(tokenised_turns) < 2:
        return False, None

    # 1. Check for consecutive identical opening structures
    if len(tokenised_turns) >= 3:
        openings = [" ".join(t[:5]) for t in tokenised_turns if len(t) >= 5]
        if len(openings) >= 3 and len(set(openings)) == 1:
            return True, f"Repetitive opening phrase detected: '{openings[0]}...'"

    # 2. Check rolling N-gram intersection across recent turns
    latest_words = tokenised_turns[-1]
    if len(latest_words) >= min_gram:
        latest_ngrams = extract_ngrams(latest_words, min_gram)
        for prev_words in tokenised_turns[:-1]:
            if len(prev_words) >= min_gram:
                prev_ngrams = extract_ngrams(prev_words, min_gram)
                overlap = latest_ngrams.intersection(prev_ngrams)
                if len(overlap) >= 3:
                    sample = next(iter(overlap))
                    return True, f"Severe repetition overlap on phrase: '{sample}'"

    return False, None


#: A reply stuck in a loop (`collapse_start`): its end is one unit of at most
#: COLLAPSE_MAX_PERIOD characters, back to back over COLLAPSE_MIN_CHARS characters and
#: COLLAPSE_MIN_COPIES times at least. Well clear of a scream or a chanted line written on
#: purpose: a loop caught later costs only the tokens it ran on.
COLLAPSE_MAX_PERIOD = 500
COLLAPSE_MIN_CHARS = 500
COLLAPSE_MIN_COPIES = 3
#: How much of a streaming reply's end `collapse_start` needs to see.
COLLAPSE_WINDOW = COLLAPSE_MAX_PERIOD * COLLAPSE_MIN_COPIES
_COLLAPSE_PROBE = 16


def collapse_start(text: str) -> Optional[int]:
    """Where to cut a reply whose end is stuck in a loop, or None when it is not.

    The cut keeps what came before the loop and its unit once; 0 when the loop is all
    there is. The unit is read from a line's start where it has one, else a word's: the
    loop's earliest start can take in the end of the text before it ("scoffs.\\n\\n" before
    a paragraph ending the same way), and a copy read from there loses its own last
    characters, a closing `*` among them.

    A unit's possible lengths are where the reply's last characters occurred before,
    nearest first, so prose, whose ending rarely recurs, costs one `rfind`: cheap enough
    for every streamed piece (`_generate_with_heartbeat`).
    """
    n = len(text)
    if n < COLLAPSE_MIN_CHARS:
        return None
    probe, hi = text[-_COLLAPSE_PROBE:], n - 1
    lo = max(0, n - _COLLAPSE_PROBE - COLLAPSE_MAX_PERIOD)
    while (at := text.rfind(probe, lo, hi)) != -1:
        p = n - _COLLAPSE_PROBE - at
        span = max(COLLAPSE_MIN_CHARS, COLLAPSE_MIN_COPIES * p)
        if span > n:
            return None  # every longer unit needs more text still
        if text[n - span + p:] == text[n - span:n - p]:
            start = n - span
            while start >= p and text[start - p:start] == text[start:start + p]:
                start -= p
            while start and text[start - 1] == text[start - 1 + p]:
                start -= 1
            if not text[:start].strip():
                return 0
            phases = range(start, start + p)
            begins = next((i for i in phases if text[i - 1] == "\n" and not text[i].isspace()),
                          next((i for i in phases if text[i - 1].isspace() and not text[i].isspace()),
                               start))
            return begins + p
        hi = at + _COLLAPSE_PROBE - 1
    return None


def _truncate_text_by_char(text: str, max_chars: int) -> str:
    if len(text) > max_chars:
        return text[:max_chars]
    return text

def _is_history_effectively_empty(history: list) -> bool:
    # A session is effectively empty if it contains NO model turns.
    # System notes and director prompts are injected as 'user' turns.
    # Real conversation requires a 'model' response. If none exist, no real conversation is left.
    for turn in history:
        if isinstance(turn, dict) and turn.get('role') == 'model':
            return False
    return True

#: How many of a character's own turns in a row are answered with "Continue" before the
#: note turns to "Idle", and how long the whole cycle is: one Continue, then two Idles,
#: repeating. See `kickstart_note`.
KICKSTART_FOLLOW_UP_CYCLE = 3


def kickstart_note(history: List[Dict[str, Any]],
                   global_prompts: Optional[Dict[str, str]] = None,
                   log: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
    """The pseudo-user turn to append when a history ends on the character's own turn.

    An adapter needs the last turn to be the user's, so a character speaking into
    silence -- a proactive round, a regenerate, a cast that has run past everyone --
    gets one written for it. Which one is what the character is told about that silence,
    and the wording of all three is the operator's (`/mod` -> Kickstart).

    Every follow-up used to be **Idle** ("no response from anyone, or no user is
    present"), which is a true sentence and a terrible note to receive twice: told it is
    alone, a character writes *about* being alone, and three turns later the room has
    become the subject. **Continue** ("continue the public conversation") is the same
    invitation without the premise. So the run alternates -- the first unanswered turn
    is a lull in a conversation that is still going, and the two after it are the
    silence it actually is -- and it cycles rather than latching, so a character left
    alone all evening is periodically asked to carry on rather than told forty times
    over that nobody is there.

    The run length is `len(parts)` on the trailing model entry: `build_history_for_participant`
    merges consecutive same-role turns and contributes exactly one part per turn, so it
    is how many times in a row this character has spoken with nobody -- no user, no
    other participant -- answering. A turn from anyone else ends the entry, and the
    history no longer ends on a model role at all.

    Returns None when the history does not end on a model turn, which is the caller's
    "append nothing".

    `log` is the unified_log the history was built from. A message sent while the reply
    after it was being written sits above that reply (`log_user_turn`), so the round it
    opens ends on the character's own turn -- and told nobody had spoken, the character
    talked to an empty room over a question still waiting. That round is **Unanswered**.

    A history ending on nothing but `<reactions>` after the character's own turn still
    earns a note, and the caller adds it to that entry: someone reacted, nobody spoke.
    Continue, since an Idle note would tell the character nobody is there.
    """
    reacted = len(history) > 1 and history[-1].get('role') == 'user' and all(
        isinstance(p, str) and p.startswith("<reactions>") for p in history[-1].get('parts') or ())
    if not history or history[-1 - reacted].get('role', 'user') != 'model':
        return None
    prompts = global_prompts or {}
    log = log or []
    last_user = next((i for i in range(len(log) - 1, -1, -1) if log[i].get("is_user") is True), None)
    if last_user is not None and 0 < sum(t.get("type") != "reaction" for t in log[last_user + 1:]) \
            <= log[last_user].get("sent_during", 0):
        return prompts.get("KICKSTART_UNANSWERED", DEFAULT_KICKSTART_UNANSWERED)
    parts = history[-1 - reacted].get('parts') or []
    text = "".join(p if isinstance(p, str) else p.get('text', '') if isinstance(p, dict) else ''
                   for p in parts)
    # A private reply nobody else saw leaves the public conversation exactly where it
    # was, however long the run: what it is owed is Continue, not a note about silence.
    if reacted or "<private_response>" in text or len(parts) % KICKSTART_FOLLOW_UP_CYCLE == 1:
        return prompts.get("KICKSTART_CONTINUE", DEFAULT_KICKSTART_CONTINUE)
    return prompts.get("KICKSTART_IDLE", DEFAULT_KICKSTART_IDLE)


def whisper_recap(pending: List[Dict[str, Any]], clock,
                  global_prompts: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The recap of whispers a character has not yet spoken since, on its own `clock`
    (None: the session hides time).

    `pending` is whisper turns, as `pending_whispers_for_participant` returns them.
    They used to be the stored text, on whatever clock it was stamped in, so a character
    in AEST read a whisper stamped in UTC a minute ago as ten hours old. None when there
    are none.
    """
    if not pending:
        return None
    template = (global_prompts or {}).get("WHISPER_RECAP", DEFAULT_WHISPER_RECAP)
    return template.format(whispers="\n---\n".join(
        restamp_turn(t.get("content") or "", turn_posted_at(t), clock) for t in pending))


def _sanitise_filename(name: str) -> str:
    """Removes any special characters or directory traversal dots/slashes."""
    return re.sub(r'[^a-zA-Z0-9_-]', '', name)

@functools.cache
def _statx_fn():
    """libc's `statx`, or None off Linux (and on a libc too old to have it)."""
    import ctypes
    try:
        fn = ctypes.CDLL(None).statx
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p]
    return fn

def birth_time(path: str) -> Optional[float]:
    """When `path` was created, in epoch seconds, or None where the filesystem does not say.

    Python exposes `st_birthtime` on macOS alone; Linux takes `statx`. Read a *directory's*:
    every write here is an atomic replace, so a file's own is reset by each save, where a
    directory's outlives all of them. A copy (`cp -r`, an extract) stamps the copy time.
    """
    import ctypes
    import struct
    try:
        born = getattr(os.stat(path), "st_birthtime", None)
        if born is not None:
            return born
        statx = _statx_fn()
        if statx is None:
            return None
        buf = ctypes.create_string_buffer(256)  # struct statx
        # AT_FDCWD, no flags, STATX_BTIME. A filesystem without birth times leaves the bit unset.
        if statx(-100, os.fsencode(path), 0, 0x800, buf) != 0 or not struct.unpack_from("=I", buf)[0] & 0x800:
            return None
        return float(struct.unpack_from("=q", buf, 80)[0])  # stx_btime.tv_sec
    except OSError:
        return None

def _pf(val): return float(val) if val and val.strip() else None
def _pi(val): return int(val) if val and val.strip() else None
def _ps(val): return val.strip() if val and val.strip() else None
def _pb(val): return val.strip().lower() == "on"

@functools.lru_cache(maxsize=1)
def _handle_key() -> bytes:
    """`_get_user_hash`'s key, HKDF'd from ENCRYPTION_KEY as the blob and signature keys are.
    Non-alphabet characters are skipped in the decode, so a key read before BotManager strips
    its quotes still gives the same bytes."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    key = defaultConfig.ENCRYPTION_KEY
    root = base64.urlsafe_b64decode(key if isinstance(key, bytes) else key.encode())
    return HKDF(hashes.SHA256(), 32, None, b"mimicai:user-handle:v1").derive(root)


def _get_user_hash(user_id: int) -> str:
    """How a person is shown to a model, and kept in bonds: `A` and 15 hex digits.

    Keyed by this instance. A Discord ID is public, so a bare hash of one named everybody
    to anyone holding a member list, every provider reading a prompt included, and was the
    same ID on every instance. A new ENCRYPTION_KEY gives everyone a new one.
    """
    return "A" + hmac.new(_handle_key(), str(user_id).encode(), hashlib.sha256).hexdigest()[:15].upper()


def _legacy_user_hash(user_id: int) -> str:
    """The unkeyed ID every person was shown by before v0.8.4.

    ponytail: read only to carry a bond across (`PersonaContent.bonds`) and to ping from a
    turn logged before; delete once v0.8.4 has run 30 days and a few months of bonds.
    """
    return "A" + hashlib.sha256(str(user_id).encode()).hexdigest()[:15].upper()

class Timeout:
    def __init__(self, seconds=2, error_message='Function call timed out'):
        self.seconds = seconds
        self.error_message = error_message
        self.is_windows = platform.system() == "Windows"

    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    def __enter__(self):
        if not self.is_windows:
            signal.signal(signal.SIGALRM, self.handle_timeout)
            signal.alarm(self.seconds)

    def __exit__(self, type, value, traceback):
        if not self.is_windows:
            signal.alarm(0)

@functools.lru_cache(maxsize=128)
def _compile_name_scrub_patterns(escaped_names: Tuple[str, ...]) -> Tuple[re.Pattern, re.Pattern]:
    names_pattern_part = "|".join(escaped_names)
    pattern_name_prefix = re.compile(rf'(?:^|\n)(?:<\s*(?:{names_pattern_part})\s*>|{names_pattern_part})\s*:\s*', flags=re.IGNORECASE)
    pattern_name_xml = re.compile(rf'</?\s*(?:{names_pattern_part})\s*>', flags=re.IGNORECASE)
    return pattern_name_prefix, pattern_name_xml


@functools.lru_cache(maxsize=128)
def _closing_tag(tag: str) -> re.Pattern:
    return re.compile(rf"</{re.escape(tag)}>", re.IGNORECASE)


def strip_tag_blocks(text: str, opener: re.Pattern = PATTERN_SYSTEM_XML_OPEN) -> str:
    """Every block `opener` opens removed with its contents, up to the first `</tag>` after
    it -- what `re.sub(r'<(tag)...>.*?</\\1>', '', text)` did, in linear time.

    That regex scanned to the end for each opening tag with no close: 2.7 s on 100 KB of
    unclosed tags, on the loop. A tag with no close after one point has none after any
    later one, so here each tag searches to the end at most once. `tests/test_scrub_cost.py`.
    """
    out, start, pos, unclosed = [], 0, 0, set()
    while (m := opener.search(text, pos)):
        tag = m.group(1).lower()
        close = None if tag in unclosed else _closing_tag(tag).search(text, m.end())
        if close is None:
            unclosed.add(tag)
            pos = m.start() + 1  # as the regex resumed: an opening tag may sit inside this one
            continue
        out.append(text[start:m.start()])
        start = pos = close.end()
    out.append(text[start:])
    return "".join(out)


def strip_history_envelope(text: str) -> str:
    """A stored turn reduced to what the character actually wrote.

    `_format_history_entry` wraps every turn in `<Name> [ID: pid] [timestamp]:` ...
    `</Name>`, and some paths add a `(Thought Initiated: ... | Duration: 1.23s)` line.
    That envelope is load-bearing for the model -- it is how a participant knows who
    said what and when -- so it stays in `unified_log` and in the history handed to the
    generating model. It must not reach anything that measures the *character's* prose,
    because it is identical on every turn by construction.

    Built from the patterns `_scrub_response_text` already uses, and deliberately not
    from that function: this runs over a whole lookback window at once and must not take
    `Timeout`'s `signal.alarm` with it.

    XML markers are dropped without their contents. A `<private_response>` body is the
    character writing; the tag around it is not.
    """
    if not text:
        return ""
    cleaned = PATTERN_SYSTEM_XML_ORPHANS.sub('', text)
    cleaned = PATTERN_SYSTEM_HEADER.sub('', cleaned)
    cleaned = PATTERN_TIMESTAMP_HEADER.sub('', cleaned)
    cleaned = PATTERN_SPEAKER_CLOSE.sub('', cleaned)
    cleaned = PATTERN_METADATA.sub('', cleaned)
    return PATTERN_WHITESPACE_CLEANUP.sub('\n\n', cleaned).strip()


def _scrub_response_text(text: str, participant_names: Optional[List[str]] = None) -> str:
    """Hard-coded filter to remove any leaked script formatting or specific XML tags from the AI's response.

    A streamed reply is scrubbed a piece at a time, cut after lines ending a sentence
    (`typing_pacer._SETTLES`): a rule that removes text ending in sentence punctuation, or
    reads past a line end after it, scrubs the pieces differently from the reply. Add its
    text to `pieces` in tests/test_typing_pacer.py."""
    if not text or not text.strip():
        return ""

    raw_original = text.strip()

    try:
        with Timeout(seconds=2, error_message="Scrubbing timed out due to complex regex."):
            scrubbed_text = raw_original.replace("&#x20;", " ")

            scrubbed_text = strip_tag_blocks(scrubbed_text)
            scrubbed_text = PATTERN_SYSTEM_XML_ORPHANS.sub('', scrubbed_text)
            scrubbed_text = strip_tag_blocks(scrubbed_text, PATTERN_REASONING_OPEN)
            scrubbed_text = PATTERN_REASONING_ORPHANS.sub('', scrubbed_text)
            scrubbed_text = PATTERN_SYSTEM_HEADER.sub('', scrubbed_text)
            scrubbed_text = PATTERN_TIMESTAMP_HEADER.sub('', scrubbed_text)
            scrubbed_text = PATTERN_BARE_TURN_TAG.sub('', scrubbed_text)
            scrubbed_text = PATTERN_METADATA.sub('', scrubbed_text)
            scrubbed_text = PATTERN_STRAY_WRAPPERS.sub('', scrubbed_text)
            # The envelope's `</Name>`, whoever it names: the name scrub below knows only the
            # seated display names, and a renamed profile's old name or a user's reached the
            # channel. Outside code fences, where a lone `</div>` is code.
            parts = scrubbed_text.split("```")
            parts[::2] = [PATTERN_SPEAKER_CLOSE.sub('', part) for part in parts[::2]]
            scrubbed_text = "```".join(parts)

            if participant_names:
                escaped_names = tuple(re.escape(name.strip()) for name in participant_names if name and name.strip())
                if escaped_names:
                    pattern_name_prefix, pattern_name_xml = _compile_name_scrub_patterns(escaped_names)
                    scrubbed_text = pattern_name_prefix.sub('', scrubbed_text).strip()
                    scrubbed_text = pattern_name_xml.sub('', scrubbed_text).strip()

            scrubbed_text = PATTERN_MESSAGE_LINK.sub('', scrubbed_text).strip()
            scrubbed_text = PATTERN_WHITESPACE_CLEANUP.sub('\n\n', scrubbed_text).strip()

            # Recovers prose a looser pattern ate, never what was nothing but system blocks
            # and turn envelope: that reply is empty. Handing back the raw text posted a
            # `<private_response>` written into a public round -- the whispered text, tags
            # and all -- or, with a header beside it, an empty header as the turn.
            if not scrubbed_text and raw_original:
                fallback_text = strip_history_envelope(strip_tag_blocks(raw_original))
                if fallback_text:
                    print("[SCRUBBER DIAGNOSTIC] Warning: Aggressive scrubbing deleted response text. Falling back to sanitized raw text.")
                return fallback_text

            return scrubbed_text
    except TimeoutError as e:
        # Fails closed, as a reply that scrubs to nothing. The raw text posted whatever the
        # scrub was there to take out: a 78 KB reply leaked a `<private_response>` whisper.
        print(f"Warning: {e}. Dropping the reply.")
        return ""


#: A line Discord draws as empty: whitespace, or the zero-width characters a model pads with.
_BLANK_LINE = re.compile(r"[\s​-‍⁠﻿]*")
#: A heading (never `-# ` subtext), a quote or a list item, whose gaps are layout. A list
#: marker needs a space after it, so an `*action*` is not one.
_MARKDOWN_LINE = re.compile(r"\s*(?:#{1,3}\s|>|[-*+]\s|\d+[.)]\s)")


def tighten_line_spacing(text: str, config: Dict[str, Any]) -> str:
    """The reply with its blank lines removed, bar the gaps the profile keeps.

    Line Spacing (Misc tab), for the weaker models that pad a tight format with blank
    lines however its prompt asks. Each gap between two lines is decided alone, and kept
    -- as exactly one blank line -- if any rule keeps it: the first and last gaps by
    their own `LINE_SPACING_GAP_MODES`, and, while Markdown is protected, any gap the
    model wrote beside a heading, quote, list or code block. A fenced code block is one
    line here, never touched inside.

    `config` is the author's (`author_config`): the setting shapes the format a prompt
    asks for, so a borrow follows the prompt it speaks with.
    """
    if not text or not config.get("line_spacing_enabled"):
        return text

    units = []  # [text, blank line written above it, Markdown]
    fence = None
    blank = False
    for line in text.split("\n"):
        if fence is not None:
            fence[0] += "\n" + line
            if line.lstrip().startswith("```"):
                fence = None
            continue
        if _BLANK_LINE.fullmatch(line):
            blank = True
            continue
        opens = line.lstrip().startswith("```") and line.count("```") % 2 == 1
        units.append([line, blank, opens or bool(_MARKDOWN_LINE.match(line))])
        blank = False
        if opens:
            fence = units[-1]

    def wants(key, written):
        mode = config.get(key)
        return mode == "always" or (mode == "keep" and written)

    protect = config.get("line_spacing_markdown") != "merge"
    last = len(units) - 1
    out = []
    for i, (line, written, markdown) in enumerate(units):
        keep = i > 0 and ((i == 1 and wants("line_spacing_opening", written))
                          or (i == last and wants("line_spacing_closing", written))
                          or (protect and written and (markdown or units[i - 1][2])))
        out.append("\n" + line if keep else line)
    return "\n".join(out)

TIMEZONE_ALIASES: Dict[str, str] = {
    "AEST": "Australia/Sydney",
    "AEDT": "Australia/Sydney",
    "ACST": "Australia/Adelaide",
    "ACDT": "Australia/Adelaide",
    "AWST": "Australia/Perth",
    "PST": "America/Los_Angeles",
    "PDT": "America/Los_Angeles",
    "MST": "America/Denver",
    "MDT": "America/Denver",
    "CST": "America/Chicago",
    "CDT": "America/Chicago",
    "EST": "America/New_York",
    "EDT": "America/New_York",
    "AKST": "America/Anchorage",
    "HST": "Pacific/Honolulu",
    "JST": "Asia/Tokyo",
    "KST": "Asia/Seoul",
    "CST_CHINA": "Asia/Shanghai",
    "SGT": "Asia/Singapore",
    "HKT": "Asia/Hong_Kong",
    "IST": "Asia/Kolkata",
    "PKT": "Asia/Karachi",
    "BST": "Europe/London",
    "GMT": "Europe/London",
    "CET": "Europe/Berlin",
    "CEST": "Europe/Berlin",
    "EET": "Europe/Athens",
    "EEST": "Europe/Athens",
    "MSK": "Europe/Moscow",
    "NZST": "Pacific/Auckland",
    "NZDT": "Pacific/Auckland"
}

def _resolve_zoneinfo(tz_str: Optional[str]) -> Tuple[ZoneInfo, str]:
    """Resolves arbitrary timezone input or acronym into a valid IANA ZoneInfo instance."""
    if not tz_str or not tz_str.strip():
        return ZoneInfo("UTC"), "UTC"
    
    clean_tz = tz_str.strip()
    upper_tz = clean_tz.upper()

    if upper_tz in TIMEZONE_ALIASES:
        canonical = TIMEZONE_ALIASES[upper_tz]
        return ZoneInfo(canonical), canonical

    try:
        return ZoneInfo(clean_tz), clean_tz
    except Exception:
        # Check case-insensitive match against aliases
        for alias, canonical in TIMEZONE_ALIASES.items():
            if clean_tz.lower() == alias.lower() or clean_tz.lower() == canonical.lower():
                return ZoneInfo(canonical), canonical
        return ZoneInfo("UTC"), "UTC"

#: How a time is written in a turn's header and in `<current_time>` alike.
#: Seconds, not finer: enough to tell two messages in one minute apart, and every extra
#: digit is paid for again in every header of every prompt.
TURN_TIME_FORMAT = "%a, %d %b %Y, %I:%M:%S %p %Z"


def _format_history_entry(display_name: str, timestamp: Union[datetime.datetime, str], content: str, timezone_str: str = "UTC", *, entity_id: str) -> str:
    """One turn's stored form: the identity header the model reads, plus the content.

    `entity_id` is required and keyword-only. It used to default to "00000000", which
    is not a marker of anything -- it is a plausible-looking id that reads as real.
    Editing a Discord message had quietly been taking it, rewriting the user's turn with
    it in place of their stable hash, invisibly because the output still looked
    well-formed. A missing id is now a TypeError at the call site.
    """
    # The name is the tag: a `>` in it ("Sam >:)") closed the tag early, and every reader
    # of the header -- restamp, split_turn, Timestamps off -- passed the turn over.
    display_name = display_name.replace(">", "›")
    # Convert string timestamp to datetime object if necessary
    if isinstance(timestamp, str):
        try:
            timestamp = datetime.datetime.fromisoformat(timestamp)
        except ValueError:
            timestamp = datetime.datetime.now(datetime.timezone.utc)

    try:
        target_tz, _ = _resolve_zoneinfo(timezone_str)
        local_time = timestamp.astimezone(target_tz)
        time_str = f"[{local_time.strftime(TURN_TIME_FORMAT)}]"
    except Exception:
        time_str = timestamp.strftime(f"[{TURN_TIME_FORMAT.replace('%Z', 'UTC')}]")

    return f"<{display_name}> [ID: {entity_id}] {time_str}:\n{content}\n</{display_name}>\n\n"


#: The three parts `_format_history_entry` writes: header, what was said, closing tag.
#: The time is optional: `restamp_turn` takes it out of a session that hides it.
_TURN_PARTS = re.compile(r'(<([^>\r\n]+)> \[ID: [^\]\r\n]+\](?: \[[^\]\r\n]+\])?:\n)(.*)(\n</\2>\n*)', re.DOTALL)


def split_turn(content: str) -> Optional[Tuple[str, str, str]]:
    """(header, body, closer) of a stored turn, or None for one in no shape this wrote.

    Rewriting only the body keeps the name, id and moment exactly as first stamped,
    which re-running `_format_history_entry` could only do by re-resolving all three.
    """
    match = _TURN_PARTS.fullmatch(content or "")
    return (match.group(1), match.group(3), match.group(4)) if match else None


#: A stored turn's opening header, capturing its time: `<Name> [ID: x] [time]:`.
_TURN_HEADER_TIME = re.compile(r'<[^>\r\n]+> \[ID: [^\]\r\n]+\] \[([^\]\r\n]+)\]:')


def restamp_turn(content: str, moment: Optional[datetime.datetime], tz) -> str:
    """`content` with its header's time shown on `tz`'s clock.

    A turn is stamped once, in its speaker's zone, when it is stored -- so a transcript
    mixes clocks, and a character in AEST read a UTC speaker as ten hours out. Every
    reader restamps to its own clock. `moment` is `turn_posted_at`; with none, or a
    header that is not the stored shape, the content is returned as it was.

    `tz` None is a reader with no clock (`timestamps_shown`): the time comes out, brackets
    and all, so the header reads `<Name> [ID: x]:`.
    """
    match = _TURN_HEADER_TIME.match(content)
    if not match:
        return content
    if tz is None:
        return f"{content[:match.start(1) - 2]}{content[match.end(1) + 1:]}"
    if moment is None:
        return content
    stamp = moment.astimezone(tz).strftime(TURN_TIME_FORMAT)
    if match.group(1) == stamp:
        return content
    return f"{content[:match.start(1)]}{stamp}{content[match.end(1):]}"


def turn_posted_at(turn: Dict[str, Any]) -> Optional[datetime.datetime]:
    """When a turn happened, in UTC, or None when nothing in it says.

    The single answer to that question: the log's order, the session viewer and a
    regeneration all have to agree on it. A turn records a `timestamp` only when
    something other than a Discord message decided its moment -- a system note, a
    whisper, the synopsis. A delivered turn carries the ids of the messages it posted
    instead, and a Discord id encodes the moment its message went up, which is exactly
    the order the channel shows. The first id, not the last: a reply split across
    several messages happened when it started arriving.
    """
    stamp = turn.get("timestamp")
    if stamp:
        try:
            moment = datetime.datetime.fromisoformat(str(stamp))
            # A naive stamp is UTC: compared with an aware one it would raise.
            return moment if moment.tzinfo else moment.replace(tzinfo=datetime.timezone.utc)
        except (TypeError, ValueError):
            pass
    ids = turn.get("message_ids")
    if ids:
        try:
            return discord.utils.snowflake_time(int(ids[0]))
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    return None


def _add_inline_citations(text: str, grounding_metadata) -> str:
    if not grounding_metadata: return text
    supports = getattr(grounding_metadata, 'grounding_supports', None)
    chunks = getattr(grounding_metadata, 'grounding_chunks', None)
    if not supports or not chunks: return text

    # Sort descending to avoid shifting indices when inserting text
    sorted_supports = sorted(supports, key=lambda s: getattr(s.segment, 'end_index', 0), reverse=True)

    for support in sorted_supports:
        end_index = getattr(support.segment, 'end_index', None)
        indices = getattr(support, 'grounding_chunk_indices', [])
        if end_index is None or not indices: continue

        citation_links = []
        for i in indices:
            if i < len(chunks):
                citation_links.append(f"**[{i + 1}]**")

        if citation_links:
            citation_string = " " + ", ".join(citation_links)
            text = text[:end_index] + citation_string + text[end_index:]
    return text

def _format_citation_subtext(grounding_sources: List[Dict]) -> List[str]:
    if not grounding_sources: return []
    source_links = []

    # Deduplicate by URI to prevent redundant footnotes
    seen_uris = set()
    deduped_sources = []
    for s in grounding_sources:
        uri = s.get('uri')
        if uri and uri not in seen_uris:
            seen_uris.add(uri)
            deduped_sources.append(s)

    for i, source in enumerate(deduped_sources):
        domain = source.get('title')
        if not domain or domain == 'URL Context' or domain == 'User Provided Link':
            try:
                from urllib.parse import urlparse
                domain = urlparse(source['uri']).netloc
                if domain.startswith('www.'): domain = domain[4:]
            except Exception:
                domain = "source"
        domain = re.sub(r'\[|\]', '', domain)
        domain = re.sub(r'\s+', ' ', domain).strip()
        source_links.append(f"**[{i+1}]** [{domain}](<{source['uri']}>)")

    links_per_line = 5
    chunked_links = [source_links[i:i + links_per_line] for i in range(0, len(source_links), links_per_line)]

    messages = []
    for i, chunk in enumerate(chunked_links):
        if i == 0:
            messages.append(f"> -# Sources:  {'  '.join(chunk)}")
        else:
            messages.append(f"> -# {'  '.join(chunk)}")

    return messages

# Only the first line _format_citation_subtext emits carries the "Sources:" label;
# every line after it opens straight on a numbered link. Anchored, so the numbered
# form cannot match a model's own text further into a message.
_CITATION_SUBTEXT_RE = re.compile(r'^>\s*-#\s+(?:Sources:|\*\*\[\d+\]\*\*)')

def is_citation_subtext(content: str) -> bool:
    """True for any message _format_citation_subtext produced.

    Regeneration keeps a turn's source lines and deletes its other follow-ups. It
    used to decide with `"Sources:" in content`, which is false for every
    continuation line, so a turn citing more than five sources lost all but the
    first line of them each time it was regenerated.
    """
    return bool(content) and bool(_CITATION_SUBTEXT_RE.match(content))

#: A link URL Context opens: a scheme or a bare `www.`. Also what decides that a message
#: counts against ROUND_URL_MESSAGES_MAX, so the two cannot disagree.
URL_FETCH_PATTERN = re.compile(r'https?://[^\s<>"]+|www\.[^\s<>"]+')


def is_gif_link(url: str) -> bool:
    """Whether `url` is on a GIF picker's site (GIF_LINK_HOSTS), subdomains included."""
    host = (urlsplit(url if "://" in url else f"http://{url}").hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in GIF_LINK_HOSTS)


def links_to_read(text: Optional[str]) -> List[str]:
    """The links in `text` URL Context opens: all but a GIF picker's.

    A GIF's picture comes from Discord's own preview (`triggers.gif_files`), and its page
    holds nothing to read -- Klipy's answers anything but a browser with a 403, which
    reached the channel as a URL Fetching Failed warning for every GIF sent.
    """
    return [url for url in URL_FETCH_PATTERN.findall(text or "") if not is_gif_link(url)]
#: A bare link: anchored on its scheme, and stopped at whitespace, a quote or an angle
#: bracket, since error text quotes the URL it failed on as 'https://...'.
_BARE_LINK = re.compile(r"https?://[^\s<>'\"]+")
#: A link already wrapped for Discord, which a length cut must not split.
_WRAPPED_LINK = re.compile(r"<https?://[^\s<>]*>")
_LINK_OPENERS = {")": "(", "]": "[", "}": "{"}


def suppress_link_previews(text: str) -> str:
    """`text` with every bare link wrapped in `<...>`, so Discord previews none of them.

    For anything that puts error text in front of a user. An exception's message carries
    the URL it failed on, and posted bare it unfurled into an embed of that page -- or of
    whatever half of a link survived a length cut. Wrapped, the link stays clickable. A
    link already wrapped is left alone, so running this twice changes nothing.
    """
    def wrap(match: "re.Match[str]") -> str:
        link = match.group(0)
        if match.start() and text[match.start() - 1] == "<":
            return link
        end = len(link)
        # Sentence punctuation after a link is not part of it. A closing bracket is only
        # when the link opened one, as a Wikipedia title does.
        while end:
            last = link[end - 1]
            if last in ".,;:!?":
                end -= 1
            elif last in _LINK_OPENERS and link.count(last, 0, end) > link.count(_LINK_OPENERS[last], 0, end):
                end -= 1
            else:
                break
        return f"<{link[:end]}>{link[end:]}"
    return _BARE_LINK.sub(wrap, text)


def _cut_outside_links(text: str, limit: int) -> str:
    """`text` cut to `limit` characters and an ellipsis, stopping short of a wrapped link
    rather than cutting through it -- half a link is a broken one, and unwrapped."""
    if len(text) <= limit:
        return text
    cut = limit
    for match in _WRAPPED_LINK.finditer(text):
        if match.start() < cut < match.end():
            cut = match.start()
            break
    return text[:cut].rstrip() + "..."


def _host_refusal(metadata: dict) -> str:
    """OpenRouter's "Provider returned error", worded from what the host itself said.

    The host's sentence is in `metadata.raw`, as text or as its own JSON error. Without
    one, the bare "Provider Error" is all there is to say.
    """
    raw = metadata.get("raw")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            raw = parsed if isinstance(parsed, dict) else raw
        except ValueError:
            pass
    if isinstance(raw, dict):
        inner = raw.get("error")
        raw = raw.get("message") or (inner.get("message") if isinstance(inner, dict) else inner)
    reason = " ".join(raw.split()) if isinstance(raw, str) else ""
    if not reason:
        return "Provider Error"
    host = metadata.get("provider_name") or "The model's host"
    return _cut_outside_links(f"Provider Error: {host} refused the request. \"{reason}\"", 300)


def _format_api_error(error: Exception) -> str:
    """Analyses API exceptions to provide specific, user-friendly diagnostic strings.

    Whichever branch answers, the answer leaves through suppress_link_previews: several
    pass a provider's own message through, and those carry links.
    """
    return suppress_link_previews(_describe_api_error(error))


def _describe_api_error(error: Exception) -> str:
    # An exception that arrives already phrased for the user keeps its phrasing.
    formatted = getattr(error, "formatted_reason", None)
    if formatted:
        return formatted
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return "Generation Stalled (No data received for 20s)" if "Generation stalled or timed out" in str(error) else "Response Timed-out (Took longer than 2 minutes)"

    error_str = str(error)

    if "Ollama API Error" in error_str:
        return f"Ollama Error: {error_str.split(':', 1)[-1].strip()}"

    if "OpenRouter API Error" in error_str:
        # OpenRouter's own words ("You requested up to 16384 tokens, but can only afford
        # 9393") read as every turn costing the whole output cap, which is only the
        # ceiling it checks the balance against before running.
        if "OpenRouter API Error 402" in error_str:
            return ERR_REASON_OPENROUTER_CREDITS
        try:
            err_data = json.loads(error_str[error_str.find("{"):])
            err = err_data.get("error", {})
            msg = err.get("message", "")
            if err.get("code") == 429:
                # "Provider returned error" is all a host's own 429 says at the top level,
                # which read as a fault rather than as traffic that will clear.
                if msg == "Provider returned error":
                    host = (err.get("metadata") or {}).get("provider_name") or "The model's host"
                    return f"**OpenRouter Rate Limit:** {host} is turning requests away. Try again shortly."
                return f"**OpenRouter Rate Limit:** {msg}"
            # Collapsed to one line: a schema error arrives as a pretty-printed JSON
            # document inside `message`, which is a wall in the journal and a wall in
            # the channel. Cut wide, since the rest is a host's own sentence.
            msg = " ".join(msg.split())
            if msg == "Provider returned error":
                return _host_refusal(err.get("metadata") or {})
            return _cut_outside_links(f"OpenRouter: {msg}", 300)
        except Exception: pass

    error_str_clean = re.sub(r'https?://[^\s]+', '', error_str).lower()

    if "429" in error_str_clean or "resource_exhausted" in error_str_clean:
        return "**OpenRouter Rate Limit:** Add credits to your OpenRouter account for increased RPM & RPD." if "openrouter" in error_str.lower() or "sk-or" in error_str.lower() else "**Gemini Rate Limit:** Set up billing in Google AI Studio for increased RPM & RPD (Paid Tier 1+)."

    for keys, error_msg in API_ERROR_MAPPINGS.items():
        if any(k in error_str_clean for k in keys):
            return error_msg

    clean_err = suppress_link_previews(
        error_str.replace('"', "'").replace('{', '').replace('}', '').replace('\n', ' '))
    # Wrapped before the cut, so the cut can stop short of a link instead of splitting it.
    return _cut_outside_links(clean_err, 80)


def upload_too_large(error: BaseException) -> bool:
    """Whether Discord refused a send for what it attached: HTTP 413, error code 40005.

    The message itself was fine, so a sender posts it again without the file rather than
    lose both. No other refusal says anything about the attachment.
    """
    return isinstance(error, discord.HTTPException) and (error.status == 413 or error.code == 40005)


def attachment_mime(attachment: Any) -> str:
    """An attachment's type, lowercased and without its parameters.

    Takes a `discord.Attachment` or the dict a child bot's payload carries, because every
    caller here is reached from both and each used to unpack the two shapes by hand.
    Discord sends `text/plain; charset=utf-8`, so the parameters have to come off before
    anything compares the type.
    """
    raw = attachment.get("content_type") if isinstance(attachment, dict) else getattr(attachment, "content_type", None)
    return (raw or "").split(";", 1)[0].strip().lower()


def attachment_filename(attachment: Any) -> str:
    name = attachment.get("filename") if isinstance(attachment, dict) else getattr(attachment, "filename", None)
    return name or "attachment"


def is_media_attachment(attachment: Any) -> bool:
    """Whether this goes to a model as a media part rather than being read as text.

    The single test, because the intake, the child-bot payload builder and the reply
    scanner all ask it: a type one of them forwards and another drops is a file the
    character is told about and never shown.
    """
    mime = attachment_mime(attachment)
    return mime.startswith(("image/", "audio/", "video/")) or mime in DOCUMENT_MIME_TYPES


def is_text_attachment(attachment: Any) -> bool:
    """Whether this is read as text and folded into the turn that carried it."""
    mime = attachment_mime(attachment)
    if mime in DOCUMENT_MIME_TYPES:
        # A PDF is `application/`, never `text/`, but say so rather than rely on that:
        # it goes to the model whole, and reading it as text as well would send it twice.
        return False
    return mime.startswith("text/") or attachment_filename(attachment).lower().endswith(TEXT_ATTACHMENT_EXTENSIONS)


def attachment_tag(attachment: Any) -> str:
    """What a turn says to announce the file it carried: `[Attached Audio: note.ogg]`.

    The kind is read from the mime rather than assumed. Every attachment was announced as
    an Image, so a character sent a voice message was told it had been sent a picture --
    and on a model that could not hear it, that tag was the whole of what it got.

    A sticker's or an emoji's is empty: what its message says names it already (`triggers.said`).
    """
    if isinstance(attachment, dict) and attachment.get("label"):
        return ""
    kind = ATTACHMENT_TAG_KINDS.get(attachment_mime(attachment).split("/", 1)[0], ATTACHMENT_TAG_DEFAULT)
    return ATTACHMENT_TAG.format(kind=kind, filename=attachment_filename(attachment))


def voice_sample_mime_type(content_type: Optional[str], filename: Optional[str]) -> Optional[str]:
    """The audio type an uploaded voice sample is stored and sent as, or None if it is not audio.

    Discord's own label wins; an upload it did not label is judged by its suffix.
    """
    declared = (content_type or "").split(";", 1)[0].strip().lower()
    if declared.startswith("audio/"):
        return declared
    return VOICE_SAMPLE_TYPES.get(os.path.splitext(filename or "")[1].lower())


def describe_voice_samples(summary: Optional[Tuple[int, int, bool]]) -> Optional[str]:
    """A dashboard's line for `VoiceSampleManager.voice_sample_summary`, or None when no slot is filled."""
    filled, slot, selected_filled = summary or (0, 1, False)
    if not filled:
        return None
    return (f"Slot {slot}" + ("" if selected_filled else " (empty)")
            + f" \u00b7 {filled} of {VOICE_SAMPLE_SLOTS} saved")


#: A custom emoji as a message carries it, `<:name:id>` or `<a:name:id>`: name, then id.
CUSTOM_EMOJI_PATTERN = re.compile(r"<a?:(\w+):(\d+)>")
#: Discord markup a speech model would read out: custom emoji (the name is kept), links (a
#: masked link keeps its text), subtext markers, and the emphasis, strike and spoiler characters.
#: A mention, channel or timestamp: angle brackets Gemini 3.8 would take for a vocal tag.
_DISCORD_TOKEN = re.compile(r"<(?:@[!&]?|#|t:)\d+(?::\w)?>")
_MASKED_LINK = re.compile(r"\[([^\[\]\n]+)\]\(<?https?://[^\s)>]+>?\)")
_LINK = re.compile(r"<?https?://\S+>?")
_SUBTEXT = re.compile(r"^-#\s*", re.MULTILINE)
_MARKERS = re.compile(r"[*_~`|]+")
_SPACES = re.compile(r"[ \t]{2,}")

#: What a reply says about its own delivery, which a model that does not understand it reads
#: out as words: `[whispers]` as "whispers", `*sighs*` as "sighs".
_AUDIO_TAG = re.compile(r"\[[^\[\]\n]*\]")
_ITALIC = re.compile(r"(?<!\*)\*(?!\*)([^*\n]+)\*(?!\*)")

#: Word stem -> the Gemini 3.8 inline tag voicing it, from the tags Google recommends. A
#: stem stops short of any final "e" so one suffix list covers "chuckle", "chuckles" and
#: "chuckling". Sounds a stem could also mean something else ("pants") are left out: a
#: wrong sound is worse than the silence an unmatched action gets.
_VOCAL_TAGS = {
    "sigh": "sigh", "laugh": "laugh", "chuckl": "chuckle", "giggl": "giggle", "cackl": "cackle",
    "snicker": "snicker", "snort": "snort", "cough": "cough", "sneez": "sneeze", "yawn": "yawn",
    "gasp": "gasp", "groan": "groan", "growl": "growl", "grunt": "grunt", "moan": "moan",
    "whimper": "whimper", "sob": "sob", "cry": "cry", "cries": "cry", "cried": "cry",
    "scream": "scream", "shriek": "shriek", "shout": "shout", "hiss": "hiss", "tsk": "tsk",
    "whisper": "whispers", "breath": "breath", "exhal": "exhales", "paus": "short pause",
}
_VOCALISATION = re.compile(
    r"\b(" + "|".join(sorted(_VOCAL_TAGS, key=len, reverse=True))
    + r")(?:e|es|ed|ing|s|d|ter|bing|bed)?\b", re.IGNORECASE)
_THROAT = re.compile(r"\bclear\w*\s+(?:\w+\s+)?throat\b", re.IGNORECASE)


def _vocal_tag(action: str) -> str:
    """The inline tag for the first sound an action or audio tag names, "" if it names none."""
    if _THROAT.search(action):
        return "<throat-clearing>"
    match = _VOCALISATION.search(action)
    return f"<{_VOCAL_TAGS[match.group(1).lower()]}>" if match else ""


def _is_action(text: str, match: "re.Match") -> bool:
    """Whether an italic span is a roleplay action standing as a sentence of its own, rather
    than a stressed word: it starts a line or follows the end of a sentence (or another
    action), and it ends the line or a new sentence follows it. "*sighs* Fine." is an action;
    "I *never* said that" and "*Never* again" are not."""
    before = text[text.rfind("\n", 0, match.start()) + 1:match.start()].rstrip().rstrip("\"'”’)")
    if before and before[-1] not in ".!?…*":
        return False
    end = text.find("\n", match.end())
    after = text[match.end():end if end != -1 else len(text)]
    following = after.lstrip()
    return not following or (after[0].isspace() and not following[0].islower())


def speaks_verbatim(model_id: str) -> bool:
    """Whether a Google speech model reads its text word for word -- Gemini 3.8 on -- and so
    takes direction as a style line, and any Google voice id. See PROSE_DIRECTED_TTS_MODELS."""
    return model_id.removeprefix("GOOGLE/").removeprefix("models/") not in PROSE_DIRECTED_TTS_MODELS


def stored_google_voice(voice_id: str) -> str:
    """`speech_voice` for a voice Google names by id: one of the thirty in its own spelling,
    which every Gemini speech model speaks, and any other as GOOGLE_VOICE_PREFIX + id."""
    return TTS_VOICE_LOOKUP.get(voice_id.lower()) or GOOGLE_VOICE_PREFIX + voice_id


def speakable_text(text: str, keep_tags: bool = False, vocal_tags: bool = False) -> str:
    """The reply as a speech model should hear it: the words, without Discord's markup, a
    roleplay action, or -- unless `keep_tags` -- an audio tag. With `vocal_tags`, an action or
    audio tag that is a sound becomes Gemini 3.8's inline tag for it: "*sighs*" is `<sigh>`."""
    replace = _vocal_tag if vocal_tags else (lambda _action: "")
    text = CUSTOM_EMOJI_PATTERN.sub(r"\1", text or "")
    text = _DISCORD_TOKEN.sub("", text)
    text = _MASKED_LINK.sub(r"\1", text)
    text = _LINK.sub("", text)
    source = _SUBTEXT.sub("", text)
    text = _ITALIC.sub(lambda m: replace(m.group(1)) if _is_action(source, m) else m.group(0), source)
    if not keep_tags:
        text = _AUDIO_TAG.sub(lambda m: replace(m.group(0)[1:-1]), text)
    text = _MARKERS.sub("", text)
    return _SPACES.sub(" ", text).strip()


#: A spoiler, `||like this||`.
_SPOILER = re.compile(r"\|\|.+?\|\|", re.DOTALL)


def _filename_slug(text: str, limit: int) -> str:
    """`text` as ASCII words joined by hyphens, cut at a word boundary to `limit` characters."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().replace("'", "")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")
    return slug if len(slug) <= limit else slug[:limit + 1].rsplit("-", 1)[0][:limit]


def sent_file_name(speaker: str, text: str, suffix: str, fallback: str) -> str:
    """What a file a character sends is called: who sent it and how it starts,
    `Mira_hello-there-traveller.wav`.

    Discord titles an audio player with it, and a reply to the message hands it to the model
    as `[Attached Audio: ...]` -- all a model that cannot hear the clip gets of it. A spoiler
    in the text spoils the file too, and stays out of its name: speech reads one out in clear.
    ASCII only, since non-ASCII names are not known to survive Discord.
    """
    text = text or ""
    words = _filename_slug(speakable_text(_SPOILER.sub(" ", text)).lower(), 40)
    name = "_".join(part for part in (_filename_slug(speaker or "", 24), words) if part) or fallback
    return ("SPOILER_" if _SPOILER.search(text) else "") + name + suffix


#: model id -> `image_model_caps` for OpenRouter's image models, installed whole by the image
#: catalogue each time it loads or syncs. A registry rather than a catalogue lookup because
#: the pickers, the request path and /profile manage all ask `image_model_caps`, and a utils
#: function reaching into a service for it would be the wrong direction. Bounded by the image
#: models OpenRouter lists.
_OPENROUTER_IMAGE_CAPS: Dict[str, dict] = {}


def install_openrouter_image_caps(caps: Dict[str, dict]) -> None:
    """Replaces the OpenRouter image caps in one assignment, so no reader sees half a table."""
    global _OPENROUTER_IMAGE_CAPS
    _OPENROUTER_IMAGE_CAPS = dict(caps)


def openrouter_image_ratios() -> Tuple[str, ...]:
    """Every aspect ratio some listed OpenRouter image model takes, in first-seen order."""
    seen: Dict[str, None] = {}
    for caps in _OPENROUTER_IMAGE_CAPS.values():
        for ratio in caps["ratios"]:
            seen.setdefault(ratio, None)
    return tuple(seen)


def image_model_caps(raw_name: Optional[str]) -> dict:
    """What image options `raw_name` will honour: ratios, sizes, quality, thinkingLevel.

    Shared by the picker, which uses it to decide what to offer, and by
    MediaService.resolve_image_output_params, which uses it to decide what to send. If
    those two ever answered differently the dropdown would be offering settings the
    request path then silently dropped.

    An unrecognised Google id -- a model newer than this table, or a typo -- gets the
    conservative default rather than the full set. An OpenRouter id the image catalogue
    does not list gets nothing at all: see OPENROUTER_IMAGE_CAPS_UNKNOWN.
    """
    name = raw_name or ""
    # Case-sensitive, as every routing prefix is -- see APIService._instantiate_model.
    if name.startswith("OPENROUTER/"):
        return _OPENROUTER_IMAGE_CAPS.get(name[len("OPENROUTER/"):], OPENROUTER_IMAGE_CAPS_UNKNOWN)
    if name.upper().startswith("GOOGLE/"):
        name = name[7:]
    return IMAGE_MODEL_CAPS.get(name.lower(), IMAGE_MODEL_CAPS_DEFAULT)


def resolve_image_output_params(image_config, raw_name: Optional[str]) -> dict:
    """The aspect ratio, resolution and thinking level `raw_name` will actually take.

    Resolved per model rather than once per request, because the image models do
    not carry the same options: the two 3.1 models take the extreme banner ratios, 2.5
    Flash has one fixed resolution and rejects imageSize outright, and only the 3.x
    models take a thinkingLevel. A fallback onto a different model therefore needs its
    own answer, which is why the image paths resolve inside the attempt rather than
    beside it.

    An option the chosen model does not carry is dropped rather than sent and 400'd.
    That is deliberate: a profile set to 2K on 3.1 Flash keeps its stored preference
    when its owner switches to 2.5 Flash for an afternoon, instead of having it
    silently rewritten to something the previous model would not honour.

    Lives here rather than on MediaService because /profile manage reports the resolved
    settings and a manager importing a service to do it would be the wrong direction.
    """
    caps = image_model_caps(raw_name)
    cfg = image_config or {}
    out = {}

    # Not a stored preference: it is what this model must be asked to return. Resolved
    # here anyway because it varies per model exactly as the other three do, and this
    # is already the one place that knows which model the request is going to.
    if caps["modalities"]:
        out["modalities"] = caps["modalities"]

    ratio = cfg.get("image_aspect_ratio") or ""
    if ratio in caps["ratios"]:
        out["aspect_ratio"] = ratio

    size = cfg.get("image_size") or ""
    if size in caps["sizes"]:
        out["image_size"] = size

    level = (cfg.get("image_thinking_level") or "").upper()
    if caps["thinking"] and level in caps.get("thinking_levels", IMAGE_THINKING_LEVELS):
        out["thinking_level"] = level

    quality = (cfg.get("image_quality") or "").lower()
    if quality in caps["quality"]:
        out["quality"] = quality

    background = cfg.get("image_background") or ""
    if background in caps.get("background", ()):
        out["background"] = background

    # OpenRouter's Gemini models: which endpoint to post to, and the effort for an unset one.
    if caps.get("chat"):
        out["chat"] = True
        if caps.get("thinking_default"):
            out["thinking_default"] = caps["thinking_default"]

    # OpenRouter's own-search models. Off is sent as well as on: see IMAGE_NATIVE_SEARCH.
    if caps.get("search"):
        host, option, native, off = caps["search"]
        wanted = cfg.get("image_grounding_mode") in IMAGE_GROUNDING_TOOL_MODES
        out["provider_options"] = {host: {option: native if wanted else off}}

    # Not preferences either, like `modalities`: how this model is asked to encode, and how
    # many references it takes. PNG where the model offers a choice, because the 2K cap and
    # Discord's preview were both reasoned about in PNG; a model with no choice sends its own.
    if "png" in caps["formats"]:
        out["output_format"] = "png"
    if caps["max_refs"]:
        out["max_refs"] = caps["max_refs"]

    # Sampling. Carried through the same per-model filter as everything else even
    # though no image model rejects these outright, so that one call -- and one
    # stored profile -- decides the whole request. Absent stays absent: an image
    # model with no temperature on the wire uses its own, which for the Gemini 3
    # family is the value Google asks you not to move. OpenRouter's Image API takes
    # none of the three, so its models skip this outright.
    if caps["sampling"]:
        for stored, wire in (("image_temperature", "temperature"),
                             ("image_top_p", "top_p"),
                             ("image_top_k", "top_k")):
            value = cfg.get(stored)
            if value is None or value == "":
                continue
            try:
                out[wire] = int(value) if wire == "top_k" else float(value)
            except (TypeError, ValueError):
                continue

    return out


def image_command_prefix(content: Optional[str]) -> Optional[str]:
    """Which IMAGE_COMMAND_PREFIXES prefix `content` opens with, or None for neither."""
    lowered = (content or "").lower()
    return next((p for p in IMAGE_COMMAND_PREFIXES if lowered.startswith(p)), None)


def image_command_prompt(content: Optional[str]) -> Optional[str]:
    """What an image command asks to be drawn, or None when there is nothing to draw.

    Nothing to draw is None rather than "": a bare `!image` is a slip, not a request,
    and an empty prompt is refused by OpenRouter's Image API as a schema error and then
    sent to the fallback model unchanged, so it costs two calls to answer nobody. Every
    entry point asks this one question, so none of them can be the one that forgets.

    A session round may still fold an attached text file in afterwards
    (`_extend_image_prompt`), which is why it asks again after that rather than here.
    """
    prefix = image_command_prefix(content)
    if prefix is None:
        return None
    return (content or "")[len(prefix):].strip() or None


def image_suffix_for_mime(mime_type: Optional[str]) -> str:
    """The suffix a generated image is saved under. PNG when the type is missing or unknown,
    which is what every generated image was before a provider could answer in another."""
    return IMAGE_MIME_SUFFIXES.get(str(mime_type or "").split(";", 1)[0].strip().lower(), ".png")


def reference_label(n: int, source: Optional[str]) -> str:
    """How reference image `n` is named to an image model. `n` is its position among the
    images the adapter actually sends, so a dropped one leaves no number behind."""
    return f"Image {n} ({source})" if source else f"Image {n}"


def check_portrait_upload(image: Any) -> Tuple[Optional[str], Optional[str]]:
    """(mime type, None) for an uploaded picture a profile may wear, or (None, the refusal).
    `/profile generate` and Appearance both ask this, so both refuse alike."""
    mime_type = ((image.content_type or "").split(";", 1)[0].strip().lower()
                 or IMAGE_SUFFIX_MIMES.get(os.path.splitext(image.filename)[1].lower()))
    if mime_type not in IMAGE_MIME_SUFFIXES:
        return None, "❌ **Not an Image:** Upload a PNG, JPEG or WebP picture."
    # The rating reads an avatar only up to this, and judges a larger one by the
    # text alone: over it, the picture would be the face of a profile nobody rated.
    limit = defaultConfig.CONTENT_CLASSIFY_MAX_IMAGE_BYTES
    if image.size > limit:
        return None, (f"❌ **Image Too Large:** That image is {image.size / (1024 * 1024):.1f} MB. "
                      f"It can be at most {limit // (1024 * 1024)} MB.")
    return mime_type, None


def generated_image_attachment(path: Optional[str], speaker: str = "", prompt: str = "") -> Tuple[str, str]:
    """(filename, mime type) for a generated image, read back off the suffix it was saved under,
    and named by `sent_file_name` after the first line of its prompt: grounding goes below it.

    The suffix is the one place the type survives from the response to the send: a path is
    all that moves between the image workers, the round and the child bots.
    """
    mime_type = IMAGE_SUFFIX_MIMES.get(os.path.splitext(path or "")[1].lower(), "image/png")
    return (sent_file_name(speaker, (prompt or "").split("\n", 1)[0], IMAGE_MIME_SUFFIXES[mime_type],
                           "generated_image"), mime_type)


def google_thinking_caps(model_name: Optional[str]) -> Dict[str, Any]:
    """What a Google model will actually honour on the thinking config.

    Three families, three answers, and this is the only place that decides which:

    * Gemini 3 takes `thinkingLevel`. 3 Pro collapses the six levels to two -- it
      publishes LOW and HIGH and nothing between -- so `levels` says which mapping the
      caller should use.
    * Gemini 4 takes `thinkingLevel` too, but publishes no MINIMAL, so Minimal and None
      read as LOW. So does 3.8 Flash, which returns an error for it, and 3.7 Flash,
      which Google routes to 3.8.
    * Gemini 2.5 takes `thinkingBudget`, except Flash Lite, which takes neither. 2.5
      Pro refuses a budget under 128 while still allowing -1 (dynamic), hence
      `budget_floor` rather than a plain clamp.
    * Image, TTS and embedding models take nothing. An image model does accept a
      thinking level, but as an *output* control resolved by
      `resolve_image_output_params` -- not from the text profile's keys, which is why
      it is `None` here.

    The name arrives bare or prefixed depending on the call site, so both are handled.
    An unrecognised model gets `None`: sending a field a model has never heard of is a
    400, and a custom id is likelier to be a new model than a typo.
    """
    lowered = (model_name or "").lower()
    for prefix in ("google/", "openrouter/", "ollama/"):
        if lowered.startswith(prefix):
            lowered = lowered[len(prefix):]
            break

    if any(suffix in lowered for suffix in ("-image", "-tts", "-embedding")):
        return {"mode": None, "levels": "full", "budget_floor": 0}
    if any(name in lowered for name in ("gemini-4", "gemini-3.8-flash", "gemini-3.7-flash")):
        return {"mode": "level", "levels": "no_minimal", "budget_floor": 0}
    if "gemini-3" in lowered:
        return {"mode": "level",
                "levels": "binary" if "pro" in lowered else "full",
                "budget_floor": 0}
    if "gemini-2.5" in lowered:
        if "lite" in lowered:
            return {"mode": None, "levels": "full", "budget_floor": 0}
        return {"mode": "budget", "levels": "full",
                "budget_floor": 128 if "pro" in lowered else 0}
    return {"mode": None, "levels": "full", "budget_floor": 0}


def resolve_thinking_params(config: Optional[Dict[str, Any]],
                            slot: str = "response",
                            role: str = "primary", cog=None, subscription: bool = False) -> Dict[str, Any]:
    """The thinking parameters one model of one slot of one profile runs at.

    Every generation path builds its `thinking_params` through here, which is what
    stops the slots drifting into separate opinions -- they already had. The response
    slot read the profile; the critic and the grounding summariser hardcoded the same
    literal at two call sites; the LTM summariser and the session-synopsis compactor
    passed `{}` and so inherited the adapters' own `"high"` default, paying for a full
    reasoning pass to compress a transcript.

    `role` is "primary" or "fallback", and they are genuinely different questions. The
    usual fallback is a cheap standby behind an expensive primary, so one shared effort
    either wasted the money the standby was chosen to save or under-thought a request
    the primary was configured for.

    **An unset fallback inherits the primary's resolved values**, not the slot default.
    That is what keeps a fallback a drop-in replacement for anyone who never opens the
    third dropdown: raise the response primary to Max and the standby follows, until
    the moment you say otherwise.

    Storage is sparse and must stay sparse: an absent key means "inherit", not "high".
    Writing defaults out at profile-creation time would freeze today's value onto every
    profile ever made, which is the trap `index.json["defaults"]` avoids.

    `thinking_summary_visible` is response-only by construction. A utility slot's
    thoughts reach no user -- the critic's verdict is parsed, the summariser's output is
    stored -- so asking for them buys billed tokens nobody reads.

    A SYSTEM_THINKING_SLOTS slot is read off its System Models settings, and a
    SESSION_THINKING_SLOTS slot off the session's own, under the response slot's keys. Given `cog`, a profile slot on MimicAI Auto takes what the bot
    owner set for its tier over the profile's own (`auto_thinking`): every call that
    sends a profile's slot passes it. `subscription` (a reply a MimicAI subscription pays for)
    takes the owner's Thinking for the subscription likewise (`subscription_thinking`).
    """
    config = config or {}
    if cog is not None:
        overlay = auto_thinking(cog, config, slot)
        if subscription:
            overlay = {**overlay, **subscription_thinking(cog)}
        if overlay:
            config = {**config, **overlay}
    if slot not in THINKING_SLOT_DEFAULTS:
        slot = "response"
    defaults = THINKING_SLOT_DEFAULTS[slot]
    # A slot with no entry here is one nothing can configure -- `utility` -- and
    # resolves to its default alone.
    roles = THINKING_SLOT_KEYS.get(slot) or (
        THINKING_SLOT_KEYS["response"]
        if slot in SYSTEM_THINKING_SLOTS or slot in SESSION_THINKING_SLOTS else {})

    def _read(keys) -> Dict[str, Any]:
        """The level and budget stored under one (level, budget) pair, or None each."""
        if not keys:
            return {"level": None, "budget": None}
        level_key, budget_key = keys
        level = str(config.get(level_key) or "").lower()
        if level not in THINKING_LEVELS:
            level = None
        raw = config.get(budget_key)
        try:
            budget = int(raw)
        except (TypeError, ValueError):
            budget = None
        if budget is not None and budget < -1:
            budget = None
        return {"level": level, "budget": budget}

    primary = _read(roles.get("primary"))
    level = primary["level"] or defaults["level"]
    budget = primary["budget"] if primary["budget"] is not None else defaults["budget"]

    if role == "fallback":
        # Resolved against the primary rather than the slot default, so "unset" reads
        # as "same as the model in front of me".
        secondary = _read(roles.get("fallback"))
        level = secondary["level"] or level
        budget = secondary["budget"] if secondary["budget"] is not None else budget

    summary = "off"
    if slot == "response":
        summary = "on" if str(config.get("thinking_summary_visible", "off")).lower() == "on" else "off"

    return {"thinking_level": level, "thinking_budget": budget,
            "thinking_summary_visible": summary}


def resolve_media_resolution(config: Optional[Dict[str, Any]]) -> str:
    """The stored `media_input_resolution`, or "" for "send nothing".

    Validated rather than trusted: the value reaches the wire as a protobuf enum name,
    and an imported profile or an older shard can carry anything at all.
    """
    value = str((config or {}).get("media_input_resolution") or "").upper()
    return value if value in MEDIA_RESOLUTION_VALUES else ""


def resolve_unreadable_media_mode(config: Optional[Dict[str, Any]]) -> str:
    """What this profile does with an attachment none of its models can read.

    Validated rather than trusted, like every other stored mode: an imported profile or
    a shard written before this setting existed can carry anything, and the answer
    decides whether a paid describe pass runs.
    """
    value = str((config or {}).get("unreadable_media_mode") or "").lower()
    return value if value in UNREADABLE_MEDIA_VALUES else UNREADABLE_MEDIA_DEFAULT


def clean_model_name(name: Optional[str]) -> str:
    """A model id as the UI shows it: without the routing prefix that picked its provider.

    One spelling of this, because three places show a model to a user -- the turn's
    trace, the warning under a reply, and the describe line -- and a model named one way
    in one of them and another way in the next reads as two different models.
    """
    return (name or "").replace("models/", "").replace("OPENROUTER/", "").replace("GOOGLE/", "")


def refuse_unreadable_modality(mime_type: str) -> None:
    """Raises the refusal a provider would have raised, for a file an adapter cannot send.

    OpenRouter has no content part for video and Ollama has none for anything but images,
    so for those there is no request to make and no gateway message to read: this has to
    be the refusal. The text carries the phrase `UNREADABLE_MEDIA_KEYS` matches, because
    that is what `unreadable_media_modality` reads to decide the media-free retry, and
    what `_format_api_error` turns into "Unsupported File Format" for the reader. A part
    dropped without one is a file the character is never told it missed -- it keeps the
    `[Attached ...]` tag and answers as though it had read the thing.
    """
    modality = mime_type.split("/", 1)[0]
    # 'image' for anything else, because the reply path knows only these three labels and
    # the recovery is identical for all of them -- `_retry_without_media` strips every
    # attachment whichever is named. Unreachable from the intake, which admits only
    # image, audio, video and the document types an adapter handles by name.
    key = UNREADABLE_MEDIA_KEYS.get(modality, UNREADABLE_MEDIA_KEYS['image'])[0]
    raise Exception(f"No endpoints found that support {key} for {mime_type}")


def unreadable_media_modality(error: Exception) -> Optional[str]:
    """'image', 'audio' or 'video' when `error` is a model refusing to read that, else None.

    Normalised the way `_describe_api_error` normalises before its own table lookup --
    lowercased, with URLs stripped -- because these are the same substrings read for the
    same provider messages, and a refusal the user is told is a vision problem has to be
    the one the retry recognises as droppable.
    """
    text = re.sub(r'https?://[^\s]+', '', str(error)).lower()
    for modality, keys in UNREADABLE_MEDIA_KEYS.items():
        if any(key in text for key in keys):
            return modality
    return None


def _is_media_part(part: Any) -> bool:
    """An attachment: a dict carrying a `mime_type` (the `{url, mime_type}` shape the round
    builds and the `{mime_type, data}` shape a legacy path still hands over) or an object
    with `inline_data`, which is what every adapter tests for when it converts them onto
    the wire."""
    if isinstance(part, dict):
        return "mime_type" in part
    return hasattr(part, "inline_data")


def part_mime_type(part: Any) -> str:
    """An attachment's MIME type, whichever of the shapes it is."""
    if isinstance(part, dict):
        return str(part.get("mime_type", ""))
    return str(getattr(getattr(part, "inline_data", None), "mime_type", ""))


def describable_media(part: Any) -> bool:
    """An attachment `always` hands to the describer: an image, audio or video file.

    Not a custom emoji, which is a few hundred bytes the round already spends nothing on:
    a call to describe one would cost more than every picture it stood beside. Not a
    document either -- a PDF or text file is read by a model that takes it, and the
    describer chain is chosen for pictures and speech.
    """
    return (_is_media_part(part) and not (isinstance(part, dict) and part.get("emoji"))
            and part_mime_type(part).split("/", 1)[0] in UNREADABLE_MEDIA_LABELS)


def split_media_parts(history: List[Dict[str, Any]], take: Optional[Callable[[Any], bool]] = None
                      ) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """`history` with every attachment taken out, and the attachments that were in it.

    `take` narrows that to the attachments it picks; the rest stay where they are.

    A copy: the caller's history belongs to a request that has already been made, and a
    retry that mutated it would leave the trace and any later attempt looking at
    something neither of them sent. Only the `parts` lists are rebuilt -- the parts
    themselves are shared, since a media part is read and never written.
    """
    def picked(part: Any) -> bool:
        return _is_media_part(part) and (take is None or take(part))

    stripped, removed = [], []
    for turn in history:
        parts = turn.get("parts") or []
        kept = [p for p in parts if not picked(p)]
        removed.extend(p for p in parts if picked(p))
        stripped.append({**turn, "parts": kept} if len(kept) != len(parts) else turn)
    return stripped, removed


def swap_media_parts(history: List[Dict[str, Any]], take: Callable[[Any], bool],
                     replacement: List[Any]) -> List[Dict[str, Any]]:
    """`history` with the attachments `take` picks replaced by `replacement`, a copy.

    The replacement stands where the first of them was and the rest simply go, so the
    description sits where the files did: after the text naming them, and ahead of
    anything that has to stay last in the turn (`<rewrite_request>`). Written there in
    every request of a round, the turn keeps one shape for the provider's prompt cache.
    """
    swapped, placed = [], False
    for turn in history:
        parts, out, changed = turn.get("parts") or [], [], False
        for part in parts:
            if _is_media_part(part) and take(part):
                changed = True
                if not placed:
                    out.extend(replacement)
                    placed = True
            else:
                out.append(part)
        swapped.append({**turn, "parts": out} if changed else turn)
    return swapped


def media_kinds(parts: List[Any]) -> str:
    """How a batch of attachments reads in a warning: "images", "images and audio"."""
    kinds = []
    for part in parts:
        label = UNREADABLE_MEDIA_LABELS.get(part_mime_type(part).split("/")[0])
        if label and label not in kinds:
            kinds.append(label)
    if not kinds:
        return "attachments"
    return kinds[0] if len(kinds) == 1 else ", ".join(kinds[:-1]) + f" and {kinds[-1]}"


def resolve_openrouter_image_detail(config: Optional[Dict[str, Any]]) -> Optional[str]:
    """The same setting as the OpenAI-compatible per-part `detail` hint, or None: what a
    non-Gemini model on OpenRouter is sent. Two useful values against Google's four, so
    folding loses precision; the alternative is a setting that does nothing there."""
    return MEDIA_RESOLUTION_TO_OPENROUTER_DETAIL.get(resolve_media_resolution(config))


def resolve_openrouter_media_resolution(config: Optional[Dict[str, Any]]) -> Optional[str]:
    """The same setting as the request-level `media_resolution` a Gemini model on OpenRouter
    takes, in Google's enum, or None. `ULTRA_HIGH` is capped at HIGH: OpenRouter refuses it."""
    value = resolve_media_resolution(config)
    return MEDIA_RESOLUTION_TO_OPENROUTER_REQUEST.get(value, value) or None


def resolve_google_service_tier(config: Optional[Dict[str, Any]]) -> Optional[str]:
    """The profile's native Google service tier, or None for Standard. Validated as the
    OpenRouter one is: an unknown value is a 400 on every turn."""
    value = str((config or {}).get("google_service_tier") or "").lower()
    return value if value in GOOGLE_SERVICE_TIER_VALUES else None


#: What a pinned OpenRouter endpoint tag may look like before it goes on the wire: a
#: host slug and up to four variant segments (`google-vertex/global/priority`,
#: `deepinfra/fp4`). Always used with fullmatch.
OPENROUTER_ENDPOINT_TAG = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}(?:/[a-z0-9][a-z0-9._-]{0,63}){0,4}")


def resolve_openrouter_endpoint(config: Optional[Dict[str, Any]], model_id: Optional[str]) -> Optional[str]:
    """The endpoint this profile pins `model_id` to, or None for "let OpenRouter route".

    Pins live in `openrouter_endpoints`, keyed by model id rather than by slot:
    `_instantiate_model` is handed a model name and a config, never the slot it fills,
    so a pin follows its model into every slot that holds it and stops applying the
    moment a slot moves to another model. Validated like the tier, for the same reason.
    """
    pins = (config or {}).get("openrouter_endpoints")
    if not isinstance(pins, dict) or not isinstance(model_id, str):
        return None
    tag = pins.get(model_id)
    return tag if isinstance(tag, str) and OPENROUTER_ENDPOINT_TAG.fullmatch(tag) else None


def prune_openrouter_endpoints(config: Dict[str, Any]) -> None:
    """Drops pins for models no slot of `config` holds, in place; the key goes when empty.

    An orphaned pin is inert, but without this they would pile up one per model a
    profile was ever pinned on. Matched against every string value rather than a list of
    slot keys, so a slot added later needs nothing here.
    """
    pins = config.get("openrouter_endpoints")
    if not isinstance(pins, dict):
        config.pop("openrouter_endpoints", None)
        return
    held = set()
    for value in config.values():
        if isinstance(value, str):
            held.add(value[len("OPENROUTER/"):] if value.startswith("OPENROUTER/") else value)
    kept = {model: tag for model, tag in pins.items() if model in held}
    if kept:
        config["openrouter_endpoints"] = kept
    else:
        config.pop("openrouter_endpoints", None)


def record_billed_usage(meta: Dict[str, Any], response) -> None:
    """Copy what the provider reports about billing onto a turn's `meta`: its cost,
    served tier and host, any thinking tokens it counted apart from the reply, and how
    much of the input it served from its prompt cache.

    Written by every path that records a turn, read by `/audit`. Only
    OpenRouter reports a cost, tier or host: it returns what it actually charged, the one
    figure that survives a flex discount, a `:floor` route or a cached-prompt rebate.
    The rate table `_calculate_turn_cost` reads is keyed on the listed model id and
    knows about none of them, so it is the estimate and this is the invoice.

    Each key stays absent when the provider sent nothing, so the audit can tell a
    billed figure from an estimated one instead of showing 0.00 as if it were free.
    """
    cost = getattr(response, "billed_cost", None)
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        meta["cost"] = float(cost)
    tier = getattr(response, "service_tier", None)
    if tier:
        meta["service_tier"] = str(tier)
    host = getattr(response, "served_by", None)
    if isinstance(host, str) and host:
        meta["served_by"] = host[:64]
    # Google's alone: OpenRouter's completion count already includes reasoning, so a
    # key of its own there would bill the same tokens twice. Sparse, like the rest.
    thinking = getattr(response, "thinking_tokens", None)
    if isinstance(thinking, int) and not isinstance(thinking, bool) and thinking > 0:
        meta["thinking_tokens"] = thinking
    # Part of `input_tokens`, not beside it: what the prefix cache served, billed cheaper.
    cached = getattr(response, "cached_tokens", None)
    if isinstance(cached, int) and not isinstance(cached, bool) and cached > 0:
        meta["cached_tokens"] = cached


def billable_output_tokens(meta: Dict[str, Any]) -> int:
    """The output tokens a turn was billed for: the reply plus thinking counted apart from it.

    The one reading of a turn's output for pricing, so the audit's totals, its per-turn
    estimate and its projection cannot disagree about whether thinking counts.
    """
    total = 0
    for key in ("output_tokens", "thinking_tokens"):
        value = meta.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total += int(value)
    return total


def resolve_typing_cursor(config: Optional[Dict[str, Any]], fallback_emoji: str) -> Tuple[str, str]:
    """`(mode, emoji)` for the still-typing marker on one profile's replies.

    Absent reads as the default rather than as "off" -- see TYPING_CURSOR_MODES -- so
    profiles saved before the setting existed get the effect. The emoji is the same
    `placeholder_emoji` the profile already shows while a reply is generating; the
    caller passes the global PLACEHOLDER_EMOJI as the fallback so this module does not
    have to reach for defaultConfig.

    Shared by the webhook path (DeliveryMixin) and the child-bot path
    (ChildBotManager), which run the same edit loop over two different message APIs.
    """
    cfg = config or {}
    mode = str(cfg.get("typing_cursor") or DEFAULT_TYPING_CURSOR).lower()
    if mode not in _CURSOR_MARKS:
        mode = "off"
    return mode, (cfg.get("placeholder_emoji") or fallback_emoji or "")


#: Each visible cursor mode, as text around the emoji. `after` sits on the closing line
#: of a code block when the text ends with one, where it would read as the fence's
#: language: there it drops to a line of its own.
_CURSOR_MARKS = {"prefix": "{e} {t}", "after": "{t} {e}", "below": "{t}\n{e}"}


def apply_typing_cursor(text: str, mode: str, emoji: str) -> str:
    """`text` with the still-typing marker attached, or unchanged when it is off.

    Never called for the final chunk: the last edit writes the bare text, which is
    what removes the marker.
    """
    if not emoji or not text or mode not in _CURSOR_MARKS:
        return text
    if mode == "after":
        text = text.rstrip()
        if text.endswith("```"):
            mode = "below"
    return _CURSOR_MARKS[mode].format(e=emoji, t=text)


def typing_cursor_cost(mode: str, emoji: str) -> int:
    """How much room the marker needs, so the 2000-character chunker leaves it some.

    Without this a chunk sized exactly to the limit would produce a decorated body
    Discord rejects, and the edit that carries the marker would be the one that fails.
    """
    if not emoji or mode not in _CURSOR_MARKS:
        return 0
    return len(emoji) + 1


def resolve_image_tools(image_config, raw_name: Optional[str]) -> Optional[list]:
    """The native search tool `raw_name` will actually take on an image request.

    Separate from resolve_image_output_params because a tool is not a generationConfig
    field -- it rides in `tools` at the top of the payload -- but it is resolved the
    same way and for the same reason: a mode the chosen model does not carry is
    dropped rather than sent and 400'd, and a fallback onto a different image model
    needs its own answer.

    Returns the snake_case declaration shape the adapters already take
    (`_build_tools` camelCases the outer key), or None for no tool at all.
    """
    caps = image_model_caps(raw_name)
    mode = ((image_config or {}).get("image_grounding_mode") or "off")
    # "rag" is retrieval this side of the call (image_rag_enabled), never a declared tool.
    if mode not in IMAGE_GROUNDING_TOOL_MODES:
        return None
    if not caps["grounding"]:
        return None
    if mode == "web_images" and caps["image_search"]:
        # Nested inside the one google_search tool, not a second tool beside it.
        # `searchTypes` stays camelCase here: _build_tools only maps the outer key.
        return [{"google_search": {"searchTypes": {"webSearch": {}, "imageSearch": {}}}}]
    return [{"google_search": {}}]


def image_rag_enabled(image_config) -> bool:
    """Whether an image is researched before it is drawn: the grounding summariser searches,
    and its visual summary is written into the prompt whichever model then draws.

    Read off `image_grounding_mode`, never the profile's chat `grounding_mode`. The image
    paths used to follow that one, so a profile could not ground its replies without every
    picture also paying for a search and drawing from its summary.
    """
    return (image_config or {}).get("image_grounding_mode") == "rag"


def is_shipped_ltm_prompt(text: str, live_default: str) -> bool:
    """Whether `text` is a default nobody authored, rather than an owner's own prompt.

    True for the wording in force right now, and for any default this project has
    shipped before -- profiles created while the default was seeded carry an encrypted
    copy of whichever one was current that day, and a copy is not an authorship claim.
    Hashes rather than the old strings themselves, so retiring a prompt costs one line
    and never leaves a superseded default sitting in the file to be edited by mistake.
    """
    stripped = (text or "").strip()
    if not stripped:
        return True
    if stripped == (live_default or "").strip():
        return True
    return hashlib.sha256(stripped.encode("utf-8")).hexdigest() in SUPERSEDED_LTM_SUMMARIZATION_HASHES


#: A sentence end: its mark, any closing quote or bracket, then a space or the end of the
#: text -- so "18.5" and "v0.6.1" are not ends.
_SENTENCE_END = re.compile(r'[.!?]+["\'”’)\]]*(?=\s|$)')
#: A full stop after one of these belongs to a name: "Mr. C" is not a sentence end, and
#: taking it for one stored a memory ending "to which Mr.".
_TITLES = frozenset({"mr", "mrs", "ms", "mx", "dr", "prof", "st", "jr", "sr", "vs"})


def clip_to_sentence(text: str, limit: int) -> str:
    """`text` cut to `limit` characters, at a sentence end where there is one.

    A stored memory is embedded whole, so a hard cut mid-clause embeds half a thought
    and matches accordingly. Falls back to the hard cut only when nothing in range ends
    a sentence.
    """
    stripped = (text or "").strip()
    if len(stripped) <= limit:
        return stripped
    end = 0
    for match in _SENTENCE_END.finditer(stripped):
        if match.end() > limit:
            break
        word = stripped[:match.start()].rsplit(None, 1)
        if word and word[-1].lower() not in _TITLES:
            end = match.end()
    # Half the limit, so a single runaway sentence is not cut down to its first clause.
    if end >= limit // 2:
        return stripped[:end]
    return stripped[:limit].rstrip()


def is_real_model(name: Optional[str]) -> bool:
    """False for the empty, missing and explicit "no fallback" values.

    The utility fallback dropdowns offer a None option and an unset key reads back as
    absent or "", so the pickers, the apply paths and `run_with_fallback` all need the
    same three-way answer to "is there a second model to try".
    """
    if not name:
        return False
    text = str(name).strip()
    if not text:
        return False
    for prefix in ("GOOGLE/", "OPENROUTER/", "OLLAMA/"):
        if text.upper().startswith(prefix):
            text = text[len(prefix):]
            break
    return text.upper() != NO_FALLBACK


def system_model(cog, key: str, provider: Optional[str] = None) -> str:
    """A model no profile chooses: the operator's `/mod` override, else the shipped model.

    `provider` is the preference whose chain a SYSTEM_MODEL_DEFAULTS_BY_PROVIDER key is
    read from -- the profile owner's `effective_provider` -- and unset is Google, as an
    unchosen preference is everywhere. SYSTEM_MODEL_DEFAULTS' keys ignore it.

    Asked at the moment of use, never held: an override takes effect on the next call.
    """
    stored = getattr(cog, "system_models", None) or {}
    if key in SYSTEM_MODEL_DEFAULTS:
        return stored.get(key) or SYSTEM_MODEL_DEFAULTS[key]
    side = provider if provider in SYSTEM_MODEL_DEFAULTS_BY_PROVIDER else "gemini"
    return (stored.get(side) or {}).get(key) or SYSTEM_MODEL_DEFAULTS_BY_PROVIDER[side][key]


def subscription_curated(cog, key: str) -> Tuple[str, ...]:
    """What a MimicAI subscription runs for `key` (a SUBSCRIPTION_MODELS key), in order: the bot
    owner's text models from `/mod` where the category runs the shared text list, else shipped.
    Asked at the call, as `system_model` is, so a change reaches the next turn."""
    shipped = SUBSCRIPTION_MODELS.get(key) or ()
    owned = system_settings(cog, SUBSCRIPTION_SETTINGS_KEY).get("models")
    return tuple(owned) if owned and shipped == SUBSCRIPTION_TEXT_MODELS else shipped


def subscription_allowed(cog) -> frozenset:
    """Every model a subscription key may run, for `_instantiate_model`'s backstop."""
    return frozenset(m for key in SUBSCRIPTION_MODELS for m in subscription_curated(cog, key))


def subscription_thinking(cog) -> Dict[str, Any]:
    """The Thinking the bot owner set on the subscription's tab, under the response slot's keys:
    it runs in place of a profile's own for a reply the subscription pays for. Empty where unset."""
    stored = system_settings(cog, SUBSCRIPTION_SETTINGS_KEY)
    return {key: stored[key] for pair in THINKING_SLOT_KEYS["response"].values() for key in pair
            if stored.get(key) is not None}


def system_settings(cog, category: str, provider: Optional[str] = None) -> Dict[str, Any]:
    """One `/mod` System Models tab's own settings -- its thinking and its Hosts, under
    a profile's key names -- or {} where none are set. `provider` is the preference whose
    chain the tab shows, for the categories shipping one per preference, as `system_model`
    reads it; None reads the file's shared tabs, MimicAI Auto's."""
    stored = getattr(cog, "system_models", None) or {}
    if provider is not None:
        stored = stored.get(provider if provider in SYSTEM_MODEL_DEFAULTS_BY_PROVIDER else "gemini") or {}
    value = stored.get(category)
    return value if isinstance(value, dict) else {}


def session_slot_settings(cog, slot: str, own: Optional[Dict[str, Any]], owner_id) -> Dict[str, Any]:
    """A session slot's (`compaction`, `critic`, `director`) Thinking and Hosts: what the bot owner
    set on its System Models tab for the session owner's provider preference, under the session's
    own, key by key -- a Hosts pin per model, so a pin the session sets for one model leaves the
    others'. Unset in both is {}-sparse as ever. `own` is returned as it is where the tab sets nothing."""
    base = system_settings(cog, slot, cog.user_settings.provider_preference(owner_id))
    if not base:
        return own or {}
    own = own or {}
    merged = {**base, **own}
    pins = {**(base.get("openrouter_endpoints") or {}), **(own.get("openrouter_endpoints") or {})}
    if pins:
        merged["openrouter_endpoints"] = pins
    return merged


def is_guide(owner_id, profile_name: Optional[str]) -> bool:
    """Whether a profile is MimicGuide: the bot owner's System profile, which always reads the
    documentation -- it is told to answer from it -- so its Help Mode switch is not read."""
    return profile_name == GUIDE_PROFILE and str(owner_id) == str(defaultConfig.DISCORD_OWNER_ID)


def auto_thinking(cog, config: Optional[Dict[str, Any]], slot: str) -> Dict[str, Any]:
    """The thinking keys of profile `slot` that the bot owner set for the MimicAI Auto tier
    it runs on, under the profile's own key names: they stand in for the profile's, as the
    tier's Hosts do. Per role, since a Fallback can be moved off the tier. Empty
    where the slot is not on Auto or its tab sets nothing."""
    roles = THINKING_SLOT_KEYS.get(slot)
    slot_key = THINKING_SLOT_MODELS.get(slot)
    if not config or not roles or slot_key not in AUTO_SLOT_PAIRS:
        return {}
    overlay = {}
    for role, model_key in (("primary", slot_key), ("fallback", AUTO_SLOT_PAIRS[slot_key])):
        tab = AUTO_TIER_TABS.get((auto_tier(config.get(model_key)), slot_key))
        if tab is None:
            continue
        stored = system_settings(cog, tab)
        for tab_key, own_key in zip(THINKING_SLOT_KEYS["response"][role], roles[role]):
            if stored.get(tab_key) is not None:
                overlay[own_key] = stored[tab_key]
    return overlay


def auto_tier(value: Optional[str]) -> Optional[str]:
    """The MimicAI Auto tier a stored response slot names, or None for any other value."""
    text = str(value or "")
    return text[len(AUTO_MODEL_PREFIX):] if text.startswith(AUTO_MODEL_PREFIX) else None


def resolve_auto_model(cog, value: Optional[str], role: str = "primary",
                       slot: str = "primary_model") -> Optional[str]:
    """`value` itself, or for `AUTO/<tier>` the model the bot owner runs that tier's `role` of
    `slot` (an AUTO_SLOT_PAIRS Primary key) on today. A tier with nothing set -- or one this
    build does not know -- is NO_FALLBACK, which `_instantiate_model` refuses: never another
    tier's model, which may cost money."""
    tier = auto_tier(value)
    if tier is None:
        return value
    keys = AUTO_TIER_KEYS.get((tier, slot))
    return system_model(cog, keys[role == "fallback"]) if keys else NO_FALLBACK


def resolve_auto_models(cog, config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """`config` with its Auto slots turned into models, for `model_chain`. A copy when one is
    Auto, never written back: a stored model id is what Auto exists to avoid."""
    config = config or {}
    resolved = {key: resolve_auto_model(cog, config[key], role, slot)
                for slot, fallback in AUTO_SLOT_PAIRS.items()
                for key, role in ((slot, "primary"), (fallback, "fallback"))
                if auto_tier(config.get(key))}
    return {**config, **resolved} if resolved else config


def openrouter_routing(cog, config: Optional[Dict[str, Any]],
                       raw_model_name: Optional[str]) -> Optional[str]:
    """The endpoint an OpenRouter model is pinned to under `config`, or None.

    A model one of the profile's slots runs through MimicAI Auto is routed as the bot owner
    set that tier in /mod, the profile's own pins aside: the owner chose the model,
    so the owner chooses its host. By model name, as a pin is, because `_instantiate_model`
    is never told the slot.
    """
    config = config or {}
    model_id = str(raw_model_name or "").removeprefix("OPENROUTER/")
    tier = next((auto_tier(config.get(key)) for slot, fallback in AUTO_SLOT_PAIRS.items()
                 for key, role in ((slot, "primary"), (fallback, "fallback"))
                 if auto_tier(config.get(key))
                 and resolve_auto_model(cog, config.get(key), role, slot) == raw_model_name), None)
    if tier:
        stored = getattr(cog, "system_models", None) or {}
        config = {"openrouter_endpoints": stored.get(AUTO_ENDPOINTS_KEY)}
    return resolve_openrouter_endpoint(config, model_id)


def _neuro_level(value: Any, default: int) -> int:
    return max(0, min(100, int(value))) if isinstance(value, (int, float)) else default


def neuro_levels(config: Optional[Dict[str, Any]], now: Optional[float] = None) -> Dict[str, int]:
    """The four levels a profile is at now -- the only way to read `neuro_state`.

    Decay is worked out here, when read, never written on a timer: the stored state eases
    back toward `neuro_rest` by half every NEURO_HALF_LIFE_HOURS since `neuro_updated_at`.
    A reader of the raw dict shows a mood the prompt no longer has. No stamp, no decay:
    a state stored before the stamp existed holds until the next update stamps it.
    """
    config = config or {}
    state = config.get("neuro_state") or {}
    rest = config.get("neuro_rest") or {}
    stamped = config.get("neuro_updated_at")
    factor = 1.0
    if isinstance(stamped, (int, float)):
        hours = max(0.0, ((time.time() if now is None else now) - stamped) / 3600)
        factor = 0.5 ** (hours / NEURO_HALF_LIFE_HOURS)
    levels = {}
    for axis in NEURO_AXES:
        base = _neuro_level(rest.get(axis), NEURO_DEFAULT_STATE[axis])
        level = _neuro_level(state.get(axis), NEURO_DEFAULT_STATE[axis])
        levels[axis] = round(base + (level - base) * factor)
    return levels


def store_neuro_levels(config: Dict[str, Any], levels: Dict[str, int]) -> None:
    """Writes the levels a reply or a game left, stamped now so `neuro_levels` decays them."""
    config["neuro_state"] = {axis: levels[axis] for axis in NEURO_AXES if axis in levels}
    config["neuro_updated_at"] = time.time()


def pick_mood_avatar(avatars: Optional[Dict[str, str]], threshold: Optional[int],
                     config: Optional[Dict[str, Any]], shown: Optional[str] = None) -> Optional[str]:
    """The neuro axis whose mood avatar the speaking profile's `config` shows, or None for
    its usual one.

    `avatars` and `threshold` are the appearance's -- a borrow's source's -- and `config` the
    speaker's own, whose neuro state the borrow keeps. The highest level with an avatar wins
    once it reaches the threshold, a tie going to the earlier axis in NEURO_AXES (the modal's
    order). `shown`, the axis showing now, holds within MOOD_AVATAR_MARGIN. With the engine
    off the levels never move, so no mood shows.
    """
    config = config or {}
    if not avatars or not config.get("neuro_engine_enabled"):
        return None
    state = neuro_levels(config)
    levels = {a: state[a] for a in NEURO_AXES if avatars.get(a)}
    if not levels:
        return None
    floor = MOOD_AVATAR_THRESHOLD if threshold is None else threshold
    top = max(levels, key=levels.__getitem__)  # the first of equals
    if (shown in levels and levels[shown] >= floor - MOOD_AVATAR_MARGIN
            and levels[top] < levels[shown] + MOOD_AVATAR_MARGIN):
        return shown
    return top if levels[top] >= floor else None


def is_gateway_shutdown(exc: BaseException) -> bool:
    """Whether this exception is aiohttp's "the gateway went away", not a real fault.

    Every long-lived worker loop has to tell the two apart: on shutdown the session
    closes under whatever was in flight, and a worker that treats that as an error
    prints a traceback per iteration for as long as it takes the process to die. The
    three workers each carried their own copy of this string test, so a fourth added
    without it would look exactly like a crash loop on every restart.
    """
    return isinstance(exc, RuntimeError) and "Session is closed" in str(exc)


def resolve_grounding_mode(config: Optional[Dict[str, Any]]) -> str:
    """One of "off", "rag", "tool", "native" -- the only values the rest of the code sees.

    "tool" and "rag" are both the dashboard's **Web Search**: "tool" when the character
    calls `search_web`, "rag" when a gate model reads the transcript before every round
    and decides. The stored spelling is the older one because renaming it on disk would
    have to walk every profile, so the display names and the stored names differ here
    and only here -- GROUNDING_MODE_LABELS and GROUNDING_TIMING_LABELS are the other side.

    The setting has had three encodings: a bool, then "on"/"on+", then today's
    RAG/NATIVE. Nothing normalises it on write, so all three are still on disk and
    every reader has to fold them in. Doing that inline is what let two vocabularies
    drift apart -- `child_bot_manager` and the image-grounding path tested
    `in ("on", "on+")`, which no profile written since the rename matches, so a
    profile set to RAG silently got no grounding at all on those paths.
    """
    raw = (config or {}).get("grounding_mode", "off")
    if isinstance(raw, bool):
        return "rag" if raw else "off"
    if raw in ("on", "on+"):
        return "rag"
    return raw if raw in ("off", "rag", "tool", "native") else "off"


def grounding_mode_display(config: Optional[Dict[str, Any]]) -> str:
    """A profile's grounding mode as the dashboard shows it, markdown and all.

    One function for every surface, because the stored name and the shown name differ
    for two of the four values and a second copy of that mapping is how "RAG" came to
    mean two things at once. Web Search before every round names its timing: it is the
    one that bills a call each round.
    """
    mode = resolve_grounding_mode(config)
    label = GROUNDING_MODE_LABELS.get(mode, "Off")
    if label == "Off":
        return "`OFF`"
    return f"**`{label.upper()}`**" + (f" ({GROUNDING_TIMING_LABELS['rag'].lower()})"
                                       if mode == "rag" else "")


def resolve_research_search(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The `openrouter:web_search` tool Web Search's researcher sends on OpenRouter, for the
    profile's `grounding_search_engine`. Absent or unknown is Exa (OPENROUTER_RESEARCH_SEARCH):
    a value off an import or an older build reads as the default, never reaches the wire."""
    engine = (config or {}).get("grounding_search_engine")
    override = RESEARCH_SEARCH_ENGINES.get(engine, RESEARCH_SEARCH_ENGINES["exa"])[0]
    return {**OPENROUTER_RESEARCH_SEARCH,
            "parameters": {**OPENROUTER_RESEARCH_SEARCH["parameters"], **override}}


def resolve_url_mode(config: Optional[Dict[str, Any]]) -> str:
    """One of "off", "rag", "native", reading off the older `url_fetching_enabled`
    flag when `url_mode` is absent entirely."""
    config = config or {}
    if "url_mode" not in config:
        return "rag" if config.get("url_fetching_enabled", False) else "off"
    raw = config.get("url_mode", "off")
    return raw if raw in ("off", "rag", "native") else "off"


def resolve_native_tools(config: Optional[Dict[str, Any]]) -> Optional[List[Dict]]:
    """The `tools` list an instantiated model needs for native grounding/URL context.

    Google-only by construction: the caller decides whether the slot routes to Google
    before asking, because these declarations only exist there.
    """
    tools = []
    if resolve_grounding_mode(config) == "native":
        tools.append({"google_search": {}})
    if resolve_url_mode(config) == "native":
        tools.append({"url_context": {}})
    return tools or None


def provider_takes_functions(*raw_model_names: Optional[str]) -> bool:
    """Whether every model named can carry a function declaration.

    Every one, not any: the prompt describing a function is written once for the turn,
    and the fallback may be the model that answers it.

    Ollama is the only provider excluded, and only because its adapter streams -- a call
    arrives split across chunks with no accumulator written for it. An empty name is
    the "use the slot default" case, which resolves to a Google model.
    """
    return not any((name or "").upper().startswith("OLLAMA/") for name in raw_model_names)


def ltm_auto_recall_enabled(config: Optional[Dict[str, Any]]) -> bool:
    """Whether the automatic long-term memory pass runs for this profile at all.

    Absent means **on**, and that is the whole point of reading it through a function.
    Recall has been unconditional for the life of the setting, so every profile written
    before the toggle existed has no key -- and defaulting those to off would make a
    character that has been remembering things for months quietly stop, with nothing
    on screen saying why. New profiles are created with an explicit False instead, so
    "off by default" is a property of the template rather than of absence.

    The `recall` tool is a separate setting and is not consulted here: pull-only
    retrieval -- the automatic pass off, Memory Search on -- is a legitimate and much
    cheaper shape, and folding the two together would make it unreachable.
    """
    raw = (config or {}).get("ltm_recall_enabled")
    return True if raw is None else bool(raw)


def always_reads_synopsis(config: Optional[Dict[str, Any]]) -> bool:
    """Whether this profile reads the session synopsis as standing context, however far
    back it is. Off, it reads it only as a turn inside its STM window.

    Absent means on, which is how every profile read it before the setting existed. The
    two halves -- `_construct_system_instructions` and `build_history_for_participant`
    -- both ask this, so the synopsis is sent once or, scrolled out, not at all.
    """
    return (config or {}).get("always_read_synopsis") is not False


def ltm_creation_mode(config: Optional[Dict[str, Any]]) -> str:
    """"flag" or "interval": when this profile's memories are written.

    Sparse, and "flag" is the shipped default: only an explicit "interval" opts out, so a
    profile that never chose reads as what it does and a better default reaches it. The
    interval stays the ceiling either way.
    """
    return "interval" if (config or {}).get("ltm_creation_mode") == "interval" else "flag"


def ltm_flag_enabled(config: Optional[Dict[str, Any]]) -> bool:
    """Whether this profile writes memories when its character flags a reply.

    Creation must also be on -- a flag with nothing to act on it would be a character
    asked to mark replies for a summariser that never runs.
    """
    config = config or {}
    return bool(config.get("ltm_creation_enabled")) and ltm_creation_mode(config) == "flag"


def own_replies(history: List[Dict[str, Any]], count: int) -> List[str]:
    """A character's last `count` replies in its API history, oldest first, as it wrote them.

    Both the critic and the variety nudge read these, and a stored turn's envelope
    (`<Name> [ID: pid] [timestamp]:`) is byte for byte the same on every one, so it is
    stripped: left in, the scan flags every session after three turns on the scaffolding.
    Counted before the strip, so a turn that strips to nothing pulls no older one in.
    """
    found = []
    for turn in reversed(history):
        if isinstance(turn, dict) and turn.get("role") == "model":
            parts = [p if isinstance(p, str) else p.get("text", "") for p in turn.get("parts", [])]
            if parts:
                found.append(" ".join(parts))
                if len(found) >= count:
                    break
    return [t for t in (strip_history_envelope(t) for t in reversed(found)) if t]


#: What may close a reply after its last word: quotes, emphasis, a bracket.
_SHAPE_TAIL = " \t\n\"'\u201c\u201d\u2018\u2019*_)]"


#: "It's not X, it's Y" and "this isn't X. It's Y". Bounded, so it cannot rescan.
_REFRAME = re.compile(
    r"\b(?:(?:it|this|that|they|he|she)(?:['\u2019](?:s|re)|\s(?:is|was|are|were))\snot|(?:is|was|are|were)n['\u2019]t)"
    r"\s[^.!?;,\n\u2013\u2014]{1,60}[.;,\u2013\u2014]\s{0,2}"
    r"(?:it|this|that|they|he|she)(?:['\u2019](?:s|re)|\s(?:is|was|are|were))\b", re.IGNORECASE)
#: Phrases models reach for in fiction whoever is speaking.
_STOCK = re.compile(
    r"\bshivers? (?:ran |runs |running |went |goes )?(?:down|up) (?:my|your|his|her|their|the) spine"
    r"|\b(?:scent|smell|tang) of ozone|\bcouldn['\u2019]t help but\b|\b(?:barely|scarcely) above a whisper"
    r"|\bbreath (?:I|you|he|she|they) (?:didn['\u2019]t|hadn['\u2019]t) (?:know|realised?|realized?)"
    r"|\bhangs? (?:heavy )?in the air|\bhung (?:heavy )?in the air|\ba testament to\b"
    r"|\bsomething (?:unreadable|flickers|shifts) (?:in|behind)\b|\bvoice (?:drops|dropping|dropped) to a\b",
    re.IGNORECASE)
_FIRST_WORD = re.compile(r"[\w'\u2019-]+")


def variety_hint(replies: List[str], names: Iterable[str] = ()) -> Optional[str]:
    """The habit a character's recent replies share, as a VARIETY_HINTS key, else None. The
    first match is the turn's one hint.

    "question", "opening" (an *action*), "name" (one of `names`) and "length" are a shape
    every one of them has, three at least, since two in a row is chance. "reframe" and
    "stock" are wording, and two replies with it are enough: one is fine.
    Python, not `mimic_core.scan_repetition`, which must stay interchangeable with its
    fallback: this is a dozen short strings at most.
    """
    if len(replies) < 3:
        return None
    if all(r.rstrip(_SHAPE_TAIL).endswith("?") for r in replies):
        return "question"
    if all(r.lstrip()[:1] in ("*", "_") for r in replies):
        return "opening"
    called = {name.split()[0].casefold() for name in names if name.strip()}
    openers = [_FIRST_WORD.match(r.lstrip(_SHAPE_TAIL + "([")) for r in replies]
    if called and all(m and m.group().casefold() in called for m in openers):
        return "name"
    if sum(bool(_REFRAME.search(r)) for r in replies) >= 2:
        return "reframe"
    if sum(bool(_STOCK.search(r)) for r in replies) >= 2:
        return "stock"
    # Short replies are all much alike; at 30 words and up, within 15% is a template.
    words = [len(r.split()) for r in replies]
    if min(words) >= 30 and max(words) <= min(words) * 1.15:
        return "length"
    return None


def resolve_critic_settings(session: Optional[Session]) -> Dict[str, Any]:
    """The Critic's effective settings for one session (`session['critic']`).

    Values out of range are clamped rather than rejected: these arrive from a Discord
    modal, and a critic that silently runs at a sane lookback beats a turn that fails
    because someone typed 400. `skip` is the PIDs of the seats left out: stored that way
    round so a character seated later is screened without anyone ticking it.
    """
    config = session.config.critic if session else {}

    mode = str(config.get("mode") or "").strip().lower()
    if mode not in CRITIC_MODES:
        mode = DEFAULT_CRITIC_MODE

    scope = str(config.get("scope") or "").strip().lower()
    if scope not in CRITIC_SCOPES:
        scope = DEFAULT_CRITIC_SCOPE

    strictness = str(config.get("strictness") or "").strip().lower()
    if strictness not in CRITIC_STRICTNESS_LEVELS:
        strictness = DEFAULT_CRITIC_STRICTNESS

    def _clamp(key, default, low, high):
        try:
            value = int(config.get(key, default))
        except (TypeError, ValueError):
            return default
        return max(low, min(high, value))

    return {
        "mode": mode,
        "enabled": mode != "off",
        "scope": scope,
        "strictness": strictness,
        "min_gram": CRITIC_STRICTNESS_MIN_GRAM[strictness],
        "lookback": _clamp("lookback", DEFAULT_CRITIC_LOOKBACK,
                           CRITIC_LOOKBACK_MIN, CRITIC_LOOKBACK_MAX),
        "persistence": _clamp("persistence", DEFAULT_CRITIC_PERSISTENCE,
                              CRITIC_PERSISTENCE_MIN, CRITIC_PERSISTENCE_MAX),
        "skip": frozenset(str(pid) for pid in config.get("skip") or ()),
    }


# --- Server context (`/session` -> Server Context) ---------------------------

def server_context_guild(session: Optional[Session], channel) -> Optional[discord.Guild]:
    """The guild a session's characters are told about, or None while its Server Context
    is off. The one test for both halves: the block in the prompt and the emoji swap on
    the reply, so a character is never shown a list it cannot use, or the reverse."""
    if not session or not session.config.server_context:
        return None
    return getattr(channel, "guild", None)


def server_emojis(guild) -> Dict[str, str]:
    """name -> markup for the custom emojis a character may write in `guild`.

    Sorted and capped, so the list is identical on every call and the system instruction
    it sits in stays cached. Role-restricted emojis are left out -- a webhook holds no
    role -- and so is one the server lost with its boost level (`available`)."""
    out: Dict[str, str] = {}
    for emoji in sorted(guild.emojis, key=lambda e: e.name):
        if emoji.available and not emoji.roles:
            out.setdefault(emoji.name, str(emoji))
            if len(out) >= LIMIT_SERVER_EMOJIS:
                break
    return out


#: `:name:` written for a custom emoji. Not the middle of `<:name:id>` or `<a:name:id>`,
#: and not `1:30:` -- a colon run touching a word character is not a shortcode.
_EMOJI_SHORTCODE = re.compile(r"(?<![<\w]):(\w{2,32}):(?!\d)")


def expand_server_emojis(text: str, guild) -> str:
    """Each `:name:` naming one of `guild`'s custom emojis, written as Discord's markup. A
    bot's message is never converted by the client the way a person's is, so without
    this the shortcode the prompt asked for posts as text. Unknown names are left as typed."""
    if not text or ":" not in text:
        return text
    emojis = server_emojis(guild)
    if not emojis:
        return text
    return _EMOJI_SHORTCODE.sub(lambda m: emojis.get(m.group(1), m.group(0)), text)


#: How a transcript shows a person (`_get_user_hash`), as a character may write it to them:
#: `<@id>`, `@id` or bare. A profile's PID has the same shape and is never in the table.
_PERSON_ID = re.compile(r"<@!?(A[0-9A-F]{15})>|@?\b(A[0-9A-F]{15})\b")
_SPEAKER_NAME = re.compile(r"<([^>\r\n]+)> \[ID: ")


def ping_people(text: str, log: Optional[List[Dict[str, Any]]], guild=None) -> str:
    """Each person `text` names the way a character can -- `@name`, `<@name>`, or the ID its
    transcript shows them by -- written as a Discord mention, the only form that pings.

    Only people who have spoken in `log`: a character pings no one outside the conversation.
    A name two of them share is left as typed. For the wire alone (`ProfileManager.signed`):
    stored, `<@id>` would hand the model a Discord ID in every later prompt.
    """
    if not text or ("@" not in text and not _PERSON_ID.search(text)):
        return text
    uids: Dict[int, Optional[str]] = {}
    # ponytail: walks the whole log, and only for a message holding an @ or an ID.
    for turn in reversed(log or ()):
        pid = str(turn.get("speaker_pid") or "")
        if turn.get("is_user") and pid.isdigit() and int(pid) not in uids:
            name = _SPEAKER_NAME.match(turn.get("content") or "")
            uids[int(pid)] = name.group(1) if name else None
    if not uids:
        return text
    # Both IDs: a turn logged before v0.8.4 shows its speaker by the legacy one.
    hashes = {h: uid for uid in uids for h in (_get_user_hash(uid), _legacy_user_hash(uid))}
    text = _PERSON_ID.sub(lambda m: f"<@{hashes[m[1] or m[2]]}>" if (m[1] or m[2]) in hashes else m[0], text)
    people: Dict[str, Optional[int]] = {}
    for uid, shown in uids.items():
        member = guild.get_member(uid) if guild is not None else None
        aliases = {shown} | ({member.name, member.global_name, member.nick, member.display_name} if member else set())
        for alias in {a.lower() for a in aliases if a}:
            people[alias] = uid if people.get(alias, uid) == uid else None
    names = sorted((a for a, uid in people.items() if uid), key=len, reverse=True)
    if not names:
        return text
    alt = "|".join(map(re.escape, names))
    return re.sub(rf"<@!?({alt})>|(?<![\w<])@({alt})(?!\w)",
                  lambda m: f"<@{people[(m[1] or m[2]).lower()]}>", text, flags=re.IGNORECASE)


def server_context_block(channel) -> Optional[str]:
    """`<server_context>`: where the conversation is, for the system instruction.

    Everything in it changes only when an admin edits it -- names, the topic, the emoji
    list -- so it costs one cache miss per edit. Nothing live (members, presence) belongs
    here: it would re-bill the whole transcript behind it on every call."""
    guild = getattr(channel, "guild", None)
    if guild is None:
        return None
    parent = getattr(channel, "parent", None)
    where = (f"#{parent.name} › {channel.name}" if isinstance(channel, discord.Thread) and parent
             else f"#{channel.name}")
    lines = [f"Server: {guild.name}", f"Channel: {where}"]
    topic = getattr(channel, "topic", None) or getattr(parent, "topic", None)
    if topic:
        lines.append(f"Channel topic: {' '.join(topic.split())[:SERVER_TOPIC_MAX_CHARS]}")
    emojis = server_emojis(guild)
    if emojis:
        lines.append("Custom emojis you may use, written as :name: -- "
                     + " ".join(f":{name}:" for name in emojis))
    return "<server_context>\n" + "\n".join(lines) + "\n</server_context>"


# --- Imported text -------------------------------------------------------------------

#: An HTML comment, which a renderer hides and a model reads in full. Closed by `-->` or
#: the end of the text, so an unclosed one is one match rather than a rescan per `<!--`.
_HTML_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
#: The format characters real writing needs: the joiners Persian, Indic scripts and emoji
#: are spelled with, and the left-to-right and right-to-left marks. None of them hides a word.
_KEPT_FORMAT_CHARS = frozenset("\u200c\u200d\u200e\u200f")


def clean_imported_text(text: Any, limit: int) -> str:
    """Text from a file someone else wrote, as no more than a person could have typed.

    Cut to `limit` first -- the editor's own cap, and what bounds the tag scrub below.
    Then drops HTML comments; invisible format characters (Unicode Cf: zero-width spaces,
    bidi overrides that reorder what a reviewer sees, and the U+E0000 tag block, which a
    model reads and a person never sees), bar `_KEPT_FORMAT_CHARS`; and this bot's own
    prompt tags, so imported text cannot close `<persona_profile>` and open something it is not.
    """
    if not isinstance(text, str):
        return ""
    text = _HTML_COMMENT.sub("", text[:limit])
    text = "".join(c for c in text if c in _KEPT_FORMAT_CHARS or unicodedata.category(c) != "Cf")
    return PATTERN_SYSTEM_XML_ORPHANS.sub("", text).strip()
