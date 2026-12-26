"""Realistic Typing: a reply shown at its profile's pace, as it streams or once it is whole.

One pacer for both transports -- a channel webhook (`DeliveryMixin`) and a child bot
(`ChildBotManager`) -- and both sources: a streamed reply still arriving, and a finished
one, which is a source complete from the start. DOCS/STREAMING_TYPING_PLAN.md.

What is shown while a reply streams is provisional. The turn's text is `_reply_text`'s,
and the last write shows exactly that (`TypingSource.finish`), so the channel and the log
agree. The reply is shown as written: its own line breaks and paragraphs, a unit at a
time (a sentence, or a line), or a word at a time.

Each unit takes its length over the profile's characters a second, between half a second
and its max delay, and starts once it has arrived and the one before it has finished:

    takes[k]    = clamp(len[k] / cps, 0.5, max_delay)
    begins[k]   = max(arrived[k], finishes[k-1])
    finishes[k] = begins[k] + takes[k]

How often Discord is called is not the pace's: writes are the transport's interval apart
at least (`edit_seconds`), one at a time.
"""
import asyncio
import bisect
import dataclasses
import re
import time
from typing import Any, Awaitable, Callable, List, Optional, Tuple

from ...utils.constants import (DEFAULT_TYPING_CPS, DEFAULT_TYPING_MAX_DELAY, LIMIT_TYPING_CPS, LIMIT_TYPING_MAX_DELAY, PATTERN_WHITESPACE_CLEANUP,
                                PROFILE_MESSAGE_MAX_LENGTH, STREAM_PREVIEW_LINES, TYPING_EDIT_SECONDS)
from ...utils.helpers import (ABBREVIATIONS, _yield_message_chunks, apply_typing_cursor,
                              resolve_typing_cursor, typing_cursor_cost)

#: The clock and the sleep the pacer runs on. Swapped for fakes in tests.
clock = time.monotonic
sleep = asyncio.sleep

#: The least time a unit takes, however short.
_UNIT_FLOOR = 0.5
#: How long an idle pacer gathers new text before reading it: two scrubs a second at most.
#: It is also the wait before the first text shows. A read cost ~0.07 ms on dev for a
#: 12,000-character reply in paragraphs, ~2.7 ms as one paragraph (prod_tests/typing_read_bench.py).
_IDLE_GATHER = 0.5
#: The longest the pacer sleeps without looking whether its text was taken back.
_TAKE_BACK_CHECK = 0.5
#: Discord's Unknown Message: someone deleted a message the reply is being typed into.
_UNKNOWN_MESSAGE = 10008


class _Deleted(Exception):
    """A message of the reply was deleted by hand: typing stops where it is."""

#: Where a unit ends: after a sentence's closing punctuation, and whatever closes around it
#: (a quote, a bracket, emphasis), when space follows; or at the end of a line.
_UNIT_END = re.compile(r'[.!?…]+[)\]"\'”’*_~]*(?=\s)|[^\n](?=\n)')
_SPACE = re.compile(r'\s')
#: An opening tag, for a block whose closing tag has not arrived yet.
_TAG_OPEN = re.compile(r'<([A-Za-z_][\w-]*)(?=[\s/>])[^<>]*>')
_TAG_STARTED = re.compile(r'<[A-Za-z_/]')


@dataclasses.dataclass(frozen=True)
class Pace:
    """One profile's Realistic Typing settings, clamped (`typing_pace`)."""
    cps: float = DEFAULT_TYPING_CPS
    max_delay: float = DEFAULT_TYPING_MAX_DELAY
    word: bool = False
    cursor: str = "off"
    emoji: str = ""


def _clamped(value: Any, bounds: Tuple[float, float], default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return min(max(number, bounds[0]), bounds[1])


def typing_pace(config: Optional[dict], fallback_emoji: str) -> Pace:
    """A profile's pace, inside the limits whatever was stored before them."""
    cfg = config or {}
    cursor, emoji = resolve_typing_cursor(cfg, fallback_emoji)
    return Pace(cps=_clamped(cfg.get("typing_cps"), LIMIT_TYPING_CPS, DEFAULT_TYPING_CPS),
                max_delay=_clamped(cfg.get("typing_max_delay"), LIMIT_TYPING_MAX_DELAY, DEFAULT_TYPING_MAX_DELAY),
                word=cfg.get("typing_mode") == "word", cursor=cursor, emoji=emoji)


def unit_ends(text: str) -> List[int]:
    """Where each unit of `text` ends: the places typing may stop. Never inside a code
    block, which shows whole: half of one greys out everything after it."""
    fences = [m.start() for m in re.finditer('```', text)]
    ends: List[int] = []
    for m in _UNIT_END.finditer(text):
        end = m.end()
        start = ends[-1] if ends else 0
        if not text[start:end].strip() or bisect.bisect_left(fences, end) % 2:
            continue
        if text[end - 1] == '.':
            word_start = max(text.rfind(' ', start, end), text.rfind('\n', start, end)) + 1
            if text[word_start:end].lower() in ABBREVIATIONS:
                continue
        ends.append(end)
    return ends


def _safe_end(raw: str) -> int:
    """How much of a reply still arriving may be shown: not a tag half written, not a block
    whose closing tag has not come (a `<neuro_update>`, a `<think>`: the scrub takes only a
    closed one), and not an open code block, which greys out everything after it."""
    end = len(raw)
    last = raw.rfind('<')
    if last != -1 and '>' not in raw[last:] and _TAG_STARTED.match(raw, last):
        end = last
    lower = None
    for m in _TAG_OPEN.finditer(raw, 0, end):
        if m.group(0).endswith('/>'):
            continue
        lower = lower or raw.lower()
        if lower.find('</' + m.group(1).lower(), m.end()) == -1:
            end = m.start()
            break
    if raw.count('```', 0, end) % 2:
        end = raw.rfind('```', 0, end)
    return end


def _shut_ends(text: str, ends: List[int]) -> List[int]:
    """`ends` bar those inside a tag or a block (a `<think>` closed further on, a quoted
    attribute) or just after one: cut there, the scrub shows what the block held."""
    blocks, lower = [], None
    for m in _TAG_OPEN.finditer(text):
        if not m.group(0).endswith('/>'):
            lower = lower or text.lower()
            close = lower.find('</' + m.group(1).lower(), m.end())
            blocks.append((m.start(), len(text) if close == -1 else close))
    # Found once and looked up: an `rfind` back from each end was quadratic in a reply with
    # no `<`, and one with no line break is read whole every time (prod_tests/typing_read_bench.py).
    opens = [m.start() for m in re.finditer('<', text)]
    closes = [m.start() for m in re.finditer('>', text)]
    shut = []
    for end in ends:
        k = bisect.bisect_left(opens, end)
        last = opens[k - 1] if k else -1
        g = bisect.bisect_left(closes, last)
        if (text[end - 1] != '>' and not (last != -1 and _TAG_STARTED.match(text, last)
                                          and not (g < len(closes) and closes[g] < end))
                and not any(start < end <= close for start, close in blocks)):
            shut.append(end)
    return shut


#: The last character of a line a streamed reply may be cut after, to be cleaned a piece at
#: a time (`TypingSource`): a sentence's. No scrub rule ends on one or reads past it -- a
#: header ends in `]` or `:`, a tag in `>`, a `(Duration: 4s)` in `)`, which leaves the line
#: before it to a rule reading to the line's end -- so the pieces are the reply cleaned whole.
_SETTLES = frozenset('.!?…"\'”’*_~')
#: Holds a piece's ends while it is cleaned: no strip takes it and no scrub rule matches it.
_MARK = "\x00"


def _joined(text: str, body: str) -> str:
    """Two cleaned pieces end to end, a run of blank lines where they meet collapsed as the
    scrub's last rule collapses it in the whole reply (`PATTERN_WHITESPACE_CLEANUP`)."""
    if not text:
        return body
    a = len(text.rstrip("\n"))
    b = len(text) + len(body) - len(body.lstrip("\n"))
    joined = text + body
    return joined[:a] + PATTERN_WHITESPACE_CLEANUP.sub("\n\n", joined[a:b]) + joined[b:]


_FENCE_BREAK = re.compile(r'`(?=`)')
_SERVER_EMOJI = re.compile(r'<a?(:\w+:)\d+>')


def preview(said: str, room: int) -> str:
    """The Live Preview of a reply still arriving: its last lines in a code block, at most
    `room` characters. Inside one nothing pings or renders, so a server emoji reads as its
    `:name:`, and the reply's own backticks and @s are broken with a zero-width space: one
    of its ``` would close the block, and `signed` would make an @name a mention."""
    if not said:
        return ""
    tail = "\n".join(said.splitlines()[-STREAM_PREVIEW_LINES:])
    tail = _FENCE_BREAK.sub('`​', _SERVER_EMOJI.sub(r'\1', tail)).replace('@', '@​')
    tail = tail[-max(room - 8, 0):].strip()
    return f"```\n{tail}\n```" if tail else ""


class TypingSource:
    """A reply as it arrives, for one pacer to show.

    One run writes at a time (`owner`): the first to send text, when a primary and its
    fallback race. What it wrote is taken back (`epoch`) when it asks again -- a round that
    called a function, or a request sent twice -- and when another run takes over from one
    that failed. A failed writer's text otherwise stays, and is the reply cut short if no
    other run answers (`cut_off`).

    `clean` turns text into what the channel shows, a piece at a time: the lines read
    already are cleaned once and kept (`_read`), so a read costs what arrived since, not the
    reply's length -- a whole reply was quadratic, and 12,000 characters a scrub of tens of
    ms a second on the server. `dress` reads the whole of it after (line spacing, emojis);
    `lead` goes in front (a child bot's mention).
    """

    def __init__(self, clean: Optional[Callable[[str], str]] = None, lead: str = "",
                 dress: Optional[Callable[[str], str]] = None):
        self.clean = clean or str.strip
        self.dress = dress
        self.lead = lead
        self.raw = ""
        self.owner: Any = None
        self.epoch = 0
        self.final: Optional[str] = None
        self.changed = asyncio.Event()
        #: `raw[:_done]`, the lines read already, cleaned.
        self._done, self._kept = 0, ""

    @classmethod
    def whole(cls, text: str) -> "TypingSource":
        """A finished reply, to be typed out."""
        source = cls()
        source.finish(text)
        return source

    def piece(self, run: Any, text: str) -> bool:
        """`text` from `run`'s stream. True when it makes `run` the writer."""
        if self.final is not None or (self.owner is not None and run is not self.owner):
            return False
        claimed = self.owner is None
        if claimed:
            if not text:
                return False
            self.owner = run
            self._take_back()
        if text:
            self.raw += text
            self.changed.set()
        return claimed

    def restart(self, run: Any) -> None:
        """`run` sends another request: what it wrote so far is not the reply."""
        if run is self.owner:
            self.owner = None
            self._take_back()

    def release(self, run: Any) -> None:
        """`run` failed. Its text stays until another run takes over."""
        if run is self.owner:
            self.owner = None

    def finish(self, text: str) -> None:
        """The reply as it is posted and logged: what the last write shows."""
        self.final = text
        self.changed.set()

    def _take_back(self) -> None:
        if self.raw:
            self.raw, self._done, self._kept = "", 0, ""
            self.epoch += 1
            self.changed.set()

    def _read(self, whole: bool) -> str:
        """What arrived that may be shown, cleaned: to its last complete unit while it is
        still arriving (`whole` False), all of it once it has stopped -- never a tag half
        written, a block still open or half a code block (`_safe_end`). Cleaned whole, it is
        the same text (tests/test_typing_pacer.py), bar a reply all scrubbed away so far,
        which shows nothing where the scrub would fall back to the raw text."""
        tail = self.raw[self._done:]
        tail = tail[:_safe_end(tail)]
        ends = _shut_ends(tail, unit_ends(tail))
        cut = next((end for end in reversed(ends) if tail[end] == "\n" and tail[end - 1] in _SETTLES), 0)
        piece = self._clean_piece(tail[:cut], False) if cut else None
        if piece is not None:
            self._kept, self._done = _joined(self._kept, piece), self._done + cut
            tail, ends = tail[cut:], [end - cut for end in ends if end > cut]
        if not whole:
            tail = tail[:ends[-1]] if ends else ""
        rest = self._clean_piece(tail, True) if tail.strip() else ""
        text = (self.clean(self.raw[:self._done + len(tail)]) if rest is None
                else _joined(self._kept, rest).strip())
        return self.dress(text) if self.dress and text else text

    def _clean_piece(self, text: str, last: bool) -> Optional[str]:
        """`text`, what follows `raw[:_done]`, cleaned as part of the reply: stripped only
        where the reply starts, and where it ends when `last`. None when the clean took a
        mark: a rule read across the cut, and the piece is no piece."""
        first = not self._done
        out = self.clean(("" if first else _MARK) + text + ("" if last else _MARK))
        if not first:
            if not out.startswith(_MARK):
                return None
            out = out[1:]
        if not last:
            if not out.endswith(_MARK):
                return None
            out = out[:-1]
        return out

    def target(self) -> Tuple[str, bool]:
        """What may be shown now, and whether that is the whole reply."""
        if self.final is not None:
            return self.final, True
        shown = self._read(False)
        return (self.lead + shown if shown else ""), False

    def said(self) -> str:
        """Everything that arrived, cleaned, without the lead: what a reply cut short logs."""
        return self._read(True)

    def cut_off(self) -> str:
        """What a reply cut short ends as on screen."""
        if self.final is not None:
            return self.final
        said = self.said()
        return self.lead + said if said else ""


Unit = Tuple[int, int, float, float]  # start, end, begins, finishes


def _timed(units: List[Unit], target: str, now: float, pace: Pace, before: str = "") -> List[Unit]:
    """`target`'s units, each with when it begins and finishes. Units already timed keep
    their times by position, so a final text that differs from the streamed one in a
    detail (a citation marker) does not start the typing over. The target always ends on
    a whole unit: a streamed one is cut there (`TypingSource._read`), and cleaned of the
    space after. Units of `before`, the target timed last, that `target` begins with too
    are not read again, bar its last: what changes is near the end (a gap Line Spacing
    keeps only last), and the units before it are found by halving."""
    keep = bisect.bisect_left(units, True, hi=max(len(units) - 1, 0),
                              key=lambda unit: len(before) <= unit[1]
                              or not target.startswith(before[:unit[1] + 1]))
    if keep:
        at = units[keep - 1][1]
        ends = [unit[1] for unit in units[:keep]] + [at + end for end in unit_ends(target[at:])]
    else:
        ends = unit_ends(target)
    if target:
        if ends and not target[ends[-1]:].strip():
            ends[-1] = len(target)
        else:
            ends.append(len(target))
    timed: List[Unit] = units[:keep]
    for k in range(keep, len(ends)):
        end = ends[k]
        start = ends[k - 1] if k else 0
        if k < len(units):
            begins, finishes = units[k][2], units[k][3]
        else:
            begins = max(now, timed[k - 1][3]) if k else now
            takes = len(target[start:end].strip()) / pace.cps
            finishes = begins + min(max(takes, _UNIT_FLOOR), pace.max_delay)
        timed.append((start, end, begins, finishes))
    return timed


def _last_space(text: str, lo: int, hi: int) -> int:
    return max(text.rfind(' ', lo, hi), text.rfind('\n', lo, hi))


def _revealed(units: List[Unit], target: str, now: float, word: bool) -> int:
    """How many characters of `target` are shown at `now`."""
    n = 0
    for start, end, begins, finishes in units:
        if finishes <= now:
            n = end
            continue
        if word and begins < now:
            part = int((now - begins) / (finishes - begins) * (end - start))
            n = max(n, _last_space(target, start + 1, start + part + 1))
        break
    return n


def _next_change(units: List[Unit], target: str, n: int, now: float, word: bool) -> Optional[float]:
    """When what is shown next grows, or None when everything arrived is shown."""
    for start, end, begins, finishes in units:
        if finishes <= now:
            continue
        if word:
            space = _SPACE.search(target, max(n, start) + 1, end)
            if space:
                at = begins + (space.start() - start) / (end - start) * (finishes - begins)
                return max(at, now) + 0.01
        return finishes
    return None


class TypingPacer:
    """Shows a `TypingSource` at a `Pace`, one write at a time.

    The transport: `post(text, files, first)` sends a message (`first`: the reply's first,
    which a child bot sends as a Discord reply); `edit(target, text, files)` rewrites one --
    a message, or the placeholder's ID from `take` -- adding `files` to what it carries;
    `delete(target)` removes one. Each returns the message. `files()` makes the first
    message's attachments. `take()` hands over the turn's placeholder to become the first
    message, or None; `give_back(message)` makes the first message the placeholder again
    when its text is taken back. Without them, a post and a delete.

    `at_once`: nothing until the reply is final, then all of it in one write. A Live
    Preview's reply, which streams into the placeholder's preview meanwhile (`preview`).
    `edit_seconds`: the least time between writes, the transport's rate limit allowing.
    """

    def __init__(self, source: TypingSource, pace: Pace,
                 post: Callable[[str, Optional[list], bool], Awaitable[Any]],
                 edit: Callable[[Any, str, Optional[list]], Awaitable[Any]],
                 delete: Callable[[Any], Awaitable[Any]], *,
                 take: Optional[Callable[[], Awaitable[Any]]] = None,
                 give_back: Optional[Callable[[Any], Awaitable[Any]]] = None,
                 files: Optional[Callable[[], list]] = None, at_once: bool = False,
                 edit_seconds: float = TYPING_EDIT_SECONDS):
        self.at_once, self.edit_seconds = at_once, edit_seconds
        self.source, self.pace = source, pace
        self.post, self.edit, self.delete = post, edit, delete
        self.take, self.give_back, self.files = take, give_back, files
        self.messages: List[Any] = []
        #: Each message's text as last written, cursor included.
        self._written: List[str] = []
        #: What is shown, without the cursor.
        self.shown = ""
        #: No cursor on screen: the last write was the final one.
        self.bare = True
        #: The status line under the last message (`footnote`), if one shows.
        self._footnote: Optional[str] = None
        #: `/cancel` on a finished reply: the rest is shown in the next write.
        self.hurried = False
        self.limit = PROFILE_MESSAGE_MAX_LENGTH - typing_cursor_cost(pace.cursor, pace.emoji)

    def hurry(self) -> None:
        self.hurried = True
        self.source.changed.set()

    async def run(self) -> List[Any]:
        """Types the reply out; the messages it is in. Cancelled (a `/cancel`), it shows
        everything that arrived, with no cursor, before it stops. A message of it deleted
        by hand stops it too, with nothing more posted: the messages are returned as they
        stand, dead one included, so the turn they are logged on is deleted whole
        (`on_turn_messages_deleted`)."""
        try:
            return await self._run()
        except _Deleted:
            return self.messages
        except asyncio.CancelledError:
            try:
                await asyncio.shield(self._render(self.source.cut_off(), True))
            except Exception as e:
                print(f"Typing could not settle a reply cut short: {e}")
            raise

    async def _run(self) -> List[Any]:
        source, pace = self.source, self.pace
        epoch = source.epoch
        units: List[Unit] = []
        before = ""
        last_write: Optional[float] = None
        while True:
            if source.epoch != epoch:
                epoch = source.epoch
                units = []
                await self._take_back()
            source.changed.clear()
            target, whole = (("", False) if self.at_once and source.final is None
                             else source.target())
            now = clock()
            units, before = _timed(units, target, now, pace, before), target
            n = (len(target) if self.at_once or (whole and self.hurried)
                 else _revealed(units, target, now, pace.word))
            done = whole and n >= len(target)
            wanted = target[:n] != self.shown or (done and not self.bare)
            if wanted and (last_write is None or now >= last_write + self.edit_seconds):
                await self._render(target[:n], done)
                last_write = clock()
                wanted = False
            if done and not wanted:
                return self.messages
            # Written or not, the next write waits out the interval.
            due = None if wanted else _next_change(units, target, n, now, pace.word)
            if last_write is not None and (wanted or due is not None):
                due = max(due or 0.0, last_write + self.edit_seconds)
            await self._pause(due, epoch)

    async def _pause(self, due: Optional[float], epoch: int) -> None:
        source = self.source
        if due is None:
            await source.changed.wait()
            if source.epoch == epoch and source.final is None:
                await sleep(_IDLE_GATHER)
            return
        # A `hurry` ends this wait once; the wait for the edit interval that follows it holds.
        hurried = self.hurried
        while (left := due - clock()) > 0 and source.epoch == epoch and self.hurried == hurried:
            await sleep(min(left, _TAKE_BACK_CHECK))

    async def _render(self, text: str, final: bool) -> None:
        parts = list(_yield_message_chunks(text, self.limit)) if text else []
        for i, part in enumerate(parts):
            wire = part if final or i < len(parts) - 1 else apply_typing_cursor(
                part, self.pace.cursor, self.pace.emoji)
            if i < len(self.messages):
                if self._written[i] != wire:
                    self.messages[i] = await self._edit(self.messages[i], wire)
                    self._written[i] = wire
                continue
            first = i == 0
            placeholder = await self.take() if first and self.take else None
            files = self.files() if first and self.files else None
            if placeholder is None:
                message = await self.post(wire, files, first)
            else:
                try:
                    message = await self.edit(placeholder, wire, files)
                except Exception as e:
                    # Deleted by hand, most likely: post instead, and take down whatever is left.
                    print(f"Typing could not write into the placeholder ({e}); posting instead.")
                    await self._quietly(self.delete(placeholder))
                    message = await self.post(wire, self.files() if self.files else None, first)
            self.messages.append(message)
            self._written.append(wire)
        while len(self.messages) > len(parts):
            self._written.pop()
            await self._quietly(self.delete(self.messages.pop()))
        self.shown, self.bare = text, final

    async def _edit(self, message: Any, text: str) -> Any:
        """An edit that fails is reported and passed over: the next one carries the text.
        Bar a deleted message, which no later edit reaches."""
        try:
            return await self.edit(message, text, None) or message
        except Exception as e:
            if getattr(e, "code", None) == _UNKNOWN_MESSAGE:
                raise _Deleted() from e
            print(f"Typing edit failed: {e}")
            return message

    async def _take_back(self) -> None:
        messages, self.messages, self._written = self.messages, [], []
        self.shown, self.bare = "", True
        for message in messages[1:]:
            await self._quietly(self.delete(message))
        if messages:
            await self._quietly(self.give_back(messages[0]) if self.give_back
                                else self.delete(messages[0]))

    @staticmethod
    async def _quietly(step: Awaitable[Any]) -> None:
        try:
            await step
        except Exception as e:
            print(f"Typing could not take a message back: {e}")

    async def attach(self, files: list) -> Any:
        """Adds `files` to the first message, by an edit: speech, made once the text is final.
        The message as edited; raises as the edit does."""
        if not self.messages:
            return None
        self.messages[0] = await self.edit(self.messages[0], self._written[0], files) or self.messages[0]
        if len(self.messages) == 1:
            self._footnote = None
        return self.messages[0]

    async def footnote(self, line: Optional[str]) -> None:
        """`line` under the reply's last message, or None to take it off: the status of a
        step still running once the reply shows (speech), as the placeholder showed it. The
        last message, where the reader is and which has room; skipped where it would not fit."""
        if not self.messages or (line is None and self._footnote is None):
            return
        i = len(self.messages) - 1
        text = self._written[i] if line is None else f"{self._written[i]}\n{line}"
        if len(text) > PROFILE_MESSAGE_MAX_LENGTH:
            return
        try:
            self.messages[i] = await self.edit(self.messages[i], text, None) or self.messages[i]
            self._footnote = line
        except Exception as e:
            print(f"Typing could not write its status line: {e}")
