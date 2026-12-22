"""A channel session's live state: three parts, three lifetimes.

`SessionConfig` is what the blueprint persists. Each field's default is what an absent key
in a stored blueprint reads as, so a setting a session never changed follows whatever
ships next, and nothing is written for it that was not written before.

`SessionRuntime` is handles and flags that live only in this process and outlast an
eviction: the worker, its queue, the busy flags, and the bookkeeping of a round.

`Session` holds the cast, the log and its persistence bookkeeping. `dehydrate` is the one
place that knows what leaves memory with the log -- the sweep used to pop those keys by
hand, and a key added without a pop outlived its log.

`GlobalChatSession` is a `/chat` card's: a log and the card's reply round.
"""
import asyncio
import time
from dataclasses import dataclass, field, fields
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import orjson as json

from ..utils.constants import DEFAULT_CAST_POLICY, ROUND_SETTLE_TYPING_SECONDS, SESSION_BUSY_FLAGS


@dataclass(slots=True, eq=False)
class SessionConfig:
    """A session's settings, as its blueprint stores them."""
    owner_id: Optional[int] = None
    type: str = "multi"
    session_prompt: Optional[str] = None
    session_mode: str = "sequential"
    proactivity: Dict[str, Any] = field(default_factory=dict)
    # Absent is off: see session_history.compaction_enabled.
    compaction: Dict[str, Any] = field(default_factory=dict)
    critic: Dict[str, Any] = field(default_factory=dict)
    # Absent means CLOSED: a blueprint written before this field existed keeps the
    # admin-only access it was configured under.
    cast_policy: str = DEFAULT_CAST_POLICY
    # Absent means started (`SessionManager.is_started`); only a new shell writes False.
    started: bool = True
    audio_mode: str = "off"
    max_responses: int = 10
    # Sparse: a value the Settle Window never set reads the shipped constant.
    settle: Dict[str, Any] = field(default_factory=dict)
    name_wakewords: bool = True
    server_context: bool = True
    # Off: no reader in this session sees a time -- `session_history.timestamps_shown`.
    timestamps: bool = True
    # Sparse: None is unset, read as ANIMATED_IMAGE_MODES' first.
    animated_images: Optional[str] = None
    content_policy: bool = True
    features: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_blueprint(cls, blueprint: Dict[str, Any]) -> "SessionConfig":
        """The one reading of a blueprint. Boot, hydration, the `/session` shell and
        a branch each listed these by hand once, and a setting one of them left out saved,
        showed and worked, then reverted on the next restart.

        A copy: shared with the cached server index, a setting edited in place
        (`proactivity`, `compaction`, `settle`) changed the index too, so the save saw no
        difference and wrote nothing. `tests/test_session_persistence.py`.
        """
        names = {f.name for f in fields(cls)} - {"type"}
        config = cls(**json.loads(json.dumps({k: v for k, v in blueprint.items() if k in names})))
        # A stored null reads as absent: every reader took `or {}` against it, and one
        # that forgot would have raised.
        for name in _DICT_SETTINGS:
            if getattr(config, name) is None:
                setattr(config, name, {})
        return config

    def to_blueprint(self) -> Dict[str, Any]:
        """The settings `_blueprint` saves, sharing this config's dicts: it copies."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["type"] = "multi"
        for name in ("started", "name_wakewords", "server_context", "timestamps", "content_policy"):
            out[name] = bool(out[name])
        return out


_DICT_SETTINGS = ("proactivity", "compaction", "critic", "settle", "features")


@dataclass(slots=True, eq=False)
class SessionRuntime:
    """What only this process knows of a session, kept across an eviction."""
    task_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    worker_task: Optional[asyncio.Task] = None
    # SESSION_BUSY_FLAGS: each holds the channel while it is set. `busy` reads them.
    is_running: bool = False
    is_regenerating: bool = False
    is_purging: bool = False
    is_whispering: bool = False
    is_memorising: bool = False
    is_compacting: bool = False
    #: Whispers queued behind a busy channel; eviction treats them as busy too.
    whisper_waiting: int = 0
    last_bot_message_id: Optional[int] = None
    last_speaker_key: Optional[Tuple[int, str]] = None
    #: (profile order, index of the seat speaking) while a round runs.
    round_order: Optional[Tuple[List[Dict[str, Any]], int]] = None
    in_flight: List[Dict[str, Any]] = field(default_factory=list)
    regen_tasks: Dict[int, asyncio.Task] = field(default_factory=dict)
    #: Made on first use: a deque is ~0.6 KB, and most sessions never regenerate.
    regen_line: Optional[Deque[Any]] = None
    pending_reactions: Dict[Any, Any] = field(default_factory=dict)
    queued_reaction_triggers: Set[Tuple[int, str]] = field(default_factory=set)
    #: Triggers taken off `task_queue` this round. A message is logged only when the round
    #: reads it, so until then this is the one place /cancel can find it. Cleared when the
    #: round ends.
    in_hand: List[Any] = field(default_factory=list)
    #: user id -> [first seen, last seen], monotonic.
    typing: Dict[int, List[float]] = field(default_factory=dict)
    #: Per seat, at most: a repeated-phrase constraint still in force, Full mode's notes on
    #: its last reply (`CriticNotes`), and the review writing them.
    critic_cache: Dict[Any, Any] = field(default_factory=dict)
    critic_notes: Dict[Any, Any] = field(default_factory=dict)
    critic_tasks: Dict[Any, asyncio.Task] = field(default_factory=dict)
    pending_image_gen_data: Optional[Dict[str, Any]] = None
    pending_turn_deletions: Dict[str, Any] = field(default_factory=dict)
    pending_turn_deletion_task: Optional[asyncio.Task] = None
    #: Candidates a failed fold needs before it is tried again; 0 is "no wait".
    compaction_retry_at: float = 0.0
    #: The background fold (`start_compaction`), None while there is none. Not a busy flag:
    #: rounds run while it writes. Eviction waits on it.
    fold_task: Optional[asyncio.Task] = None
    #: Its finished synopsis (`WrittenFold`), until it is placed between rounds.
    ready_fold: Optional[Any] = None

    def busy(self, ignore: Optional[str] = None) -> bool:
        """Whether any SESSION_BUSY_FLAGS holds the channel, bar `ignore` (the caller's own)."""
        return any(getattr(self, flag) for flag in SESSION_BUSY_FLAGS if flag != ignore)


@dataclass(slots=True, eq=False)
class Session:
    """A channel session. Identity is the object: `eq=False`, as a dict compared by value
    would have matched any other session with the same settings."""
    profiles: List[Dict[str, Any]] = field(default_factory=list)
    config: SessionConfig = field(default_factory=SessionConfig)
    runtime: SessionRuntime = field(default_factory=SessionRuntime)
    #: Empty while dehydrated; `is_hydrated` says whether it is the log or a placeholder.
    unified_log: List[Dict[str, Any]] = field(default_factory=list)
    is_hydrated: bool = False
    #: `cold file == unified_log[:log_cold_len]` (CLAUDE.md, Persistence).
    log_cold_len: int = 0
    #: The server the session is filed under, once found (`_session_server`).
    home: Optional[str] = None
    # Derived from the log, and dropped with it.
    pending_whispers: Dict[Tuple[int, str], List[Dict[str, Any]]] = field(default_factory=dict)
    cancelled_reaction_triggers: Set[Tuple[int, str]] = field(default_factory=set)
    deleted_unlogged_messages: Set[int] = field(default_factory=set)

    def dehydrate(self) -> None:
        """Drop the log and everything derived from it. The next hydration re-reads the
        log from disk and re-derives the rest; cancellations only matter to a queued
        trigger, and dropping them is what bounds the set for an abandoned session."""
        self.is_hydrated = False
        self.unified_log = []
        # Meaningless without the log it indexes, and stale if the session rehydrates
        # from a file another process has since rewritten.
        self.log_cold_len = 0
        self.pending_whispers = {}
        self.cancelled_reaction_triggers = set()
        self.deleted_unlogged_messages = set()

    @classmethod
    def of(cls, **flat: Any) -> "Session":
        """A session from flat field names, each routed to the part that declares it."""
        parts = {}
        for part in (cls, SessionConfig, SessionRuntime):
            names = {f.name for f in fields(part)}
            parts[part] = {k: flat.pop(k) for k in list(flat) if k in names}
        if flat:
            raise TypeError(f"not session fields: {sorted(flat)}")
        top = parts[cls]
        top.setdefault("config", SessionConfig(**parts[SessionConfig]))
        top.setdefault("runtime", SessionRuntime(**parts[SessionRuntime]))
        return cls(**top)


def session_from_blueprint(blueprint: Dict[str, Any], profiles: List[Dict[str, Any]]) -> Session:
    """A dehydrated session restored from `blueprint`, seating `profiles`. Its first
    trigger loads the log (`_ensure_session_hydrated`)."""
    return Session(profiles=profiles, config=SessionConfig.from_blueprint(blueprint))


@dataclass(slots=True, eq=False)
class GlobalChatSession:
    """One Global Chat conversation. Only the log is persisted; the rest is the round being
    gathered -- who has queued a reply, who is still writing, and the wait before it plays --
    and the card showing it.

    `card` is the message the card is drawn on, last posted or pressed: a press on any card
    adopts it, so it is learnt again after a restart. `settle_task` waits for the queue to
    settle (`GlobalChatCard.settle`); `round_task` is the round, until its reply lands:
    what Cancel stops, and one round at a time."""
    unified_log: List[Dict[str, Any]] = field(default_factory=list)
    pending_queue: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    #: user id -> when they pressed Reply, monotonic. Read through `writing`.
    writers: Dict[int, float] = field(default_factory=dict)
    #: When a reply was last queued, monotonic: the quiet gap runs from here.
    queued_at: float = 0.0
    is_locked: bool = True
    card: Optional[Any] = None
    settle_task: Optional[asyncio.Task] = None
    round_task: Optional[asyncio.Task] = None
    #: What the running round has drawn over the log (its placeholder and status), so a
    #: redraw mid-round -- someone pressing Reply -- draws it too rather than the last reply.
    drawing: Optional[Dict[str, Any]] = None

    def writing(self) -> Dict[int, float]:
        """Who has the reply box open. Discord says nothing when a box is closed unsent,
        so a box open longer than the typing wait counts as given up."""
        now = time.monotonic()
        self.writers = {u: t for u, t in self.writers.items() if now - t < ROUND_SETTLE_TYPING_SECONDS}
        return self.writers
