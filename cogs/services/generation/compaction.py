import asyncio
import time
import uuid
import datetime
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Tuple, Union

from ...utils.constants import (
    COMPACTION_ATTEMPT_SECONDS, COMPACTION_CHAIN_SECONDS, COMPACTION_OUTPUT_TOKENS,
    COMPACTION_CHUNK_DEFAULT, COMPACTION_CHUNK_MIN, COMPACTION_MAX_CHUNK_RATIO,
    COMPACTION_SYNOPSIS_WORDS_DEFAULT, COMPACTION_SYNOPSIS_WORDS_MAX,
    COMPACTION_SYNOPSIS_WORDS_MIN, COMPACTION_THRESHOLD_DEFAULT, COMPACTION_THRESHOLD_MAX,
    COMPACTION_THRESHOLD_MIN, COMPACTION_WORDS_PER_FACT, DEFAULT_SESSION_SYNOPSIS_PROMPT,
    DEFAULT_SESSION_SYNOPSIS_USER_PROMPT, GREEDY_SAMPLING, SESSION_BUSY_FLAGS,
    COMPACT_KEEP_DEFAULT, COMPACT_PASS_MAX_CHARS, COMPACT_RUN_DEADLINE_SECONDS,
    FOLD_LAND_POLL_SECONDS, PURGE_BUSY_WAIT_TIMEOUT_SECONDS,
)

#: Says how far a manual compaction has got, to whoever is watching its status.
Progress = Callable[[str], Awaitable[None]]


async def _no_progress(_text: str) -> None:
    pass
from ...utils.helpers import (_format_api_error, restamp_turn, resolve_thinking_params, session_slot_settings,
                              turn_posted_at)
from ...managers.session_manager import intern_turn
from ...managers.session_history import compaction_enabled, reader_clock, reply_tags, turn_lookup, with_reply
from ..api_service import key_state_failure
from ...managers.session_state import Session

#: What the settings modal wrote into every session it saved, typed or not: the shipped
#: pair of the day, seeded rather than resolved. Read as unset, so those sessions follow
#: the shipped chain like the rest instead of staying on nova-micro for good.
_SEEDED_MODELS = {"model": "OPENROUTER/amazon/nova-micro-v1",
                  "fallback_model": "GOOGLE/gemini-2.5-flash-lite"}


def _synopsis_cap(thinking: Dict[str, Any]) -> Optional[int]:
    """COMPACTION_OUTPUT_TOKENS plus any token budget, at low thinking or lighter. None,
    the shared cap, above that: reasoning counts as output, and alone could run past it."""
    if str(thinking.get("thinking_level") or "high").lower() not in ("low", "minimal", "none"):
        return None
    return COMPACTION_OUTPUT_TOKENS + max(0, int(thinking.get("thinking_budget") or 0))


def compaction_model_config(session: Session) -> Dict[str, Optional[str]]:
    """The session's own summariser choice, None where it made none, for
    `model_chain(this, "compaction_model", ...)`: unchosen, the synopsis's shipped chain under
    the session owner's preference. A Primary and a Fallback, never a third model.
    """
    raw = session.config.compaction or {}
    chosen = {key: (str(raw.get(key) or "").strip() or None) for key in _SEEDED_MODELS}
    return {slot: None if chosen[key] == _SEEDED_MODELS[key] else chosen[key]
            for key, slot in (("model", "compaction_model"), ("fallback_model", "compaction_fallback_model"))}


def resolve_compaction_settings(session: Session) -> Dict[str, Any]:
    """The session's compaction config, clamped to something that can actually run.

    Session config is user-entered and persisted, so a value that was valid when it was
    written may not be now -- and a chunk that swallows its own threshold would compact
    the whole transcript on the first pass and then have nothing left to summarise
    against. Clamping here rather than at the modal means old sessions and hand-edited
    blueprints get the same guarantees.
    """
    raw = session.config.compaction or {}

    threshold = raw.get("threshold", COMPACTION_THRESHOLD_DEFAULT)
    try:
        threshold = int(threshold)
    except (TypeError, ValueError):
        threshold = COMPACTION_THRESHOLD_DEFAULT
    threshold = max(COMPACTION_THRESHOLD_MIN, min(COMPACTION_THRESHOLD_MAX, threshold))

    chunk = raw.get("chunk", COMPACTION_CHUNK_DEFAULT)
    try:
        chunk = int(chunk)
    except (TypeError, ValueError):
        chunk = COMPACTION_CHUNK_DEFAULT
    # Never fold away the whole window: something has to survive for the next round to
    # read, and for the next synopsis to be written against.
    chunk = max(COMPACTION_CHUNK_MIN, min(chunk, int(threshold * COMPACTION_MAX_CHUNK_RATIO)))

    words = raw.get("max_words", COMPACTION_SYNOPSIS_WORDS_DEFAULT)
    try:
        words = int(words)
    except (TypeError, ValueError):
        words = COMPACTION_SYNOPSIS_WORDS_DEFAULT
    words = max(COMPACTION_SYNOPSIS_WORDS_MIN, min(COMPACTION_SYNOPSIS_WORDS_MAX, words))

    return {
        "enabled": compaction_enabled(session),
        "threshold": threshold,
        # Due sooner once the channel is quiet -- see `_plan_compaction`.
        "idle_threshold": min(threshold, chunk + COMPACT_KEEP_DEFAULT),
        "chunk": chunk,
        "max_words": words,
    }


class WrittenFold(NamedTuple):
    """A synopsis written and not yet in the log: the turns it folds, what each said when it
    was read, and the synopsis it carries forward. `_place_fold` checks all three."""
    turns: List[Dict[str, Any]]
    said: List[Optional[str]]
    previous: Optional[str]
    synopsis: str


class SessionCompactionMixin:
    """Rolling synopsis: folds the oldest public turns of a long session into one
    `<session_synopsis>` block so the scene stays coherent past the STM window.

    Three properties this deliberately holds to:

    *Only public turns are eligible.* Whispers and private responses are per-participant
    by construction -- `build_history_for_participant` shows each profile only its own.
    One shared synopsis cannot represent them without telling every profile what another
    was told privately, so they are skipped as sources and left visible as turns.

    *Compaction hides, it does not delete.* Folded turns stay in `unified_log` under a
    `compacted` flag. The audit view, `/regenerate`, message-delete cleanup and LTM all
    keep working on the full transcript, and turning compaction off restores it.

    *`compacted` is not `is_hidden`.* Mute (`is_hidden`) retracts a turn, which is why
    the pending-whisper derivation skips hidden turns -- a retracted answer should make
    its whisper pending again. A compacted turn still happened, so it must keep stopping
    that backwards walk, or every session would re-inject whispers it answered hours ago.
    """

    def _compaction_settings(self, session: Session) -> Dict[str, Any]:
        return resolve_compaction_settings(session)

    @staticmethod
    def _compactable_indices(unified_log: List[Dict]) -> List[int]:
        """Positions of the public turns a synopsis may be built from, oldest first."""
        return [
            i for i, turn in enumerate(unified_log)
            if not turn.get("type")
            and not turn.get("compacted")
            and not turn.get("is_hidden")
        ]

    @staticmethod
    def _latest_synopsis(unified_log: List[Dict], before_index: Optional[int] = None) -> Optional[str]:
        limit = len(unified_log) if before_index is None else before_index
        for i in range(limit - 1, -1, -1):
            if unified_log[i].get("type") == "synopsis":
                return (unified_log[i].get("content") or "").strip() or None
        return None

    def _plan_compaction(self, session: Session,
                         idle: bool = False) -> Optional[Tuple[List[int], Dict[str, Any]]]:
        """The indices to fold this pass, or None if the session is not due.

        Due at `threshold` live turns at a round's end. `idle` -- the eviction sweep, the
        session quiet for five minutes -- is due sooner, at `idle_threshold` (a chunk plus
        COMPACT_KEEP_DEFAULT), so a session with pauses folds while nobody waits on the
        summariser and the provider's prompt cache has gone cold anyway. Never later than
        `threshold`: the default STM window equals it (`CHATBOT_MEMORY_LENGTH`), and a turn
        past both the window and the synopsis is read by nobody.

        Returns positions rather than turn objects because the synopsis has to be
        inserted at the end of the folded range to keep the transcript chronological.
        """
        settings = self._compaction_settings(session)
        if not settings["enabled"]:
            return None

        unified_log = session.unified_log
        if not unified_log:
            return None

        candidates = self._compactable_indices(unified_log)
        if len(candidates) < settings["idle_threshold" if idle else "threshold"]:
            return None
        # Backing off after a failure. On a server where neither summariser can run,
        # every round end used to spend both attempts again, for the life of the session.
        if len(candidates) < session.runtime.compaction_retry_at:
            return None

        return candidates[:settings["chunk"]], settings

    async def _run_session_compaction(self, channel_id: int, *, idle: bool = False) -> bool:
        """Fold this session's oldest public turns into a synopsis. True if it ran.

        Nothing holds the channel while the summariser writes: a round used to wait up to
        COMPACTION_CHAIN_SECONDS behind it, showing nothing. What does need a still log is
        placing it -- inserting a turn shifts every index after it, and `batch_start_index`
        is captured at round start -- so that waits for the channel, or for the round
        running to end and place it itself (`_land_fold`), which a busy channel needs: it
        is never seen idle from here.
        """
        session = self.cog.multi_profile_channels.get(channel_id)
        if not session or not session.is_hydrated:
            return False
        plan = self._plan_compaction(session, idle)
        if plan is None:
            return False
        indices, settings = plan
        runtime = session.runtime

        fold = await self._write_fold(channel_id, session, indices, settings)
        if not fold:
            # Tried again once another fold's worth of public turns has built up. Held in
            # memory only: a restart is a fair moment to try again. A fold of nothing
            # waits too, or the idle sweep would retry it every minute and never evict.
            runtime.compaction_retry_at = (
                len(self._compactable_indices(session.unified_log or [])) + settings["chunk"])
            return False
        runtime.compaction_retry_at = 0.0

        runtime.ready_fold = fold
        while runtime.ready_fold is fold and runtime.busy():
            await asyncio.sleep(FOLD_LAND_POLL_SECONDS)
        if runtime.ready_fold is not fold:
            return True
        # No await since that check, so nothing can have captured a position.
        runtime.is_compacting = True
        try:
            return await self._land_fold(channel_id, session)
        finally:
            runtime.is_compacting = False

    def start_compaction(self, channel_id: int, session: Session, *, idle: bool = False) -> bool:
        """Folds a session in the background if it is due. True if started.

        Called at a round's end, and `idle` by the eviction sweep on a quiet session,
        which it leaves in memory while `fold_task` is set. One at a time.
        """
        runtime = session.runtime
        if runtime.fold_task or not session.is_hydrated or self._plan_compaction(session, idle) is None:
            return False

        async def fold():
            try:
                await self._run_session_compaction(channel_id, idle=idle)
            except Exception as e:
                # Raised rather than failed: retried every minute, it would also keep the
                # session from ever being evicted. Until a restart, as a failure waits.
                runtime.compaction_retry_at = float("inf")
                print(f"[Compaction] Fold failed for channel {channel_id}: {e}")
            finally:
                runtime.fold_task = None

        runtime.fold_task = task = asyncio.create_task(fold())
        self.cog.background_tasks.add(task)
        task.add_done_callback(self.cog.background_tasks.discard)
        return True

    async def _land_fold(self, channel_id: int, session: Session) -> bool:
        """Put the synopsis waiting for this session in its log and save it. True if one
        went in. The caller holds the channel, between rounds."""
        fold, session.runtime.ready_fold = session.runtime.ready_fold, None
        # Switched off, ended or evicted while it was written: nobody would read it.
        if (not fold or not session.is_hydrated or not compaction_enabled(session)
                or self.cog.multi_profile_channels.get(channel_id) is not session
                or not self._place_fold(session, fold)):
            return False
        await self._flush_folds(channel_id, session)
        return True

    @staticmethod
    def _fold_text(turn: Dict[str, Any], clock, tags, find) -> str:
        """A turn as the summariser reads it: what was said, what it replied to, and the
        page it linked.

        The page travels beside the turn rather than in it (see `keep_url_context`), and
        a folded turn is never shown again -- so a synopsis written from `content` alone
        remembered that a link was posted and nothing of what it said.
        """
        text = with_reply(restamp_turn(turn.get("content") or "", turn_posted_at(turn), clock),
                          turn, clock, tags, find).strip()
        if turn.get("url_context"):
            text += f"\n<document_context>\n{turn['url_context']}\n</document_context>"
        return text

    async def _write_fold(self, channel_id: int, session: Session, indices: List[int],
                          settings: Dict[str, Any]) -> Union[WrittenFold, int, None]:
        """The synopsis of the turns at `indices`, not yet in the log. 0 when there was
        nothing to summarise, None when the summariser failed."""
        unified_log = session.unified_log
        turns = [unified_log[i] for i in indices]
        said = [turn.get("content") for turn in turns]
        # One clock for a synopsis the whole cast shares: the session owner's. Stored
        # turns carry each speaker's own, and a date read across two zones is wrong.
        clock = reader_clock(session, self.cog.user_settings.user_timezone(session.config.owner_id))
        tags, find = reply_tags(turns), turn_lookup(unified_log)
        transcript = "\n".join(text for text in (self._fold_text(t, clock, tags, find) for t in turns) if text)
        if not transcript.strip():
            return 0

        previous = self._latest_synopsis(unified_log, before_index=indices[0])
        synopsis = await self._generate_synopsis(channel_id, session, transcript, previous, settings)
        return WrittenFold(turns, said, previous, synopsis) if synopsis else None

    async def _fold(self, channel_id: int, session: Session, indices: List[int],
                    settings: Dict[str, Any]) -> Optional[int]:
        """One pass of a manual compact, which holds `is_compacting` throughout: write the
        synopsis of the turns at `indices` and place it. How many were folded; 0 for
        nothing, None when the summariser failed. Saving is the caller's."""
        fold = await self._write_fold(channel_id, session, indices, settings)
        if not fold:
            return fold
        # A round stops waiting on `is_compacting` after WHISPER_BUSY_WAIT_TIMEOUT_SECONDS,
        # and a synopsis inserted now would shift every position it captured.
        if session.runtime.busy('is_compacting'):
            return 0
        return self._place_fold(session, fold)

    def _place_fold(self, session: Session, fold: WrittenFold) -> int:
        """Hide the turns `fold` covers behind its synopsis. How many; 0 when the log moved on.

        By the turns themselves, never the positions it was planned from: rounds ran while
        it was written. One of them deleted, muted, reworded or folded by /compact since, or
        the synopsis before them gone, and this one repeats what is no longer so: dropped,
        and planned again at the next round's end.
        """
        unified_log = session.unified_log
        at = {id(turn): i for i, turn in enumerate(unified_log)}
        if any(id(turn) not in at or turn.get("compacted") or turn.get("is_hidden")
               or turn.get("content") != said for turn, said in zip(fold.turns, fold.said)):
            return 0
        if self._latest_synopsis(unified_log, before_index=at[id(fold.turns[0])]) != fold.previous:
            return 0

        marked_ids = [turn.get("turn_id") for turn in fold.turns]
        for turn in fold.turns:
            turn["compacted"] = True
        marked = len(marked_ids)

        synopsis_turn = intern_turn({
            "turn_id": str(uuid.uuid4()),
            "type": "synopsis",
            "is_user": False,
            "speaker_pid": "SYSTEM",
            "message_ids": [],
            "content": fold.synopsis,
            "covers": marked,
            # Which turns it folded, so deleting one of them can find this synopsis --
            # see turn_deletion. Left off when a folded turn has no id to name, and that
            # synopsis is then found by position like the ones written before this.
            **({"covers_turn_ids": marked_ids} if all(marked_ids) else {}),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })
        # After the last folded turn, so the synopsis sits where the range it replaces
        # used to be rather than after conversation that came later.
        unified_log.insert(at[id(fold.turns[-1])] + 1, synopsis_turn)
        return marked

    async def _flush_folds(self, channel_id: int, session: Session):
        # Structural: the flags land on turns anywhere in the log, including ones already
        # sealed into the cold segment, and an insert or removal shifts the tail boundary.
        session.log_cold_len = 0
        await self.cog.session_manager.flush_session(
            (channel_id, None, None), session.config.type, structural=True)

    async def manual_compaction(self, channel_id: int, *, undo: bool = False,
                                keep: int = COMPACT_KEEP_DEFAULT,
                                progress: Progress = _no_progress) -> str:
        """`/compact` and the session editor's Compaction buttons: fold now, or unfold everything.

        Returns what to tell whoever asked. Claims the channel for the whole run, as
        /memorise does: a round captures `batch_start_index` when it starts, and a
        synopsis inserted under it would shift every turn that round is about to read.
        `progress` hears each wait and each pass, so a long run does not look stalled.
        """
        session = self.cog.multi_profile_channels.get(channel_id)
        if not session:
            return "There is no session in this channel."
        if not session.is_hydrated:
            session = await self.cog.session_manager._ensure_session_hydrated(
                channel_id, session.config.type)
            if not session:
                return "Could not load this session's transcript."
        if session.runtime.busy():
            await progress("Waiting for the current round to finish...")
        if not await self.cog.session_manager._wait_for_session_flags(
                session, SESSION_BUSY_FLAGS, PURGE_BUSY_WAIT_TIMEOUT_SECONDS):
            return (f"The session is still busy after {int(PURGE_BUSY_WAIT_TIMEOUT_SECONDS)}s. "
                    "Nothing was changed \u2014 try again in a moment.")
        session.runtime.is_compacting = True
        try:
            if undo:
                return await self._unfold_all(channel_id, session)
            return await self._fold_all(channel_id, session, keep, progress)
        finally:
            session.runtime.is_compacting = False

    async def _fold_all(self, channel_id: int, session: Session, keep: int,
                        progress: Progress = _no_progress) -> str:
        """Fold every public turn but the newest `keep`, in passes of bounded size, starting
        none after COMPACT_RUN_DEADLINE_SECONDS."""
        settings = self._compaction_settings(session)
        folded, failed, out_of_time = 0, False, False
        deadline = time.monotonic() + COMPACT_RUN_DEADLINE_SECONDS
        while True:
            log = session.unified_log or []
            candidates = self._compactable_indices(log)
            foldable = candidates[:max(0, len(candidates) - keep)]
            if not foldable:
                break
            if time.monotonic() > deadline:
                out_of_time = True
                break
            await progress(f"Folding the conversation into its synopsis... {folded} turn(s) so far, "
                           f"{len(foldable)} to go.")
            # Oldest first, up to the size cap, and always at least one turn: a single
            # turn over the cap -- a long pasted file -- is still a turn to fold.
            indices, size = [], 0
            for i in foldable:
                turn = log[i]
                size += len(turn.get("content") or "") + len(turn.get("url_context") or "")
                if indices and size > COMPACT_PASS_MAX_CHARS:
                    break
                indices.append(i)
            count = await self._fold(channel_id, session, indices, settings)
            if count is None:
                failed = True
            if not count:
                break
            folded += count

        if not folded:
            if failed:
                return "The summariser could not run, so nothing was folded."
            live = len(self._compactable_indices(session.unified_log or []))
            return f"Nothing to fold: the session has {live} live turn(s), and the newest {keep} are kept."

        session.runtime.compaction_retry_at = 0.0
        notes = []
        if not settings["enabled"]:
            # Folded turns are hidden, and the synopsis sent, only while it is on. Left
            # off, this would have paid for a synopsis nobody reads and hidden nothing.
            session.config.compaction["enabled"] = True
            self.cog.session_manager._save_multi_profile_sessions()
            notes.append("The rolling synopsis was off and is now on, or the synopsis would never be sent.")
        await self._flush_folds(channel_id, session)

        remaining = len(self._compactable_indices(session.unified_log))
        message = f"Folded {folded} turn(s) into the session synopsis; {remaining} live turn(s) remain."
        if failed:
            message += " The summariser failed partway, so some of those were meant to be folded too."
        if out_of_time:
            message += " It stopped there to finish within Discord's time limit; run it again to fold the rest."
        return " ".join([message, *notes])

    async def _unfold_all(self, channel_id: int, session: Session) -> str:
        """Unfold every folded turn and drop every synopsis block, back to the transcript."""
        log = session.unified_log or []
        folded = [turn for turn in log if turn.get("compacted")]
        synopses = sum(1 for turn in log if turn.get("type") == "synopsis")
        if not folded and not synopses:
            return "Nothing in this session is folded."
        for turn in folded:
            del turn["compacted"]
        # In place: whatever holds this list keeps seeing the session's log.
        log[:] = [turn for turn in log if turn.get("type") != "synopsis"]
        session.runtime.compaction_retry_at = 0.0
        await self._flush_folds(channel_id, session)

        message = f"Unfolded {len(folded)} turn(s) and removed {synopses} synopsis block(s)."
        settings = self._compaction_settings(session)
        if settings["enabled"]:
            message += (f" The rolling synopsis is still on, so it folds {settings['chunk']} again at a "
                        f"round's end whenever {settings['threshold']} or more turns are live, or once "
                        f"{settings['idle_threshold']} are and the channel goes quiet. Turn it off "
                        "under Compaction in `/session` to keep them.")
        return message

    async def _generate_synopsis(self, channel_id: int, session: Session, transcript: str,
                                 previous: Optional[str], settings: Dict[str, Any]) -> Optional[str]:
        channel = self.cog.bot.get_channel(channel_id)
        guild_id = channel.guild.id if channel and getattr(channel, 'guild', None) else 0
        if not guild_id:
            return None

        system_instruction = self.cog.global_prompts.get(
            "SESSION_SYNOPSIS", DEFAULT_SESSION_SYNOPSIS_PROMPT
        ).format(max_words=settings["max_words"],
                 max_facts=settings["max_words"] // COMPACTION_WORDS_PER_FACT)

        previous_block = f"Synopsis of everything before this excerpt:\n{previous}\n\n" if previous else ""
        user_prompt = self.cog.global_prompts.get(
            "SESSION_SYNOPSIS_USER", DEFAULT_SESSION_SYNOPSIS_USER_PROMPT
        ).format(previous_synopsis=previous_block, transcript=transcript)

        # A synopsis replaces the one before it, so a reply cut off mid-sentence, or one that
        # dropped the Standing facts the previous one carried, loses them for good (the free
        # router did both in `prod_tests/synopsis_drift_live.py`). Raised, so the next model
        # in the chain gets a go and, failing that, the turns wait unfolded. The first pass too:
        # its excerpt's facts are hidden once folded, and a refusal written as text has no list.
        keeps_list = "standing facts:" in system_instruction.casefold()

        # Wall time, for each model and for the chain: see COMPACTION_CHAIN_SECONDS. A
        # timeout is transient to `run_with_fallback`, so the next model still gets a go.
        ends = time.monotonic() + COMPACTION_CHAIN_SECONDS
        # The session's own Thinking and Hosts over the bot owner's System Models tab.
        slot_settings = session_slot_settings(self.cog, "compaction", session.config.compaction,
                                              session.config.owner_id)
        #: Every model asked and why it failed, for the failure line. `run_with_fallback`
        #: is silent on a Primary that timed out or met its key's state, so the raised
        #: error alone named only the Fallback's failure, as if it were the chain's.
        tried = []

        async def _attempt(model_name, is_fallback):
            try:
                return await _ask(model_name, is_fallback)
            except Exception as e:
                tried.append((model_name, e))
                raise

        async def _ask(model_name, is_fallback):
            # `{}` here was the same defect the LTM summariser had: not "no thinking"
            # but "whatever the adapter defaults to", which is high.
            thinking = resolve_thinking_params(
                slot_settings, "compaction", "fallback" if is_fallback else "primary")
            model = self.cog.api_service._instantiate_model(
                model_name, guild_id, session.config.owner_id,
                system_instruction=system_instruction,
                config_owner_id=session.config.owner_id,
                # Summariser Model's Hosts.
                profile_settings=slot_settings,
                thinking_params=thinking)
            config = dict(GREEDY_SAMPLING)
            if cap := _synopsis_cap(thinking):
                config["max_output_tokens"] = cap
            seconds = min(COMPACTION_ATTEMPT_SECONDS, ends - time.monotonic())
            try:
                if seconds <= 0:
                    raise asyncio.TimeoutError
                resp = await asyncio.wait_for(
                    model.generate_content_async([user_prompt], generation_config=config), seconds)
            except asyncio.TimeoutError:
                timeout = TimeoutError(f"no synopsis after {max(0.0, seconds):.0f}s")
                timeout.formatted_reason = str(timeout)
                raise timeout from None
            candidate = (getattr(resp, "candidates", None) or [None])[0]
            finish = str(getattr(candidate, "finish_reason", None) or "").upper()
            text = getattr(resp, "text", None) or ""
            if finish in ("LENGTH", "MAX_TOKENS"):
                raise ValueError(f"synopsis cut off ({finish})")
            if keeps_list and text.strip() and "standing facts:" not in text.casefold():
                raise ValueError("synopsis dropped its Standing facts")
            return resp

        try:
            resp, _used, _was_fallback = await self.cog.api_service.run_with_fallback(
                *self.cog.api_service.model_chain(
                    compaction_model_config(session), "compaction_model", session.config.owner_id,
                    guild_id=guild_id, user_id=session.config.owner_id),
                _attempt, label="Session synopsis")
        except Exception as e:
            # A spent, rate-limited or missing key is the payer's, and the turns wait unfolded
            # for the next fold's worth (`compaction_retry_at`). Judged on the Primary: the
            # free router behind it, on the same key, timing out too is not a fault either --
            # testing the last error alone let it log every spent key. Phrased: `{e}` is the
            # provider's JSON body, a kilobyte a line in the journal.
            errors = [error for _, error in tried] or [e]
            if not (key_state_failure(errors[0]) and all(
                    key_state_failure(error) or isinstance(error, TimeoutError) for error in errors[1:])):
                print(f"[Compaction] Synopsis generation failed for channel {channel_id}: "
                      f"{'; '.join(f'{m}: {_format_api_error(x)}' for m, x in tried) or _format_api_error(e)}")
            return None

        text = getattr(resp, "text", None) if resp else None
        if not text or not text.strip():
            return None

        from ...utils.helpers import _scrub_response_text
        # The model was told not to emit tags, but its output is wrapped in one and
        # replayed as context on every later turn -- a stray tag would compound.
        return _scrub_response_text(text).strip() or None
