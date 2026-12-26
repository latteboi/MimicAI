import io
import os
import re
import time
import uuid
import random
import asyncio
import discord
import traceback
import collections
import itertools
import datetime
from dataclasses import dataclass, field
from typing import Any, Optional
from ..utils.constants import (
    defaultConfig, PLACEHOLDER_EMOJI, GAME_BEAT_STALE_SECONDS, VARIETY_HINTS,
    WHISPER_BUSY_WAIT_TIMEOUT_SECONDS, TYPING_HOLD_SECONDS,
    WARN_VOICE_SYNTHESIS_FAILED,
    ERR_REASON_AUDIO_TOO_LARGE, ERR_REASON_AUDIO_NOT_UPLOADED,
    DEFAULT_KICKSTART_START,
    DEFAULT_DIRECTOR_USER_PROMPT, DEFAULT_DIRECTOR_INSTRUCTIONS,
    DEFAULT_IMAGE_GROUNDING, DEFAULT_IMAGE_PRESENT,
    DEFAULT_IMAGE_PRESENT_OTHER, DEFAULT_IMAGE_FAILED,
    DEFAULT_SPEECH_VOICE, TTS_SYNTHESIS_PREAMBLE, CRITIC_AUDIT_TEXT_MAX,
    LOG_TRIM_TARGET, LOG_TRIM_HIGH_WATER,
    PLACEMENT_REFUSALS,
    GEMINI_FREE_TIER_BLOCKED, STATUS_SEARCHING_WEB, STATUS_THINKING, STATUS_READING,
    STATUS_REMEMBERING, STATUS_SPEAKING, NO_KEY_NOTICE_FLAG, NO_SERVER_KEY_NOTICE, UNASSIGNED_KEY_NOTICE,
    ROUND_URL_MESSAGES_MAX, ROUND_URLS_SKIPPED_NOTE, SPEAK_AGAIN_EMOJI,
)
from ..utils.constants import SAFETY_SETTINGS
from ..utils.helpers import (
    _format_api_error, _format_citation_subtext, _scrub_response_text,
    restamp_turn, turn_posted_at, server_context_guild,
    _format_history_entry, _get_user_hash, _split_into_sentences_with_abbreviations, generated_image_attachment, sent_file_name,
    resolve_critic_settings, own_replies, variety_hint, ltm_flag_enabled,
    image_command_prompt, image_rag_enabled, is_gateway_shutdown, kickstart_note, whisper_recap,
    resolve_grounding_mode,
    resolve_thinking_params, resolve_url_mode, session_slot_settings,
    links_to_read,
)
from ..utils import follow_ups, mem_probe
from ..utils.attachment_limits import upload_limit_bytes

#: How long a refused send keeps its sender out of that channel's rounds, unless a send
#: lands first. Long enough to stop a run of paid replies, short enough to notice a fix.
SEND_REFUSAL_HOLD_SECONDS = 600
#: How long someone calling a character the placement gate refuses goes untold again, per
#: channel, character and reason: once is an answer, every message would be the spam the
#: silent skip replaced.
PLACEMENT_NOTICE_HOLD_SECONDS = 3600
from ..managers.session_manager import (commit_reactions, director_enabled, director_model_config,
                                        drop_reaction_turns, feature_access, intern_turn,
                                        keep_url_context, log_user_turn, pin_grounding,
                                        rotated_cast)
from ..managers.session_history import (build_history_for_participant, compaction_enabled, reader_clock, timestamps_shown,
                                        get_latest_synopsis)
from ..managers.session_state import Session

from .generation.heartbeat import HeartbeatMixin
from .generation.prompt_builder import PromptBuilderMixin
from .generation.tool_loop import functions_for, ltm_auto_threshold
from .generation.delivery import DeliveryMixin
from .generation.regeneration import RegenerationMixin
from .generation.speak import SpeakAsMixin
from .generation.global_chat import GlobalChatMixin
from .generation.whisper import WhisperMixin
from .generation.image_round import ImageRoundMixin
from .generation.triggers import (TriggerIntakeMixin, animated_parts, batched_message, labelled, media_context, referenced_message,
                                  round_notes, said, reply_record, wakeword_position)
from .generation.compaction import SessionCompactionMixin
from .generation.critic import CriticMixin, recent_names, take_notes
from .generation.ltm_capture import LtmCaptureMixin
from .generation.turn_deletion import TurnDeletionMixin
from .generation.describe import MediaDescriptionMixin
from .generation.reply import ReplyAttempt, ReplyMixin, reply_gen_config, reply_meta
from .generation.typing_pacer import typing_pace


@dataclass(slots=True)
class Round:
    """What the seats of one round share: the only way one seat's turn reaches the next.

    `_run_seat_turn` runs each seat in a frame of its own, so a name a turn binds dies
    with it; anything a later seat or the round's end must see is set here. Slots, so a
    misspelt field raises instead of quietly becoming a new one. The names are the
    worker's own locals, which it builds this from.
    """
    session: Session
    session_type: str
    channel_id: int
    channel: Any
    #: Rewritten in place by handoffs and by seats leaving: `round_order` is this list.
    profile_order: list
    all_triggers_for_round: list
    new_round_turn_data: list
    batch_start_index: int
    round_author_name: str
    triggering_user_id: Optional[int]
    anchor_message: Any
    single_turn_round: bool
    is_proactive_auto_round: bool
    proactive_follow_up: Any
    pre_generation_warnings: list
    urls_skipped: int
    round_url_turns: list
    #: The worker's, not the round's: it outlives the round, and its `finally` sweeps it.
    round_audio_paths: list
    grounding_sources: list
    grounding_profile_key: Any
    #: The image fields a mid-round `!image` replaces for the seats after it.
    is_image_gen_round: bool
    image_gen_prompt: str
    generated_image_path_for_round: Optional[str]
    generator_profile_key: Any
    generator_display_name: str
    image_gen_error_msg: Optional[str]
    #: The next seat's container, opened by the handoff before that seat's turn begins.
    pending_state_container: Optional[dict]
    #: (speaker, reply) for each seat that has answered: what later seats search their
    #: memories with, and the round so far that speech is voiced against.
    responses_this_round: list = field(default_factory=list)
    #: One follow-up raised per round across the cast, so a round never turns into
    #: everyone's reminders at once.
    follow_up_raised_this_round: bool = False


class GenerationService(HeartbeatMixin, PromptBuilderMixin, DeliveryMixin, RegenerationMixin,
                        SpeakAsMixin, GlobalChatMixin, WhisperMixin, ImageRoundMixin,
                        TriggerIntakeMixin, SessionCompactionMixin, LtmCaptureMixin,
                        TurnDeletionMixin, MediaDescriptionMixin, ReplyMixin, CriticMixin):
    """Owns the core generation engine: the multi-participant turn-rotation worker
    (_multi_profile_worker, defined here) plus the heartbeat/prompt-building/delivery/
    regeneration/speak/global-chat/whisper mixins (each in cogs/services/generation/) that
    together implement the rest of the generation surface.

    Holds a back-reference to the parent cog for state/logic not yet migrated
    (bot, queues, caches, and the many profile/session/memory/tools/media
    lookups this engine orchestrates), per the transitional Dependency
    Injection pattern in CLAUDE.md.
    """

    def __init__(self, cog):
        self.cog = cog

    @staticmethod
    def _promote_game_beats(session, triggers):
        """Drop the game beats that are no longer worth answering, and put the survivor
        at the front of the round.

        Returns `(triggers, seated_participant_or_None, cast)`, where `cast` is empty
        for an ordinary beat and holds the whole seated table for a finale.

        Two beats are dropped rather than answered. One that has waited out a long round
        is describing a table that has since moved on -- reacting to it late is worse
        than not reacting, because it reads as a character talking about the wrong hand.
        And one whose character has been muted in this session goes too: the alternative
        is the starting override falling through to somebody else, who would then react
        to a Draw Four that landed on a different player.

        A finale is the same trigger with a cast attached. It supersedes any ordinary
        beat batched with it -- the game has ended, which is the most permanent version
        of "the table has moved on" the stale rule exists for -- and it survives one
        thing an ordinary beat does not: a muted lead. The end of a game belongs to everyone who
        played it, so a muted winner hands the round to the next seat rather than taking
        the aftermath down with it. That rebinds the trigger, because index 2 is what
        `_collect_round_triggers` reads the starting override from.

        The reorder is the queue jump. Everything else batched into this round still
        gets answered -- it just answers after the character the table was actually
        looking at. `_collect_round_triggers` reads the starting override off index 0
        only, so putting the beat there is what carries it.
        """
        beat_participant = None
        beat_cast = []
        surviving = []
        queue = session.runtime.task_queue

        def drop():
            if queue is not None:
                try:
                    queue.task_done()
                except ValueError:
                    pass

        # A finale in the batch supersedes every ordinary beat in it. The game has
        # ended, which is the most permanent version of "the table has moved on" the
        # stale rule exists for -- and it also settles the ordering, since the round's
        # starting override is read off index 0 and there can only be one of those.
        has_finale = any(isinstance(t, tuple) and t[0] == 'game_beat'
                         and t[1].get('finale') for t in triggers)

        for trigger in triggers:
            if isinstance(trigger, tuple) and trigger[0] == 'game_beat':
                payload, seated = trigger[1], trigger[2]
                if has_finale and not payload.get('finale'):
                    drop()
                    continue
                stale = (time.monotonic() - payload.get('queued_at', 0)
                         > payload.get('stale_after', GAME_BEAT_STALE_SECONDS))
                cast = [p for p in (payload.get('cast') or [])
                        if not p.get('is_skipped')]
                if seated.get('is_skipped'):
                    seated = cast[0] if cast else None
                    if seated is not None:
                        trigger = (trigger[0], payload, seated)
                if stale or seated is None:
                    drop()
                    continue
                if beat_participant is None:
                    beat_participant, beat_cast = seated, cast
            surviving.append(trigger)

        if beat_participant is not None:
            surviving.sort(key=lambda t: 0 if (isinstance(t, tuple)
                                               and t[0] == 'game_beat') else 1)
        return surviving, beat_participant, beat_cast

    #: Trigger kinds that name the participant who answers first, at index 2.
    #: A `cue` is `/continue` with arguments: `('cue', note_or_None, seat_or_None)`.
    SPEAKER_NAMING_TRIGGERS = ('reply', 'reaction', 'reaction_single', 'child_mention', 'game_beat', 'cue')

    @classmethod
    def _calling_trigger(cls, triggers):
        """The trigger that names who answers first, or None: the round's first where it
        names a seat, else the first reply or @ batched behind it. A message that reached
        the queue a moment ahead of a reply does not take the reply's claim."""
        def names(t, kinds):
            return isinstance(t, tuple) and len(t) > 2 and t[0] in kinds and t[2] is not None
        if triggers and names(triggers[0], cls.SPEAKER_NAMING_TRIGGERS):
            return triggers[0]
        return next((t for t in triggers or () if names(t, ('reply', 'child_mention'))), None)

    @classmethod
    def _starting_override(cls, triggers):
        """The participant the round's calling trigger names, or None.

        Read straight off the tuple, with no await, so the worker can settle who speaks
        -- and put that participant's placeholder up -- before `_collect_round_triggers`
        spends its network round trips. That function reads index 0 alone and keeps what
        it is handed unless index 0 names a seat, which is this read too, so the two
        cannot disagree.
        """
        calling = cls._calling_trigger(triggers)
        return calling[2] if calling else None

    def _defer_reactions(self, session, triggers):
        """The mid-round batch less its 🍿/▶️/⏯️ presses, put back in the queue for a round of their own.

        A press made while a round runs is acknowledged as waiting. Taken in at a handoff
        it ran nothing -- the mid-round intake reads messages only -- and, no longer
        queued, pulling it back withdrew nothing: the bot's copy stayed on for good.
        """
        kept = []
        for t in triggers:
            if isinstance(t, tuple) and t[0] in ('reaction', 'reaction_single'):
                self.cog.session_manager.note_reaction_queued(session, (t[1].message_id, str(t[1].emoji)))
                session.runtime.task_queue.put_nowait(t)
            else:
                kept.append(t)
        return kept

    @staticmethod
    def _first_human_author(triggers) -> Optional[int]:
        """The id of whoever sent the round's first message or reaction, or None.

        None for a round nobody started -- proactivity, the Director, a game beat.
        """
        for trigger in triggers or ():
            if isinstance(trigger, tuple):
                if len(trigger) < 2 or trigger[0] not in ('reply', 'reaction', 'reaction_single', 'child_mention'):
                    continue
                trigger = trigger[1]
            if isinstance(trigger, discord.Message):
                return trigger.author.id
            if isinstance(trigger, discord.RawReactionActionEvent):
                return trigger.user_id
            if isinstance(trigger, dict) and trigger.get('author_id'):
                return int(trigger['author_id'])
        return None

    async def _notify_no_server_key(self, channel, user_id: Optional[int],
                                    bot_id: Optional[str] = None) -> None:
        """Tells a server once that it has no key, addressed to whoever ran into it.

        Once per server rather than once per message: every line anyone typed in a
        channel with no key used to get the same paragraph back, and nothing else was
        going to change until an administrator acted on the first one. Recorded in the
        server index, so a restart does not send it again; `NO_KEY_NOTICE_FLAG` is
        cleared when a key is next assigned there.

        Nothing is spent on a round nobody started: the notice waits for a person to
        address. `bot_id` sends it as that child bot, the one that was spoken to.
        """
        guild = getattr(channel, 'guild', None)
        if guild is None or not user_id:
            return
        server_id = str(guild.id)
        index = self.cog.server_manager._get_server_index(server_id)
        if index.get(NO_KEY_NOTICE_FLAG):
            return
        # Claimed before the first await, so two channels cannot both send it.
        index[NO_KEY_NOTICE_FLAG] = True
        await asyncio.to_thread(self.cog.server_manager._save_server_index, server_id, index)

        mention = f"<@{user_id}>"
        # A free-tier Gemini key held back by the server's data policy is not a missing
        # key, and saying so would send someone to add one they have.
        if self.cog.storage_manager.admin_key_unassigned(guild, int(user_id)):
            text = UNASSIGNED_KEY_NOTICE.format(mention=mention, server=guild.name)
        elif self.cog.storage_manager.gemini_blocked_for_guild(guild.id):
            text = f"{mention} {GEMINI_FREE_TIER_BLOCKED}"
        else:
            text = NO_SERVER_KEY_NOTICE.format(mention=mention, server=guild.name)
        if bot_id:
            await self.cog.manager_queue.put({
                "action": "send_to_child", "bot_id": bot_id,
                "payload": {"action": "send_message", "channel_id": channel.id, "content": text,
                            "signer": None}})
            return
        try:
            await channel.send(text, allowed_mentions=discord.AllowedMentions(
                everyone=False, roles=False, users=[discord.Object(id=int(user_id))]))
        except discord.HTTPException:
            pass

    @staticmethod
    def _is_single_turn_round(initial_trigger, triggers, game_beat_participant, game_beat_cast) -> bool:
        """Whether the round is one character's turn and nobody else's."""
        if isinstance(initial_trigger, tuple) and (initial_trigger[0] == 'reaction_single' or (
                initial_trigger[0] == 'cue' and initial_trigger[2] is not None)):
            return True
        # A beat on its own is one character's moment, not a cue for the
        # whole cast -- five profiles all reacting to one Draw Four is the
        # noise the batched narrator was removed for. A beat batched with
        # real conversation is different: the others are answering the
        # people, not the card, so they keep their turn.
        #
        # A finale carries a cast, and is the one beat that is meant for all
        # of them: the game has ended, and a table that empties in silence
        # is what this whole path exists to prevent.
        return game_beat_participant is not None and not game_beat_cast and all(
            isinstance(t, tuple) and t[0] == 'game_beat' for t in triggers if t is not None)

    @staticmethod
    def _reply_only(triggers) -> bool:
        """Whether the batch is nothing but replies and @s. Each talks to the character it
        names, so the round is theirs: the cast does not roll, and nobody hands on. A plain
        message among them is talking to the room, and makes it a round like any."""
        return bool(triggers) and all(
            isinstance(t, tuple) and len(t) > 2 and t[0] in ('reply', 'child_mention') and t[2]
            for t in triggers)

    @staticmethod
    def _trigger_text(t) -> str:
        """A trigger's text, lowered, for wakewords to be found in; "" if it carries none."""
        if isinstance(t, tuple) and len(t) > 1:
            t = t[1]
        if isinstance(t, discord.Message):
            return said(t).lower()
        if isinstance(t, dict) and 'content' in t:
            return t['content'].lower()
        return t.lower() if isinstance(t, str) else ""

    def _seat_wakewords(self, session, seat) -> list:
        """The words that call this seat: its own, and its names unless the session says not.

        The names are read here, at match time, never written into `wakewords`: stored,
        they would go on answering to a name the profile has since been renamed from.
        """
        words = list(seat.get('wakewords') or ())
        if session.config.name_wakewords:
            words.append(seat['profile_name'])
            words.append(self._resolve_appearance_data(seat['owner_id'], seat['profile_name'])[0])
        return words

    def _select_round_speakers(self, session, initial_trigger, triggers, game_beat_participant,
                               game_beat_cast, starting_profile_override):
        """The round's speaking order: the roll, the override, the cap and the ephemeral seat.

        Returns an empty list when nobody answers. Synchronous on purpose -- it reads only
        the raw triggers and the cast -- because the first participant's placeholder is put
        up on its result, before the trigger intake spends any network round trips. The
        worker still runs that intake for an empty order, so a message nobody answers is
        recorded all the same.

        A wakeword makes its seat answer whatever its chance, and where nothing else named
        who goes first, the seat called earliest in the text does. A batch of replies and @s
        (`_reply_only`) is answered by the characters it calls and nobody else.
        """
        session_mode = session.config.session_mode
        is_single_turn_only = self._is_single_turn_round(
            initial_trigger, triggers, game_beat_participant, game_beat_cast)
        reply_only = self._reply_only(triggers)

        trigger_content_lower = " ".join(self._trigger_text(t) for t in triggers)

        active_participants = []
        called = []  # (position, seat) for each seat a wakeword called
        for p in session.profiles:
            if p.get('is_skipped', False): continue
            position = wakeword_position(self._seat_wakewords(session, p), trigger_content_lower)
            if position is not None:
                called.append((position, p))
                active_participants.append(p)
            elif reply_only:
                if any(t[2] == p for t in triggers):
                    active_participants.append(p)
            elif random.randint(1, 100) <= p.get('chance', 100):
                active_participants.append(p)

        # The seat the beat landed on speaks regardless of its response chance.
        # A reaction that rolls a die against `chance` is a reaction that
        # silently vanishes for the profile the table is looking at, and the
        # beat has already been paid for by the time it reaches here. For a
        # finale that is every seat that played, not just the lead -- the whole
        # point of the aftermath is that the table answers it.
        if game_beat_participant is not None:
            for seated in (game_beat_cast or [game_beat_participant]):
                if not any(p is seated for p in active_participants):
                    active_participants.insert(0, seated)

        # Likewise the seat a reply (or an @ of its child bot), a ⏯️ or a `/continue profile:`
        # asks for by name: a call it lost to Chance handed the turn to whoever won theirs, or
        # to nobody -- and silence after a reply reads as the bot being broken. ▶️ and 🍿 ask
        # only for the next seat, which rolls like any. Skipped or gone since, it is not brought back.
        first = self._calling_trigger(triggers)
        is_reaction = isinstance(first, tuple) and first[0] in ('reaction', 'reaction_single')
        named = isinstance(first, tuple) and (first[0] in ('cue', 'reply') or (
            first[0] == 'reaction_single' and str(getattr(first[1], 'emoji', '')) == SPEAK_AGAIN_EMOJI))
        if (named and starting_profile_override is not None
                and starting_profile_override in session.profiles
                and not starting_profile_override.get('is_skipped')
                and starting_profile_override not in active_participants):
            active_participants.insert(0, starting_profile_override)

        # A guest -- the child bot an @ named, or the one a reply was to -- is named, not rolled
        # for: it speaks whatever the cast rolled, and with no cast at all (a child bot's answer in
        # a channel with no session runs on an empty one). Read ahead of the early return, which
        # used to drop it along with the seats that missed their roll.
        ephemeral_participant = None
        if isinstance(first, tuple):
            if first[0] == 'child_mention':
                ephemeral_participant = first[2]
            elif first[0] == 'reply' and starting_profile_override and starting_profile_override.get('ephemeral'):
                ephemeral_participant = starting_profile_override

        if not active_participants and not ephemeral_participant:
            return []

        # Where nothing else named who goes first, the seat called earliest does -- and as a
        # reply's seat does, so it keeps that place in the rounds after.
        if called and not starting_profile_override:
            starting_profile_override = min(called, key=lambda c: c[0])[1]

        if not active_participants:
            profile_order = []  # only the guest speaks
        elif starting_profile_override:
            start_p = starting_profile_override
            if start_p.get('is_skipped') or start_p not in active_participants:
                # A ▶️ or 🍿 asks for the next turn, not that seat's: lost, it walks on round
                # the cast to the first seat that won its roll.
                cast = session.profiles
                at = cast.index(start_p) if is_reaction and start_p in cast else None
                walk = cast[at:] + cast[:at] if at is not None else []
                start_p = next((p for p in walk if p in active_participants), active_participants[0])

            if session_mode == 'sequential':
                self._turn_cast_to(session, start_p)

            if is_single_turn_only:
                profile_order = [start_p]
            else:
                profile_order = [p for p in session.profiles if p in active_participants]
                if session_mode == 'random':
                    if start_p in profile_order: profile_order.remove(start_p)
                    random.shuffle(profile_order)
                    profile_order.insert(0, start_p)
        else:
            profile_order = [p for p in session.profiles if p in active_participants]
            if session_mode == 'random':
                random.shuffle(profile_order)
            else:
                profile_order = [p for p in rotated_cast(session) if p in active_participants]

        # Apply response limit if set
        max_responses = session.config.max_responses
        if len(profile_order) > max_responses:
            profile_order = profile_order[:max_responses]

        # --- Ephemeral Participant Injection (the guest was read above) ---

        if ephemeral_participant:
            # For child bots, bot_id is the key. For parent bot (webhook), profile_name/owner_id is the key.
            existing_permanent = None
            if ephemeral_participant.get('method') == 'child_bot':
                existing_permanent = next((p for p in profile_order if p.get('bot_id') == ephemeral_participant.get('bot_id')), None)
            else:
                existing_permanent = next((p for p in profile_order if p['owner_id'] == ephemeral_participant['owner_id'] and p['profile_name'] == ephemeral_participant['profile_name']), None)

            if existing_permanent:
                profile_order.remove(existing_permanent)
                profile_order.insert(0, existing_permanent)
            else:
                profile_order.insert(0, ephemeral_participant)

        return profile_order

    def _may_still_speak(self, session, participant) -> bool:
        """Whether `participant` may still take its turn this round: it is seated now, or it
        is the guest a reply or an @ brought in. The order is fixed when the round starts and
        nothing else tells a running round, so a seat removed since -- `/swap`, the
        cast dropdown -- would otherwise speak, and sit in the turn order as a guest."""
        if participant.get('ephemeral'):
            return True
        identity = self.cog.session_manager.participant_identity
        return identity(participant) in {identity(p) for p in session.profiles or []}

    def _seat_settings(self, seat) -> dict:
        """The stored config of the profile a seat speaks as, `{}` when it has none."""
        profiles = self.cog.profile_manager
        borrowed = seat['profile_name'] in profiles._get_user_index(seat['owner_id']).get("borrowed", [])
        return profiles._get_profile_config(seat['owner_id'], seat['profile_name'], borrowed) or {}

    def _turn_cast_to(self, session, seat) -> None:
        """Turns the cast to start at `seat`, and saves it: the place a seat that was called
        on -- replied to, @'d, reacted to, named -- keeps, so the rounds after go on from it
        rather than from where the cast stood. Sequential sessions only; the caller asks.
        A seat outside the cast (a reply's ephemeral one) changes nothing."""
        profiles = session.profiles or []
        if seat in profiles:
            start = profiles.index(seat)
            if start:
                session.profiles = profiles[start:] + profiles[:start]
                self.cog.session_manager._save_multi_profile_sessions()

    def _give_next_turn(self, session, channel, profile_order, i, seat, capped=True) -> bool:
        """Puts `seat` at `profile_order[i + 1]`, moved up if it is waiting, brought in if
        not. False, and nothing moved, where it may not speak.

        In a sequential session the seats still waiting then go on round the cast from it,
        and the cast turns to start there (`_turn_cast_to`), as a round started by a reply
        to it would: a seat called mid-round keeps the place it was called to.

        Brought in past `max_responses` while `capped`, it takes the last waiting seat's
        turn, and with nobody waiting it is not brought in.
        """
        waiting = profile_order[i + 1:]
        brought_in = seat not in waiting
        if not brought_in:
            # By value from `waiting`: a seat a user called back can also be in the order
            # behind `i`, and that copy has spoken.
            waiting.remove(seat)
        elif (seat.get('is_skipped')
              or not self.cog.content_rating._check_unrestricted_safety_policy(
                  seat['owner_id'], seat['profile_name'], channel)
              or self._delivery_refused(seat, channel)):
            return False
        elif capped and len(profile_order) >= session.config.max_responses and not waiting:
            return False
        if session.config.session_mode == 'sequential' and seat in session.profiles:
            self._turn_cast_to(session, seat)
            ring = session.profiles
            waiting.sort(key=lambda p: ring.index(p) if p in ring else len(ring))
        if brought_in and capped and len(profile_order) >= session.config.max_responses:
            waiting.pop()
        profile_order[i + 1:] = [seat] + waiting
        return True

    def _hand_on(self, session, channel, profile_order, i, reply_text) -> None:
        """Gives the next turn to the seat that `profile_order[i]`'s reply names first.

        A wakeword beats a seat's chance here as it does in a user's message. Only a seat
        that has not spoken this round: one turn each is what ends a round that two
        characters keep naming each other in.
        """
        spoken = {(p['owner_id'], p['profile_name']) for p in profile_order[:i + 1]}
        waiting = profile_order[i + 1:]
        candidates = waiting + [p for p in session.profiles if p not in waiting]
        text = reply_text.lower()
        called = []
        for p in candidates:
            if (p['owner_id'], p['profile_name']) in spoken:
                continue
            position = wakeword_position(self._seat_wakewords(session, p), text)
            if position is not None:
                called.append((position, p))
        for _, seat in sorted(called, key=lambda c: c[0]):
            if self._give_next_turn(session, channel, profile_order, i, seat):
                return

    def _user_called_seat(self, session, triggers):
        """The seat the first message in `triggers` to call one calls, or None.

        A reply to a character or an @ of its child bot names its seat outright; otherwise
        it is the seat whose wakeword comes earliest in the text.
        """
        for t in triggers:
            if isinstance(t, tuple):
                if t[0] not in ('reply', 'child_mention'):
                    continue
                if len(t) > 2 and t[2]:
                    return t[2]
            elif not isinstance(t, discord.Message):
                continue
            text = self._trigger_text(t)
            called = [(position, p) for p in session.profiles if not p.get('is_skipped')
                      and (position := wakeword_position(self._seat_wakewords(session, p), text)) is not None]
            if called:
                return min(called, key=lambda c: c[0])[1]
        return None

    def _queue_rating_check(self, owner_id: int, profile_name: str, refusal: str) -> None:
        """The rating of a profile held for one, queued by a round it stopped: one held by
        an import or `/profile generate` has nobody else to ask."""
        if refusal == PLACEMENT_REFUSALS["checking"]:
            self.cog.content_rating.schedule_content_classification(
                *self.cog.profile_manager._resolve_effective_profile(owner_id, profile_name))

    async def _tell_blocked_caller(self, channel, seat) -> None:
        """Say in the channel why a character someone called will not answer there.

        A round skips a seat the placement gate refuses without a word: it used to post the
        reason every round and log it as a turn every later prompt re-read. Called by name --
        a wakeword, a reply, an @ of its child bot -- silence reads as the bot being broken,
        so the caller is told: once an hour per reason, and never into the log. The cast
        listings say it for good (`silent_seats`).
        """
        if seat is None:
            return
        refusal = self.cog.content_rating.placement_refusal(seat['owner_id'], seat['profile_name'], channel)
        if not refusal:
            return
        key = (channel.id, seat['owner_id'], seat['profile_name'], refusal)
        told = self.cog.placement_notices.get(key)
        if told is not None and time.monotonic() - told < PLACEMENT_NOTICE_HOLD_SECONDS:
            return
        self.cog.placement_notices[key] = time.monotonic()
        await self._send_channel_message(channel, f"**{seat['profile_name']}** {refusal}")

    def _director_history(self, session: Session) -> str:
        """What the AI Director reads: the scene, its synopsis, and the last ten public turns.

        Public only. Its note is narrated to the whole cast, so a whisper it read could
        surface in it; the last ten log entries used to go whatever their type, private
        replies and retracted turns included. The scene and the synopsis are there so an
        event fits the setting: ten lines alone rarely say where anyone is. On the
        session owner's clock, like any text the cast shares.
        """
        log = session.unified_log or []
        recent = list(itertools.islice(
            (t for t in reversed(log) if not t.get("type") and not t.get("is_hidden")), 10))
        clock = reader_clock(session, self.cog.user_settings.user_timezone(session.config.owner_id))
        parts = []
        if session.config.session_prompt:
            parts.append(f"<scene_prompt>\n{session.config.session_prompt}\n</scene_prompt>")
        synopsis = get_latest_synopsis(session)
        if synopsis:
            parts.append(f"<session_synopsis>\n{synopsis}\n</session_synopsis>")
        parts.extend(restamp_turn(t.get("content") or "", turn_posted_at(t), clock).strip()
                     for t in reversed(recent))
        return "\n\n".join(p for p in parts if p)

    async def _fire_follow_up(self, channel_id: int, session_type: str):
        """The (seat, follow-up) a proactive round raises, or None; the hint moved on to the
        next one either way (`follow_ups.fire`)."""
        session = self.cog.multi_profile_channels.get(channel_id)
        if not (session and session.is_hydrated):
            session = await self.cog.session_manager._ensure_session_hydrated(channel_id, session_type)
        if not session:
            return None
        seats = [(p, p.get("pid") or self.cog.profile_manager._get_pid_from_name_any(p['owner_id'], p['profile_name']))
                 for p in session.profiles if not p.get('is_skipped')]
        fired, next_at = follow_ups.fire(session.unified_log or [], seats, time.time())
        pro = session.config.proactivity
        if next_at:
            pro["follow_up_at"] = next_at
        else:
            pro.pop("follow_up_at", None)
        self.cog.session_manager._save_multi_profile_sessions()
        return fired

    async def _director_note(self, channel_id: int, session: Session) -> Optional[str]:
        """The AI Director's note for a proactive round, or None when it is off or fails.

        Its models are its own, as the session synopsis's are: a model the session chose
        goes first, none chosen means the shipped one, and either falls back
        rather than leaving the round with no event because one provider was busy.
        """
        pro = session.config.proactivity or {}
        if not director_enabled(pro):
            return None
        channel = self.cog.bot.get_channel(channel_id)
        guild_id = channel.guild.id if channel and getattr(channel, 'guild', None) else 0
        owner_id = session.config.owner_id
        instructions = pro.get("director_instructions") or DEFAULT_DIRECTOR_INSTRUCTIONS
        request = self.cog.global_prompts.get("DIRECTOR_USER_PROMPT", DEFAULT_DIRECTOR_USER_PROMPT).format(
            history=self._director_history(session))

        slot_settings = session_slot_settings(self.cog, "director", pro, owner_id)

        async def _attempt(model_name, is_fallback):
            # `{}` reads as "high" in every adapter. Unset, a Director's note thinks at
            # its slot's default, low. `pro` carries Director Model's Hosts.
            model = self.cog.api_service._instantiate_model(
                model_name, guild_id, owner_id, system_instruction=instructions,
                profile_settings=slot_settings,
                config_owner_id=owner_id, thinking_params=resolve_thinking_params(
                    slot_settings, "director", "fallback" if is_fallback else "primary"))
            return await model.generate_content_async([request])

        try:
            resp, _used, _was_fallback = await self.cog.api_service.run_with_fallback(
                *self.cog.api_service.model_chain(director_model_config(pro), "director_model", owner_id,
                                                  guild_id=guild_id or None, user_id=owner_id),
                _attempt, label="AI Director")
        except Exception as e:
            print(f"AI Director failed: {e}")
            return None
        text = _scrub_response_text(getattr(resp, "text", None) or "").strip() if resp else ""
        # Scrubbed: it goes back to the cast inside a tag, and a stray one would compound.
        return f"<internal_note>Director's Note: {text}</internal_note>" if text else None

    #: How often a settling round looks at the queue and the typers.
    SETTLE_POLL_SECONDS = 0.25

    @staticmethod
    def _is_talk(trigger) -> bool:
        """Whether a trigger is something a person said: a message, a reply or an @."""
        return isinstance(trigger, discord.Message) or (
            isinstance(trigger, tuple) and trigger[0] in ('reply', 'child_mention'))

    async def _settle_round(self, session: Session, typing_only: bool = False) -> None:
        """Wait until the channel has settled, per the session's Settle Window. Asked before
        every turn of every round, whatever started it.

        Holds while the channel has not been quiet for the quiet gap (each message
        restarts it, up to the maximum wait), or while the typer is still typing (up to
        the typing wait). Both caps count from here, and whichever is longer bounds the
        whole wait. The typer is whoever has been typing longest when one is first seen,
        and stays the only one: a chatty channel cannot pass the hold along. Anyone counts,
        not the round's authors alone: that left out whoever joined mid-round, and everyone
        but the presser of a 🍿. The listener drops a typer's entry when their message
        lands, which is the only way to learn they stopped.

        `typing_only` is a turn with no new message to let settle: a handoff, or a round
        opened by a press, `/continue`, proactivity or a game beat. Nobody typing waits not
        at all; once one has, it settles as a round does.
        """
        quiet, burst_cap, typing_cap = self.cog.session_manager.settle_window(session)
        if typing_only and not typing_cap:
            return
        queue = session.runtime.task_queue
        start = quiet_since = time.monotonic()
        seen = queue.qsize()
        anchor = None
        while True:
            now = time.monotonic()
            if queue.qsize() != seen:
                seen, quiet_since = queue.qsize(), now
            typers = {uid: first for uid, (first, last) in (session.runtime.typing or {}).items()
                      if now - last < TYPING_HOLD_SECONDS}
            if anchor is None and typers:
                anchor = min(typers, key=lambda uid: typers[uid])
            settling = ((anchor is not None or not typing_only)
                        and now - quiet_since < quiet and now - start < burst_cap)
            held = anchor in typers and now - start < typing_cap
            if not (settling or held):
                return
            await asyncio.sleep(self.SETTLE_POLL_SECONDS)

    def _delivery_refused(self, participant, channel) -> Optional[str]:
        """Why Discord would refuse this seat's reply in `channel`, or None if it should land.

        A timed-out member keeps every permission bit, so only the member says so; that is
        asked of a child bot alone, since a webhook is not a member. Anything else is known
        only once it happens, and `refused_sends` remembers it.
        """
        bot_id = participant.get('bot_id') if participant.get('method') == 'child_bot' else None
        bot_id = str(bot_id) if bot_id else None
        if bot_id and bot_id not in self.cog.child_bots:
            # Unlinked, or its profile deleted: there is nothing left to send through.
            return "its child bot is no longer linked"
        if bot_id:
            child = self.cog.child_bot_manager.clients.get(bot_id)
            guild = child.get_guild(channel.guild.id) if child else None
            if guild and guild.me and guild.me.is_timed_out():
                return "its bot is timed out in this server"
        refused_at = self.cog.refused_sends.get((bot_id, channel.id))
        if refused_at is not None and time.monotonic() - refused_at < SEND_REFUSAL_HOLD_SECONDS:
            return "Discord refused its last message here"
        return None

    def _grounding_history(self, session, seat, settings, cast_size) -> list:
        """What a grounding search reads beside its query: the seat's own view of the log,
        its last ten exchanges at most. From unified_log, never a shadow copy."""
        stm = min(10, int(settings.get("stm_length", defaultConfig.CHATBOT_MEMORY_LENGTH)))
        if stm <= 0:
            return []
        pid = self.cog.profile_manager._get_pid_from_name_any(seat['owner_id'], seat['profile_name'])
        return build_history_for_participant(
            session.unified_log, pid, settings, cast_size or 1,
            hide_folded=compaction_enabled(session), timestamps=timestamps_shown(session),
        )[-(stm * 2):]

    def _round_search(self, session, channel, seat, cast_size: int, image_prompt: Optional[str], query: str):
        """The web search a round runs before its first speaker, as an awaitable, or None
        where `seat`, that speaker, has none. `image_prompt` is an image round's, else None.

        An image round's search goes into the image prompt alone -- its replies have never
        carried one -- so it answers to the image setting instead."""
        settings = self._seat_settings(seat)
        drawing = image_prompt is not None
        if not (image_rag_enabled(settings) if drawing else resolve_grounding_mode(settings) == "rag"):
            return None
        # The first speaker's grounding slot searches, as its setting decided to.
        return self.cog.tools_service._get_hybrid_grounding_context(
            image_prompt if drawing else query, channel.guild.id,
            self._grounding_history(session, seat, settings, cast_size), settings, seat['owner_id'],
            safety_settings=SAFETY_SETTINGS, is_for_image=drawing, warning_channel=channel)

    async def _multi_profile_worker(self, channel_id: int):
        session = self.cog.multi_profile_channels.get(channel_id)
        if not session: return

        session_type = session.config.type
        session = await self.cog.session_manager._ensure_session_hydrated(channel_id, session_type)
        if not session:
            print(f"Worker for channel {channel_id} could not hydrate session. Aborting.")
            return

        session.runtime.is_running = False
        recent_processed_ids = collections.deque(maxlen=20)
        #: Speech files synthesised and not yet removed. A turn removes its own once it has
        #: been delivered; the round's `finally` sweeps what a turn that raised left behind.
        round_audio_paths = []
        
        while True:
            try:
                initial_trigger = None
                is_proactive_auto_round = False
                rnd = None  # the round, once built; the `finally` below reads it
                ahead = None  # what it began while it settled (`_look_ahead`), likewise

                try:
                    initial_trigger = await session.runtime.task_queue.get()
                    # Held across the waits below, which a /cancel can land in.
                    session.runtime.in_hand.append(initial_trigger)

                    # Bounded, as the whisper wait below is: a flag a dead task leaked must make this
                    # round late, never stop the channel answering for the life of the process. Long
                    # enough for a compaction or a regeneration to finish.
                    busy = ('is_purging', 'is_regenerating', 'is_memorising', 'is_compacting')
                    if any(getattr(session.runtime, f) for f in busy):
                        if not await self.cog.session_manager._wait_for_session_flags(
                                session, busy, WHISPER_BUSY_WAIT_TIMEOUT_SECONDS):
                            print(f"Channel {channel_id} is still flagged {[f for f in busy if getattr(session.runtime, f)]} "
                                  f"after {WHISPER_BUSY_WAIT_TIMEOUT_SECONDS:.0f}s; proceeding with the round.")

                    # Yield to a whisper that is already queued for this channel. Without
                    # this the whisper polls for an idle instant that a busy channel never
                    # offers -- the worker re-arms is_running within the same event-loop
                    # tick that the previous round cleared it, and the whisper's 0.5 s poll
                    # loses every time. Waiting on the counter rather than on is_whispering
                    # is what closes that gap: it is set before the whisper starts waiting.
                    # This cannot deadlock -- a whisper never waits on this counter, and it
                    # drops the counter at the instant it claims is_whispering.
                    if session.runtime.whisper_waiting:
                        await self.cog.session_manager._wait_for_session_flags(
                            session, ('whisper_waiting',), WHISPER_BUSY_WAIT_TIMEOUT_SECONDS)

                    session.runtime.is_running = True

                except asyncio.CancelledError:
                    raise

                # [NEW] Gather all batched triggers immediately
                all_triggers_for_round = [initial_trigger]
                while not session.runtime.task_queue.empty():
                    try: all_triggers_for_round.append(session.runtime.task_queue.get_nowait())
                    except asyncio.QueueEmpty: break
                
                # Reactions pulled back off while they waited are withdrawn, and every
                # reaction in the batch stops counting as queued.
                valid_triggers = self.cog.session_manager.withdraw_cancelled_triggers(
                    session, all_triggers_for_round)
                
                all_triggers_for_round = valid_triggers

                (all_triggers_for_round, game_beat_participant,
                 game_beat_cast) = self._promote_game_beats(
                    session, all_triggers_for_round)
                if game_beat_participant is not None:
                    initial_trigger = all_triggers_for_round[0]

                # The log trim, here and not at the round's end: a round nobody speaks in
                # (every chance missed, every seat refused, an empty cast) logs its user
                # turns and leaves early, so a trim at the end let a quiet session grow
                # without bound -- and its turn numbers with it. Before the batch start is
                # taken, which indexes the trimmed log.
                #
                # Hysteresis, not a hard cap. Trimming *to* the threshold left the log
                # sitting exactly on it, so the next append crossed it again and every
                # round from then on zeroed the boundary and rewrote the whole log
                # instead of appending a tail -- an O(log length) write per round,
                # forever, on precisely the sessions long enough for it to hurt.
                # Trimming to LOG_TRIM_TARGET only once the log reaches
                # LOG_TRIM_HIGH_WATER pays that rewrite once per 150 rounds instead.
                if len(session.unified_log) > LOG_TRIM_HIGH_WATER:
                    session.unified_log = session.unified_log[-LOG_TRIM_TARGET:]
                    # A new list object whose head no longer matches the cold segment.
                    session.log_cold_len = 0
                    self.cog.session_manager.mark_session_dirty(
                        (channel_id, None, None), session_type, structural=True)
                # Read Reactions Disabled takes back what the cast already read. Here for the
                # same reason as the trim: the batch start below indexes the filtered log.
                if (feature_access(session, "read_reactions") == "off"
                        and drop_reaction_turns(session)):
                    self.cog.session_manager.mark_session_dirty(
                        (channel_id, None, None), session_type, structural=True)

                # [NEW] Record the start of this batch for Hybrid STM
                batch_start_index = len(session.unified_log)

                is_proactive_auto_round = False
                # A due follow-up's round: its character alone speaks, with the reminder, and
                # the Director is not asked -- Proactivity may be off, and nobody else chose
                # to come back. Nothing due (raised or replaced since the hint was set) and
                # the round is dropped, as a missed roll would be.
                proactive_follow_up = None
                if ('proactive_trigger', 'follow_up') in all_triggers_for_round:
                    all_triggers_for_round.remove(('proactive_trigger', 'follow_up'))
                    proactive_follow_up = await self._fire_follow_up(channel_id, session_type)
                    if proactive_follow_up:
                        is_proactive_auto_round = True
                        all_triggers_for_round.insert(0, ('cue', None, proactive_follow_up[0]))
                        initial_trigger = all_triggers_for_round[0]
                for i, t in enumerate(all_triggers_for_round):
                    if isinstance(t, tuple) and t[0] == 'proactive_trigger':
                        is_proactive_auto_round = True
                        all_triggers_for_round[i] = await self._director_note(channel_id, session)

                if not all_triggers_for_round and not is_proactive_auto_round:
                    session.runtime.is_running = False
                    continue
                
                # We re-verify hydration here to catch sessions that were dehydrated during the await queue.get()
                if not session.is_hydrated:
                    session = await self.cog.session_manager._ensure_session_hydrated(channel_id, session_type)

                # Bound once for the whole round: discord.py updates a cached channel in
                # place, so a re-fetch only ever adds the chance of None. None means it left
                # the cache (deleted, or an archived thread); the round is dropped, the
                # session kept -- ending one is `_drop_departed_sessions`'s call alone.
                channel = self.cog.bot.get_channel(channel_id)
                if channel is None:
                    print(f"Channel {channel_id} is not in the cache; dropping the round.")
                    for trigger in all_triggers_for_round:
                        if trigger is not None: session.runtime.task_queue.task_done()
                    continue
                has_gemini = self.cog.storage_manager._get_api_key_for_guild(channel.guild.id, "gemini")
                has_openrouter = self.cog.storage_manager._get_api_key_for_guild(channel.guild.id, "openrouter")
                
                # Ollama is the one route no server key stands behind, so it is only looked for where
                # there is no key: a server with one need not read every seat's profile each round. A
                # guest the round names (an @'d child bot) counts as much as the cast.
                has_ollama = False
                if not (has_gemini or has_openrouter):
                    guest = self._starting_override(all_triggers_for_round)
                    for p in [*session.profiles, *([guest] if guest and guest.get('ephemeral') else [])]:
                        if (self._seat_settings(p).get("primary_model", "").upper().startswith("OLLAMA/")
                                and self.cog.user_settings.may_use_ollama(p['owner_id'])):
                            has_ollama = True
                            break
                
                if not has_gemini and not has_openrouter and not has_ollama:
                    await self._notify_no_server_key(
                        channel, self._first_human_author(all_triggers_for_round))

                    # Mark triggers as done to prevent queue stalling
                    for trigger in all_triggers_for_round:
                        if trigger is not None: session.runtime.task_queue.task_done()
                    continue

                # Now process triggers into new_round_turn_data and unified_log...
                primary_eager_placeholder = None
                is_image_gen_round = False
                image_gen_prompt = ""
                generated_image_path_for_round = None
                # [UPDATED] Store tuples of (base_text, url_context_text, media_parts) 
                new_round_turn_data = [] 
                round_author_name = "A user"
                starting_profile_override = None
                triggering_user_id = session.config.owner_id

                # [NEW] Standardized initialization to prevent UnboundLocalErrors
                pre_generation_warnings = []
                pending_url_fetches = []
                urls_skipped = 0

                # Who speaks is settled before the trigger intake runs, not after it. The
                # choice reads only the raw triggers and the cast, and the placeholder waits
                # on it; the intake waits on the network.
                starting_profile_override = self._starting_override(all_triggers_for_round)
                single_turn_round = self._is_single_turn_round(
                    initial_trigger, all_triggers_for_round, game_beat_participant, game_beat_cast
                ) or self._reply_only(all_triggers_for_round)
                profile_order = self._select_round_speakers(
                    session, initial_trigger, all_triggers_for_round,
                    game_beat_participant, game_beat_cast, starting_profile_override)

                # --- Age-restriction gate, applied before any feedback is dispatched ---
                # The per-participant loop below re-checks this and skips the turn, but the
                # placeholder and typing indicator are dispatched *here*, so a blocked
                # profile used to flash its emoji or a "typing..." bubble and then fall
                # silent. Worse, profile_order[0] could itself be blocked, so the placeholder
                # wore the name and avatar of a profile that was never going to speak.
                # A blocked seat is skipped in silence (`_tell_blocked_caller`).
                blocked_participants = [
                    (p, refusal) for p in profile_order
                    if (refusal := self.cog.content_rating.placement_refusal(
                        p['owner_id'], p['profile_name'], channel))
                ]
                if blocked_participants:
                    blocked = [p for p, _ in blocked_participants]
                    profile_order = [p for p in profile_order if p not in blocked]

                # --- Delivery gate, here for the same reason ---
                # A seat Discord will refuse still costs a full generation, thrown away at
                # the send, on every round it is picked for.
                for p in list(profile_order):
                    refusal = self._delivery_refused(p, channel)
                    if refusal:
                        print(f"Skipping '{p['profile_name']}' in channel {channel.id}: {refusal}.")
                        profile_order.remove(p)

                # The order and whose turn it is, for the turn-order dashboards (`turn_order`).
                # The list itself, so the handoffs that move seats in it show as they land.
                session.runtime.round_order = (profile_order, 0)

                # --- Synchronised Feedback Step ---
                # As early as it can safely go. Everything that decides who speaks is settled
                # above -- the drain, the withdrawn-reaction filter, the key gate, the roll
                # and the age filter -- and none of it waits on the network. The trigger
                # intake does (reply lookups, attachment downloads, a reaction's fetch and
                # clear), so it runs below with the placeholder already up.
                #
                # _open_turn_feedback registers the container before it sends. Anything that
                # ends the round between here and the first participant's turn -- a cancel,
                # an error in grounding or image generation -- tears the placeholder down
                # rather than leaving it in the channel.
                pending_state_container = None
                first_participant = profile_order[0] if profile_order else None
                if first_participant:
                    pending_state_container = await self._open_turn_feedback(
                        session, channel, first_participant)

                    # A burst settles into this round behind the placeholder, not ahead of
                    # it (`_settle_round`). Who speaks was rolled on what had arrived,
                    # as for a message landing mid-round; the rest is read as this round's
                    # history. Polled, not pulled, so a /cancel meanwhile drains it. With
                    # nothing said in the batch (a press, /continue, a game beat) only
                    # someone typing is waited for. The whole batch is asked, not its
                    # first trigger: a message behind a press settles like any.
                    # The whole batch is filtered again, not just what came late: the
                    # message that opened the round can be deleted while it settles, and
                    # a round left with nothing to answer ends here, the finally below
                    # taking its placeholder down.
                    talk = any(self._is_talk(t) for t in all_triggers_for_round)
                    queue = session.runtime.task_queue
                    if talk:
                        ahead = self._look_ahead(
                            session, session_type, channel, all_triggers_for_round, first_participant,
                            starting_profile_override, len(profile_order), recent_processed_ids)
                    await self._await_with_status(
                        self._settle_round(session, typing_only=not talk), STATUS_THINKING,
                        channel, first_participant, pending_state_container)
                    opened_by, late = all_triggers_for_round, []
                    while not queue.empty():
                        late.append(queue.get_nowait())
                    all_triggers_for_round = self.cog.session_manager.withdraw_cancelled_triggers(
                        session, opened_by + late)
                    if not talk:
                        # Such a round takes in what was said while it waited and nothing
                        # else: a second press or a game beat goes back for its own round.
                        came = [t for t in all_triggers_for_round if not any(t is o for o in opened_by)]
                        all_triggers_for_round = [
                            t for t in all_triggers_for_round if any(t is o for o in opened_by)]
                        for t in self._defer_reactions(session, came):
                            if self._is_talk(t):
                                all_triggers_for_round.append(t)
                            else:
                                queue.put_nowait(t)
                    if not all_triggers_for_round:
                        continue
                    if ahead and all_triggers_for_round != ahead.triggers:
                        ahead.drop_search()  # a follow-up, or one withdrawn: ask again below
                    # A reply or wakeword that landed while it settled calls its seat as one
                    # landing mid-round does: the next turn, the first one's placeholder being
                    # up. Drained here, the handoff's own read never sees it.
                    called = self._user_called_seat(
                        session, [t for t in late if t in all_triggers_for_round])
                    if called is not None and called != profile_order[0]:
                        self._give_next_turn(session, channel, profile_order, 0, called, capped=False)

                # Runs for an empty order too: a message nobody answers is still part of
                # the conversation the next round reads.
                (is_image_gen_round, image_gen_prompt, starting_profile_override,
                 round_author_name, triggering_user_id,
                 batch_start_index) = await self._collect_round_triggers(
                    session, session_type, channel_id, all_triggers_for_round,
                    new_round_turn_data, pending_url_fetches, recent_processed_ids,
                    is_image_gen_round, image_gen_prompt, starting_profile_override,
                    round_author_name, triggering_user_id, batch_start_index,
                    reads=ahead.reads if ahead else None,
                )
                # The reactions caught since the last commit, just above the round's first
                # message. The insert moves the round's turns down one, so nothing gathered
                # above may hold a log index past batch_start_index: pending_url_fetches
                # holds turn objects, new_round_turn_data positions in itself.
                if commit_reactions(session, batch_start_index):
                    self.cog.session_manager.mark_session_dirty((channel_id, None, None), session_type)

                for p, refusal in blocked_participants:
                    self._queue_rating_check(p['owner_id'], p['profile_name'], refusal)
                # After the intake, so it lands below the message it answers. Asked of the
                # seat called, not of the order: one that lost its roll was called all the same.
                await self._tell_blocked_caller(channel, self._user_called_seat(session, all_triggers_for_round))

                if not profile_order:
                    for trigger in all_triggers_for_round:
                        if trigger is not None: session.runtime.task_queue.task_done()
                    continue

                # --- Whisper barrier ---
                # A whisper claims the channel and everything else queues behind it. The
                # wait sits *here*, deliberately: the placeholder and typing indicator above
                # have already been dispatched, so the profile that is up next shows its
                # feedback immediately and does the waiting silently, exactly as if it were
                # composing a long reply. Putting it earlier -- with the other flag waits at
                # the top of the loop -- would leave the channel showing nothing at all for
                # the length of the whisper.
                #
                # It also has to be before the prompt is built rather than only before the
                # model call: the whisper appends its turns to unified_log when it lands, and
                # a round that had already derived its history would answer a conversation
                # missing them.
                #
                # Bounded, and proceeds anyway on timeout -- a leaked is_whispering must
                # degrade to "the round runs late", never to a channel that stops answering.
                if session.runtime.is_whispering:
                    # Thinking, not named: a whisper is private, and naming the wait
                    # would tell the channel one is under way.
                    if not await self._await_with_status(
                        self.cog.session_manager._wait_for_session_flags(
                            session, ('is_whispering',), WHISPER_BUSY_WAIT_TIMEOUT_SECONDS),
                        STATUS_THINKING, channel, profile_order[0], pending_state_container,
                    ):
                        print(f"Whisper barrier timed out in channel {channel_id}; proceeding with the round.")

                generator_profile_key = None
                generator_display_name = "A participant"
                image_gen_error_msg = None
                image_gen_placeholder_id = None

                if is_image_gen_round:
                    if starting_profile_override:
                        generator_profile_key = (starting_profile_override['owner_id'], starting_profile_override['profile_name'])
                    elif profile_order:
                        first_participant = profile_order[0]
                        generator_profile_key = (first_participant['owner_id'], first_participant['profile_name'])
                    
                    if generator_profile_key:
                        gen_owner_id, gen_profile_name = generator_profile_key
                        gen_effective_owner_id, gen_effective_profile_name = self.cog.profile_manager._resolve_effective_profile(gen_owner_id, gen_profile_name)
                        
                        gen_appearance_data = self.cog.user_appearances.get(str(gen_effective_owner_id), {}).get(gen_effective_profile_name, {})
                        if gen_appearance_data.get("custom_display_name"):
                            generator_display_name = gen_appearance_data["custom_display_name"]
                        else:
                            generator_display_name = gen_effective_profile_name

                # [FIXED] Populate initial context immediately from batched triggers
                initial_round_context = "\n".join([t[0] for t in new_round_turn_data])

                # [NEW] Determine Anchor Message for Response Modes
                anchor_message = None
                if isinstance(initial_trigger, discord.Message):
                    anchor_message = initial_trigger
                elif isinstance(initial_trigger, tuple) and len(initial_trigger) > 1 and isinstance(initial_trigger[1], discord.Message):
                    anchor_message = initial_trigger[1]
                else:
                    # Auto-continue or reactor: use the last bot message in the session
                    try:
                        last_mid = session.runtime.last_bot_message_id
                        if last_mid: anchor_message = await channel.fetch_message(last_mid)
                    except Exception: pass

                grounding_sources = []
                grounding_profile_key = None

                grounding_target_participant = starting_profile_override or (profile_order[0] if profile_order else None)

                if grounding_target_participant:
                    g_owner_id = grounding_target_participant['owner_id']
                    g_profile_name = grounding_target_participant['profile_name']

                    # Parallelise Grounding RAG and URL Research Context Fetching. Begun while
                    # the channel settled, where nothing followed the messages it was asked of.
                    if ahead:
                        await asyncio.wait((ahead.task,))  # its reading is done, so this is no wait
                    grounding_task = (ahead and ahead.search) or self._round_search(
                        session, channel, grounding_target_participant, len(profile_order),
                        image_gen_prompt if is_image_gen_round else None, initial_round_context)

                ## [NEW] Phase: Research Once (URL Context)
                # This round's messages carrying fetched page text; see keep_url_context.
                round_url_turns = []
                
                url_tasks = []
                pending_url_fetches, links_skipped = self._round_links(pending_url_fetches)
                urls_skipped += links_skipped
                if pending_url_fetches:
                    for fetch in pending_url_fetches:
                        url_tasks.append((ahead and ahead.links.get(fetch["content"])) or self._open_links(fetch))

                # Gather Grounding and URL tasks to run concurrently, under one status: two
                # would take turns rewriting the same placeholder. The search names it.
                tasks_to_gather = ([grounding_task] if grounding_task else []) + url_tasks

                gathered_results = []
                if tasks_to_gather:
                    gathered_results = await self._await_with_status(
                        asyncio.gather(*tasks_to_gather),
                        STATUS_SEARCHING_WEB if grounding_task else STATUS_READING,
                        channel, first_participant, pending_state_container)

                grounding_result = None
                if grounding_task:
                    grounding_result = gathered_results[0]
                    url_results = gathered_results[1:]
                else:
                    url_results = gathered_results

                # Unpack and apply Grounding results
                if grounding_result:
                    g_context, g_sources, _, g_warning = grounding_result
                    if g_warning:
                        pre_generation_warnings.append(g_warning)
                    
                    if g_context:
                        if is_image_gen_round:
                            grounding_template = self.cog.global_prompts.get("IMAGE_GROUNDING", DEFAULT_IMAGE_GROUNDING)
                            image_gen_prompt = grounding_template.format(prompt=image_gen_prompt, grounding=g_context)
                        else:
                            pin_grounding(session.unified_log, g_context)

                            # The purge above rewrites turns anywhere in the log, including
                            # ones already sealed into the cold segment, so this cannot ride
                            # out on a tail write -- a stale grounding blob left on disk is
                            # re-injected as context on the next hydration.
                            self.cog.session_manager.mark_session_dirty(
                                (channel_id, None, None), session_type, structural=True)

                        grounding_sources = g_sources
                    grounding_profile_key = (g_owner_id, g_profile_name)

                # Unpack and apply URL results
                for i, (u_t, u_m, u_w) in enumerate(url_results):
                    fetch_info = pending_url_fetches[i]
                    pre_generation_warnings.extend(u_w)

                    if u_t:
                        url_text_content = "\n".join(u_t)
                        if "turn_object" in fetch_info:
                            fetch_info["turn_object"]["url_context"] = url_text_content
                            round_url_turns.append(fetch_info["turn_object"])

                    if u_m:
                        # Update new_round_turn_data
                        idx = fetch_info["turn_data_index"]
                        user_line, old_url_text, old_media = new_round_turn_data[idx]
                        old_media.extend(u_m)
                        new_round_turn_data[idx] = (user_line, url_text_content if u_t else old_url_text, old_media)
                        
                if round_url_turns:
                    # Structural for the same reason as the grounding purge above: older
                    # turns lose their url_context as well as these gaining theirs.
                    purged = keep_url_context(session.unified_log, round_url_turns)
                    self.cog.session_manager.mark_session_dirty(
                        (channel_id, None, None), session_type, structural=purged)

                # --- NEW IMAGE GENERATION LOGIC ---
                if is_image_gen_round and generator_profile_key:
                    with mem_probe.probe("image round (total)", peak=False):
                        (generated_image_path_for_round,
                         image_gen_placeholder_id,
                         image_gen_error_msg) = await self._run_image_generation_round(
                            session, channel, generator_profile_key, image_gen_prompt,
                            generator_display_name, first_participant, pending_state_container,
                            new_round_turn_data, generated_image_path_for_round,
                            image_gen_placeholder_id, image_gen_error_msg,
                        )

                rnd = Round(
                    session=session, session_type=session_type, channel_id=channel_id, channel=channel,
                    profile_order=profile_order, all_triggers_for_round=all_triggers_for_round,
                    new_round_turn_data=new_round_turn_data, batch_start_index=batch_start_index,
                    round_author_name=round_author_name, triggering_user_id=triggering_user_id,
                    anchor_message=anchor_message, single_turn_round=single_turn_round,
                    is_proactive_auto_round=is_proactive_auto_round, proactive_follow_up=proactive_follow_up,
                    pre_generation_warnings=pre_generation_warnings, urls_skipped=urls_skipped,
                    round_url_turns=round_url_turns, round_audio_paths=round_audio_paths,
                    grounding_sources=grounding_sources, grounding_profile_key=grounding_profile_key,
                    is_image_gen_round=is_image_gen_round, image_gen_prompt=image_gen_prompt,
                    generated_image_path_for_round=generated_image_path_for_round,
                    generator_profile_key=generator_profile_key, generator_display_name=generator_display_name,
                    image_gen_error_msg=image_gen_error_msg, pending_state_container=pending_state_container)
                for i, participant in enumerate(profile_order):
                    if not await self._run_seat_turn(rnd, i, participant):
                        break
                # A mid-round `!image` replaces the round's image, and it is that one removed below.
                generated_image_path_for_round = rnd.generated_image_path_for_round

                session.runtime.round_order = None
                self.cog.session_manager.mark_session_dirty((channel_id, None, None), session_type)

                for trigger in all_triggers_for_round:
                    if trigger is not None:
                        try:
                            session.runtime.task_queue.task_done()
                        except (ValueError, RuntimeError):
                            pass

                # Round-end memory purge: the pictures this round carried go now, not when the next
                # round rebinds the name. In place, because `rnd` shares the list.
                for _, _, media in new_round_turn_data:
                    media.clear()

                if generated_image_path_for_round:
                    if os.path.exists(generated_image_path_for_round):
                        try: os.remove(generated_image_path_for_round)
                        except OSError: pass
                    generated_image_path_for_round = rnd.generated_image_path_for_round = None

                guild_id = channel.guild.id
                
                # Each seat that spoke this round, due once it has replied its
                # `ltm_creation_interval` since its last memory (LtmCaptureMixin).
                for participant in profile_order:
                    owner_id = participant['owner_id']
                    profile_name = participant['profile_name']
                    p_index = self.cog.profile_manager._get_user_index(owner_id)
                    p_is_borrowed = profile_name in p_index.get("borrowed", [])
                    p_settings = self.cog.profile_manager._get_profile_config(owner_id, profile_name, p_is_borrowed) or {}

                    if not p_settings.get("ltm_creation_enabled", False): continue
                    if not self._ltm_due(session, participant, p_settings): continue

                    # Offloaded to a background task so a slow summary doesn't block the
                    # queue. The flag keeps a slow one from being started twice.
                    async def background_ltm_gen(seat, p_stgs, r_author, g_id, t_user_id):
                        try:
                            await self._summarize_and_store_ltm(
                                session, seat, p_stgs, g_id, r_author, t_user_id)
                        except Exception as e:
                            print(f"Background LTM generation failed for {seat['profile_name']}: {e}")
                        finally:
                            seat.pop("_ltm_running", None)

                    participant["_ltm_running"] = True
                    asyncio.create_task(background_ltm_gen(participant, p_settings, round_author_name, guild_id, triggering_user_id))

                # Let go of the round: the worker idles on the queue until the next one.
                rnd = new_round_turn_data = all_triggers_for_round = None

                # [NEW] Mandatory Round-End Persistence
                # Ensures the transcript is saved immediately after the last participant speaks.
                dummy_session_key = (channel_id, None, None)
                with mem_probe.probe("  end-of-round flush"):
                    await self.cog.session_manager.flush_session(dummy_session_key, session_type)

                # Rolling synopsis: one that finished while this round ran goes in here,
                # after the round's own flush. Not earlier: inserting a synopsis turn shifts
                # every index after it, and batch_start_index -- captured at round start --
                # is read while each participant's prompt is built. The next, if one is due,
                # is written in the background. No-ops unless the session enables it.
                try:
                    await self._land_fold(channel_id, session)
                    self.start_compaction(channel_id, session)
                except Exception as e:
                    print(f"Session compaction failed for channel {channel_id}: {e}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                if is_gateway_shutdown(e):
                    break
                print(f"Error in multi-profile worker for channel {channel_id}: {e}")
                # A 403 is the server's permissions, not a bug, and `refused_sends` already
                # holds the seat out of this channel.
                if not isinstance(e, discord.Forbidden):
                    traceback.print_exc()
            finally:
                # Round has concluded, AI is no longer active
                session.runtime.in_hand.clear()
                session.runtime.is_running = False
                if ahead:
                    ahead.stop()
                session.runtime.round_order = None
                # Speech files a turn made but never reached its own cleanup for: a delivery
                # that raised. Each is a whole reply as WAV, so /tmp would fill with them.
                for audio_path in round_audio_paths:
                    try: os.remove(audio_path)
                    except OSError: pass
                round_audio_paths.clear()
                # The round's generated image, if it died holding one. The normal path removes it
                # and clears this, so only an abnormal exit finds it set.
                if rnd is not None and rnd.generated_image_path_for_round:
                    try: os.remove(rnd.generated_image_path_for_round)
                    except OSError: pass
                    rnd.generated_image_path_for_round = None
                # Nothing this round published is in flight any more. Each seat's turn
                # tears its own container down (`_run_seat_turn`'s finally); this catches
                # the ones no turn owned yet -- the feedback step's, when the round dies
                # before its first seat, and a handoff's, when it dies before the next.
                #
                # This used to *keep* the containers holding a sending_task and drop the
                # rest, which was exactly backwards: a container still holding one here is
                # a round that died mid-delivery, so the filter preserved the broken ones.
                # Their heartbeat went on editing a placeholder every ten seconds for the
                # life of the process, and is_delivering -- which reads this list -- then
                # refused every /cancel in the channel for good.
                #
                # Only this task's own containers: a regeneration registers here too, and
                # tearing down a live one would cancel its heartbeat and delete its
                # placeholder out from under it.
                me = asyncio.current_task()
                abandoned = [c for c in session.runtime.in_flight
                             if c.get('owner_task') is me]
                if abandoned:
                    ch = self.cog.bot.get_channel(channel_id)
                    cancelled_here = False
                    for c in abandoned:
                        try:
                            await self._abandon_state_container(ch, c, session=session)
                        except asyncio.CancelledError:
                            # Noted, not propagated yet: each teardown is launched before
                            # its await, so it completes on its own, but re-raising here
                            # would skip every container after this one in the list.
                            cancelled_here = True
                        except Exception as e:
                            print(f"Placeholder teardown failed for channel {channel_id}: {e}")
                    if cancelled_here:
                        raise asyncio.CancelledError()
        
        # [NEW] Lifecycle protection: Remove from background set and clear reference
        ctask = asyncio.current_task()
        self.cog.background_tasks.discard(ctask)
        if session.runtime.worker_task == ctask:
            session.runtime.worker_task = None

    async def _recall_for_seat(self, rnd: "Round", seat: dict, p_settings: dict) -> tuple:
        """What `seat` remembers of the round so far: its long-term memories, its training
        examples, and its help block or None."""
        session, channel = rnd.session, rnd.channel
        owner_id, profile_name = seat['owner_id'], seat['profile_name']
        query = "\n".join([*(t[0] for t in rnd.new_round_turn_data),
                           *(text for _, text in rnd.responses_this_round)]).strip()
        if not query and session.unified_log:
            # Fallback to the last available turn for vector search context
            query = session.unified_log[-1].get("content", "")

        ltm = self.cog.memory_manager._get_relevant_ltm_for_prompt(
            (rnd.channel_id, owner_id, profile_name), session.unified_log, owner_id, profile_name, query,
            rnd.round_author_name, channel.guild.id, rnd.triggering_user_id,
            threshold=ltm_auto_threshold(p_settings))
        training = self.cog.memory_manager._get_relevant_training_examples(
            owner_id, profile_name, query, channel.guild.id)
        help_block = self.cog.help_service.context_for_turn(
            query, channel.guild.id, owner_id, profile_name, p_settings)
        results = await asyncio.gather(ltm, training, *([help_block] if help_block else []))
        return results[0], results[1], results[2] if help_block else None

    def _recall_ahead(self, rnd: "Round", seat: dict) -> None:
        """Looks up the next seat's memories while this one's reply is voiced and typed.

        For the caches alone: the round's text is embedded and the seat's vectors are read
        by the time its turn asks, and the answer is thrown away -- the log it is read
        against has moved by then. The whole lookup rather than the embedding, so a seat
        with nothing to search is still never billed for one. A message landing in between
        changes the text, and the turn then asks afresh.
        """
        async def look_up():
            try:
                await self._recall_for_seat(rnd, seat, self._seat_settings(seat))
            except Exception as e:
                print(f"Early recall failed for {seat['profile_name']}: {e}")
        task = asyncio.create_task(look_up())
        self.cog.background_tasks.add(task)
        task.add_done_callback(self.cog.background_tasks.discard)

    @staticmethod
    def _seat_reply_shape(rnd: "Round", i: int, participant: dict, profile_settings: dict) -> dict:
        """How a seat's typed reply answers the round's message (Response Mode): a mention in
        front of it, or a child bot's Discord reply. The first seat only, as the plain send."""
        anchor = rnd.anchor_message if i == 0 else None
        if anchor is None:
            return {}
        rmode = profile_settings.get("response_mode", "regular")
        child = participant.get('method') == 'child_bot'
        mentions = ("mention",) if child else ("mention", "mention_reply")
        return {"lead": f"{anchor.author.mention} " if rmode in mentions else "",
                "reply_to_id": anchor.id if child and rmode in ("reply", "mention_reply") else None,
                "ping": rmode == "mention_reply"}

    @staticmethod
    def _round_image_files(rnd: "Round"):
        """The round's drawn image as a typed reply's first attachment, made when it is sent."""
        path = rnd.generated_image_path_for_round
        if not path:
            return None
        name = generated_image_attachment(path, rnd.generator_display_name, rnd.image_gen_prompt)[0]
        return lambda: [discord.File(path, filename=name)]

    async def _keep_typed_reply(self, pacer, state_container, rnd: "Round", turn_object,
                                owner_id: int, profile_name: str, speaker_display_name: str,
                                timezone_str: str) -> None:
        """A seat's turn cancelled while its reply was typed: the reply stays as far as it
        got, cursor off (`TypingPacer.run`), and the log says what the channel shows -- the
        turn's messages, or a turn for a reply cut short before it was logged."""
        task = state_container.pop('typing_task', None) if state_container else None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if not pacer.messages:
            return
        # Cancelled while speaking: the "Speaking..." line under the reply goes too.
        if state_container:
            async with self._placeholder_lock(state_container):
                await pacer.footnote(None)
        session = rnd.session
        ids = [m.id for m in pacer.messages]
        if turn_object is not None:
            turn_object["message_ids"] = [*turn_object.get("message_ids", []),
                                          *(m for m in ids if m not in turn_object.get("message_ids", []))]
        else:
            said = pacer.source.said()
            if not said:
                return
            turn = {
                "turn_id": str(uuid.uuid4()), "is_user": False,
                "speaker_pid": self.cog.profile_manager._get_pid_from_name_any(owner_id, profile_name),
                "owner_id": owner_id, "profile_name": profile_name, "message_ids": ids,
                "content": _format_history_entry(
                    speaker_display_name, datetime.datetime.now(datetime.timezone.utc), said, timezone_str,
                    entity_id=self.cog.profile_manager._get_profile_id(owner_id, profile_name)),
                "meta": {"cut_off": True},
            }
            session.unified_log.append(intern_turn(turn))
        session.runtime.last_bot_message_id = ids[-1]
        await self.cog.session_manager.flush_session((rnd.channel_id, None, None), rnd.session_type)
        await self._drop_if_deleted(session, rnd.channel_id, ids)

    async def _drop_if_deleted(self, session, channel_id: int, message_ids) -> bool:
        """A turn just logged loses all of it when part was deleted before it was logged --
        typed into, most often. The listener found no turn and only noted the id, so this
        does what it would have done for a logged one (deferred while the round runs)."""
        gone = session.deleted_unlogged_messages.intersection(message_ids)
        if not gone:
            return False
        session.deleted_unlogged_messages -= gone
        await self.on_turn_messages_deleted(channel_id, gone)
        return True

    async def _run_seat_turn(self, rnd: Round, i: int, participant: dict) -> bool:
        """One seat's turn in `rnd`: True to go on to the next seat, False to end the round.

        Its own frame, so nothing a turn binds outlives it. The worker used to run every
        seat in one frame, and a turn that failed early read the previous seat's values
        -- one seat's recalls and hormone vector were recorded on another's turn. What
        the seats share is `rnd`, and they share it only through `rnd`.
        """
        session, channel, channel_id = rnd.session, rnd.channel, rnd.channel_id
        session_type = rnd.session_type
        # Taken before anything can fail, so every exit owns it: the feedback step opens it
        # for the first seat, the previous turn's handoff for every later one, and the
        # turn opens its own when neither did. The `finally` is its teardown on every
        # exit -- a skipped seat, a cancel, a delivery that raised. On the delivered path
        # the turn has already taken it down, and the `finally` finds nothing left.
        state_container, rnd.pending_state_container = rnd.pending_state_container, None
        try:
            session.runtime.round_order = (rnd.profile_order, i)
            turn_warnings = []
            if i == 0:
                turn_warnings.extend(rnd.pre_generation_warnings)

            api_key = self.cog.storage_manager._get_api_key_for_guild(channel.guild.id, "gemini")
            or_key = self.cog.storage_manager._get_api_key_for_guild(channel.guild.id, "openrouter")
            
            # Bound before the generation try below, because everything after its except
            # reads them on every exit -- including one where the try raised before
            # assigning them. Left unbound, the recovery path would itself raise
            # (UnboundLocalError) and take the round with it. tests/test_turn_locals.py.
            is_generator = False
            p_settings = {}
            participant_key = (participant['owner_id'], participant['profile_name'])
            turn_grounding_sources = []
            if participant_key == rnd.grounding_profile_key:
                turn_grounding_sources.extend(rnd.grounding_sources)
            sources_text_list = []
            contents_for_api_call = [] 
            response_text = ""
            was_blocked = False
            # The generation `try` raised: the turn is the profile's error text, not a reply.
            generation_failed = False
            placeholder_message = None
            # Critic audit trail: a turn that failed before the critic ran still writes
            # a turn object, and the meta block records these.
            critic_constraints = None
            critic_settings = None
            critic_source = None
            critic_hint = None
            # Assigned deep inside the generation try -- the gather at the top of it,
            # and the neuro extraction after the response lands -- and read by the meta
            # block whether or not it got that far.
            ltm_recall = None
            training_examples_list = []
            parsed_neuro_state = None
            parsed_ltm_flag = False
            # (setter's turn_id, record) raised in this turn's prompt, and the one
            # its reply set, for the meta block -- same hazard as the four above.
            raised_follow_up = None
            set_follow_up = None
            # Realistic Typing's pacer, once the reply is asked for, and the turn once logged:
            # what a cancel keeps (`_keep_typed_reply`).
            typing = None
            turn_object = None

            if not self._may_still_speak(session, participant):
                return True

            # Resolve Real-time settings
            p_owner_id = participant['owner_id']
            p_name = participant['profile_name']
            p_index = self.cog.profile_manager._get_user_index(p_owner_id)
            p_is_b = p_name in p_index.get("borrowed", [])
            p_settings = self.cog.profile_manager._get_profile_config(p_owner_id, p_name, p_is_b)
            if p_settings is None:
                # Deleted since the round began: a turn now is paid for and spoken
                # with no persona. The next hydration unseats it.
                return True

            is_ollama = p_settings.get("primary_model", "").upper().startswith("OLLAMA/")
            
            if not api_key and not or_key and not is_ollama:
                if i == 0:
                    # Not `triggering_user_id`: that falls back to the session's
                    # owner for a round nobody started.
                    await self._notify_no_server_key(
                        channel, self._first_human_author(rnd.all_triggers_for_round))
                # Skipped, not the end of the round: a seat after it may route through Ollama, which
                # no server key stands behind.
                return True

            # Ensure custom_main is safely bound early for error fallback
            custom_main = p_settings.get("error_response", "An error has occurred.")

            # Check Image Gen intent vs Profile Toggle
            if rnd.is_image_gen_round and participant_key == rnd.generator_profile_key:
                is_generator = p_settings.get("image_generation_enabled", False)

            placeholder_message = None
            response_text = ""

            profile_settings = {} # Initialize to prevent UnboundLocalError
            t1_start_mono = time.monotonic()
            self.cog.session_manager._mark_session_accessed(channel_id)
            participant_key = (participant['owner_id'], participant['profile_name'])

            owner_id = participant['owner_id']
            profile_name = participant['profile_name']
            attempt = ReplyAttempt()

            # [FIX] Initialize these before the try block to prevent UnboundLocalError
            response = None
            response_text = ""
            was_blocked = False
            # Assigned from _construct_system_instructions well inside the try below,
            # but read by the meta block after the except handler. Anything that
            # raises before that point — a missing guild API key is the common one —
            # left it unbound, so the recovery path itself died with an
            # UnboundLocalError and masked the real error.
            fallback_model_name = None

            # Backstop only. profile_order was filtered before the feedback step, so
            # this fires only if the profile's rating changes mid-round.
            refusal = self.cog.content_rating.placement_refusal(owner_id, profile_name, channel)
            if refusal:
                self._queue_rating_check(owner_id, profile_name, refusal)
                return True

            user_index = self.cog.profile_manager._get_user_index(owner_id)
            is_borrowed = profile_name in user_index.get("borrowed", [])
            effective_owner_id, effective_profile_name = self.cog.profile_manager._resolve_effective_profile(owner_id, profile_name)

            speaker_display_name = profile_name
            appearance_data = self.cog.user_appearances.get(str(effective_owner_id), {}).get(effective_profile_name, {})
            if appearance_data.get("custom_display_name"):
                speaker_display_name = appearance_data["custom_display_name"]

            placeholder_message = None
            response_text = ""

            try:
                # No key gate here. The provider-aware gate above already broke out
                # of the loop if this participant has nothing to route with. Re-checking
                # only the Gemini slot killed every turn on OpenRouter-only or Ollama
                # servers, and on a Gemini server whose key was inside the 60s 429
                # cooldown -- both reported as "not configured", which they are not.
                msg_a_id = None
                app_name, app_avatar = self._resolve_appearance_data(owner_id, profile_name)
                
                # Opened already unless the seat before this one left the loop
                # before its handoff. The first participant's container is also the
                # one the image round ticked, so a placeholder its heartbeat spawned
                # is already recorded here.
                if state_container is None:
                    state_container = await self._open_turn_feedback(
                        session, channel, participant, p_settings)

                # A `!image` taken in mid-round is drawn here, by the seat it reached,
                # as the opening one is before the loop: the seats after see this image.
                # Not by a seat that cannot draw: the request stays an ordinary message.
                mid_round_image, session.runtime.pending_image_gen_data = session.runtime.pending_image_gen_data, None
                if mid_round_image and p_settings.get("image_generation_enabled", False):
                    if rnd.generated_image_path_for_round:
                        # The round's earlier image, posted by its seat already.
                        try: os.remove(rnd.generated_image_path_for_round)
                        except OSError: pass
                    rnd.is_image_gen_round = is_generator = True
                    rnd.image_gen_prompt = mid_round_image['prompt']
                    rnd.generator_profile_key = participant_key
                    rnd.generator_display_name = speaker_display_name
                    # Its search, as the opening image's: into the image prompt alone.
                    if image_rag_enabled(p_settings):
                        grounded = await self._await_with_status(
                            self.cog.tools_service._get_hybrid_grounding_context(
                                rnd.image_gen_prompt, channel.guild.id,
                                self._grounding_history(session, participant, p_settings, len(rnd.profile_order)),
                                p_settings, owner_id, safety_settings=SAFETY_SETTINGS,
                                is_for_image=True, warning_channel=channel),
                            STATUS_SEARCHING_WEB, channel, participant, state_container)
                        if grounded:
                            g_context, g_sources, _, g_warning = grounded
                            if g_warning:
                                turn_warnings.append(g_warning)
                            if g_context:
                                rnd.image_gen_prompt = self.cog.global_prompts.get(
                                    "IMAGE_GROUNDING", DEFAULT_IMAGE_GROUNDING).format(
                                        prompt=rnd.image_gen_prompt, grounding=g_context)
                                turn_grounding_sources.extend(g_sources or [])
                    (rnd.generated_image_path_for_round, _,
                     rnd.image_gen_error_msg) = await self._run_image_generation_round(
                        session, channel, participant_key, rnd.image_gen_prompt,
                        speaker_display_name, participant, state_container,
                        rnd.new_round_turn_data)

                # [NEW] Hybrid STM: Rebuild history dynamically from unified_log.
                # Whatever this round appended is reserved, so a batch of user
                # messages does not push history out of the window. Anything built
                # into contents_for_api_call before this point would be discarded
                # by the assignment -- the URL context and the kickstart fallback
                # are both re-applied below, from supplementary_parts.
                bot_pid = self.cog.profile_manager._get_pid_from_name_any(owner_id, profile_name)

                # Read Reactions caught since the last seat spoke, appended for this
                # one. The first seat's were committed with the round.
                if i and commit_reactions(session, len(session.unified_log)):
                    self.cog.session_manager.mark_session_dirty((channel_id, None, None), session_type)

                unified_log = session.unified_log
                hide_folded = compaction_enabled(session)
                contents_for_api_call = build_history_for_participant(
                    unified_log, bot_pid, p_settings,
                    len(rnd.profile_order) or 1,
                    reserved_tail=len(unified_log) - rnd.batch_start_index,
                    hide_folded=hide_folded, timestamps=timestamps_shown(session),
                )

                ltm_recall, training_examples_list, help_context_text = await self._await_with_status(
                    self._recall_for_seat(rnd, participant, p_settings), STATUS_REMEMBERING,
                    channel, participant, state_container)

                # The session's critic, on every seat it was not told to leave out.
                # Persistence is how many further rounds a constraint stays in force.
                critic_settings = resolve_critic_settings(session)
                if not critic_settings["enabled"] or self.cog.session_manager.participant_identity(
                        participant)[1] in critic_settings["skip"]:
                    critic_settings = None
                if critic_settings:
                    cache = session.runtime.critic_cache.get(participant_key)

                    if cache and cache.get("rounds", 0) > 0:
                        critic_constraints = cache["text"]
                        critic_source = "cache"
                        cache["rounds"] -= 1
                    else:
                        # "session" scope screens this profile against every
                        # screened seat's recent lines instead of only its own: a
                        # seat left out is usually there for a catchphrase, which
                        # would trip everyone else's scan. Walked backwards and
                        # stopped at the quota, not filtered over the whole log:
                        # this is tail-local state.
                        session_transcript = None
                        if critic_settings["scope"] == "session":
                            session_transcript = []
                            for _t in reversed(unified_log):
                                if (_t.get("is_user") or _t.get("type") or _t.get("is_hidden")
                                        or (hide_folded and _t.get("compacted"))
                                        or _t.get("speaker_pid") in critic_settings["skip"]):
                                    continue
                                session_transcript.append(_t.get("content", ""))
                                if len(session_transcript) >= critic_settings["lookback"]:
                                    break
                            session_transcript.reverse()

                        # contents_for_api_call is already the unified_log-derived history
                        # for this participant.
                        critic_constraints = self.cog.tools_service.scan_critic(
                            contents_for_api_call, critic_settings, session_transcript)
                        critic_source = "lexical" if critic_constraints else None
                        if critic_constraints and critic_settings["persistence"] > 0:
                            session.runtime.critic_cache[participant_key] = {
                                "text": critic_constraints,
                                "rounds": critic_settings["persistence"],
                            }
                    # What Full mode made of this character's last reply, written since.
                    notes = take_notes(session, participant_key) if critic_settings["mode"] == "full" else None
                    if notes:
                        critic_constraints = "\n".join(c for c in (critic_constraints, notes) if c)
                        critic_source = f"{critic_source}+model" if critic_source else "model"
                    # The variety nudge, in any mode but Off and fresh every turn. Off this
                    # character's own replies whatever the scope -- a shape is one
                    # character's rut, not the cast's.
                    critic_hint = variety_hint(
                        own_replies(contents_for_api_call, max(3, critic_settings["lookback"])),
                        recent_names(unified_log) - {speaker_display_name})

                # _construct_system_instructions places <negative_constraints>
                # itself, so the critic has to have run by now. It reads only
                # contents_for_api_call and the log tail, both of which are built
                # above, so moving it ahead of this call costs nothing.
                # One tuple for the prompt and both models -- see tool_loop.
                functions = functions_for(p_settings)
                follow_up_block = None
                if follow_ups.enabled(session):
                    if rnd.proactive_follow_up and rnd.proactive_follow_up[0] == participant:
                        raised_follow_up = rnd.proactive_follow_up[1]
                    elif not rnd.follow_up_raised_this_round:
                        raised_follow_up = follow_ups.due(unified_log, bot_pid, owner_id, time.time())
                    follow_up_block = follow_ups.prompt_block(
                        self.cog.global_prompts, raised_follow_up, unified_log)
                full_system_instruction, turn_context, grounding_enabled, temp, top_p, top_k, primary_model, fallback_model_name = await asyncio.to_thread(
                    self._construct_system_instructions,
                    owner_id, profile_name, channel.id, is_multi_profile=True,
                    training_examples_list=training_examples_list, recalled_ltm=ltm_recall.text,
                    critic_constraints=critic_constraints, variety_hint=VARIETY_HINTS.get(critic_hint),
                    follow_up_block=follow_up_block, functions=functions,
                )

                # The history ends on this character's own turn when nobody has
                # answered it -- which note that earns is `kickstart_note`.
                follow_up = kickstart_note(contents_for_api_call, self.cog.global_prompts, unified_log)
                if follow_up and contents_for_api_call[-1]['role'] == 'user':
                    contents_for_api_call[-1]['parts'].append(follow_up)  # after <reactions>
                elif follow_up:
                    contents_for_api_call.append({'role': 'user', 'parts': [follow_up]})

                # Collect all supplementary context to inject into the final user turn.
                # The turn context first: straight after the conversation, ahead of
                # the round's own material, so the transcript before it stays a
                # cacheable prefix.
                supplementary_parts = [turn_context] if turn_context else []
                supplementary_parts.extend(round_notes(rnd.all_triggers_for_round))

                # [UPDATED] Standardised XML injection for pending whispers
                whisper_context = whisper_recap(
                    session.pending_whispers.pop(participant_key, None),
                    reader_clock(session, p_settings.get("timezone")), self.cog.global_prompts)
                if whisper_context:
                    supplementary_parts.append(whisper_context)

                if help_context_text:
                    supplementary_parts.append(help_context_text)

                # [FIXED] Ephemeral Media Injection: Manually add all current round media to the API call
                # This allows participants to see images this round without them persisting in RAM history.
                all_current_media, media_skipped_note = self._round_media(
                    rnd.new_round_turn_data, links=resolve_url_mode(p_settings) != "off",
                    emojis=server_context_guild(session, channel) is not None)
                # Each GIF as a sheet of its frames; converted once, whoever speaks first.
                all_current_media = await animated_parts(all_current_media, session.config.animated_images)
                if media_skipped_note:
                    supplementary_parts.append(media_skipped_note)
                if rnd.urls_skipped and resolve_url_mode(p_settings) == "rag":
                    supplementary_parts.append(ROUND_URLS_SKIPPED_NOTE.format(
                        limit=ROUND_URL_MESSAGES_MAX, count=rnd.urls_skipped))
                if all_current_media:
                    supplementary_parts.extend(labelled(all_current_media))
                
                if rnd.is_image_gen_round:
                    if rnd.generated_image_path_for_round:
                        if is_generator:
                            present_template = self.cog.global_prompts.get("IMAGE_PRESENT", DEFAULT_IMAGE_PRESENT)
                            system_note = present_template.format(prompt=rnd.image_gen_prompt)
                        else:
                            other_template = self.cog.global_prompts.get("IMAGE_PRESENT_OTHER", DEFAULT_IMAGE_PRESENT_OTHER)
                            system_note = other_template.format(name=rnd.generator_display_name, prompt=rnd.image_gen_prompt)
                        
                        text_gen_parts = [
                            system_note,
                            {"mime_type": generated_image_attachment(rnd.generated_image_path_for_round)[1],
                             "url": rnd.generated_image_path_for_round}
                        ]
                        supplementary_parts.extend(text_gen_parts)
                    else:
                        if is_generator:
                            fail_reason = rnd.image_gen_error_msg or "Safety Filter / Unknown"
                            failed_template = self.cog.global_prompts.get("IMAGE_FAILED", DEFAULT_IMAGE_FAILED)
                            system_note = failed_template.format(prompt=rnd.image_gen_prompt, reason=fail_reason)
                            supplementary_parts.append(system_note)

                # What was said beside the files, which Always On reads them by. Only a round
                # that has a file: most do not, and this is a regex over each of its lines.
                round_media_context = (media_context([t[0] for t in rnd.new_round_turn_data])
                                       if all_current_media or rnd.generated_image_path_for_round else "")

                if not contents_for_api_call:
                    contents_for_api_call.append({'role': 'user', 'parts': [self.cog.global_prompts.get("KICKSTART_START", DEFAULT_KICKSTART_START)]})

                # Inject supplementary parts into the final user turn to ensure alternating roles
                if supplementary_parts:
                    if contents_for_api_call[-1].get('role') == 'user':
                        contents_for_api_call[-1]['parts'].extend(supplementary_parts)
                    else:
                        contents_for_api_call.append({'role': 'user', 'parts': supplementary_parts})

                # [NEW] Advanced Params Injection
                p_index = self.cog.profile_manager._get_user_index(owner_id)
                p_is_borrowed = profile_name in p_index.get("borrowed", [])
                profile_settings = self.cog.profile_manager._get_profile_config(owner_id, profile_name, p_is_borrowed) or {}
                
                gen_config = reply_gen_config(profile_settings, temp, top_p, top_k)

                all_participant_names = self._participant_names(session)

                # Waited on, never awaited directly: an await cancelled the send
                # along with the turn, losing the id of a message Discord had
                # already posted. The send records that id on the container itself.
                # Typing off, the Live Preview streams the reply into the placeholder.
                typing_on = profile_settings.get("realistic_typing_enabled", False)
                if (typing_on or profile_settings.get("stream_preview") == "on") and isinstance(
                        channel, (discord.TextChannel, discord.Thread)):
                    typing = await self._start_seat_typing(
                        channel, participant, state_container, profile_settings,
                        owner_id=owner_id, profile_name=profile_name,
                        participant_names=all_participant_names,
                        guild=server_context_guild(session, channel),
                        **self._seat_reply_shape(rnd, i, participant, profile_settings),
                        files=self._round_image_files(rnd) if is_generator else None,
                        preview=not typing_on)

                await self._await_turn_feedback(state_container)
                msg_a_id = state_container.get('msg_a_id')
                attempt = await self._attempt_reply(
                    channel=channel, participant=participant, p_settings=p_settings,
                    owner_id=owner_id, user_id=rnd.triggering_user_id,
                    system_instruction=full_system_instruction, primary_model=primary_model,
                    fallback_model_name=fallback_model_name, history=contents_for_api_call,
                    gen_config=gen_config, msg_a_id=msg_a_id, app_name=app_name,
                    app_avatar=app_avatar, state_container=state_container,
                    participant_names=all_participant_names, log_context="multi_profile",
                    probe_label=f"  participant turn {i}", functions=functions,
                    typing_source=typing.source if typing is not None else None,
                    media_context=round_media_context)
                response = attempt.response

                reply = self._reply_text(attempt, p_settings, owner_id, profile_name, all_participant_names,
                                         guild=server_context_guild(session, channel))
                response_text, was_blocked, parsed_neuro_state = reply.text, reply.blocked, reply.neuro_state
                # A blocked reply is not one worth remembering. On the seat, in memory
                # like `_ltm_retry_at`, for `_ltm_due` at this round's end.
                parsed_ltm_flag = reply.ltm_flag and not was_blocked and ltm_flag_enabled(p_settings)
                if parsed_ltm_flag:
                    participant["_ltm_flag"] = True
                # Not from a round nobody asked for: set there, one would bring an
                # absent person back up every time the channel went quiet.
                if (reply.follow_up and not was_blocked and not rnd.is_proactive_auto_round
                        and follow_ups.enabled(session)):
                    set_follow_up = follow_ups.resolve(
                        reply.follow_up, session.unified_log, time.time())
                    if set_follow_up:
                        follow_ups.note_set(session, set_follow_up)
                        self.cog.session_manager._save_multi_profile_sessions()
                turn_warnings.extend(reply.warnings)
                if reply.sources is not None:
                    turn_grounding_sources.extend(reply.sources)
                    sources_text_list = _format_citation_subtext(turn_grounding_sources)
                    
                # --- Native Tool Extraction (Citations) ---
                # Native citations are now handled inline directly in the text response above.
                    
                # --- Placeholder Update & Sending ---
                if not was_blocked:
                    # spawn_after: everything below this point -- speech synthesis
                    # above all -- happens before the turn is delivered, and a child
                    # bot with no placeholder of its own has nothing on screen once
                    # its typing indicator expires nine seconds in.
                    await self._update_sending_placeholder(channel, participant.get('method', 'webhook'), participant.get('bot_id'), state_container, t1_start_mono, spawn_after=10.0)

            except Exception as e:
                print(f"Multi-profile generation error for '{profile_name}': {e}")
                traceback.print_exc()
                response_text = f"{custom_main}\n\n-# Blocked due to: **Unknown**."
                # Not a reply, so it is not voiced (a paid call), not handed to the seats after it
                # as what this one said, and no handoff reads it for names.
                generation_failed = True
                # `was_blocked` stays False here, and the turn is the error text: a
                # follow-up raised to it was never answered, nor one set by it.
                raised_follow_up = set_follow_up = None

            participant_key = (participant['owner_id'], participant['profile_name'])

            # Inside the participant loop, after response extraction:
            
            thought_text = ""
            if hasattr(response, 'thought') and response.thought:
                thought_text = response.thought.strip()
            
            # Deduplication logic (handled in previous step)
            if thought_text and response_text:
                if thought_text in response_text:
                    response_text = response_text.replace(thought_text, "").strip()
                
                response_text = re.sub(r'^\**Thoughts:?\**\n?', '', response_text, flags=re.IGNORECASE).strip()
                response_text = re.sub(r'^\**Reasoning:?\**\n?', '', response_text, flags=re.IGNORECASE).strip()

                if len(thought_text) > 50:
                    snippet = thought_text[:50]
                    if snippet in response_text:
                        parts = response_text.split(snippet, 1)
                        if len(parts) > 1:
                            response_text = parts[1].strip()

            # [NEW] Reformat summary text: one sentence per line
            if thought_text:
                sentences = _split_into_sentences_with_abbreviations(thought_text)
                thought_text = "\n".join(sentences)

            if typing is not None:
                # A reply that failed part way stands as far as it was typed: it is on screen.
                if (was_blocked or generation_failed) and typing.source.said():
                    response_text = typing.source.said()
                typing.source.finish(typing.source.lead + response_text)

            # Update Display Text and Prepare Thought File
            display_text = response_text
            thought_file_to_send = None
            if thought_text and p_settings.get("thinking_summary_visible") == "on":
                thought_file_to_send = discord.File(io.BytesIO(thought_text.encode('utf-8')), filename="thinking_summary.txt")

            t2_end_mono = time.monotonic()
            duration = t2_end_mono - t1_start_mono
            sent_timestamp = datetime.datetime.now(datetime.timezone.utc) 

            timezone_str = profile_settings.get("timezone", "UTC")
            profile_id = self.cog.profile_manager._get_profile_id(owner_id, profile_name)
            main_history_line = _format_history_entry(speaker_display_name, sent_timestamp, response_text, timezone_str, entity_id=profile_id)
            
            history_line = main_history_line

            turn_id = str(uuid.uuid4())
            bot_pid = self.cog.profile_manager._get_pid_from_name_any(owner_id, profile_name)
            
            # The Critic. Recorded only when the critic was actually
            # on for this seat, so an absent key reads as "off" rather
            # than as an empty verdict -- the same contract as neuro_state. The
            # text is capped because this rides in every turn of a 1000-turn log
            # that is re-serialised, re-compressed and re-encrypted on flush.
            critic = None
            if critic_settings and critic_settings["enabled"]:
                critic = {
                    "mode": critic_settings["mode"],
                    "scope": critic_settings["scope"],
                    "strictness": critic_settings["strictness"],
                    "lookback": critic_settings["lookback"],
                    "source": critic_source,
                    "text": (critic_constraints or "")[:CRITIC_AUDIT_TEXT_MAX],
                    **({"hint": critic_hint} if critic_hint else {}),
                }
            meta = reply_meta(
                attempt, duration=duration, training_examples=training_examples_list,
                ltm_recall=ltm_recall, sources=turn_grounding_sources,
                neuro_state=parsed_neuro_state, critic=critic,
                ltm_flag=parsed_ltm_flag)
            if set_follow_up:
                meta["follow_up"] = set_follow_up
            # Raised means put to the character: answered whether it brought the
            # thing up or let it go, as the reminder allows. A blocked reply saw it
            # and said nothing, so it stays for the next turn.
            if raised_follow_up and not was_blocked:
                meta["follow_up_answered"] = raised_follow_up[0]
                rnd.follow_up_raised_this_round = True

            turn_object = {
                "turn_id": turn_id,
                "is_user": False,
                "speaker_pid": bot_pid,
                "owner_id": owner_id,
                "profile_name": profile_name,
                "message_ids": [],
                "content": history_line,
                "meta": meta
            }
            
            # Clean up any legacy signature if it exists
            turn_object.pop('thought_signature', None)
            
            session.unified_log.append(intern_turn(turn_object))
            session.runtime.last_speaker_key = participant_key
            # What the seats after this one search their memories with, and the
            # speech that voices them hears as the round so far.
            if not (was_blocked or generation_failed):
                rnd.responses_this_round.append((speaker_display_name, response_text))
                if not rnd.single_turn_round and i + 1 < len(rnd.profile_order):
                    self._recall_ahead(rnd, rnd.profile_order[i + 1])

            # Append only. The delivery branches below flush as soon as the
            # message_ids are known, and the round-end flush backs that up.
            self.cog.session_manager.mark_session_dirty((channel_id, None, None), session_type)
            if critic_settings and not (was_blocked or generation_failed):
                self._start_critic_review(session, participant, participant_key, speaker_display_name,
                                          turn_object, critic_settings, channel.guild.id,
                                          compaction_enabled(session))

            # [NEW] Unified Synthesis Logic
            audio_file_for_send = None
            turn_audio_path = None
            #: The messages meant to carry this turn's audio, to tell afterwards
            #: whether Discord took it.
            audio_carriers = []
            
            # Not for a reply that failed: that is the profile's error text, and
            # voicing it bought a second paid call and held the failure back for
            # the half-minute synthesis takes.
            if (profile_settings.get("speech_tts_enabled", False) and session.config.audio_mode == "on"
                    and not was_blocked and not generation_failed):
                s_voice = profile_settings.get("speech_voice", DEFAULT_SPEECH_VOICE)
                s_model = profile_settings.get("speech_model")
                if s_model and "none" not in s_model.lower():
                    # 1. Build Contextual Round Transcript
                    round_transcript = ""
                    for prev_name, prev_resp in rnd.responses_this_round[:-1]:
                        round_transcript += f"{prev_name}: {prev_resp}\n\n"

                    # 2. Construct Conditional Markdown Prompt
                    s_temp = float(profile_settings.get("speech_temperature", 1.0))
                    s_arch = profile_settings.get("speech_archetype", "")
                    s_acc = profile_settings.get("speech_accent", "")
                    s_dyn = profile_settings.get("speech_dynamics", "")
                    s_styl = profile_settings.get("speech_style", "")
                    s_pace = profile_settings.get("speech_pacing", "")

                    prompt_parts = []
                    if s_arch or s_acc:
                        part = f"# AUDIO PROFILE: {speaker_display_name}\n"
                        if s_arch: part += f"Archetype: {s_arch}\n"
                        if s_acc: part += f"Accent: {s_acc}\n"
                        prompt_parts.append(part.strip())
                    if s_dyn:
                        part = f"## THE SCENE\nDynamics: {s_dyn}\nAction: Fluid conversation."
                        prompt_parts.append(part.strip())
                    if s_styl or s_pace:
                        part = "### DIRECTOR'S NOTES\n"
                        if s_styl: part += f"Style: {s_styl}\n"
                        if s_pace: part += f"Pacing: {s_pace}\n"
                        prompt_parts.append(part.strip())
                    if round_transcript:
                        prompt_parts.append(f"#### SAMPLE CONTEXT\nPrevious turn flow:\n{round_transcript.strip()}")
                    prompt_parts.append(f"#### TRANSCRIPT\n{speaker_display_name}: {response_text}")

                    # Only once there is direction above it -- see
                    # TTS_SYNTHESIS_PREAMBLE. prompt_parts always ends with the
                    # transcript, so anything beyond it is a director section.
                    if len(prompt_parts) > 1:
                        prompt_parts.insert(0, TTS_SYNTHESIS_PREAMBLE)

                    tts_priming_prompt = "\n\n".join(prompt_parts)
                    # The same direction for a model that would read the prompt above
                    # aloud (Gemini 3.8): one style line sent beside the bare reply.
                    tts_style = "; ".join(f"{label}: {value}" for label, value in (
                        ("Archetype", s_arch), ("Accent", s_acc), ("Scene", s_dyn),
                        ("Style", s_styl), ("Pacing", s_pace)) if value)

                    # 3. Synthesise Audio
                    #
                    # The heartbeat started before this is still the one running, so
                    # the phase is renamed rather than restarted. Without it a TTS
                    # round trip reads as "Sending..." for half a minute, which is
                    # both wrong and the least informative thing it could say.
                    if state_container:
                        state_container['phase_label'] = STATUS_SPEAKING
                    try:
                        turn_audio_path = await self.cog.media_service.synthesise_speech(
                            response_text,
                            channel.guild.id,
                            directed_prompt=tts_priming_prompt,
                            style=tts_style or None,
                            voice_sample_of=(owner_id, profile_name),
                            user_id=rnd.triggering_user_id,
                            config_owner_id=owner_id,
                            model_id=s_model,
                            voice_name=s_voice,
                            temperature=s_temp,
                            speed=profile_settings.get("speech_speed"),
                            language_code=profile_settings.get("speech_language") or None,
                            fallback_model_id=profile_settings.get("speech_fallback_model"),
                            # Audio past it is paid for and then refused, so a model
                            # billed by the second is capped here, not only checked below.
                            max_bytes=upload_limit_bytes(channel.guild),
                        )
                        rnd.round_audio_paths.append(turn_audio_path)
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        turn_warnings.append(WARN_VOICE_SYNTHESIS_FAILED.format(reason=_format_api_error(e)))
                    finally:
                        if state_container:
                            state_container['phase_label'] = "Sending"

                    if turn_audio_path:
                        # Checked before sending, so a file over the limit is never
                        # uploaded only to be refused.
                        audio_size = os.path.getsize(turn_audio_path)
                        upload_limit = upload_limit_bytes(channel.guild)
                        if audio_size > upload_limit:
                            turn_warnings.append(WARN_VOICE_SYNTHESIS_FAILED.format(
                                reason=ERR_REASON_AUDIO_TOO_LARGE.format(
                                    size=f"{audio_size / 1048576:.1f}",
                                    limit=f"{upload_limit / 1048576:.0f}")))
                        else:
                            audio_file_for_send = discord.File(
                                turn_audio_path,
                                filename=sent_file_name(speaker_display_name, response_text,
                                                        os.path.splitext(turn_audio_path)[1], "voice"))

            typed = await self._typed_messages(typing, state_container) if typing is not None else None
            if typed:
                # Under the lock, so a "Speaking..." line on its way under the reply lands
                # first; the audio's edit, or failing it the footnote's, takes the line off.
                async with self._placeholder_lock(state_container):
                    if audio_file_for_send:
                        try:
                            audio_carriers.append(await typing.attach([audio_file_for_send]))
                        except Exception as e:
                            print(f"Speech could not be added to the typed reply: {e}")
                    await typing.footnote(None)

            file_to_send = None
            extra_audio_file = None
            if typed:
                pass  # the image rode the first message, the speech was added to it
            elif is_generator and rnd.generated_image_path_for_round:
                file_to_send = discord.File(
                    rnd.generated_image_path_for_round,
                    filename=generated_image_attachment(
                        rnd.generated_image_path_for_round, rnd.generator_display_name, rnd.image_gen_prompt)[0])
                if audio_file_for_send:
                    extra_audio_file = audio_file_for_send
            elif audio_file_for_send:
                file_to_send = audio_file_for_send

            is_realistic_typing = profile_settings.get("realistic_typing_enabled", False)

            # Realistic typing streams its own first chunk instead of editing the
            # placeholder, so the placeholder has to come down before the send --
            # but not a moment earlier. This teardown used to sit above the speech
            # synthesis block, which meant that with realistic typing *and* audio
            # enabled the placeholder vanished and the channel then showed nothing
            # at all for the whole duration of the TTS round-trip. Deferring it to
            # here keeps the placeholder (and its "Sending..." heartbeat) up until
            # the turn is genuinely ready to be delivered.
            if is_realistic_typing and not typed:
                await self._stop_sending_heartbeat(state_container)
                msg_a_to_delete = state_container.get('msg_a_id') if state_container else msg_a_id
                msg_b_to_delete = state_container.get('msg_b_id') if state_container else None
                # bot_id, because a child bot participant reaches this branch too.
                # Without it the webhook delete 10008s and the client delete needs
                # Manage Messages -- and the ids are cleared either way, so the
                # bot_id-aware delete a dozen lines below never got a second go at
                # them. That left the placeholder in the channel for good.
                p_bot_id = participant.get('bot_id')
                await self._safe_delete_placeholder(channel, msg_a_to_delete, bot_id=p_bot_id)
                await self._safe_delete_placeholder(channel, msg_b_to_delete, bot_id=p_bot_id)
                if state_container:
                    state_container['msg_a_id'] = None
                    state_container['msg_b_id'] = None

            if participant.get('method') == 'child_bot':
                # Stop any pending sending heartbeat task immediately
                await self._stop_sending_heartbeat(state_container)

                # Delete placeholder before child bot delivers
                msg_to_delete = state_container.get('msg_a_id') if state_container else msg_a_id
                if msg_to_delete:
                    await self._safe_delete_placeholder(channel, msg_to_delete, bot_id=participant.get('bot_id'))
                    if state_container:
                        state_container['msg_a_id'] = None

                rmode = profile_settings.get("response_mode", "regular")
                reply_id = None
                should_ping = False

                if i == 0:
                    if rnd.anchor_message and rmode == "mention":
                        display_text = f"{rnd.anchor_message.author.mention} {display_text}"
                    reply_id = rnd.anchor_message.id if (rnd.anchor_message and rmode in ["reply", "mention_reply"]) else None
                    should_ping = (rmode == "mention_reply")

                payload = {
                    "channel_id": channel.id, "content": display_text,
                    "realistic_typing": is_realistic_typing,
                    "pace": typing_pace(profile_settings, PLACEHOLDER_EMOJI),
                    "reply_to_id": reply_id, "ping": should_ping,
                    # The seat, which on a borrow is not the bot's own profile.
                    "signer": (owner_id, profile_name)
                }

                if file_to_send:
                    # The child bot lives in this process, so it can open the
                    # file itself: no read, no base64, nothing resident here.
                    attachment_data = None
                    if is_generator and rnd.generated_image_path_for_round:
                        attachment_data = {
                            "filename": generated_image_attachment(
                                rnd.generated_image_path_for_round, rnd.generator_display_name, rnd.image_gen_prompt)[0],
                            "path": rnd.generated_image_path_for_round
                        }
                    elif audio_file_for_send:
                        attachment_data = {
                            "filename": audio_file_for_send.filename,
                            "path": turn_audio_path
                        }
                    if attachment_data:
                        payload["attachment"] = attachment_data
                    if attachment_data and attachment_data.get("path"):
                        # file_to_send was opened from this same path for the
                        # webhook branch and is never sent here -- execute_send
                        # opens its own handle. Release the descriptor rather
                        # than leaving it to the round's teardown.
                        file_to_send.close()
                        file_to_send = None

                # Direct in-process execution (replaces 45-second queue wait)
                sent_child_messages = typed or await self.cog.child_bot_manager.execute_send(
                    participant['bot_id'], payload)
                if audio_file_for_send and not extra_audio_file and not typed:
                    audio_carriers.extend(sent_child_messages or [])
                
                if sent_child_messages:
                    session.runtime.last_bot_message_id = sent_child_messages[-1].id
                    for sm in sent_child_messages:
                        turn_object.setdefault("message_ids", []).append(sm.id)

                # Dispatch citation sources directly
                if sources_text_list:
                    for source_msg in sources_text_list:
                        s_msgs = await self.cog.child_bot_manager.execute_send(participant['bot_id'], {
                            "channel_id": channel.id, "content": source_msg, "signer": (owner_id, profile_name),
                            "realistic_typing": False, "reply_to_id": None, "ping": False
                        })
                        if s_msgs:
                            for sm in s_msgs:
                                turn_object.setdefault("message_ids", []).append(sm.id)

                # Dispatch extra audio attachment directly
                if extra_audio_file:
                    # A path, as the image goes: execute_send opens its own handle, so
                    # the one opened for the webhook branch is released here.
                    extra_audio_file.close()
                    a_msgs = await self.cog.child_bot_manager.execute_send(participant['bot_id'], {
                        "channel_id": channel.id, "content": "", "realistic_typing": False,
                        "signer": (owner_id, profile_name),
                        "attachment": {"filename": extra_audio_file.filename, "path": turn_audio_path}
                    })
                    audio_carriers.extend(a_msgs or [])
                    if a_msgs:
                        for sm in a_msgs:
                            turn_object.setdefault("message_ids", []).append(sm.id)

                # Dispatch thinking summary directly
                if thought_file_to_send and thought_text:
                    t_msgs = await self.cog.child_bot_manager.execute_send(participant['bot_id'], {
                        "channel_id": channel.id, "content": "", "realistic_typing": False,
                        "signer": (owner_id, profile_name),
                        "attachment": {"filename": "thinking_summary.txt", "data": thought_text.encode('utf-8')}
                    })
                    if t_msgs:
                        for sm in t_msgs:
                            turn_object.setdefault("message_ids", []).append(sm.id)

                # The webhook branch persists its message_ids the moment they are
                # known; this branch used to leave them to whichever save came next
                # -- the following participant's, or the round-level one. A crash in
                # that window left the turn on disk with an empty message_ids list,
                # which is what regenerate, delete and the audit view key off, so the
                # messages stayed in the channel with nothing able to address them.
                if turn_object.get("message_ids"):
                    await self.cog.session_manager.flush_session((channel_id, None, None), session_type)

            else: # Webhook logic
                sent_messages = list(typed) if typed else await self._send_channel_message(
                    channel, display_text, target_message_to_edit=None,
                    profile_owner_id_for_appearance=owner_id, profile_name_for_appearance=profile_name,
                    file=file_to_send, reply_to=(rnd.anchor_message if i == 0 else None)
                )
                if audio_file_for_send and not extra_audio_file and not typed:
                    audio_carriers.extend(sent_messages)
                
                if sources_text_list:
                    for source_msg in sources_text_list:
                        s_msgs = await self._send_channel_message(
                            channel, source_msg, bypass_typing=True,
                            profile_owner_id_for_appearance=owner_id, profile_name_for_appearance=profile_name
                        )
                        if s_msgs: sent_messages.extend(s_msgs)
                
                # [NEW] Dispatch extra audio follow-up for Webhook
                if extra_audio_file:
                    # Recorded like every other message the turn posts. It was the
                    # one follow-up left off message_ids, so deleting or
                    # regenerating the turn could never reach it.
                    a_msgs = await self._send_channel_message(
                        channel, "", file=extra_audio_file,
                        profile_owner_id_for_appearance=owner_id, profile_name_for_appearance=profile_name,
                        bypass_typing=True
                    )
                    audio_carriers.extend(a_msgs)
                    if a_msgs: sent_messages.extend(a_msgs)

                if thought_file_to_send:
                    t_msgs = await self._send_channel_message(
                        channel, "", file=thought_file_to_send,
                        profile_owner_id_for_appearance=owner_id, profile_name_for_appearance=profile_name,
                        bypass_typing=True
                    )
                    if t_msgs: sent_messages.extend(t_msgs)

                if sent_messages:
                    session.runtime.last_bot_message_id = sent_messages[-1].id
                    
                    for msg in sent_messages:
                        turn_object.setdefault("message_ids", []).append(msg.id)
                    
                    await self.cog.session_manager.flush_session((channel_id, None, None), session_type)
            
            # --- Dispatch Warnings and Clean Up Placeholders ---
            await self._stop_sending_heartbeat(state_container)
            self.cog.session_manager.release_in_flight(session, state_container)

            msg_a_to_delete = state_container.get('msg_a_id') if state_container else msg_a_id
            msg_b_to_delete = state_container.get('msg_b_id') if state_container else None

            await self._safe_delete_placeholder(channel, msg_a_to_delete, bot_id=participant.get('bot_id'))
            await self._safe_delete_placeholder(channel, msg_b_to_delete, bot_id=participant.get('bot_id'))

            if state_container:
                state_container['msg_a_id'] = None
                state_container['msg_b_id'] = None
                
            # The text posted and the audio did not: Discord refused the file after all,
            # and the send went on without it rather than lose the reply.
            if audio_file_for_send and turn_object.get("message_ids") and not any(
                    m.attachments for m in audio_carriers):
                turn_warnings.append(WARN_VOICE_SYNTHESIS_FAILED.format(reason=ERR_REASON_AUDIO_NOT_UPLOADED))

            # A reply deleted while it was typed warns about nothing.
            if await self._drop_if_deleted(session, channel_id, turn_object.get("message_ids", ())):
                turn_warnings.clear()

            await self._dispatch_warnings(channel, participant.get('method', 'webhook'), participant.get('bot_id'), turn_warnings, owner_id, profile_name, session, turn_object)

            # Delivered or lost by now, and nothing reads the file again.
            if turn_audio_path:
                for audio_file in (audio_file_for_send, extra_audio_file):
                    if audio_file:
                        audio_file.close()
                try: os.remove(turn_audio_path)
                except OSError: pass
                rnd.round_audio_paths.remove(turn_audio_path)
            
            # Released before the handoff below, which waits on the network.
            contents_for_api_call.clear()

            # Check if session was cancelled mid-turn and stop the round
            if not session.runtime.is_running and not session.runtime.is_regenerating:
                return False

            # Ahead of `next_p`, so the placeholder that goes up is the named seat's.
            if not (was_blocked or generation_failed) and not rnd.single_turn_round:
                self._hand_on(session, channel, rnd.profile_order, i, response_text)

            # Seats removed while this one wrote leave the order before the next
            # placeholder goes up in their name. In place: `round_order` is this list,
            # and the loop reads on past `i` from it.
            rnd.profile_order[i + 1:] = [p for p in rnd.profile_order[i + 1:]
                                         if self._may_still_speak(session, p)]
            is_last_participant = (participant == rnd.profile_order[-1])
            if not is_last_participant:
                # What arrived while this seat was writing is taken ahead of the next
                # placeholder, so that placeholder goes up once, for the right seat:
                # a message in it that calls a seat gives it the next turn, even one
                # that has spoken -- this round is the one that answers it -- and past
                # the response limit, as its own round would have been. What arrives
                # while it settles is read as history, as at the round's opening.
                batched_triggers = []
                while not session.runtime.task_queue.empty():
                    try: batched_triggers.append(session.runtime.task_queue.get_nowait())
                    except asyncio.QueueEmpty: break
                batched_triggers = self._defer_reactions(session, self.cog.session_manager.withdraw_cancelled_triggers(
                    session, batched_triggers))
                called = self._user_called_seat(session, batched_triggers)
                if called is not None:
                    self._give_next_turn(session, channel, rnd.profile_order, i, called,
                                         capped=False)
                    await self._tell_blocked_caller(channel, called)

                # Pipelined visual feedback for next participant
                next_p = rnd.profile_order[i + 1]

                # Yield briefly to ensure Discord orders messages correctly
                await asyncio.sleep(0.2)

                # The next seat's placeholder goes up here rather than at the top of
                # its turn, where it waited on the mid-round intake below (reply
                # lookups, URL fetches). Not before the sleep: a child bot's warnings
                # leave through manager_queue as background sends, and the sleep is
                # their head start on this placeholder.
                rnd.pending_state_container = await self._open_turn_feedback(
                    session, channel, next_p)

                # Anyone who began typing while this seat was writing is waited
                # for behind the next placeholder, as the round's opening is.
                await self._await_with_status(
                    self._settle_round(session, typing_only=True),
                    STATUS_THINKING,
                    channel, next_p, rnd.pending_state_container)

                while not session.runtime.task_queue.empty():
                    try: batched_triggers.append(session.runtime.task_queue.get_nowait())
                    except asyncio.QueueEmpty: break
                # The whole batch again: a message taken above can be deleted while
                # it settles.
                batched_triggers = self._defer_reactions(session, self.cog.session_manager.withdraw_cancelled_triggers(
                    session, batched_triggers))

                if batched_triggers:
                    batched = []
                    for trigger in batched_triggers:
                        # [UPDATED] Unpack structured tuples in mid-round batches to ensure all messages are read
                        if isinstance(trigger, tuple) and len(trigger) > 1 and isinstance(trigger[1], discord.Message):
                            trigger = trigger[1]
                        batched.append((trigger, await batched_message(trigger)))
                    # The newest linked messages only, as at the round's start.
                    linked = [n for n, (_, m) in enumerate(batched)
                              if m is not None and links_to_read(m.typed)]
                    opened, links_skipped = self._round_links(linked)
                    rnd.urls_skipped += links_skipped

                    # Whether any seat fetches links itself: asked once for the batch, and only when a
                    # message in it has a link to open.
                    any_url_enabled_batch = bool(opened) and any(
                        resolve_url_mode(self._seat_settings(p)) == "rag" for p in session.profiles)
                    for batch_index, (trigger, msg) in enumerate(batched):
                        if msg is not None:
                            # None when there is nothing to draw, which queues no
                            # image round: the message still reaches the round as
                            # an ordinary turn.
                            batched_image_prompt = image_command_prompt(msg.typed)
                            if batched_image_prompt and self._may_draw(session, channel_id, msg.author_id):
                                session.runtime.pending_image_gen_data = {'prompt': batched_image_prompt}

                            author_name = msg.author_name
                            reply_to, reply_media = reply_record(
                                session.unified_log, msg.reply_ref)
                            batch_turn = await self._compose_user_turn(
                                msg.typed, msg.attachments)
                            content, batch_msg_media = batch_turn.content, batch_turn.media_parts
                            
                            
                            url_text_batch = None
                            url_media_batch = []
                            
                            if any_url_enabled_batch and batch_index in opened:
                                # The message's own text, not the quoted reply folded into
                                # `content` above -- see _collect_round_triggers.
                                url_text_list, url_media, _ = await self._await_with_status(
                                    self.cog.tools_service._process_urls_in_content(msg.typed, msg.guild_id, {"url_fetching_enabled": True}, warning_channel=channel),
                                    STATUS_READING, channel, next_p, rnd.pending_state_container)
                                if url_text_list: url_text_batch = "\n".join(url_text_list)
                                url_media_batch = url_media

                            # The batched turn's author, same source as the
                            # single-turn path in triggers.py.
                            batch_tz = self.cog.user_settings.user_timezone(msg.author_id)
                            batch_hash = _get_user_hash(msg.author_id)

                            user_line = _format_history_entry(author_name, msg.created_at, content, batch_tz, entity_id=batch_hash)

                            new_turn_id = str(uuid.uuid4())
                            new_turn_object = {
                                "turn_id": new_turn_id,
                                "is_user": True,
                                "speaker_pid": str(msg.author_id),
                                "message_ids": [msg.message_id],
                                "content": user_line
                            }
                            if reply_to:
                                new_turn_object["reply_to"] = reply_to
                            if url_text_batch:
                                new_turn_object["url_context"] = url_text_batch
                                rnd.round_url_turns.append(new_turn_object)
                                if keep_url_context(session.unified_log, rnd.round_url_turns):
                                    self.cog.session_manager.mark_session_dirty(
                                        (channel_id, None, None), session_type, structural=True)
                            # Before the reply that was still being delivered when
                            # this was sent, which is the order the channel shows.
                            insert_index = log_user_turn(
                                session, new_turn_object, msg.created_at)
                            rnd.batch_start_index = min(rnd.batch_start_index, insert_index)
                            # Read Reactions, as at the round's opening. Without it a
                            # reaction then a message sent while a seat was still
                            # writing -- the usual order -- waited for a round that
                            # opens on a message, and the seats left never read it.
                            if commit_reactions(session, insert_index):
                                self.cog.session_manager.mark_session_dirty(
                                    (channel_id, None, None), session_type)
                            # Into the round's turn data as well, or its pictures reach
                            # no one: the log keeps text only, and the characters still
                            # to speak take their media from here.
                            rnd.new_round_turn_data.append(
                                (user_line, url_text_batch, reply_media + batch_msg_media + url_media_batch))

                    rnd.all_triggers_for_round.extend(batched_triggers)
            
            # No forced gc.collect() here. It ran once per participant per round and
            # cost ~11 ms of pure GIL-held CPU on a warm heap (worse on the e2-micro),
            # stalling Discord heartbeats; asyncio.to_thread does not avoid that, since
            # a collection holds the GIL regardless of which thread calls it. Image
            # buffers are freed by refcounting the moment the last reference drops, so
            # the pass only ever reclaimed reference cycles the automatic collector
            # would have caught anyway.

            return True
        except asyncio.CancelledError:
            if typing is not None:
                await asyncio.shield(self._keep_typed_reply(
                    typing, state_container, rnd, turn_object, owner_id, profile_name,
                    speaker_display_name, profile_settings.get("timezone", "UTC")))
            raise
        finally:
            await self._abandon_state_container(
                channel, state_container, session=session, bot_id=participant.get('bot_id'))

