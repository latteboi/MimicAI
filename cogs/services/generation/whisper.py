import uuid
import asyncio
import discord
import datetime
from typing import Dict, Optional

from ...utils.constants import (
    PLACEHOLDER_EMOJI, DEFAULT_WHISPER_INJECTION,
    SESSION_BUSY_FLAGS, WHISPER_BUSY_WAIT_TIMEOUT_SECONDS, WHISPER_WAITING_NOTICE, is_guild_admin,
)
from ...utils.helpers import (_format_citation_subtext, _format_history_entry, _get_user_hash,
                             default_profile_avatar_url, restamp_turn, server_context_guild,
                             turn_posted_at)
from . import tool_loop
from .reply import ReplyText, reply_gen_config
from ...gui.gui_sessions import WhisperActionView, WhisperCancelView
from ...managers.session_manager import feature_allowed, feature_refusal, intern_turn
from ...managers.session_history import build_history_for_participant, compaction_enabled, reader_clock, timestamps_shown
from ...gui.base_components import dismissible, text_embed
from ...managers.session_state import Session


class WhisperMixin:
    """Private (ephemeral) whisper exchanges with a single multi-profile
    participant, their regeneration, and reply-context resolution for replies
    to a previous message.
    """

    async def _execute_whisper(self, interaction: discord.Interaction, target_participant: Dict, whisper_message: str):
        """Gate, claim, run, release.

        A whisper is a blocking private turn. It never generates on top of a live round --
        it would be answering a conversation that is still changing underneath it, and its
        own turns would land in unified_log in the middle of one. So it waits for the
        channel to go idle, claims it with is_whispering, and everything else queues behind
        it until it lands: _multi_profile_worker holds before its model call (after posting
        the placeholder, so the queued profile still shows feedback and waits silently), and
        the regeneration reaction already queues on the same flags.

        The claim is released in a finally. is_whispering is read by the worker, /purge, the
        regeneration reaction and the eviction sweep, so leaking it True blocks all four for
        the life of the process.
        """
        session = self.cog.multi_profile_channels.get(interaction.channel_id)

        # [NEW] Force hydration if session exists or might exist on disk
        if not session or not session.is_hydrated:
            session = await self.cog.session_manager._ensure_session_hydrated(interaction.channel_id, session.config.type if session else "multi")

        if not session: 
            await interaction.followup.send(embed=text_embed("Session not found."), ephemeral=True)
            return

        owner_id = target_participant['owner_id']
        profile_name = target_participant['profile_name']
        participant_key = (owner_id, profile_name)

        # Ensure session is hydrated to get history
        if not session.is_hydrated:
            session = await self.cog.session_manager._ensure_session_hydrated(interaction.channel_id, session.config.type)

        participant_keys = {(p['owner_id'], p['profile_name']) for p in session.profiles}
        if participant_key not in participant_keys:
            await interaction.followup.send(embed=text_embed("An error occurred: Could not find that participant in this session."), ephemeral=True)
            return

        # Announce the intent before waiting for the channel. The worker checks this
        # counter before it claims a round, so a whisper cannot be starved by a channel
        # that never goes quiet -- polling for an idle instant at 2 Hz would lose that race
        # every time against a worker that re-arms is_running the moment its queue refills.
        cancel = WhisperCancelView(self.cog, dismissible(text_embed("Whisper cancelled. Nothing was recorded.")))
        session.runtime.whisper_waiting += 1
        waiting_msg = None
        try:
            # Tell the user *before* the wait, not after it -- an ephemeral that sits on
            # "thinking" for a whole round is indistinguishable from a dead command. The
            # notice is then edited into the placeholder rather than replaced, so this costs
            # no extra message when the channel was busy and none at all when it was not.
            if session.runtime.busy():
                waiting_msg = await interaction.followup.send(embed=text_embed(WHISPER_WAITING_NOTICE), view=cancel,
                                                              ephemeral=True, wait=True)

            if not await self.cog.session_manager._wait_for_session_flags(
                session, SESSION_BUSY_FLAGS, WHISPER_BUSY_WAIT_TIMEOUT_SECONDS
            ):
                timed_out = (f"The session is still busy after {int(WHISPER_BUSY_WAIT_TIMEOUT_SECONDS)}s. "
                             "Your whisper was not sent \u2014 try again in a moment.")
                if waiting_msg:
                    await waiting_msg.edit(content=None, embed=text_embed(timed_out), view=None)
                else:
                    await interaction.followup.send(embed=text_embed(timed_out), ephemeral=True)
                return

            # No await between the clear return above and this claim, which is what makes
            # check-then-set atomic on a single-threaded loop.
            session.runtime.is_whispering = True
        finally:
            # Released on the claim, not on completion -- from here the channel is held by
            # is_whispering, and a worker still parked on this counter would deadlock.
            session.runtime.whisper_waiting = max(0, session.runtime.whisper_waiting - 1)

        try:
            await self._run_whisper_turn(interaction, session, target_participant, whisper_message, cancel, waiting_msg)
        finally:
            session.runtime.is_whispering = False

    async def _whisper_reply(self, interaction: discord.Interaction, session: Session,
                             target_participant: Dict, p_settings: Dict, history,
                             placeholder_msg, custom_emoji: str, display_name: str, avatar_url,
                             log_context: str) -> ReplyText:
        """One whispered reply, made the way a session reply is: `_attempt_reply`'s primary
        and fallback race, then `_reply_text`'s text, sources and warnings.

        Whispers used to build one model and call it: no fallback at all, though they read
        one, and a block reason of their own wording. Private by construction still -- the
        placeholder is the whisperer's ephemeral embed, and the caller puts the warnings in
        it rather than in the channel.
        """
        owner_id, profile_name = target_participant['owner_id'], target_participant['profile_name']
        refusal = self.cog.content_rating.placement_refusal(owner_id, profile_name, interaction.channel)
        if refusal:
            return ReplyText(text=f"**{profile_name}** {refusal}", blocked=True)

        # One tuple for the prompt and both models -- see tool_loop.
        functions = tool_loop.functions_for(p_settings)
        (system_instruction, turn_context, _, temp, top_p, top_k,
         primary_model, fallback_model_name) = await asyncio.to_thread(
            self._construct_system_instructions, owner_id, profile_name, interaction.channel_id,
            is_multi_profile=True, functions=functions)
        # `_whisper_history` always ends on the user turn carrying the whisper, as its last
        # part. It stays last: read before the turn context, it was one more thing in a turn
        # of public lines, and the character answered those too.
        if turn_context:
            history[-1]['parts'].insert(-1, turn_context)

        # Every name the history wraps a turn in: the whisperer, and each seated profile under
        # both the name its private turns are logged as and the one it is shown as.
        names = [interaction.user.name, *(p['profile_name'] for p in session.profiles),
                 *self._participant_names(session)]
        state_container = {"custom_emoji": custom_emoji, "placeholder_msg": placeholder_msg,
                           "message_type": "embed"}
        try:
            attempt = await self._attempt_reply(
                channel=interaction.channel,
                # No `method`: the placeholder is this embed, never a child bot's message.
                participant={"owner_id": owner_id, "profile_name": profile_name},
                p_settings=p_settings, owner_id=owner_id, user_id=interaction.user.id,
                system_instruction=system_instruction, primary_model=primary_model,
                fallback_model_name=fallback_model_name, history=history,
                gen_config=reply_gen_config(p_settings, temp, top_p, top_k),
                msg_a_id=placeholder_msg.id, app_name=display_name, app_avatar=avatar_url,
                state_container=state_container, participant_names=names,
                log_context=log_context, functions=functions, private=True)
        finally:
            await self._safe_delete_placeholder(interaction.channel, state_container.get('msg_b_id'))
        return self._reply_text(attempt, p_settings, owner_id, profile_name, names,
                                guild=server_context_guild(session, interaction.channel))

    @staticmethod
    def _whisper_display(reply: ReplyText, replied_at: Optional[datetime.datetime] = None) -> str:
        """The reply as the whisperer's embed shows it: when it was written, the text, its
        sources, the warnings. The time is a line of its own, as `<t:>` renders in each
        reader's zone in a description and nowhere else in an embed."""
        text = reply.text
        if replied_at:
            text = f"-# {discord.utils.format_dt(replied_at, 't')}\n{text}"
        sources = _format_citation_subtext(reply.sources or [])
        if sources:
            text += "\n\n" + "\n".join(sources)
        if reply.warnings:
            text += "\n\n" + "\n".join(f"-# {i+1}. {w}" for i, w in enumerate(reply.warnings))
        return text[:4096]

    def _whisper_history(self, session: Session, log, bot_pid: str, p_settings: Dict, whisper_turn: Dict):
        """What a whisper is answered from: `log` as this participant sees it, then the
        whisper itself in its <whisper_context>. The one prompt for a whisper and its
        regeneration, which used to read the whisper back out of the log as a bare
        <private_whisper> -- without the note that it is private -- and exempted every
        turn since the last user message from STM.

        Derived from unified_log, the single source of truth, rather than a shadow copy
        maintained by incremental appends. build_history_for_participant already rewrites
        this participant's own whispers and private responses into their XML tags, and
        hides other participants' — so the privacy boundary is enforced in one place.
        """
        contents = build_history_for_participant(
            log, bot_pid, p_settings, hide_folded=compaction_enabled(session), timestamps=timestamps_shown(session))
        # On the character's clock, like every turn the builder shows it. It went as stored,
        # in UTC, so a character in AEST was whispered to ten hours from its own present.
        clock = reader_clock(session, p_settings.get("timezone"))
        whisper_content = restamp_turn(whisper_turn.get("content") or "", turn_posted_at(whisper_turn), clock)
        prompt = self.cog.global_prompts.get("WHISPER_INJECTION", DEFAULT_WHISPER_INJECTION).format(
            whisper_content=whisper_content.strip())
        # Ensure alternating roles by appending to the last user turn if present
        if contents and contents[-1].get('role', 'user') == 'user':
            contents[-1]['parts'].append(prompt)
        else:
            contents.append({'role': 'user', 'parts': [prompt]})
        return contents

    def _whisper_appearance(self, owner_id: int, profile_name: str, p_settings: Dict):
        """(effective owner, effective name, display name, avatar url, placeholder emoji). A
        profile with no picture of its own has its default one, as in the channel: never the
        bot's."""
        effective_owner_id, effective_profile_name = self.cog.profile_manager._resolve_effective_profile(owner_id, profile_name)
        display_name = effective_profile_name
        avatar_url = default_profile_avatar_url(effective_profile_name)
        appearance = self.cog.profile_manager._get_user_appearance(owner_id, profile_name)
        if appearance:
            display_name = appearance.get("custom_display_name") or display_name
            avatar_url = appearance.get("custom_avatar_url") or avatar_url
        custom_emoji = p_settings.get("placeholder_emoji") or PLACEHOLDER_EMOJI
        return effective_owner_id, effective_profile_name, display_name, avatar_url, custom_emoji

    def _whisper_embed(self, interaction: discord.Interaction, description: str, display_name: str,
                       avatar_url, whisper_message: str,
                       whispered_at: Optional[datetime.datetime] = None) -> discord.Embed:
        """`whispered_at` is the embed's timestamp, which Discord draws in the footer beside
        the whisper it holds; the reply's own time is `_whisper_display`'s."""
        embed = discord.Embed(description=description, color=discord.Color.dark_grey(),
                              timestamp=whispered_at)
        embed.set_author(name=display_name, icon_url=avatar_url)
        embed.set_footer(text=f"{whisper_message}"[:1000], icon_url=interaction.user.display_avatar.url)
        return embed

    async def _run_whisper_turn(self, interaction: discord.Interaction, session: Session, target_participant: Dict, whisper_message: str,
                                cancel: WhisperCancelView, waiting_msg: Optional[discord.Message] = None):
        """The whisper turn proper. Only called with the channel already claimed by
        _execute_whisper -- never call this directly."""
        owner_id = target_participant['owner_id']
        profile_name = target_participant['profile_name']
        participant_key = (owner_id, profile_name)

        user_index = self.cog.profile_manager._get_user_index(owner_id)
        is_borrowed = profile_name in user_index.get("borrowed", [])
        p_settings = self.cog.profile_manager._get_profile_config(owner_id, profile_name, is_borrowed) or {}
        effective_owner_id, effective_profile_name, display_name, avatar_url, custom_emoji = \
            self._whisper_appearance(owner_id, profile_name, p_settings)

        bot_pid = self.cog.profile_manager._get_pid_from_name_any(owner_id, profile_name)
        # Built now, logged only once the character has answered. On the whisperer's
        # clock, as every user turn is stored.
        whisper_turn = {
            "turn_id": str(uuid.uuid4()), "type": "whisper",
            "is_user": True, "speaker_pid": str(interaction.user.id), "target_pid": bot_pid,
            "message_ids": [],
            "content": _format_history_entry(
                interaction.user.name, interaction.created_at, whisper_message,
                self.cog.user_settings.user_timezone(interaction.user.id),
                entity_id=_get_user_hash(interaction.user.id)),
            "timestamp": interaction.created_at.isoformat(),
        }
        contents_for_api_call = self._whisper_history(
            session, session.unified_log, bot_pid, p_settings, whisper_turn)

        placeholder_embed = self._whisper_embed(interaction, self._placeholder(custom_emoji), display_name, avatar_url,
                                                whisper_message, interaction.created_at)
        if waiting_msg is not None:
            placeholder_msg = await waiting_msg.edit(content=None, embed=placeholder_embed)
        else:
            placeholder_msg = await interaction.followup.send(embed=placeholder_embed, view=cancel, ephemeral=True, wait=True)

        try:
            reply = await self._whisper_reply(
                interaction, session, target_participant, p_settings, contents_for_api_call,
                placeholder_msg, custom_emoji, display_name, avatar_url, "whisper")
        except asyncio.CancelledError:
            return
        cancel.task = None  # Landed: from here it is logged, and Cancel is too late.

        if reply.blocked:
            # Nothing is logged: the character said nothing, and the whisper is theirs to send again.
            await placeholder_msg.edit(embed=self._whisper_embed(
                interaction, self._whisper_display(reply), display_name, avatar_url, whisper_message,
                interaction.created_at), view=None)
            return

        # Recorded with its citations, as a session turn is; the warnings are shown, never
        # recorded -- the model would read them back as something the character said.
        response_text = reply.text
        sources = _format_citation_subtext(reply.sources or [])
        if sources:
            response_text += "\n\n" + "\n".join(sources)

        whisper_turn_id = whisper_turn["turn_id"]
        session.unified_log.append(intern_turn(whisper_turn))

        response_turn_id = str(uuid.uuid4())
        profile_id = self.cog.profile_manager._get_profile_id(effective_owner_id, effective_profile_name)
        now = datetime.datetime.now(datetime.timezone.utc)
        # On the character's clock, as its session turns are.
        response_content = _format_history_entry(
            profile_name, now, response_text, p_settings.get("timezone", "UTC"), entity_id=profile_id)

        resp_log = {
            "turn_id": response_turn_id, "type": "private_response",
            "is_user": False, "speaker_pid": bot_pid, "target_id": interaction.user.id,
            "message_ids":[],
            "content": response_content,
            "timestamp": now.isoformat()
        }

        session.unified_log.append(intern_turn(resp_log))

        # Both turns are already in unified_log above; build_history_for_participant
        # wraps them in <private_whisper> / <private_response> when it derives this
        # participant's history, so there is no second copy to maintain here.

        # Add to pending whispers to be injected into the next public turn
        session.pending_whispers.setdefault(participant_key, []).append(whisper_turn)

        # [NEW] Immediate persistence for private whisper turns
        session_type = session.config.type
        await self.cog.session_manager.flush_session((interaction.channel_id, None, None), session_type)

        # self.cog, not self. WhisperActionView reaches for cog.multi_profile_channels and
        # cog.generation_service; handed the GenerationService instead, every button press
        # raised AttributeError inside the callback and surfaced as "This interaction
        # failed" -- which is why Delete and Regenerate did nothing at all.
        view = WhisperActionView(self.cog, interaction, whisper_turn_id, response_turn_id, target_participant, whisper_message)
        resp_msg = await placeholder_msg.edit(
            embed=self._whisper_embed(interaction, self._whisper_display(reply, now), display_name, avatar_url,
                                      whisper_message, interaction.created_at),
            view=view)

        # Inject the message ID back into the log turn
        if resp_msg:
            resp_log["message_ids"] = [resp_msg.id]
            await self.cog.session_manager.flush_session((interaction.channel_id, None, None), session_type)

    async def _execute_whisper_regeneration(self, interaction: discord.Interaction, whisper_turn_id: str, response_turn_id: str, target_participant: Dict, whisper_message: str,
                                            keep: Optional[discord.ui.View] = None):
        """Gate, claim, run, release -- the same contract as _execute_whisper.

        `keep` is the screen it was pressed on, when that is not a whisper card (Whisper
        History): the new reply is drawn on it with its controls, and Cancel brings it back.

        This is a component interaction, so the 3-second response deadline is what decides
        the shape: the waiting notice has to *be* the response, and the placeholder then
        edits it, rather than the other way round.
        """
        session = self.cog.multi_profile_channels.get(interaction.channel_id)

        # [NEW] Force hydration if session exists or might exist on disk
        if not session or not session.is_hydrated:
            session = await self.cog.session_manager._ensure_session_hydrated(interaction.channel_id, session.config.type if session else "multi")

        if not session:
            await interaction.response.send_message(embed=text_embed("Session not found."), ephemeral=True)
            return
        # A regenerated whisper is a new one; /whisper asks the same before sending.
        if not feature_allowed(session, "whispers", is_guild_admin(interaction.user)):
            await interaction.response.send_message(embed=text_embed(feature_refusal(session, "whispers")), ephemeral=True)
            return

        # Cancelled, the card goes back to the reply it was showing, its buttons with it.
        cancel = WhisperCancelView(self.cog, interaction.message.embeds[0], keep or WhisperActionView(
            self.cog, interaction, whisper_turn_id, response_turn_id, target_participant, whisper_message))
        session.runtime.whisper_waiting += 1
        answered = False
        try:
            if session.runtime.busy():
                await interaction.response.edit_message(content=None, embed=text_embed(WHISPER_WAITING_NOTICE), view=cancel)
                answered = True

            if not await self.cog.session_manager._wait_for_session_flags(
                session, SESSION_BUSY_FLAGS, WHISPER_BUSY_WAIT_TIMEOUT_SECONDS
            ):
                timed_out = (f"The session is still busy after {int(WHISPER_BUSY_WAIT_TIMEOUT_SECONDS)}s. "
                             "Nothing was regenerated \u2014 try again in a moment.")
                if answered:
                    await interaction.edit_original_response(content=None, embed=dismissible(text_embed(timed_out)), view=None)
                else:
                    await interaction.response.send_message(embed=text_embed(timed_out), ephemeral=True)
                return

            session.runtime.is_whispering = True
        finally:
            session.runtime.whisper_waiting = max(0, session.runtime.whisper_waiting - 1)

        try:
            await self._run_whisper_regeneration(interaction, session, whisper_turn_id, response_turn_id, target_participant, whisper_message, cancel, answered)
        finally:
            session.runtime.is_whispering = False

    async def _run_whisper_regeneration(self, interaction: discord.Interaction, session: Session, whisper_turn_id: str, response_turn_id: str, target_participant: Dict, whisper_message: str,
                                        cancel: WhisperCancelView, answered: bool = False):
        """Only called with the channel already claimed by _execute_whisper_regeneration."""
        owner_id = target_participant['owner_id']
        profile_name = target_participant['profile_name']

        user_index = self.cog.profile_manager._get_user_index(owner_id)
        is_borrowed = profile_name in user_index.get("borrowed", [])
        p_settings = self.cog.profile_manager._get_profile_config(owner_id, profile_name, is_borrowed) or {}
        effective_owner_id, effective_profile_name, display_name, avatar_url, custom_emoji = \
            self._whisper_appearance(owner_id, profile_name, p_settings)

        # When the whisper was sent, not this press: from the log, which the card was drawn from.
        whispered_at = next((turn_posted_at(t) for t in session.unified_log
                             if t.get("turn_id") == whisper_turn_id), None)
        placeholder_embed = self._whisper_embed(interaction, self._placeholder(custom_emoji), display_name, avatar_url,
                                                whisper_message, whispered_at)
        if answered:
            # The waiting notice already consumed the interaction response.
            await interaction.edit_original_response(content=None, embed=placeholder_embed, view=cancel)
        else:
            await interaction.response.edit_message(embed=placeholder_embed, view=cancel)
        placeholder_msg = await interaction.original_response()

        # Reconstruct context for AI
        log = session.unified_log
        indices = {t.get("turn_id"): i for i, t in enumerate(log)
                   if t.get("turn_id") in (whisper_turn_id, response_turn_id)}
        if response_turn_id not in indices:
            await interaction.edit_original_response(embed=dismissible(text_embed("Original response not found in log.")), view=None)
            return
        # The log as it stood when the whisper was sent, and the whisper as it was logged.
        cut = indices.get(whisper_turn_id, indices[response_turn_id])
        whisper_turn = log[cut] if whisper_turn_id in indices else {"content": whisper_message}

        bot_pid = self.cog.profile_manager._get_pid_from_name_any(owner_id, profile_name)
        participant_history = self._whisper_history(session, log[:cut], bot_pid, p_settings, whisper_turn)

        try:
            reply = await self._whisper_reply(
                interaction, session, target_participant, p_settings, participant_history,
                placeholder_msg, custom_emoji, display_name, avatar_url, "whisper_regen")
        except asyncio.CancelledError:
            return
        cancel.task = None  # Landed: from here it is logged, and Cancel is too late.

        if reply.blocked:
            # The old reply stays in the log; this one only says why it was not replaced.
            await interaction.edit_original_response(embed=self._whisper_embed(
                interaction, ("Regeneration failed.\n\n" + self._whisper_display(reply))[:4096],
                display_name, avatar_url, whisper_message, whispered_at), view=cancel.restore_view)
            return

        response_text = reply.text
        sources = _format_citation_subtext(reply.sources or [])
        if sources:
            response_text += "\n\n" + "\n".join(sources)

        # Update log
        profile_id = self.cog.profile_manager._get_profile_id(effective_owner_id, effective_profile_name)
        now = replied_at = datetime.datetime.now(datetime.timezone.utc)
        for turn in log:
            if turn.get("turn_id") == response_turn_id:
                # Rewrites what the reply says, not when: the same as a session turn's
                # regeneration (see _execute_regeneration).
                replied_at = turn_posted_at(turn) or now
                turn["content"] = _format_history_entry(
                    profile_name, replied_at, response_text,
                    p_settings.get("timezone", "UTC"), entity_id=profile_id)
                turn["edited_at"] = now.isoformat()
                turn.pop('thought_signature', None) # Clean up legacy signature
                break

        await self.cog.session_manager._save_session_to_disk((interaction.channel_id, None, None), session.config.type, log)
        # No is_hydrated=False here: this rewrites one turn's content, which nothing
        # derives from, and clearing the flag without rehydrating left the session
        # holding a full unified_log that _evict_inactive_sessions then skipped --
        # its entire body is gated on is_hydrated, so the log never got released.

        await interaction.edit_original_response(
            embed=self._whisper_embed(interaction, self._whisper_display(reply, replied_at), display_name,
                                      avatar_url, whisper_message, whispered_at),
            view=cancel.restore_view)
