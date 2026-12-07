import re
import uuid
import asyncio
import datetime
import discord
from typing import Any, Dict, Optional, Tuple

from ...utils.constants import (
    DEFAULT_SPEAK_REWRITE_STRICT, DEFAULT_SPEAK_REWRITE_LOOSE,
    SPEAK_REWRITE_HISTORY_TURNS, SPEAK_REWRITE_MAX_INPUT_CHARS,
    PLACEHOLDER_EMOJI, EDIT_ATTRIBUTION, PROFILE_MESSAGE_MAX_LENGTH,
)
from ...utils.constants import SAFETY_SETTINGS
from ...utils.helpers import (
    _format_history_entry, _scrub_response_text,
    expand_server_emojis, resolve_native_tools, resolve_thinking_params, server_context_guild,
    split_turn, suppress_link_previews, tighten_line_spacing,
)
from ...managers.session_manager import intern_turn
from ...managers.session_history import build_history_for_participant, compaction_enabled, timestamps_shown
from ...utils.signatures import unsign
from . import tool_loop
from ...gui.base_components import INTO_V2, text_embed
from ...managers.session_state import Session


#: What the channel shows around a message's share of a reply but the log does not keep:
#: the mention a "mention" response mode puts first, and a /speak or edit credit line.
_LEADING_MENTION = re.compile(r'<@!?\d+> ')
_MENTION = re.compile(r'<@!?(\d+)>')
_TRAILING_CREDIT = re.compile(r'\n\n\|\|-# (?:Authored|Directed|Edited) by <@\d+> \(\d+\)\.\|\|\Z')


def edit_attribution(editor_id: int) -> str:
    """The spoilered line under an edited message, worded as /speak's "Authored by" line."""
    return EDIT_ATTRIBUTION.format(id=editor_id)


class SpeakAsMixin:
    """The `/speak` one-off message injection, verbatim or re-voiced in character,
    and the Edit Profile Message context menu, which rewrites one already sent."""

    async def _execute_speak_as(self, interaction_to_respond: discord.Interaction, channel: discord.abc.Messageable, author: discord.User, profile_name: str, message: str, method: str, style: str = 'verbatim', fidelity: str = 'strict'):
        ctx = await self._resolve_speak_target(interaction_to_respond, channel, author, profile_name, method)
        if ctx is None:
            return

        if style != 'in_character':
            if await self._deliver_speak_as(interaction_to_respond, ctx, message):
                await interaction_to_respond.followup.send(embed=text_embed("Message sent."), ephemeral=True)
            else:
                await interaction_to_respond.followup.send(
                    embed=text_embed("That profile is no longer seated in this channel's session."), ephemeral=True)
            return

        if len(message) > SPEAK_REWRITE_MAX_INPUT_CHARS:
            await interaction_to_respond.followup.send(
                embed=text_embed(f"That line is {len(message):,} characters. In-character delivery takes at most "
                f"{SPEAK_REWRITE_MAX_INPUT_CHARS:,} — shorten it, or send it verbatim."),
                ephemeral=True)
            return

        from ...gui.gui_sessions import SpeakPreviewView, build_speak_placeholder_embed

        # The card goes up before the wait, not after it. A rewrite is a full model call
        # against the character's own prompt, and until it lands the author has an
        # ephemeral that says nothing and a channel where nothing is happening -- the
        # same dead-command problem WHISPER_WAITING_NOTICE solves. It is then edited into
        # the preview rather than replaced, so this costs no extra message.
        placeholder = await interaction_to_respond.followup.send(
            embed=build_speak_placeholder_embed(self.cog, ctx, message, fidelity),
            ephemeral=True, wait=True)

        rewritten, error = await self._rewrite_in_character(ctx, message, fidelity, placeholder)
        if not rewritten:
            # Never silently fall back to posting the raw text: the author asked for the
            # character's voice, and delivering their own words under the character's
            # face is a different message than the one they approved.
            await placeholder.edit(
                embed=text_embed(f"{ctx['speaker_display_name']} could not deliver that line.\n-# {error}"))
            return

        view = SpeakPreviewView(self.cog, interaction_to_respond, ctx, message, rewritten, fidelity)
        await placeholder.edit(**INTO_V2, view=view.framed(view.build_embed()))

    # --- Resolution -----------------------------------------------------------

    async def _resolve_speak_target(self, interaction_to_respond: discord.Interaction, channel: discord.abc.Messageable, author: discord.User, profile_name: str, method: str) -> Optional[Dict[str, Any]]:
        """Every gate `/speak` applies, resolved once into the context both styles need.

        Split out of _execute_speak_as so the in-character path can resolve, generate,
        preview and only then deliver -- three entry points into the same gate rather
        than a second copy of it.
        """
        user_id = author.id
        index = self.cog.profile_manager._get_user_index(user_id)

        is_borrowed = profile_name in index.get("borrowed", [])
        is_personal = profile_name in index.get("personal", [])

        if not is_borrowed and not is_personal:
            await interaction_to_respond.followup.send(embed=text_embed(f"You do not have a profile named '{profile_name}'."), ephemeral=True)
            return None

        if isinstance(channel, (discord.TextChannel, discord.Thread)):
            if not channel.permissions_for(channel.guild.me).send_messages:
                await interaction_to_respond.followup.send(embed=text_embed("I do not have permission to send messages in that channel."), ephemeral=True)
                return None

        effective_owner_id = user_id
        effective_profile_name = profile_name
        profile_data_source = {}

        if is_borrowed:
            borrowed_data = self.cog.profile_manager._get_profile_config(user_id, profile_name, True) or {}
            effective_owner_id, effective_profile_name = \
                self.cog.profile_manager._resolve_effective_profile(user_id, profile_name)
            profile_data_source = self.cog.profile_manager._get_profile_config(effective_owner_id, effective_profile_name, False) or {}
            own_config = borrowed_data
        else:
            profile_data_source = self.cog.profile_manager._get_profile_config(user_id, profile_name, False) or {}
            own_config = profile_data_source

        refusal = self.cog.content_rating.placement_refusal(effective_owner_id, effective_profile_name, channel)
        if refusal:
            await interaction_to_respond.followup.send(embed=text_embed(f"**{effective_profile_name}** {refusal}"), ephemeral=True)
            return None

        delivery_method = 'webhook'
        child_bot_id = None

        session = self.cog.multi_profile_channels.get(channel.id)
        
        # [NEW] Force hydration if session exists or might exist on disk
        if not session or not session.is_hydrated:
            session = await self.cog.session_manager._ensure_session_hydrated(channel.id, "multi")

        if session:
            participant_data = next((p for p in session.profiles if p.get("owner_id") == user_id and p.get("profile_name") == profile_name), None)
            if not participant_data:
                await interaction_to_respond.followup.send(embed=text_embed(f"The profile '{profile_name}' is not an active participant in this channel's multi-profile session."), ephemeral=True)
                return None

            session_method = participant_data.get("method", "webhook")
            child_bot_id = participant_data.get("bot_id")

            if method == 'auto':
                delivery_method = session_method
            elif method == 'child_bot':
                if session_method == 'child_bot' and child_bot_id:
                    delivery_method = 'child_bot'
                else:
                    await interaction_to_respond.followup.send(embed=text_embed(f"This profile is not configured to use a Child Bot in this session. Cannot use 'child_bot' method."), ephemeral=True)
                    return None
        else:
            linked_bot_id = next((bot_id for bot_id, data in self.cog.child_bots.items() if data.get("owner_id") == effective_owner_id and data.get("profile_name") == effective_profile_name), None)
            if linked_bot_id and channel.guild.get_member(int(linked_bot_id)):
                child_bot_id = linked_bot_id

            if method == 'auto':
                if child_bot_id:
                    delivery_method = 'child_bot'
            elif method == 'child_bot':
                if child_bot_id:
                    delivery_method = 'child_bot'
                else:
                    await interaction_to_respond.followup.send(embed=text_embed(f"The profile '{effective_profile_name}' is not linked to a Child Bot, or that bot is not present in this server. Cannot use 'child_bot' method."), ephemeral=True)
                    return None

        speaker_display_name = effective_profile_name
        appearance_data = self.cog.profile_manager._get_user_appearance(user_id, profile_name)
        if appearance_data.get("custom_display_name"):
            speaker_display_name = appearance_data["custom_display_name"]

        return {
            "channel": channel,
            "author": author,
            "user_id": user_id,
            # The invoker's handle on the profile -- a borrow keeps its own config, so
            # this is what the persona, the model slots and the thinking level resolve
            # through, matching _multi_profile_worker.
            "profile_name": profile_name,
            "is_borrowed": is_borrowed,
            # The original, for appearance, safety policy and the child-bot link.
            "effective_owner_id": effective_owner_id,
            "effective_profile_name": effective_profile_name,
            "profile_data_source": profile_data_source,
            "delivery_method": delivery_method,
            "child_bot_id": child_bot_id,
            "speaker_display_name": speaker_display_name,
            "profile_id": self.cog.profile_manager._get_profile_id(effective_owner_id, effective_profile_name),
            # Read off the invoker's handle, like every other config value here: a borrow
            # owns its own placeholder emoji. Carried in ctx so the preview and the
            # waiting card it grows out of are built from one resolution.
            "placeholder_emoji": own_config.get("placeholder_emoji") or PLACEHOLDER_EMOJI,
        }

    # --- In-character rewrite -------------------------------------------------

    async def _rewrite_in_character(self, ctx: Dict[str, Any], source_text: str, fidelity: str,
                                    placeholder_msg: Optional[discord.Message] = None, draw=None):
        """Re-voice `source_text` as the character. Returns (text, error_message).

        `placeholder_msg` is the ephemeral card to tick while the model works. Absent,
        the generation runs exactly as before and nothing is edited. `draw`, when the card
        is Components V2 (the preview's Reroll), draws each tick in place of an embed edit.

        The prompt is the one the profile would get for an ordinary turn --
        _construct_system_instructions unchanged, history from
        build_history_for_participant unchanged -- with the directive appended as the
        last part of the final user turn.

        That position is the feature. Every block in the system instruction says "you
        are mid-scene, continue the conversation", and <session_rules> says
        "Write only your own reply"; a rewrite directive placed anywhere earlier loses
        to them and the model answers the transcript instead of re-voicing the line.

        The history tail is SPEAK_REWRITE_HISTORY_TURNS rather than the profile's STM
        window for the same reason: enough to catch the tone the scene is in, not so
        much that the pull to continue it wins anyway.
        """
        channel = ctx["channel"]
        owner_id = ctx["user_id"]
        profile_name = ctx["profile_name"]
        guild_id = channel.guild.id if getattr(channel, "guild", None) else 0

        p_settings = self.cog.profile_manager._get_profile_config(
            owner_id, profile_name, ctx["is_borrowed"]) or {}

        template = (DEFAULT_SPEAK_REWRITE_LOOSE if fidelity == 'loose'
                    else DEFAULT_SPEAK_REWRITE_STRICT)
        key = "SPEAK_REWRITE_LOOSE" if fidelity == 'loose' else "SPEAK_REWRITE_STRICT"
        directive = self.cog.global_prompts.get(key, template).format(source_text=source_text.strip())

        session = self.cog.multi_profile_channels.get(channel.id)
        contents = []
        if session:
            bot_pid = self.cog.profile_manager._get_pid_from_name_any(owner_id, profile_name)
            contents = build_history_for_participant(
                session.unified_log, bot_pid,
                {**p_settings, "stm_length": SPEAK_REWRITE_HISTORY_TURNS},
                hide_folded=compaction_enabled(session), timestamps=timestamps_shown(session), stepped=False,
            )

        # One tuple for the prompt and both models -- see tool_loop.
        functions = tool_loop.functions_for(p_settings, has_server=bool(guild_id))
        try:
            system_instruction, turn_context, _, temp, top_p, top_k, primary_model, fallback_model = await asyncio.to_thread(
                self._construct_system_instructions,
                owner_id, profile_name, channel.id, is_multi_profile=bool(session),
                functions=functions,
            )
        except Exception as e:
            return None, f"Could not build the character's prompt: {e}"

        # Its own final user turn where the history allows one. Merged into a trailing
        # user turn only when there is one, which is what the adapters' role handling
        # everywhere else in the codebase expects. The turn context goes ahead of the
        # directive, which must stay last.
        final_parts = [p for p in (turn_context, directive) if p]
        if contents and contents[-1].get('role') == 'user':
            contents[-1]['parts'].extend(final_parts)
        else:
            contents.append({'role': 'user', 'parts': final_parts})

        safety_settings = SAFETY_SETTINGS
        tools = resolve_native_tools(p_settings)
        fn_ctx = tool_loop.FunctionContext(
            owner_id=owner_id, profile_name=profile_name,
            author_dn=ctx["speaker_display_name"], guild_id=guild_id or None,
            triggering_user_id=getattr(ctx.get("author"), "id", owner_id),
            safety_settings=safety_settings, channel_id=getattr(channel, "id", None))

        gen_config = {"temperature": temp, "top_p": top_p, "top_k": top_k}
        # Mutated in place by every attempt, so a fallback keeps ticking the card the
        # primary was already ticking rather than opening a second one beside it.
        state_container = {
            "custom_emoji": ctx.get("placeholder_emoji") or PLACEHOLDER_EMOJI,
            "placeholder_msg": placeholder_msg,
            **({"draw": draw} if draw else {}),
        }

        async def _attempt(model_name, is_fallback):
            # The response slot, not `utility`: this is a visible in-character line and
            # gets what a real one gets. `utility` is for internal passes with no
            # profile setting to hang off, and its shipped default is low/dynamic.
            model = self.cog.api_service._instantiate_model(
                model_name, guild_id, owner_id, system_instruction, safety_settings,
                resolve_thinking_params(p_settings, "response",
                                        "fallback" if is_fallback else "primary", cog=self.cog,
                                        subscription=self.cog.storage_manager.subscription_payer(
                                            guild_id, owner_id)),
                tools, p_settings, config_owner_id=owner_id, functions=functions,
            )

            async def send(turn, cfg):
                reply, _ = await self._generate_with_heartbeat(
                    model, turn, cfg, channel, None, None,
                    is_fallback=is_fallback, message_type="embed",
                    existing_state=state_container)
                return reply

            looped = await tool_loop.run(self.cog, model, contents, gen_config, fn_ctx, send)
            return looped.response, state_container

        status = "api_error"
        try:
            primary_model, fallbacks = self.cog.api_service.model_chain(
                {**p_settings, "primary_model": primary_model, "fallback_model": fallback_model},
                "primary_model", owner_id, guild_id=guild_id, user_id=owner_id)
            result, model_used, _was_fallback = await self.cog.api_service.run_with_fallback(
                primary_model, fallbacks, _attempt, label="Speak rewrite")
            response, _state = result
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.cog._log_api_call(user_id=owner_id, guild_id=guild_id, context="speak_rewrite",
                                   model_used=primary_model, status=status)
            return None, str(e)

        if not response or not response.candidates:
            self.cog._log_api_call(user_id=owner_id, guild_id=guild_id, context="speak_rewrite",
                                   model_used=model_used, status="blocked_by_safety")
            return None, "The response was empty or blocked by a safety filter."

        self.cog._log_api_call(user_id=owner_id, guild_id=guild_id, context="speak_rewrite",
                               model_used=model_used, status="success")

        text = (getattr(response, 'text', "") or "").strip()
        text, _ = self._extract_and_apply_neuro_state(text, owner_id, profile_name)

        # The model routinely echoes the tag it was addressed in. Both are in
        # SYSTEM_XML_TAGS, so strip_tag_blocks would delete the entire reply
        # rather than the wrapper -- the same trap _run_whisper_turn strips for
        # <private_response>. Unwrap before scrubbing, not after.
        for tag in ("rewrite_request", "source_text"):
            text = text.replace(f"<{tag}>", "").replace(f"</{tag}>", "")

        names = [ctx["speaker_display_name"], ctx["effective_profile_name"], profile_name]
        if session:
            for p in session.profiles:
                names.append(p['profile_name'])
                other_name, _ = self._resolve_appearance_data(p['owner_id'], p['profile_name'])
                names.append(other_name)

        text = tighten_line_spacing(_scrub_response_text(text, participant_names=names).strip(),
                                    self.cog.profile_manager.author_config(owner_id, profile_name))
        guild = server_context_guild(session, channel)
        if guild is not None:
            text = expand_server_emojis(text, guild)
        if not text:
            return None, "The response was empty after cleanup."
        return text, None

    # --- Delivery -------------------------------------------------------------

    async def _deliver_speak_as(self, interaction_to_respond: discord.Interaction, ctx: Dict[str, Any], text: str, *, style: str = 'verbatim') -> bool:
        """Log the turn and send it. Returns False if the session moved out from under us.

        The session is re-read here rather than carried in `ctx`: the in-character path
        puts a preview and an author's attention span between resolution and delivery,
        and in that gap the session can be suspended, purged, or reseated without this
        profile.
        """
        channel = ctx["channel"]
        author = ctx["author"]

        session = self.cog.multi_profile_channels.get(channel.id)
        if session:
            if not session.is_hydrated:
                session = await self.cog.session_manager._ensure_session_hydrated(channel.id, session.config.type)
            if session and not any(p.get("owner_id") == ctx["user_id"] and p.get("profile_name") == ctx["profile_name"]
                                   for p in session.profiles):
                return False

        history_line = _format_history_entry(
            ctx["speaker_display_name"], interaction_to_respond.created_at, text,
            entity_id=ctx["profile_id"])

        display_message = f"{text}\n\n||-# {'Directed by' if style == 'in_character' else 'Authored by'} {author.mention} ({author.id}).||"

        turn_object = None
        if session:
            turn_id = str(uuid.uuid4())
            turn_object = {
                "turn_id": turn_id,
                "is_user": False,
                # The seat's, as the worker's turns are: the owner the PID belongs to. A
                # borrow was filed under its source, so the pair named no one profile.
                "speaker_pid": self.cog.profile_manager._get_pid_from_name_any(ctx["user_id"], ctx["profile_name"]),
                "owner_id": ctx["user_id"],
                "profile_name": ctx["profile_name"],
                "message_ids": [],
                "content": history_line,
                # Who put these words in the character's mouth. The attribution used to
                # live only in the Discord message body, so a reloaded log could not tell
                # a puppeted turn from a generated one -- not for the critic, not for
                # compaction, and not for whoever is reading the log afterwards.
                "authored_by": author.id,
                "speak_style": style,
            }
            session.unified_log.append(intern_turn(turn_object))

            session_type = session.config.type
            self.cog.session_manager._mark_session_accessed(channel.id)
            # message_ids land below once the send returns, and that flush persists both.
            self.cog.session_manager.mark_session_dirty((channel.id, None, None), session_type)

        sent_messages = []
        if ctx["delivery_method"] == 'child_bot' and ctx["child_bot_id"]:
            profile_data_source = ctx["profile_data_source"]
            payload = {
                "channel_id": channel.id,
                "content": display_message,
                "realistic_typing": profile_data_source.get("realistic_typing_enabled", False),
                "typing_cps": profile_data_source.get("typing_cps", 30.0),
                "typing_max_delay": profile_data_source.get("typing_max_delay", 2.5),
                "typing_mode": profile_data_source.get("typing_mode", "sentence"),
                "signer": (ctx["user_id"], ctx["profile_name"]),
            }
            sent_messages = await self.cog.child_bot_manager.execute_send(ctx["child_bot_id"], payload)
        else:
            sent_messages = await self._send_channel_message(
                channel, display_message,
                profile_owner_id_for_appearance=ctx["effective_owner_id"],
                profile_name_for_appearance=ctx["effective_profile_name"],
                # Shown as a borrow's source, signed as the borrow: who ran it.
                signer=(ctx["user_id"], ctx["profile_name"])
            )

        if sent_messages and turn_object and session:
            for msg in sent_messages:
                turn_object.setdefault("message_ids", []).append(msg.id)
            session.runtime.last_bot_message_id = sent_messages[-1].id
            await self.cog.session_manager.flush_session((channel.id, None, None), session.config.type)

        return True

    # --- Editing a sent message -----------------------------------------------

    def _profile_edit_target(self, session: Optional[Session], message: discord.Message) -> Tuple[Optional[Dict], str]:
        """What an edit of `message` rewrites, or (None, refusal).

        One message, not the whole reply: every message a profile sends leaves room for
        the edit's line (PROFILE_MESSAGE_MAX_LENGTH), so any one of them can take it. Its
        text is found in the turn by its words, not its characters: realistic typing
        rejoins sentences with single spaces, so the channel's whitespace is not the log's.

        Asked when the form opens and again on submit, against the message as it is then,
        since a round can run while an admin types. Any profile's reply: the caller has
        already required a server admin. Refused while the channel is busy -- a round or
        a regeneration may be writing this turn -- and for a turn folded into the
        synopsis, which would go on repeating the old words to every prompt.
        """
        session = session or {}
        turn = next((t for t in session.unified_log or ()
                     if message.id in (t.get("message_ids") or ())), None)
        if not turn or turn.get("is_user") is not False or turn.get("type"):
            return None, "Only a profile's reply in this channel's session can be edited."
        if turn.get("compacted"):
            return None, "That reply is folded into the session synopsis, so it can no longer be edited."
        if session.runtime.busy():
            return None, "The channel is busy. Try again once the current turn has finished."
        parts = split_turn(turn.get("content"))
        if not parts:
            return None, "That reply is stored in an older format and cannot be edited."
        # Less the spacer a message carrying a file is sent with (`_send_channel_message_once`):
        # str.split() keeps a zero-width space as a word the stored reply never said.
        posted = _TRAILING_CREDIT.sub("", unsign(message.content or "").removesuffix("\n​"))
        mention = _LEADING_MENTION.match(posted)
        prefix = mention.group(0) if mention else ""
        posted = posted[len(prefix):].strip()
        # A ping was written on the way out (`ping_people`): the log holds it as the
        # character typed it, so it matches any words, and the form shows it by name.
        names = {user.id: user.display_name for user in message.mentions}
        shown = _MENTION.sub(lambda m: f"@{names[int(m[1])]}" if int(m[1]) in names else m[0], posted)
        words = [_MENTION.sub(".+?", re.escape(word)) for word in posted.split()]
        # The first place the reply says these words, should it say them twice.
        span = re.search(r"\s+".join(words), parts[1]) if words else None
        if not span:
            return None, "That message holds none of what the character said (a source line or a file), so there is nothing to edit."
        if len(shown) > PROFILE_MESSAGE_MAX_LENGTH:
            return None, (f"That message was sent before edits had room: it is {len(shown):,} characters, "
                          f"and an edit takes at most {PROFILE_MESSAGE_MAX_LENGTH:,}.")
        return {"turn": turn, "parts": parts, "span": span.span(), "prefix": prefix, "text": shown}, ""

    async def _execute_profile_edit(self, interaction: discord.Interaction, channel, message_id: int, text: str) -> None:
        """Replace what one of a profile's messages says, in the channel and the log. Plain text only.

        The rest of the reply is untouched. The header keeps its name, id and moment; the
        turn records `edited_by` and `edited_at` (a /speak turn keeps its `authored_by`),
        and the message's credit line becomes the edit's. No memory already formed is
        revisited.
        """
        session = self.cog.multi_profile_channels.get(channel.id)
        text = text.strip()
        try:
            message = await channel.fetch_message(message_id)
            target, refusal = self._profile_edit_target(session, message)
        except discord.HTTPException:
            message, target, refusal = None, None, "That message is no longer there to edit."
        if target is not None and not text:
            target, refusal = None, "An edit cannot be empty. Delete the message instead."
        if message is None or target is None:
            # With their text: a modal cannot be reopened from its own submit.
            await interaction.followup.send(
                ephemeral=True,
                embeds=[text_embed(refusal), *([discord.Embed(description=text[:4096])] if text else [])])
            return

        display = target["prefix"] + text + edit_attribution(interaction.user.id)
        # Signed again as the turn's speaker: an edit replaces the whole message, token too.
        signer = (target["turn"].get("owner_id"), target["turn"].get("profile_name"))
        try:
            if message.webhook_id:
                if await self.cog.server_manager.run_webhook(channel, "edit_message", message.id,
                                                             content=display, signer=signer) is None:
                    raise RuntimeError("no webhook in this channel")
            elif str(message.author.id) in self.cog.child_bots:
                # Reports nothing back: a failure is printed by the child bot's manager.
                await self.cog.child_bot_manager.execute_regenerate(
                    str(message.author.id), {"channel_id": channel.id, "message_id": message.id,
                                             "content": display, "signer": signer})
            elif message.author.id == self.cog.bot.user.id:
                await message.edit(content=self.cog.profile_manager.signed(channel, signer, display))
            else:
                raise RuntimeError("it was not sent by this bot")
        except (discord.HTTPException, RuntimeError) as e:
            await interaction.followup.send(embed=text_embed(f"Could not edit that message: {suppress_link_previews(str(e))}"), ephemeral=True)
            return

        turn = target["turn"]
        header, body, closer = target["parts"]
        start, end = target["span"]
        turn["content"] = header + body[:start] + text + body[end:] + closer
        turn["edited_by"] = interaction.user.id
        turn["edited_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        log = session.unified_log or []
        index = next((i for i, t in enumerate(log) if t is turn), 0)
        await self.cog.session_manager.flush_session(
            (channel.id, None, None), session.config.type,
            structural=index < session.log_cold_len)
        await interaction.followup.send(embed=text_embed("Message edited."), ephemeral=True)
