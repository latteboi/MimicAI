import time
import uuid
import asyncio
import discord
from discord import ui
import traceback
import datetime
from typing import Awaitable, Callable, Dict, List, NamedTuple, Optional, Tuple

from ...utils.constants import (
    defaultConfig, MEDIA_CONTEXT_MAX_CHARS, STM_LIMIT_MAX, PLACEHOLDER_EMOJI,
    GEMINI_FREE_TIER_BLOCKED, STATUS_SEARCHING_WEB, STATUS_READING,
)
from ...utils.constants import SAFETY_SETTINGS
from ...utils.helpers import (
    _format_citation_subtext, _format_history_entry, _get_user_hash, default_profile_avatar_url, resolve_grounding_mode,
    suppress_link_previews, turn_posted_at,
)
from . import tool_loop
from .reply import _merge_sources, reply_gen_config
from .triggers import animated_parts, labelled
from ...gui.base_components import V2_TEXT_LIMIT, text_embed
from ...managers.session_state import GlobalChatSession
from ...utils import signatures

#: Speakers named on the card before the rest collapse into "+n". Four fits the status
#: line and the heading at any sensible display-name length.
MAX_NAMED_SPEAKERS = 4
#: Discord's cap on an embed's description.
EMBED_DESCRIPTION_MAX = 4096


def _name_list(names: List[str], limit: int = MAX_NAMED_SPEAKERS) -> str:
    """`Alice, Bob and Carol`, or `Alice, Bob, Carol, Dave +3` past the limit."""
    names = [n for n in names if n]
    if not names:
        return "someone"
    if len(names) <= limit:
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return ", ".join(names[:limit]) + f" +{len(names) - limit}"


def _incoming_from_log(log: List[Dict]) -> List[Dict]:
    """The user turns that produced the newest reply.

    Walked backwards from the last model turn and stopped at the first non-user turn --
    a multi-user round appends one user turn per speaker before the single model turn,
    so the run is the whole round. Backwards rather than `log[::-1]`, which copies the
    entire log on every render.
    """
    model_index = None
    for i in range(len(log) - 1, -1, -1):
        if log[i].get("role") == "model":
            model_index = i
            break
    if model_index is None:
        return []

    incoming: List[Dict] = []
    i = model_index - 1
    while i >= 0 and log[i].get("role") == "user":
        incoming.append(log[i])
        i -= 1
    incoming.reverse()
    return incoming


def with_sources(body: str, sources: Optional[str], limit: int = EMBED_DESCRIPTION_MAX) -> str:
    """A reply and the sources under it, fitted to `limit` characters: the reply is cut to
    make room, since the sources are what a reader checks it against. Appended to the reply
    before the cut, they were the first thing lost. The whole reply stays in the log."""
    tail = f"\n\n{sources}" if sources else ""
    room = max(limit - len(tail), limit // 2)
    if len(body) > room:
        body = body[:room - 1] + "…"
    return (body + tail)[:limit]


def speaker_line(turn: Dict, timezone: str) -> str:
    """A user turn as the character reads it: who said it and when, on the character's
    clock, then what they said. Every round's turns, not only this one's: sent bare, a
    group's earlier rounds read as one voice."""
    return _format_history_entry(turn.get("display_name") or "Someone", turn.get("timestamp") or "",
                                 turn.get("content") or "", timezone,
                                 entity_id=_get_user_hash(turn.get("user_id") or 0))


class CardWords(NamedTuple):
    """What a Global Chat card says, before it is drawn as the card or as an embed."""
    name: str
    avatar: str
    body: str
    sources: Optional[str]
    colour: discord.Colour
    replied_at: Optional[datetime.datetime]
    heading: str        # over `lines`: "In reply to ..."
    lines: str          # the turns the reply answers, one a line; empty when none
    status: str


def _card_words(cog, host_user_id: int, profile_name: str,
                session_data: Optional[GlobalChatSession], *,
                description: Optional[str] = None,
                incoming: Optional[List[Dict]] = None,
                footer: Optional[str] = None,
                colour: Optional[discord.Colour] = None,
                replied_at: Optional[datetime.datetime] = None,
                sources: Optional[str] = None) -> CardWords:
    """The Global Chat card, worded one way wherever it is drawn.

    The view and the generator had each grown their own version and they disagreed: one
    drew grey with a `You: ...` footer under the *host's* avatar, the other blue with
    every speaker's line run together on a single line under the avatar of whoever
    pressed Play. With more than one person in the session both were simply false --
    "You" named whoever happened to be reading, and neither avatar belonged to a
    speaker. So speakers are named apart, and the status line carries the state the
    other people in a channel could not see at all: who may reply, and who is waiting.

    `description` and `incoming` override what the log says, for the placeholder and for
    the round being generated -- its turns are not in the log yet. `footer` replaces the
    status line, which means nothing on a history browser looking at an old round.

    The card is edited in place round after round, so its message's own time says when it
    was opened, nothing more. The reply's time is `replied_at`, or the log's when
    `description` is not overridden, and each incoming line carries its own.

    `sources` are the reply's citation lines, drawn under it (`with_sources`); read off the
    log's reply when `description` is not overridden.
    """
    session_data = session_data or GlobalChatSession()
    log = session_data.unified_log

    eff_owner, eff_name = cog.profile_manager._resolve_effective_profile(host_user_id, profile_name)
    appearance = cog.profile_manager._get_user_appearance(host_user_id, profile_name) or {}
    display_name = appearance.get("custom_display_name") or profile_name
    avatar_url = appearance.get("custom_avatar_url") or default_profile_avatar_url(eff_name)

    last_model = next((t for t in reversed(log) if t.get("role") == "model"), None)
    body = description if description is not None else (last_model or {}).get("content")
    has_reply = bool(body)
    if not has_reply:
        body = "Nothing said here yet. Press **Reply** to start."

    if description is None and last_model:
        replied_at = replied_at or turn_posted_at(last_model)
        sources = sources or last_model.get("sources")

    if incoming is None:
        incoming = _incoming_from_log(log)

    heading = lines = ""
    if incoming:
        # Budgeted per line, not truncated as a whole: one long message from the first
        # speaker would otherwise push everyone else's out entirely. The name and time come
        # out of the line's budget, so the cap never cuts a `<t:>`.
        per_line = max(60, 1000 // len(incoming))
        shown = []
        for turn in incoming[:MAX_NAMED_SPEAKERS * 2]:
            sent_at = turn_posted_at(turn)
            prefix = f"**{(turn.get('display_name') or 'Someone')[:32]}** " + (
                f"{discord.utils.format_dt(sent_at, 't')} " if sent_at else "")
            budget = max(20, per_line - len(prefix))
            text = " ".join((turn.get("content") or "").split()) or "—"
            if len(text) > budget:
                text = text[:budget - 1] + "…"
            shown.append(prefix + text)
        heading = ("In reply to" if len(incoming) == 1
                   else f"In reply to {_name_list([t.get('display_name') for t in incoming])}")[:256]
        lines = "\n".join(shown)[:1024]

    if footer is None:
        status = ["🔒 Only the host can reply" if session_data.is_locked else "🔓 Anyone here can reply"]
        if queue := session_data.pending_queue:
            status.append("waiting on " + _name_list([q.get("display_name") for q in queue.values()]))
        # Only while a round waits for them: that wait is what redraws the count as boxes close.
        if session_data.settle_task and (writing := len(session_data.writing())):
            status.append(f"{writing} still writing")
        footer = " · ".join(status)

    return CardWords(display_name[:256], avatar_url, body, sources,
                     colour or (discord.Colour.blue() if has_reply else discord.Colour.dark_grey()),
                     replied_at, heading, lines, footer[:1024])


def build_global_chat_embed(cog, host_user_id: int, profile_name: str,
                            session_data: Optional[GlobalChatSession], **drawing) -> discord.Embed:
    """The card's words as an embed, for the history browser, which is an ephemeral reply.
    `drawing` as `_card_words` takes it."""
    words = _card_words(cog, host_user_id, profile_name, session_data, **drawing)
    embed = discord.Embed(description=with_sources(words.body, words.sources),
                          colour=words.colour, timestamp=words.replied_at)
    embed.set_author(name=words.name, icon_url=words.avatar)
    if words.lines:
        embed.add_field(name=words.heading, value=words.lines, inline=False)
    embed.set_footer(text=words.status)
    return embed


def build_global_chat_card(cog, host_user_id: int, profile_name: str,
                           session_data: Optional[GlobalChatSession], token: str = "",
                           **drawing) -> ui.Container:
    """The card itself, in Components V2: the profile and the turns it answers beside its
    avatar, the reply under them, then the status line. The caller adds the buttons.

    `token` is the card's signature, and ends the status line: a V2 message has no
    `content`, where every other signature lives (MESSAGE_SIGNATURES.md). The line is
    stripped of any other, so only ours ends it. The reply is cut to what the 4,000
    characters a V2 message holds leave it. `drawing` as `_card_words` takes it."""
    words = _card_words(cog, host_user_id, profile_name, session_data, **drawing)
    head = f"### {words.name}" + (f"\n-# {words.heading}\n{words.lines}" if words.lines else "")
    when = f" · {discord.utils.format_dt(words.replied_at, 'R')}" if words.replied_at else ""
    status = signatures.attach(f"-# {words.status}{when}", token)
    body = with_sources(words.body, words.sources, V2_TEXT_LIMIT - len(head) - len(status))
    return ui.Container(ui.Section(head, accessory=ui.Thumbnail(words.avatar)),
                        ui.TextDisplay(body), ui.TextDisplay(status), accent_colour=words.colour)


class GlobalChatMixin:
    """The `/profile global_chat` session (its own model-caching and history path,
    separate from the multi-profile worker).

    Not a DM and not a channel of messages: the conversation is one card, posted
    wherever the command was run and edited in place by GlobalChatCard. History
    is keyed on (host, profile) rather than on a channel, which is what makes it
    "global" -- the same conversation continues in any server, or in a DM.
    """

    def global_chat_keys(self, host_user_id: int, guild_id: Optional[int],
                         profile_data: Dict) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """(Gemini key, OpenRouter key, why none can run this) for a conversation on the host's own keys.

        Asked when the card opens as well as on each reply, so it does not open into a
        Reply button that can only refuse. The host's own key, carrying a conversation
        others can be let into wherever the card was opened: a free Gemini tier answers to
        that server's policy, and is refused with no server at all. See cogs/utils/data_policy.
        """
        storage = self.cog.storage_manager
        user_api_key = storage._get_api_key_for_user(host_user_id, "gemini")
        or_key = storage._get_api_key_for_user(host_user_id, "openrouter")
        has_ollama = (str(profile_data.get("primary_model") or "").upper().startswith("OLLAMA/")
                      and self.cog.user_settings.may_use_ollama(host_user_id))
        gemini_blocked = bool(user_api_key) and not storage.personal_gemini_allowed_in_conversation(
            host_user_id, guild_id)
        if gemini_blocked:
            user_api_key = None
        block = None
        if not user_api_key and not or_key and not has_ollama:
            block = (GEMINI_FREE_TIER_BLOCKED if gemini_blocked else
                     "The host of this session needs to submit a personal API key using `/settings` to use this feature.")
        return user_api_key, or_key, block

    async def _global_chat_turns(self, turns: List[Dict]) -> List[Dict]:
        """Each turn as it is logged: `content` with its text files read in and a tag per
        file, and `media`, the parts the character is shown. A queued turn is made from what
        was typed and attached (`_compose_user_turn`, a session message's builder); a logged
        one, sent again by Regenerate, is made already."""
        made = []
        for turn in turns:
            if "attachments" not in turn:
                made.append(turn)
                continue
            composed = await self._compose_user_turn(turn["content"], turn["attachments"])
            entry = {k: turn[k] for k in ("user_id", "display_name", "timestamp")}
            entry["content"] = composed.content
            if composed.media_parts:
                entry["media"] = composed.media_parts
            made.append(entry)
        return made

    async def _execute_global_chat(self, interaction: discord.Interaction, host_user_id: int, profile_name: str,
                                   queued_turns: List[Dict], on_landed: Callable[[], None],
                                   draw: Callable[..., Awaitable], replacing: Optional[Dict] = None):
        """`on_landed` is called the moment the reply is in hand, before anything is logged: the
        card's Cancel is refused from then on, and a round that never calls it is put back.

        `draw(**drawing)` draws the card with `drawing` over what the log says, as
        `build_global_chat_card` takes it, and `draw()` as the log says. The card is a V2
        message, so every edit sends it whole, buttons too: the card draws, not the round
        (`GlobalChatCard._round`).

        `queued_turns` are the card's queue: what each person typed, and the files they
        attached. With `replacing`, the log's last reply, they are the logged turns it
        answered, sent again (Regenerate): the round is left out of the history, and only
        its reply is swapped once the new one lands."""
        t1_start_mono = time.monotonic()
        t1_start_utc = datetime.datetime.now(datetime.timezone.utc)

        source_owner_id, source_profile_name = \
            self.cog.profile_manager._resolve_effective_profile(host_user_id, profile_name)

        profile_data = self.cog.profile_manager._get_profile_config(source_owner_id, source_profile_name, False)

        if not profile_data:
            await interaction.followup.send(embed=text_embed(f"The source for '{profile_name}' could not be found."), ephemeral=True)
            return

        # Global Chat takes an Allowed profile alone. Read through the resolver rather
        # than off the config, so a borrowed profile is judged by its source's rating.
        allowed, deny_reason = self.cog.content_rating.content_capability(
            host_user_id, profile_name, "global_chat")
        if not allowed:
            await interaction.followup.send(
                embed=text_embed(f"**'{profile_name}' cannot be used in Global Chat.**\n{deny_reason}"), ephemeral=True)
            return

        # The host's own copy from here on, as a session reads a seated borrow's: a borrow
        # owns its config, and its models and sampling are what the host set on it.
        is_borrowed = profile_name in self.cog.profile_manager._get_user_index(host_user_id).get("borrowed", [])
        profile_data = self.cog.profile_manager._get_profile_config(
            host_user_id, profile_name, is_borrowed) or {}

        user_api_key, or_key, block = self.global_chat_keys(host_user_id, interaction.guild_id, profile_data)
        if block:
            await interaction.followup.send(embed=text_embed(block), ephemeral=True)
            return

        model_cache_key = ('global', host_user_id, profile_name)

        try:
            # The people writing in this round: whose birthdays the character may know.
            present_users = [(t["user_id"], t["display_name"]) for t in queued_turns]
            # No server, so no `recall`: memories are filed per server. One tuple for the
            # prompt and every model -- see tool_loop.
            functions = tool_loop.functions_for(profile_data, has_server=False,
                                                can_search=bool(user_api_key or or_key))
            # Channel 0 resolves to no channel: the card can be opened in any.
            (system_instruction, turn_context, _, temp, top_p, top_k,
             primary_model, fallback_model_name) = await asyncio.to_thread(
                self._construct_system_instructions, host_user_id, profile_name, 0,
                present_users=present_users, functions=functions)

            session_data = self.cog.global_chat_sessions.get(model_cache_key)
            if not session_data:
                session_data = await self.cog.session_manager._load_session_from_disk(model_cache_key, 'global_chat')

            if not session_data:
                session_data = GlobalChatSession()

            self.cog.global_chat_sessions[model_cache_key] = session_data

            self.cog.session_manager._mark_session_accessed(model_cache_key)

            session_data.unified_log = session_data.unified_log[-(STM_LIMIT_MAX * 2):]
            user_tz = profile_data.get("timezone", "UTC")
            # Derived from unified_log on every turn, leaving out a round being regenerated:
            # it is sent again as this one.
            skip = {t.get("turn_id") for t in (*queued_turns, replacing or {}) if t.get("turn_id")}
            rebuilt_history = [
                {'role': t.get('role'),
                 'parts': [speaker_line(t, user_tz) if t.get('role') == 'user' else t.get('content')]}
                for t in session_data.unified_log if t.get("turn_id") not in skip]

            combined_prompt_text = "\n\n".join([f"{t['display_name']}: {t['content']}" for t in queued_turns])

            contents_for_api_call =[]

            final_user_parts = []
            turn_warnings =[]

            custom_emoji = profile_data.get("placeholder_emoji") or PLACEHOLDER_EMOJI

            # `incoming` is passed explicitly: this round's turns are only appended to
            # unified_log once the reply lands, so the card would otherwise show the
            # previous round's speakers while answering this one.
            #
            # Before link reading and the web search, not after: the search names itself
            # on this placeholder when it runs long. GlobalChatCard.play redraws the card
            # once this returns, so a failure in either still leaves a working card.
            placeholder = {"incoming": queued_turns, "colour": discord.Colour.dark_grey()}
            await draw(description=self._placeholder(custom_emoji), **placeholder)

            async def draw_status(text):
                await draw(description=text, **placeholder)

            # What the steps before the reply tick on: the heartbeat writes through `draw`.
            card_status = {"custom_emoji": custom_emoji, "draw": draw_status,
                           "message_type": "card", "started": t1_start_mono}

            # Each turn as a session's message is made: its text files read in, and a tag
            # for each file the character is shown. A logged turn being regenerated is
            # made already, and carries the media its round sent.
            user_turns = await self._await_with_status(
                self._global_chat_turns(queued_turns), STATUS_READING, interaction.channel, None, card_status)
            round_media, media_note = self._round_media(
                [(None, None, t.get("media") or ()) for t in user_turns], emojis=False)
            round_media = await animated_parts(round_media)

            url_mode = profile_data.get('url_mode', 'off')
            if 'url_mode' not in profile_data:
                url_mode = 'rag' if profile_data.get('url_fetching_enabled', False) else 'off'

            if url_mode == 'rag':
                u_text, _, u_warn = await self._await_with_status(
                    self.cog.tools_service._process_urls_in_content(combined_prompt_text, 0, {"url_fetching_enabled": True}),
                    STATUS_READING, interaction.channel, None, card_status)
                turn_warnings.extend(u_warn)
                if u_text:
                    final_user_parts.append(f"<document_context>\n" + "\n".join(u_text) + "\n</document_context>")

            # [NEW] RAG Grounding for Global Chat
            grounding_mode = resolve_grounding_mode(profile_data)

            global_rag_sources = []
            # Legacy RAG only. RAG ("tool") is the character's own `search_web`, which
            # this path declares and answers through `tool_loop.run` like every other --
            # running the gate here as well would search twice.
            if grounding_mode == "rag":
                g_hist = []
                stm_length = int(profile_data.get("stm_length", defaultConfig.CHATBOT_MEMORY_LENGTH))
                g_stm_capped = min(10, stm_length)
                if g_stm_capped > 0:
                    g_hist = rebuilt_history[-(g_stm_capped * 2):]

                d_safe = SAFETY_SETTINGS

                # No owner: guild 0 is falsy, so one here would bill the host's own key
                # with no data policy -- this call does not take Global Chat's yet.
                g_res = await self._await_with_status(
                    self.cog.tools_service._get_hybrid_grounding_context(combined_prompt_text, 0, g_hist, profile_data, None, safety_settings=d_safe),
                    STATUS_SEARCHING_WEB, interaction.channel, None, card_status)
                if g_res:
                    g_ctx, g_srcs, _, g_warn = g_res
                    if g_warn: turn_warnings.append(g_warn)
                    if g_ctx:
                        final_user_parts.append(g_ctx)
                        global_rag_sources.extend(g_srcs)

            final_user_parts.extend(speaker_line(t, user_tz) for t in user_turns)
            if media_note:
                final_user_parts.append(media_note)
            final_user_parts.extend(labelled(round_media))
            if turn_context:
                final_user_parts.append(turn_context)

            user_content_obj_for_turn = {'role': 'user', 'parts': final_user_parts}

            stm_length = int(profile_data.get("stm_length", defaultConfig.CHATBOT_MEMORY_LENGTH))
            if stm_length > 0:
                history_slice = rebuilt_history[-stm_length:]
                contents_for_api_call.extend(history_slice)

            if contents_for_api_call and contents_for_api_call[-1].get('role') == 'user':
                contents_for_api_call[-1]['parts'].extend(user_content_obj_for_turn['parts'])
            else:
                contents_for_api_call.append(user_content_obj_for_turn)

            app_name, app_avatar = self._resolve_appearance_data(host_user_id, profile_name)
            # No server: `recall` is not offered here, and a search bills the host's keys,
            # policed as the reply is -- see `_attempt_reply`'s `conversation`.
            fn_ctx = tool_loop.FunctionContext(
                owner_id=host_user_id, profile_name=profile_name, author_dn=app_name,
                guild_id=None,
                triggering_user_id=queued_turns[-1]["user_id"] if queued_turns else host_user_id,
                safety_settings=SAFETY_SETTINGS,
                policy={"policy_guild_id": interaction.guild_id, "conversation": True})
            chat_participant_names = [app_name] + [t['display_name'] for t in queued_turns]
            state_container = dict(card_status)

            # The session reply's own path -- primary, fallback race, the warnings -- on
            # the host's key. It used to be a copy of it with the fallback retried by hand,
            # and it drifted the way copies do.
            try:
                attempt = await self._attempt_reply(
                    channel=interaction.channel,
                    # No `method`: the placeholder is the card, never a child bot's message.
                    participant={"owner_id": host_user_id, "profile_name": profile_name},
                    p_settings=profile_data, owner_id=host_user_id, user_id=host_user_id,
                    system_instruction=system_instruction, primary_model=primary_model,
                    fallback_model_name=fallback_model_name, history=contents_for_api_call,
                    gen_config=reply_gen_config(profile_data, temp, top_p, top_k),
                    msg_a_id=None, app_name=app_name, app_avatar=app_avatar,
                    state_container=state_container, participant_names=chat_participant_names,
                    log_context="global_chat", functions=functions, conversation=True,
                    function_context=fn_ctx,
                    media_context=combined_prompt_text[-MEDIA_CONTEXT_MAX_CHARS:] if round_media else "")
            except asyncio.CancelledError:
                if state_container.get('sending_task'):
                    state_container['sending_task'].cancel()
                await self._safe_delete_placeholder(interaction.channel, state_container.get('msg_b_id'))
                return

            reply = self._reply_text(attempt, profile_data, host_user_id, profile_name,
                                     chat_participant_names)
            turn_warnings.extend(reply.warnings)

            if reply.blocked:
                await draw(description=reply.text, **placeholder)

                if state_container.get('sending_task'):
                    state_container['sending_task'].cancel()
                await self._safe_delete_placeholder(interaction.channel, state_container.get('msg_b_id'))
                state_container['msg_b_id'] = None

                await self._dispatch_warnings(interaction.channel, 'webhook', None, turn_warnings, host_user_id, profile_name)
                return

            on_landed()

            # Kept apart from the reply: the card fits the reply around them, and the
            # character is not handed its own footnotes back in every later round.
            sources_text = "\n".join(_format_citation_subtext(_merge_sources(global_rag_sources, reply.sources)))

            if len(session_data.unified_log) > STM_LIMIT_MAX * 2:
                session_data.unified_log = session_data.unified_log[-(STM_LIMIT_MAX * 2):]

            # --- Turn Logging ---
            if replacing:
                # The round's own turns are logged already: only its reply is swapped.
                session_data.unified_log = [t for t in session_data.unified_log
                                            if t.get("turn_id") != replacing.get("turn_id")]
            else:
                for turn in user_turns:
                    session_data.unified_log.append({"turn_id": str(uuid.uuid4()), "role": "user", **turn})

            model_turn_id = str(uuid.uuid4())
            timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
            model_log = {
                "turn_id": model_turn_id, "role": "model", "content": reply.text, "timestamp": timestamp
            }
            if sources_text:
                model_log["sources"] = sources_text

            session_data.unified_log.append(model_log)

            await self._safe_delete_placeholder(interaction.channel, state_container.get('msg_b_id'))
            state_container['msg_b_id'] = None

            await self._update_sending_placeholder(interaction.channel, 'webhook', None, state_container, t1_start_mono)

            if state_container.get('sending_task'):
                state_container['sending_task'].cancel()

            # As the log now says, so the redraw that follows in GlobalChatCard.play draws
            # the same card instead of flipping colour and status.
            await draw()
            await self._dispatch_warnings(interaction.channel, 'webhook', None, turn_warnings, host_user_id, profile_name)

            t2_end_mono = time.monotonic()
            duration = t2_end_mono - t1_start_mono

            await self.cog.session_manager._save_session_to_disk(model_cache_key, 'global_chat', session_data)

        except Exception as e:
            await interaction.followup.send(embed=text_embed(f"An error occurred during the global chat: {suppress_link_previews(str(e))}"), ephemeral=True)
            traceback.print_exc()