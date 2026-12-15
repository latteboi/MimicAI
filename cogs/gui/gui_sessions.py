from ..utils.constants import *

import discord
from discord import ui
import datetime
import pathlib
import time
import asyncio
import urllib.parse
from typing import TYPE_CHECKING, List, Dict, Any, Optional, Tuple
from ..utils.helpers import (_estimate_text_tokens, _get_user_hash, _yield_message_chunks,
                             billable_output_tokens, clean_model_name, openrouter_routing, resolve_auto_model,
                             resolve_google_service_tier,
                             resolve_critic_settings, strip_history_envelope, turn_posted_at,
                             _SPEAKER_NAME, _resolve_zoneinfo, default_profile_avatar_url)
from ..utils.data_policy import may_pick_training_models
from ..utils import follow_ups
from .base_components import (BlockedGuard, PageJumpModal, PanelView, SELECT_ALL, SELECT_PAGE, add_button,
                              closed_panel, panel,
                              paged_nav_options, send_status, settle_status, update_status,
                              add_select, build_pagination_controls,
                              bulk_select_options, match_names, refuse_uninformed,
                              resolve_bulk_select, unmatched_note)
from ..services.generation.compaction import compaction_model_config, resolve_compaction_settings
from ..utils.user_defaults import chain_lines
from ..managers.session_manager import (director_enabled, director_model_config, feature_access,
                                        feature_allowed, rotated_cast)
from ..managers.session_history import (build_history_for_participant, compaction_enabled, timestamps_shown,
                                        reaction_lines, turn_lookup, turn_numbers, with_reply)


from ..services.generation.global_chat import (_incoming_from_log, build_global_chat_card,
                                               build_global_chat_embed)
from ..utils.token_advice import FOOTER as TOKEN_ADVICE_FOOTER, LARGE, cast_costs, quiet_label, session_advice
from ..services.generation.tool_loop import functions_for
from .base_components import ActionTextInputModal, text_embed
from .gui_settings import _fit_list
from ..managers.session_state import GlobalChatSession, Session

if TYPE_CHECKING:
    # This only runs during "hinting" and prevents the circular crash
    from ..MimicCog import MimicCog


#: Files one person may attach to a Global Chat reply. A round shows the character its
#: newest ROUND_MEDIA_MAX, as a session's round does.
GLOBAL_CHAT_FILES_MAX = 4


class GlobalChatInputModal(ui.Modal, title="Draft Your Reply"):
    """What one person sends in a round: text, files, or both. Files are kept as the dicts
    a child bot's payload carries, which every attachment helper takes, since they wait in
    the queue until Play. An edit cannot show the files already attached (Discord's file
    box starts empty), so an empty one keeps them."""

    def __init__(self, card: "GlobalChatCard", existing_text="", is_edit=False, kept_files=()):
        super().__init__()
        self.card = card
        self.is_edit = is_edit
        self.kept_files = list(kept_files)
        self.input_field = ui.TextInput(
            style=discord.TextStyle.paragraph,
            default=existing_text,
            max_length=2000,
            required=False
        )
        self.add_item(ui.Label(text="Message", component=self.input_field))
        self.files = ui.FileUpload(required=False, max_values=GLOBAL_CHAT_FILES_MAX)
        self.add_item(ui.Label(
            text="Files", component=self.files,
            description=(f"Leave empty to keep the {len(self.kept_files)} already attached."
                         if self.kept_files else "Pictures, audio, video, PDFs or text files.")))

    async def on_submit(self, interaction: discord.Interaction):
        session_data = await self.card.session()
        session_data.writers.pop(interaction.user.id, None)

        text = (self.input_field.value or "").strip()
        files = [{"url": a.url, "filename": a.filename, "content_type": a.content_type, "size": a.size}
                 for a in self.files.values] or self.kept_files
        if not text and not files:
            await interaction.response.send_message(embed=text_embed("Write something or attach a file."), ephemeral=True)
            await self.card.redraw()
            return

        session_data.pending_queue[interaction.user.id] = {
            "user_id": interaction.user.id,
            "display_name": interaction.user.display_name,
            "content": text,
            "attachments": files,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
        }
        session_data.queued_at = time.monotonic()

        queue_view = GlobalChatQueueView(self.card.cog, self.card, interaction.user.id)
        embed = queue_view.get_embed()

        if self.is_edit:
            await interaction.response.edit_message(view=queue_view.framed(embed))
        else:
            await interaction.response.send_message(view=queue_view.framed(embed), ephemeral=True)
        self.card.settle(session_data, interaction)
        await self.card.redraw()

class GlobalChatQueueView(PanelView):
    def __init__(self, cog, card: "GlobalChatCard", user_id):
        # Timed out, unlike the card: one of these is sent with every queued reply, and a
        # view that never times out is held by discord.py until the process ends.
        super().__init__(timeout=600)
        self.cog = cog
        self.card = card
        self.user_id = user_id
        add_button(self, "Edit Reply", self.edit_btn, style=discord.ButtonStyle.primary)
        add_button(self, "Delete Reply", self.del_btn, style=discord.ButtonStyle.danger)

    def get_embed(self):
        session_data = self.cog.global_chat_sessions.get(self.card.session_key) or GlobalChatSession()
        queue = session_data.pending_queue

        embed = discord.Embed(title="Queued Messages", color=discord.Color.gold())

        script_text = ""
        queued_turns = sorted(list(queue.values()), key=lambda x: x["timestamp"])
        for turn in queued_turns:
            preview = turn['content']
            if len(preview) > 800: preview = preview[:797] + "..."
            if files := len(turn.get("attachments") or ()):
                preview = f"{preview} *({files} file{'s' if files > 1 else ''})*".strip()
            marker = "[You] " if turn['user_id'] == self.user_id else ""
            script_text += f"**{marker}{turn['display_name']}**: {preview}\n\n"

        if not script_text:
            script_text = "No messages currently in the queue."

        embed.description = script_text
        return embed

    async def edit_btn(self, interaction: discord.Interaction):
        session_data = self.cog.global_chat_sessions.get(self.card.session_key)
        if not session_data or self.user_id not in session_data.pending_queue:
            await interaction.response.send_message(embed=text_embed("This turn has already been played or removed."), ephemeral=True)
            return

        entry = session_data.pending_queue[self.user_id]
        await interaction.response.send_modal(GlobalChatInputModal(
            self.card, entry["content"], is_edit=True, kept_files=entry.get("attachments") or ()))
        # Writing again: the round waits for them as it would for a new reply.
        session_data.writers[self.user_id] = time.monotonic()
        await self.card.redraw()

    async def del_btn(self, interaction: discord.Interaction):
        session_data = self.cog.global_chat_sessions.get(self.card.session_key)
        changed = bool(session_data and self.user_id in session_data.pending_queue)
        if changed:
            del session_data.pending_queue[self.user_id]
            session_data.writers.pop(self.user_id, None)

        await interaction.response.edit_message(view=self.framed(self.get_embed()))
        if changed:
            await self.card.redraw()


#: A Global Chat card button's custom_id: what it does, and whose conversation -- the host
#: and the profile's PID. That is everything a press needs, so a card answers after a
#: restart, and nothing is held in memory per card.
GLOBAL_CHAT_BUTTON = r"gc:(?P<action>reply|play|regen|lock|cancel):(?P<host>\d+):(?P<pid>[\w-]+)"

#: A card's words are model output and what people typed. In Components V2 they ping, where
#: an embed's never did, so the card pings nobody.
NO_PINGS = discord.AllowedMentions.none()

#: Why a card could not be posted, or moved to the bottom of the channel.
GLOBAL_CHAT_CANNOT_POST = ("I can't post in this channel. Open the card in a channel where I can "
                           "send messages and embeds.")


class GlobalChatButton(BlockedGuard, ui.DynamicItem[ui.Button], template=GLOBAL_CHAT_BUTTON):
    """One of a Global Chat card's buttons: runs its action on the conversation it names.
    Registered once (`MimicCog.__init__`), so it is found from its custom_id alone."""

    def __init__(self, cog, action: str, host_id: int, pid: str, **button):
        super().__init__(ui.Button(custom_id=f"gc:{action}:{host_id}:{pid}", **button))
        self.cog, self.action, self.host_id, self.pid = cog, action, host_id, pid

    @classmethod
    async def from_custom_id(cls, interaction: discord.Interaction, item: ui.Button, match):
        return cls(interaction.client.get_cog("MimicCog"), match["action"],
                   int(match["host"]), match["pid"])

    async def callback(self, interaction: discord.Interaction):
        card = GlobalChatCard(self.cog, self.host_id, self.pid)
        if card.profile_name is None:
            await interaction.response.send_message(
                embed=text_embed("This card's profile no longer exists."), ephemeral=True)
            return
        await getattr(card, self.action)(interaction)


class GlobalChatCard:
    """A Global Chat conversation's card, for the length of one press.

    The card is a message the bot posted itself (`post`), so `redraw` edits it with the
    bot's own login, however long it stays open. It used to be the command's reply,
    redrawn through the command's interaction token -- which lasts fifteen minutes, so a
    quarter of an hour in, a queued reply never lit Play and nobody could press it.

    `session().card` is the message to draw on: whichever card was last posted or pressed.
    """

    def __init__(self, cog, host_id: int, pid: str):
        self.cog, self.host_id, self.pid = cog, host_id, pid
        # By PID, then the name it has now: a rename between presses otherwise played the
        # old name. None once the profile is gone.
        self.profile_name = cog.profile_manager._get_name_from_pid(host_id, pid, include_borrowed=True)
        self.session_key = ('global', host_id, self.profile_name)

    async def session(self) -> GlobalChatSession:
        # From disk, never an empty shell: the card outlives its cache entry, and an empty
        # log put back here is what the next Play would find and save over the history.
        session_data = self.cog.global_chat_sessions.get(self.session_key)
        if not session_data:
            session_data = await self.cog.session_manager._load_session_from_disk(self.session_key, 'global_chat')
            if not session_data:
                session_data = GlobalChatSession()
            self.cog.global_chat_sessions[self.session_key] = session_data
        return session_data

    def layout(self, session_data: GlobalChatSession, channel) -> ui.LayoutView:
        """The card whole, as every draw sends it -- an edit of a V2 message replaces all of
        it: its words, signed for `channel`, with its buttons inside. A running round's
        `drawing` over the log's."""
        token = self.cog.profile_manager.signed(channel, (self.host_id, self.profile_name), "")
        panel = build_global_chat_card(self.cog, self.host_id, self.profile_name, session_data, token,
                                       **(session_data.drawing or {}))
        panel.add_item(ui.ActionRow(*self.buttons(session_data)))
        return ui.LayoutView(timeout=None).add_item(panel)

    def buttons(self, session_data: GlobalChatSession) -> List[ui.Item]:
        """The card's buttons. Every one is a `GlobalChatButton`, so discord.py stores
        nothing for the card: it is rebuilt from the custom_id on each press."""
        items = []

        def add(action, **button):
            items.append(GlobalChatButton(self.cog, action, self.host_id, self.pid, **button))

        if session_data.round_task:
            add("cancel", label="Cancel", style=discord.ButtonStyle.danger)
            return items

        queue = session_data.pending_queue
        is_session_locked = session_data.is_locked

        add("reply", label="Reply", style=discord.ButtonStyle.primary, emoji="✍️")
        if queue:
            # Plays itself once the queue settles; pressed, it plays now.
            add("play", label=f"Play ({len(queue)})", style=discord.ButtonStyle.success)
        else:
            add("play", label="Play", style=discord.ButtonStyle.secondary, disabled=True)
        if self.last_round(session_data):
            add("regen", label="Regenerate", emoji=REGENERATE_EMOJI)

        # Labelled, because the lock decides who may press these buttons and a bare
        # padlock read as "this conversation is private" -- which the card is not.
        add("lock", label="Host only" if is_session_locked else "Open to all",
            style=discord.ButtonStyle.danger if is_session_locked else discord.ButtonStyle.success,
            emoji="🔒" if is_session_locked else "🔓")
        return items

    async def post(self, channel) -> bool:
        """A new card at the bottom of `channel`, adopted. False if the bot cannot post there."""
        session_data = await self.session()
        try:
            session_data.card = await channel.send(view=self.layout(session_data, channel),
                                                   allowed_mentions=NO_PINGS)
        except discord.HTTPException:
            return False
        return True

    async def redraw(self, session_data: Optional[GlobalChatSession] = None) -> bool:
        """Draw the card again where it is. False once there is no card to draw on.
        `session_data` is a round's own, which an eviction mid-round leaves out of the cache."""
        session_data = session_data or self.cog.global_chat_sessions.get(self.session_key)
        card = session_data.card if session_data else None
        if card is None:
            return False
        try:
            await card.edit(view=self.layout(session_data, card.channel), allowed_mentions=NO_PINGS)
        except discord.NotFound:
            if session_data.card is card:
                session_data.card = None
            return False
        except discord.HTTPException:
            pass
        return True

    async def resink(self, session_data: GlobalChatSession, channel) -> bool:
        """Redraw the card, at the bottom of `channel` if anything has landed under it.

        As a Mimic Eights table moves (`GameService._draw`), and burial is read the same
        way, off `channel.last_message_id`. Unlike the table, the new card is posted before
        the old one goes: one that cannot be posted leaves the card where it was. False
        when there is no card to write the round into.
        """
        card = session_data.card
        buried = card is not None and getattr(channel, "last_message_id", None) not in (None, card.id)
        if not buried and await self.redraw():
            return True
        if await self.post(channel):
            if card is not None:
                try:
                    await card.delete()
                except discord.HTTPException:
                    pass
            return True
        return card is not None and await self.redraw()

    def adopt(self, session_data: GlobalChatSession, interaction: discord.Interaction):
        """The pressed card becomes the card -- how one is found again after a restart --
        unless a round is writing into another."""
        if interaction.message is not None and not session_data.round_task:
            session_data.card = interaction.message

    @staticmethod
    def last_round(session_data: GlobalChatSession):
        """(the turns the last reply answered, that reply), or None when there is none to
        regenerate. A reply without a turn_id is never offered: removing it by id would
        take every other turn without one."""
        log = session_data.unified_log
        reply = next((t for t in reversed(log) if t.get("role") == "model"), None)
        turns = _incoming_from_log(log) if reply and reply.get("turn_id") else None
        return (turns, reply) if turns else None

    async def _answer(self, session_data: GlobalChatSession, interaction: discord.Interaction):
        """The press answered by drawing the card it was made on."""
        await interaction.response.edit_message(view=self.layout(session_data, interaction.channel),
                                                allowed_mentions=NO_PINGS)

    async def _refused_locked(self, session_data: GlobalChatSession, interaction: discord.Interaction) -> bool:
        if session_data.is_locked and interaction.user.id != self.host_id:
            await interaction.response.send_message(embed=text_embed("This session is currently locked by the host."), ephemeral=True)
            return True
        return False

    async def _refused_round(self, session_data: GlobalChatSession, interaction: discord.Interaction) -> bool:
        """Locked to the host, or a round already running: one at a time."""
        if await self._refused_locked(session_data, interaction):
            return True
        if session_data.round_task:
            await interaction.response.send_message(embed=text_embed("A reply is already being written."), ephemeral=True)
            return True
        return False

    async def _round(self, interaction: discord.Interaction, session_data: GlobalChatSession,
                     turns: List[Dict], replacing: Optional[Dict] = None) -> bool:
        """One round written into the card, moved to the bottom of the channel first if it
        was buried. True once its reply landed; then the caller redraws, with `_after_round`.
        `interaction` is a press, or the reply that started a settled round: already answered."""
        landed = False

        def on_landed():
            # From here the round is being logged: too late to cancel, and nothing to put back.
            nonlocal landed
            landed, session_data.round_task = True, None

        async def draw(**drawing):
            session_data.drawing = drawing
            await self.redraw(session_data)

        session_data.round_task = asyncio.current_task()
        try:
            if not interaction.response.is_done():
                await interaction.response.defer()
            if await self.resink(session_data, interaction.channel):
                await self.cog.generation_service._execute_global_chat(
                    interaction, self.host_id, self.profile_name, turns, on_landed, draw,
                    replacing=replacing)
            else:
                await interaction.followup.send(embed=text_embed(GLOBAL_CHAT_CANNOT_POST), ephemeral=True)
        except asyncio.CancelledError:
            pass  # Cancel: redrawn by the caller, as any round that did not land.
        finally:
            # However it ended: a round left claimed refuses every Play after it. Unless a
            # new round has claimed it since Cancel let this one go.
            if session_data.round_task in (None, asyncio.current_task()):
                session_data.round_task = session_data.drawing = None
        return landed

    async def _after_round(self, session_data: GlobalChatSession) -> GlobalChatSession:
        current = await self.session()
        # Kept across an eviction mid-round, which reloads the log without the card.
        current.card = current.card or session_data.card
        return current

    #: (quiet gap, maximum wait, typing wait): a session's shipped Settle Window.
    SETTLE = (ROUND_SETTLE_SECONDS, ROUND_SETTLE_MAX_SECONDS, ROUND_SETTLE_TYPING_SECONDS)
    SETTLE_POLL_SECONDS = 0.25

    def settle(self, session_data: GlobalChatSession, interaction: discord.Interaction):
        """Play the queue once it settles, unless a wait is already running. `interaction`
        is the reply that started it, which hears the round's errors."""
        if not session_data.settle_task:
            session_data.settle_task = asyncio.create_task(self._settle_then_play(session_data, interaction))

    async def _settle_then_play(self, session_data: GlobalChatSession, interaction: discord.Interaction):
        """A session's Settle Window (`GenerationService._settle_round`), read off the card.
        Holds until nothing has been queued for the quiet gap (up to the maximum wait), and
        while anyone has the reply box open (up to the typing wait) -- both counted from the
        first reply -- and for as long as a round is running. An emptied queue ends it; Play
        cancels it and plays at once.

        Not after a cancelled or failed round: its queue waits for Play, or a new reply."""
        quiet, burst_cap, typing_cap = self.SETTLE
        start = time.monotonic()
        shown = len(session_data.writing())
        try:
            while session_data.pending_queue:
                now = time.monotonic()
                writing = len(session_data.writing())
                if writing != shown:
                    shown = writing
                    await self.redraw()   # the footer counts them
                settling = now - session_data.queued_at < quiet and now - start < burst_cap
                held = writing and now - start < typing_cap
                if not (settling or held or session_data.round_task):
                    break
                await asyncio.sleep(self.SETTLE_POLL_SECONDS)
        finally:
            # Unless a new wait has taken its place since Play cancelled this one.
            if session_data.settle_task is asyncio.current_task():
                session_data.settle_task = None
        if session_data.pending_queue:
            try:
                await self._play_queue(interaction, session_data)
            except Exception as e:
                print(f"Global Chat round for {self.session_key} failed: {e}")
        else:
            await self.redraw()

    async def _play_queue(self, interaction: discord.Interaction, session_data: GlobalChatSession):
        """The queue as one round. Nothing is awaited before `_round` claims the round, so a
        second Play or a settled wait cannot take the same queue."""
        queued_turns = sorted(session_data.pending_queue.values(), key=lambda x: x["timestamp"])
        session_data.pending_queue = {}
        landed = await self._round(interaction, session_data, queued_turns)
        current = await self._after_round(session_data)
        if not landed:
            # Cancelled, refused or failed: nobody's message is lost. Back in the queue,
            # behind anything its writer has queued since.
            for turn in queued_turns:
                current.pending_queue.setdefault(turn["user_id"], turn)
        await self.redraw()

    async def lock(self, interaction: discord.Interaction):
        if interaction.user.id != self.host_id:
            await interaction.response.send_message(embed=text_embed("Only the session owner can lock or unlock this session."), ephemeral=True)
            return

        session_data = await self.session()
        session_data.is_locked = not session_data.is_locked
        self.adopt(session_data, interaction)
        await self._answer(session_data, interaction)

    async def reply(self, interaction: discord.Interaction):
        session_data = await self.session()
        if await self._refused_locked(session_data, interaction):
            return

        # A queued round waits for them (`_settle_then_play`).
        session_data.writers[interaction.user.id] = time.monotonic()

        existing_text = session_data.pending_queue.get(interaction.user.id, {}).get("content", "")

        await interaction.response.send_modal(GlobalChatInputModal(self, existing_text))

        self.adopt(session_data, interaction)
        await self.redraw()

    async def play(self, interaction: discord.Interaction):
        session_data = await self.session()
        if await self._refused_round(session_data, interaction):
            return
        if not session_data.pending_queue:
            # Pressed on a card drawn before someone else played the queue.
            await self._answer(session_data, interaction)
            return

        # Played now, without waiting for the queue to settle.
        task, session_data.settle_task = session_data.settle_task, None
        if task:
            task.cancel()
        self.adopt(session_data, interaction)
        await self._play_queue(interaction, session_data)

    async def regen(self, interaction: discord.Interaction):
        """The last reply written again. Its round is sent as it was, files included; the
        old reply stays until the new one lands, so a cancelled or failed one loses nothing."""
        session_data = await self.session()
        if await self._refused_round(session_data, interaction):
            return
        last = self.last_round(session_data)
        if not last:
            await self._answer(session_data, interaction)
            return
        turns, reply = last
        self.adopt(session_data, interaction)
        await self._round(interaction, session_data, turns, replacing=reply)
        await self._after_round(session_data)
        await self.redraw()

    async def cancel(self, interaction: discord.Interaction):
        session_data = self.cog.global_chat_sessions.get(self.session_key) or GlobalChatSession()
        if await self._refused_locked(session_data, interaction):
            return
        # Taken and cancelled with no await between: `on_landed` cannot slip in.
        task, session_data.round_task = session_data.round_task, None
        if not task:
            await interaction.response.send_message(embed=text_embed("Too late to cancel: the reply is already in."), ephemeral=True)
            return
        task.cancel()
        await interaction.response.defer()

class CustomModelModal(ui.Modal, title="Enter Custom Model ID"):
    model_id_input = ui.TextInput(label="Model ID", placeholder="e.g. anthropic/claude-3 or google/gemini-2.5-flash", required=True)

    def __init__(self, view: Any, target_config_key: str):
        super().__init__()
        self.parent_view = view
        self.target_config_key = target_config_key

    async def on_submit(self, interaction: discord.Interaction):
        value = self.model_id_input.value.strip()
        
        # -----------------------------------------------------------------------------
        # DETAILED SYSTEM PREFIX RESOLUTION ARCHITECTURE:
        # 'GOOGLE/', 'OPENROUTER/', and 'OLLAMA/' are dedicated, case-sensitive system
        # routing prefixes used internally by MimicAI to route calls to the correct API adapter.
        #
        # Many providers (especially OpenRouter) host models under vendor namespaces with
        # lowercase names, such as 'google/gemini-2.5-flash' or 'meta-llama/llama-3.3-70b'.
        #
        # 1. If the user explicitly prefixes their input with one of the 3 system prefixes
        #    ('GOOGLE/', 'OPENROUTER/', 'OLLAMA/'), we honour that override directly.
        # 2. Otherwise, we automatically prepend the system prefix corresponding to the
        #    currently active view_mode (e.g. 'OPENROUTER/' if on the OpenRouter tab).
        # -----------------------------------------------------------------------------
        system_prefixes = ("GOOGLE/", "OPENROUTER/", "OLLAMA/")
        
        has_explicit_prefix = any(value.startswith(p) for p in system_prefixes)

        if not has_explicit_prefix:
            prefix = "GOOGLE/"
            if getattr(self.parent_view, 'view_mode', None) == "openrouter":
                prefix = "OPENROUTER/"
            elif getattr(self.parent_view, 'view_mode', None) == "ollama":
                prefix = "OLLAMA/"
            
            value = prefix + value

        # A picker whose slots are not a profile's -- /mod's System Models -- says what
        # they cannot hold before the profile rules below are asked.
        refuse = getattr(self.parent_view, "refuse_custom_model", None)
        refusal = refuse(self.target_config_key, value) if refuse else None
        if refusal:
            await interaction.response.send_message(embed=text_embed(refusal), ephemeral=True)
            return

        # Owner first: anyone else who types the prefix is told Ollama is the owner's, not
        # which slots it would or would not fill.
        if value.startswith("OLLAMA/") and not self.parent_view.cog.user_settings.may_use_ollama(
                getattr(self.parent_view, "user_id", interaction.user.id)):
            await interaction.response.send_message(embed=text_embed(OLLAMA_OWNER_ONLY), ephemeral=True)
            return

        is_image_slot = self.target_config_key in IMAGE_MODEL_KEYS
        is_speech_slot = self.target_config_key in AUDIO_MODEL_KEYS
        if value.startswith("OLLAMA/") and (is_image_slot or is_speech_slot):
            await interaction.response.send_message(
                embed=text_embed(IMAGE_MODEL_NO_OLLAMA if is_image_slot else SPEECH_MODEL_NO_OLLAMA), ephemeral=True)
            return
        # The API switch skips Ollama here, but a typed prefix does not.
        if value.startswith("OLLAMA/") and self.target_config_key in SEARCH_MODEL_KEYS:
            await interaction.response.send_message(embed=text_embed(SEARCH_MODEL_NO_OLLAMA), ephemeral=True)
            return

        if value.startswith("OPENROUTER/"):
            model_id = value[len("OPENROUTER/"):]
            api_service = self.parent_view.cog.api_service
            catalogue = (api_service.image_catalogue if is_image_slot
                         else api_service.speech_catalogue if is_speech_slot
                         else api_service.catalogue)
            # An image or speech slot answers to its own catalogue: a text model there would
            # reach an endpoint that 400s it, and one the catalogue left out was left out on
            # purpose. Judged once the catalogue has loaded, not on a fresh install before its sync.
            if (is_image_slot or is_speech_slot) and catalogue.models and model_id not in catalogue.models:
                await interaction.response.send_message(
                    embed=text_embed(OPENROUTER_NOT_IMAGE_MODEL if is_image_slot else OPENROUTER_NOT_SPEECH_MODEL),
                    ephemeral=True)
                return
            # A text slot is held to its list the same way: a model that also makes images or
            # audio is left out of it, since the chat adapter asks for text alone.
            if not (is_image_slot or is_speech_slot) and not catalogue.outputs_text_only(model_id):
                await interaction.response.send_message(embed=text_embed(OPENROUTER_NOT_TEXT_MODEL), ephemeral=True)
                return
            # A typed id is held to the list the dropdown offers -- see may_pick_training_models.
            if (not may_pick_training_models(getattr(self.parent_view, "user_id", interaction.user.id))
                    and not catalogue.open_to_all(model_id)):
                await interaction.response.send_message(embed=text_embed(OPENROUTER_TRAINING_MODEL_HIDDEN), ephemeral=True)
                return

        self.parent_view._save_changes(self.target_config_key, value)
        self.parent_view._build_view()
        # Once, not twice: the second call raised InteractionResponded on every custom
        # model entry and was swallowed by Modal.on_error as a logged traceback.
        await interaction.response.edit_message(**self.parent_view._picker_render())

class GlobalChatHistoryView(PanelView):
    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, user_id: int, initial_profile: Optional[str] = None):
        super().__init__(timeout=600)
        self.cog = cog
        self.original_interaction = interaction
        self.user_id = user_id
        self.user_id_str = str(user_id)
        
        self.available_profiles = self._scan_profiles()
        self.selected_profile = initial_profile if initial_profile in self.available_profiles else (self.available_profiles[0] if self.available_profiles else None)
        
        self.rounds = [] 
        self.session_key = None
        self.current_page = 0
        
    async def initialize(self):
        if self.selected_profile:
            await self._load_current_session()
        self._build_view()

    def _scan_profiles(self) -> List[str]:
        profiles = set()
        
        for key in self.cog.global_chat_sessions.keys():
            if isinstance(key, tuple) and len(key) == 3 and key[0] == 'global' and key[1] == self.user_id:
                profiles.add(key[2])

        dir_path = pathlib.Path(self.cog.USERS_DIR) / self.user_id_str / "profiles"
        index = self.cog.profile_manager._get_user_index(self.user_id)
        
        all_profiles = list(index.get("personal", {})) + list(index.get("borrowed", {}))
        for p_name in all_profiles:
            pid = self.cog.profile_manager._get_pid_from_name_any(self.user_id, p_name)
            if (dir_path / pid / "global_chat.json.gz").exists():
                profiles.add(p_name)
        
        return sorted(list(profiles))

    async def _load_current_session(self):
        if not self.selected_profile: return
        self.session_key = ('global', self.user_id, self.selected_profile)
        
        session_data = self.cog.global_chat_sessions.get(self.session_key)
        if not session_data:
            session_data = await self.cog.session_manager._load_session_from_disk(self.session_key, 'global_chat')
            if session_data:
                self.cog.global_chat_sessions[self.session_key] = session_data
        
        # A round is every user turn up to the model turn that answered them, not one
        # user turn and one model turn: an unlocked session logs a turn per speaker
        # before the single reply, and the old 1:1 pairing walked straight past all but
        # the last of them, so everybody else's messages vanished from the browser.
        self.rounds = []
        if session_data:
            pending = []
            for turn in session_data.unified_log:
                if turn.get('role') == 'user':
                    pending.append(turn)
                elif turn.get('role') == 'model' and pending:
                    self.rounds.append((pending, turn))
                    pending = []

        self.current_page = max(0, len(self.rounds) - 1)

    def _build_view(self):
        self.clear_items()
        
        if not self.available_profiles:
            return

        # Row 0: Profile Select
        profile_options = []
        for p in self.available_profiles[:25]: 
            profile_options.append(discord.SelectOption(label=p, value=p, default=(p == self.selected_profile)))
        
        add_select(self, profile_options, self.profile_callback,
                   placeholder="Select a conversation history...", row=0)

        if not self.rounds:
            return

        self.current_page = max(0, min(self.current_page, len(self.rounds) - 1))

        # Row 1: Jump Select
        options = []
        start_jump = max(0, len(self.rounds) - 25)
        for i in range(start_jump, len(self.rounds)):
            user_turns, _ = self.rounds[i]
            first = user_turns[0]
            ts_str = "Unknown"
            if first.get("timestamp"):
                try: ts_str = datetime.datetime.fromisoformat(first.get("timestamp")).strftime('%b %d, %I:%M %p')
                except: pass

            content_preview = first.get("content", "")[:50]
            if len(user_turns) > 1:
                content_preview = f"[{len(user_turns)}] {content_preview}"
            label = f"({ts_str}) {content_preview}..."
            options.append(discord.SelectOption(label=label, value=str(i), default=(i == self.current_page)))
        
        if options:
            add_select(self, options, self.jump_callback, placeholder="Jump to a round...", row=1)

        # Row 2: Buttons
        build_pagination_controls(self, self.current_page, len(self.rounds), 2, self._turn)
        add_button(self, "Delete", self.delete_callback, style=discord.ButtonStyle.danger, row=2)

    def get_embed(self) -> discord.Embed:
        session_data = self.cog.global_chat_sessions.get(self.session_key) if self.session_key else None

        if not self.rounds:
            return build_global_chat_embed(
                self.cog, self.user_id, self.selected_profile, session_data,
                description="No conversation history found.", incoming=[],
                footer="Nothing recorded yet.", colour=discord.Colour.dark_grey())

        user_turns, model_turn = self.rounds[self.current_page]
        return build_global_chat_embed(
            self.cog, self.user_id, self.selected_profile, session_data,
            description=model_turn.get("content"), incoming=user_turns, sources=model_turn.get("sources"),
            footer=f"Round {self.current_page + 1} of {len(self.rounds)}",
            colour=discord.Colour.dark_grey(), replied_at=turn_posted_at(model_turn))

    # No Reply or Play here: this view browses history, and the card is where you talk.
    # A second copy of the card's round once drifted from it unnoticed.

    async def profile_callback(self, interaction: discord.Interaction):
        self.selected_profile = interaction.data['values'][0]
        await self._load_current_session()
        self._build_view()
        await interaction.response.edit_message(view=self.framed(self.get_embed()))

    async def jump_callback(self, interaction: discord.Interaction):
        self.current_page = int(interaction.data['values'][0])
        self._build_view()
        await interaction.response.edit_message(view=self.framed(self.get_embed()))

    async def _turn(self, interaction: discord.Interaction, delta: int):
        self.current_page += delta
        self._build_view()
        await interaction.response.edit_message(view=self.framed(self.get_embed()))

    async def delete_callback(self, interaction: discord.Interaction):
        await interaction.response.defer()
        if not self.rounds: return

        user_turns, model_turn = self.rounds[self.current_page]
        # Every speaker's turn, not just the last: a round can hold several.
        ids_to_delete = {t.get("turn_id") for t in user_turns}
        ids_to_delete.add(model_turn.get("turn_id"))
        
        session_data = self.cog.global_chat_sessions.get(self.session_key)
        if not session_data:
             await interaction.followup.send(embed=text_embed("Session expired/unloaded."), ephemeral=True)
             return

        original_len = len(session_data.unified_log)
        session_data.unified_log = [t for t in session_data.unified_log if t.get('turn_id') not in ids_to_delete]
        
        if len(session_data.unified_log) < original_len:
            await self.cog.session_manager._save_session_to_disk(self.session_key, 'global_chat', session_data)

            await self._load_current_session()
            self._build_view()
            
            if not self.rounds:
                await self.cog.session_manager._delete_session_from_disk(self.session_key, 'global_chat')
                self.available_profiles.remove(self.selected_profile)
                
                if self.available_profiles:
                    self.selected_profile = self.available_profiles[0]
                    await self._load_current_session()
                    self._build_view()
                    await interaction.edit_original_response(view=self.framed(
                        self.get_embed(), note="Round deleted. Switching to next available profile."))
                else:
                    await interaction.edit_original_response(view=closed_panel("History cleared and session deleted."))
            else:
                await interaction.edit_original_response(view=self.framed(self.get_embed()))
        else:
            await interaction.followup.send(embed=text_embed("Failed to delete round."), ephemeral=True)

def whisper_pairs(log: List[Dict], user_id: int) -> List[Tuple[Dict, Dict]]:
    """Each of `user_id`'s whispers in `log` with the reply it got, oldest first."""
    pairs = []
    for i, turn in enumerate(log):
        if turn.get("type") != "whisper" or turn.get("speaker_pid") != str(user_id):
            continue
        # The first private reply from the character whispered to, after the whisper.
        reply = next((t for t in log[i + 1:] if t.get("type") == "private_response"
                      and t.get("speaker_pid") == turn.get("target_pid")), None)
        if reply:
            pairs.append((turn, reply))
    return pairs


def whisper_box(profile_name: str, on_send) -> "ActionTextInputModal":
    """The box a whisper is written in, from `/whisper` or the Whisper History screen."""
    return ActionTextInputModal(title=f"Whisper to {profile_name}"[:45], label="Whisper Message",
                                placeholder="Enter your private message...", on_submit_callback=on_send)


async def forget_whisper(cog, channel_id: int, turn_ids: set) -> Optional[str]:
    """Takes a whisper and its reply out of the session's log, so the character forgets both.
    None once done, or why it could not be."""
    session = cog.multi_profile_channels.get(channel_id)
    if session and not session.is_hydrated:
        session = await cog.session_manager._ensure_session_hydrated(channel_id, session.config.type)
    if not session:
        return "Session not found or has ended."
    kept = [turn for turn in session.unified_log if turn.get("turn_id") not in turn_ids]
    if len(kept) < len(session.unified_log):
        session.unified_log = kept
        await cog.session_manager._save_session_to_disk((channel_id, None, None), session.config.type, kept)
        # Deleting the whisper turns themselves -- recompute rather than clearing
        # is_hydrated, which stranded the in-memory log past eviction.
        cog.session_manager._recompute_pending_whispers(session)
    return None


class WhisperHistoryView(PanelView):
    """`/whisper` with nothing typed: your whispers in this session, each with its reply,
    and a list of the cast to whisper to. Each page is drawn as the whisper card was
    (`WhisperMixin._whisper_embed`), so the two cannot drift apart again: the copy here
    named only your own profiles, and called everyone else's "Unknown Profile"."""
    strip_on_timeout = True

    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, all_whispers: List[Tuple[Dict, Dict]]):
        super().__init__(timeout=600)
        self.cog = cog
        self.original_interaction = interaction
        self.user = interaction.user
        self.user_id = interaction.user.id
        self.channel_id = interaction.channel_id
        self.all_whispers = all_whispers
        self.filtered_whispers = all_whispers
        # The newest, clamped by _build_view: this is where a dismissed whisper card comes back.
        self.current_page = len(all_whispers)
        self.selected_profile_key: Optional[str] = None
        self.confirming = False   # Delete pressed: asking first
        self._build_view()

    def _session(self) -> Optional[Session]:
        return self.cog.multi_profile_channels.get(self.channel_id)

    def _seats(self) -> Dict[str, Dict]:
        """The cast by PID, the key a whisper names the character by. Read once a draw."""
        if self._seat_map is None:
            session, pm = self._session(), self.cog.profile_manager
            self._seat_map = {pm._get_pid_from_name_any(p["owner_id"], p["profile_name"]): p
                              for p in (session.profiles if session else [])}
        return self._seat_map

    def _speaker(self, pid: str, reply: Dict) -> Tuple[str, str]:
        """(name, avatar) of the character whispered to, as its whisper card shows them. One
        who has left the cast goes by the name its reply was logged under."""
        if pid not in self._speakers:
            seat = self._seats().get(pid)
            if seat:
                _, _, name, avatar, _ = self.cog.generation_service._whisper_appearance(
                    seat["owner_id"], seat["profile_name"], {})
            else:
                named = _SPEAKER_NAME.match(reply.get("content") or "")
                name = named.group(1) if named else "A character who has left"
                avatar = default_profile_avatar_url(name)
            self._speakers[pid] = (name, avatar)
        return self._speakers[pid]

    @property
    def can_whisper(self) -> bool:
        session = self._session()
        return bool(session and session.profiles
                    and feature_allowed(session, "whispers", is_guild_admin(self.user)))

    def _when(self, turn: Dict) -> str:
        """When `turn` was sent, on the reader's clock."""
        sent = turn_posted_at(turn)
        if not sent:
            return ""
        zone, _ = _resolve_zoneinfo(self.cog.user_settings.user_timezone(self.user_id))
        return sent.astimezone(zone).strftime('%d %b, %I:%M %p')

    def _build_view(self):
        self.clear_items()
        self._speakers: Dict[str, Tuple[str, str]] = {}
        self._seat_map: Optional[Dict[str, Dict]] = None
        if self.confirming:
            add_button(self, "Delete for good", self.confirm_delete_callback, style=discord.ButtonStyle.danger)
            add_button(self, "Keep it", self.keep_callback)
            return

        targets = {w.get("target_pid"): self._speaker(w.get("target_pid"), r)[0] for w, r in self.all_whispers}
        if self.selected_profile_key not in targets:
            self.selected_profile_key = None
        # Only when there is a choice to make.
        if len(targets) > 1:
            options = [discord.SelectOption(label="Everyone", value="all", default=self.selected_profile_key is None)]
            options += [discord.SelectOption(label=name[:100], value=pid, default=self.selected_profile_key == pid)
                        for pid, name in sorted(targets.items(), key=lambda t: t[1].lower())]
            add_select(self, options[:DROPDOWN_MAX_OPTIONS], self.profile_filter_callback,
                       placeholder="Show whispers to...", row=0)

        self.filtered_whispers = [pair for pair in self.all_whispers
                                  if self.selected_profile_key in (None, pair[0].get("target_pid"))]

        if self.filtered_whispers:
            self.current_page = max(0, min(self.current_page, len(self.filtered_whispers) - 1))
            options = []
            for i, (whisper, reply) in enumerate(self.filtered_whispers):
                preview = " ".join(strip_history_envelope(whisper.get("content", "")).split()) or "(empty)"
                # Who it went to, unless the list is already one person's.
                to = "" if self.selected_profile_key else "To " + self._speaker(whisper.get("target_pid"), reply)[0]
                options.append(discord.SelectOption(
                    label=preview if len(preview) <= 100 else preview[:99] + "…", value=str(i),
                    description=", ".join(filter(None, (to, self._when(whisper))))[:100] or None,
                    default=i == self.current_page))
            add_select(self, options[-DROPDOWN_MAX_OPTIONS:], self.whisper_jump_callback,
                       placeholder="Jump to a whisper...", row=1)

            async def turn(i, delta):
                self.current_page += delta
                self._build_view()
                await i.response.edit_message(view=self.framed(self._get_current_embed()))

            build_pagination_controls(self, self.current_page, len(self.filtered_whispers), 2, turn)
            add_button(self, "Delete", self.delete_callback, style=discord.ButtonStyle.danger, row=2)
            add_button(self, "Regenerate", self.regenerate_callback, row=2)

        if self.can_whisper:
            options = []
            for pid, seat in self._seats().items():
                options.append(discord.SelectOption(label=self._speaker(pid, {})[0][:100],
                                                    value=f"{seat['owner_id']}:{seat['profile_name']}"))
            add_select(self, options[:DROPDOWN_MAX_OPTIONS], self.whisper_to_callback,
                       placeholder="Whisper to...", row=3)

    def _get_current_embed(self) -> discord.Embed:
        if self.confirming:
            return text_embed("They forget this whisper and their reply to it. This can't be undone.",
                              title="Delete this whisper?")
        if not self.filtered_whispers:
            text = ("No whispers yet. Pick someone below to whisper to them." if self.can_whisper
                    else "You have no whisper history in this session.")
            return discord.Embed(title="Whisper History", description=text, color=discord.Color.dark_grey())

        whisper_turn, response_turn = self.filtered_whispers[self.current_page]
        # Stored turns carry the `<Name> [ID: ...]` header and the `</Name>` close the model
        # reads. Dropping only the first line had left the close at the foot of both.
        response_content = strip_history_envelope(response_turn.get("content", ""))
        replied_at = turn_posted_at(response_turn)
        if replied_at:
            response_content = f"-# {discord.utils.format_dt(replied_at, 't')}\n{response_content}"
        name, avatar = self._speaker(whisper_turn.get("target_pid"), response_turn)
        return self.cog.generation_service._whisper_embed(
            self.original_interaction, response_content[:4096], name, avatar,
            strip_history_envelope(whisper_turn.get("content", "")), turn_posted_at(whisper_turn))

    async def _redraw(self, interaction: discord.Interaction):
        self._build_view()
        await interaction.response.edit_message(view=self.framed(self._get_current_embed()))

    async def refresh(self):
        """Read the whispers again from the session, as they are now."""
        session = self._session()
        if session and not session.is_hydrated:
            session = await self.cog.session_manager._ensure_session_hydrated(self.channel_id, session.config.type)
        self.all_whispers = whisper_pairs(session.unified_log if session else [], self.user_id)
        self._build_view()

    async def profile_filter_callback(self, interaction: discord.Interaction):
        selection = interaction.data['values'][0]
        self.selected_profile_key = selection if selection != "all" else None
        self.current_page = len(self.all_whispers)  # the newest, once clamped
        await self._redraw(interaction)

    async def whisper_jump_callback(self, interaction: discord.Interaction):
        self.current_page = int(interaction.data['values'][0])
        await self._redraw(interaction)

    async def delete_callback(self, interaction: discord.Interaction):
        self.confirming = True
        await self._redraw(interaction)

    async def keep_callback(self, interaction: discord.Interaction):
        self.confirming = False
        await self._redraw(interaction)

    async def confirm_delete_callback(self, interaction: discord.Interaction):
        self.confirming = False
        whisper_turn, response_turn = self.filtered_whispers[self.current_page]
        failed = await forget_whisper(self.cog, self.channel_id,
                                      {whisper_turn.get("turn_id"), response_turn.get("turn_id")})
        if failed:
            await interaction.response.edit_message(view=closed_panel(failed))
            return
        # In place, on the whisper after it.
        await self.refresh()
        await interaction.response.edit_message(view=self.framed(self._get_current_embed()))

    async def regenerate_callback(self, interaction: discord.Interaction):
        whisper_turn, response_turn = self.filtered_whispers[self.current_page]
        # The seat is found by the PID the whisper was logged against, which is how
        # _run_whisper_turn computed `target_pid` from that same seat.
        target = self._seats().get(whisper_turn.get("target_pid"))
        if not target:
            await interaction.response.send_message(
                embed=text_embed("That profile is no longer seated in this session, so its reply cannot be regenerated."),
                ephemeral=True)
            return
        # This screen stays: the new reply is drawn on it, and Cancel brings it back.
        await self.cog.generation_service._execute_whisper_regeneration(
            interaction, whisper_turn.get("turn_id"), response_turn.get("turn_id"), target,
            strip_history_envelope(whisper_turn.get("content", "")), keep=self)

    async def whisper_to_callback(self, interaction: discord.Interaction):
        session = self._session()
        key = interaction.data['values'][0]
        target = next((p for p in (session.profiles if session else [])
                       if f"{p['owner_id']}:{p['profile_name']}" == key), None)
        if not target:
            await interaction.response.send_message(
                embed=text_embed("That profile is no longer seated in this session."), ephemeral=True)
            return
        refusal = self.cog._whisper_refusal(session, interaction)
        if refusal:
            await interaction.response.send_message(embed=text_embed(refusal), ephemeral=True)
            return

        async def send(modal_interaction: discord.Interaction, text: str):
            await modal_interaction.response.defer(ephemeral=True, thinking=True)
            await self.cog.generation_service._execute_whisper(modal_interaction, target, text)
            await self.refresh()
            await self._repaint()

        await interaction.response.send_modal(whisper_box(target["profile_name"], send))
        # Cleared at once: a dropdown still showing the name sends nothing when it is
        # picked again, and closing the box unsent says nothing to the bot.
        await self._repaint()

    async def _repaint(self):
        """Drawn again through the command's own token, for a press answered with a box."""
        try:
            await self.original_interaction.edit_original_response(view=self.framed(self._get_current_embed()))
        except discord.HTTPException:
            pass   # gone, or past the token's fifteen minutes

class SpeakRewriteEditModal(ui.Modal, title="Edit the line"):
    """Edits the *source* line, not the rewrite -- then re-runs it.

    Handing back the generated text to be corrected by hand would quietly turn the
    feature into `/speak` with extra steps: whatever the author typed over would be
    delivered verbatim under the character's face. The thing worth another pass is
    the input.
    """

    def __init__(self, view: 'SpeakPreviewView'):
        super().__init__()
        self.parent_view = view
        self.input_field = ui.TextInput(
            label="What should they get across?",
            style=discord.TextStyle.paragraph,
            default=view.source_text,
            max_length=SPEAK_REWRITE_MAX_INPUT_CHARS,
        )
        self.add_item(self.input_field)

    async def on_submit(self, interaction: discord.Interaction):
        self.parent_view.source_text = self.input_field.value
        # Every stored take answered the line that was just replaced, so switching
        # fidelity must not be able to bring one of them back.
        self.parent_view.by_fidelity.clear()
        await self.parent_view.regenerate(interaction)


def build_speak_placeholder_embed(cog: 'MimicCog', ctx: Dict[str, Any], source_text: str,
                                 fidelity: str, take: int = 1) -> discord.Embed:
    """The waiting state of the preview card, built here so it is the same card.

    `_generate_with_heartbeat` rewrites `description` in place every ten seconds, so
    the placeholder is the whole description and everything else is the frame the finished
    take will keep: the author watches one embed fill in rather than a spinner that
    says nothing about whether the model is still alive.
    """
    name, avatar = cog.generation_service._resolve_appearance_data(
        ctx["effective_owner_id"], ctx["effective_profile_name"])
    embed = discord.Embed(
        description=cog.generation_service._placeholder(
            ctx.get("placeholder_emoji") or PLACEHOLDER_EMOJI),
        color=discord.Color.dark_grey())
    embed.set_author(name=name, icon_url=avatar)
    embed.add_field(name="Your line", value=source_text[:1024], inline=False)
    embed.set_footer(text=f"{fidelity.title()} \u00b7 take {take} \u00b7 finding the words")
    return embed


class SpeakPreviewView(PanelView):
    """The approve-before-posting step for `/speak style:in_character`.

    A re-voiced line is a roll of the dice, and without a preview every miss is a
    public miss the author then has to delete. The message this view lives on is
    ephemeral, so only the author ever sees a rejected take.

    Nothing is claimed or held while it is open: the log append still happens in one
    uninterrupted step at Send, exactly as the verbatim path always has, and
    `_deliver_speak_as` re-reads the session rather than trusting the one resolved
    before the preview.

    Reroll is the only button that spends a generation. Switch fidelity keeps the last
    take of each, so the two can be compared and returned to; without that, swapping
    back cost a call and answered with a different line than the one it was swapped
    away from, which made the comparison it exists for impossible.
    """

    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, ctx: Dict[str, Any],
                 source_text: str, rewritten: str, fidelity: str):
        super().__init__(timeout=300)
        self.cog = cog
        self.original_interaction = interaction
        self.ctx = ctx
        self.source_text = source_text
        self.rewritten = rewritten
        self.fidelity = fidelity
        # `takes` is what has been generated, `shown_take` is which of them is on the
        # card -- they part company the moment a stored take is restored, and only the
        # first is a count of what the model was actually asked for.
        self.takes = 1
        self.shown_take = 1
        # Keyed by fidelity, holding (text, take number). Emptied by the edit modal:
        # every entry is a take on a source line that no longer exists.
        self.by_fidelity = {fidelity: (rewritten, 1)}
        add_button(self, "Send", self.send_button, style=discord.ButtonStyle.success)
        add_button(self, "Reroll", self.reroll_button, style=discord.ButtonStyle.primary)
        add_button(self, "Edit", self.edit_button)
        add_button(self, "Switch fidelity", self.fidelity_button)
        add_button(self, "Cancel", self.cancel_button, style=discord.ButtonStyle.danger)

    def build_embed(self) -> discord.Embed:
        name, avatar = self.cog.generation_service._resolve_appearance_data(
            self.ctx["effective_owner_id"], self.ctx["effective_profile_name"])
        embed = discord.Embed(description=self.rewritten, color=discord.Color.blurple())
        embed.set_author(name=name, icon_url=avatar)
        embed.add_field(name="Your line", value=self.source_text[:1024], inline=False)
        # "of N" only once a stored take is showing, so the card says which one you are
        # looking at rather than implying the newest is the only one there is.
        counter = f"take {self.shown_take}"
        if self.takes > self.shown_take:
            counter += f" of {self.takes}"
        embed.set_footer(text=f"{self.fidelity.title()} · {counter} · nobody has seen this yet")
        return embed

    def build_placeholder_embed(self) -> discord.Embed:
        return build_speak_placeholder_embed(
            self.cog, self.ctx, self.source_text, self.fidelity, self.takes + 1)

    def _disable(self):
        for child in self.controls:
            child.disabled = True

    async def regenerate(self, interaction: discord.Interaction):
        # Swapped to the waiting card, not just greyed out: a reroll is the same model
        # call the first take was, and disabled buttons alone leave the previous take
        # sitting there looking like the answer.
        self._disable()
        await interaction.response.edit_message(view=self.framed(self.build_placeholder_embed()))
        placeholder = await interaction.original_response()

        async def draw(text: str):
            # The heartbeat's tick: the card is Components V2, so it is drawn whole.
            embed = self.build_placeholder_embed()
            embed.description = text
            await interaction.edit_original_response(view=self.framed(embed))

        rewritten, error = await self.cog.generation_service._rewrite_in_character(
            self.ctx, self.source_text, self.fidelity, placeholder, draw=draw)

        for child in self.controls:
            child.disabled = False

        if not rewritten:
            await interaction.edit_original_response(
                view=self.framed(self.build_embed(), note=f"That take failed.\n-# {error}"))
            return

        self.rewritten = rewritten
        self.takes += 1
        self.shown_take = self.takes
        self.by_fidelity[self.fidelity] = (rewritten, self.takes)
        await interaction.edit_original_response(view=self.framed(self.build_embed()))

    async def send_button(self, interaction: discord.Interaction):
        self._disable()
        await interaction.response.edit_message(view=self)

        # The button press, not the original /speak: _deliver_speak_as stamps the log
        # turn with `created_at`, and the command may have been sent minutes ago.
        delivered = await self.cog.generation_service._deliver_speak_as(
            interaction, self.ctx, self.rewritten, style='in_character')

        if delivered:
            await interaction.edit_original_response(view=closed_panel(f"Sent, after {self.takes} take(s)."))
        else:
            await interaction.edit_original_response(view=closed_panel(
                "That profile is no longer seated in this channel's session, so nothing was sent."))
        self.stop()

    async def reroll_button(self, interaction: discord.Interaction):
        await self.regenerate(interaction)

    async def edit_button(self, interaction: discord.Interaction):
        await interaction.response.send_modal(SpeakRewriteEditModal(self))

    async def fidelity_button(self, interaction: discord.Interaction):
        self.fidelity = 'loose' if self.fidelity == 'strict' else 'strict'

        stored = self.by_fidelity.get(self.fidelity)
        if stored:
            # A comparison, not a re-roll: the other reading is already paid for, and
            # generating a third one here would throw away the one being compared to.
            self.rewritten, self.shown_take = stored
            await interaction.response.edit_message(view=self.framed(self.build_embed()))
            return

        await self.regenerate(interaction)

    async def cancel_button(self, interaction: discord.Interaction):
        await interaction.response.edit_message(view=closed_panel("Discarded."))
        self.stop()


class WhisperCancelView(PanelView):
    """Cancel, on a whisper (or its regeneration) still waiting for the channel or the model.

    Stops the task that made it. The whisper path sets `task` to None the moment the reply
    lands, because from there it is writing the log. Nothing is recorded before that point,
    so a cancelled whisper leaves no trace, and a cancelled regeneration leaves the reply
    that was already there.
    """

    def __init__(self, cog: 'MimicCog', cancelled_embed: discord.Embed, restore_view: Optional[PanelView] = None):
        # Longer than the busy wait plus a primary and a fallback timing out in turn.
        super().__init__(timeout=900)
        self.cog = cog
        self.task = asyncio.current_task()
        self.cancelled_embed = cancelled_embed
        self.restore_view = restore_view
        add_button(self, "Cancel", self.cancel_button, style=discord.ButtonStyle.danger)

    async def cancel_button(self, interaction: discord.Interaction):
        task, self.task = self.task, None
        if task is None or task.done():
            await interaction.response.send_message(embed=text_embed("Too late to cancel: it has already answered."), ephemeral=True)
            return
        task.cancel()
        await interaction.response.defer()
        # Drawn once the task has stopped: a heartbeat edit still in flight would otherwise
        # land on top of this card.
        await asyncio.wait({task}, timeout=10)
        await interaction.edit_original_response(view=(self.restore_view or PanelView(timeout=None))
                                                 .framed(self.cancelled_embed))
        self.stop()


class WhisperActionView(PanelView):
    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, whisper_turn_id: str, response_turn_id: str, target_participant: Optional[Dict] = None, whisper_message: Optional[str] = None):
        super().__init__(timeout=300)
        self.cog = cog
        self.original_interaction = interaction
        self.channel_id = interaction.channel_id
        self.whisper_turn_id = whisper_turn_id
        self.response_turn_id = response_turn_id
        self.target_participant = target_participant
        self.whisper_message = whisper_message
        add_button(self, "Delete", self.delete_button, style=discord.ButtonStyle.danger,
                   custom_id="delete_whisper")
        add_button(self, "Regenerate", self.regenerate_button, custom_id="regenerate_whisper")

    async def delete_button(self, interaction: discord.Interaction):
        failed = await forget_whisper(self.cog, self.channel_id, {self.whisper_turn_id, self.response_turn_id})
        await interaction.response.edit_message(view=closed_panel(
            failed or "Whisper has been deleted from the profile's memory."))

    async def regenerate_button(self, interaction: discord.Interaction):
        if not self.target_participant or not self.whisper_message:
            await interaction.response.send_message(embed=text_embed("Regeneration is only available for recent whispers."), ephemeral=True)
            return
        await self.cog.generation_service._execute_whisper_regeneration(
            interaction, self.whisper_turn_id, self.response_turn_id, self.target_participant,
            self.whisper_message, keep=self)

class SessionPromptModal(ui.Modal, title="Set Master Prompt"):
    prompt_input = ui.TextInput(label="Master Prompt / Director's Note", style=discord.TextStyle.paragraph, placeholder="The persistent background instruction to set the scene...", required=False, max_length=1500)
    def __init__(self, view: 'SessionConfigView'):
        super().__init__()
        self.view = view
        if view.session.config.session_prompt:
            self.prompt_input.default = view.session.config.session_prompt
    async def on_submit(self, interaction: discord.Interaction):
        self.view.session.config.session_prompt = self.prompt_input.value or None
        self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()

class ReactivitySettingsModal(ui.Modal, title="Edit Reactivity"):
    chance_input = ui.TextInput(label="Chance to Respond (0-100)", placeholder="Leave blank to make no change", required=False, max_length=3)
    keywords_input = ui.TextInput(label="Wakewords (comma-separated)", style=discord.TextStyle.paragraph, placeholder="Leave blank to make no change", required=False, max_length=500)
    
    def __init__(self, view, participants: List[Dict]):
        super().__init__()
        self.view = view
        self.participants = participants
        
        if len(participants) == 1:
            p = participants[0]
            self.chance_input.default = str(p.get("chance", 100))
            self.keywords_input.default = ", ".join(p.get("wakewords", []))
            self.chance_input.placeholder = "Default: 100"
            self.keywords_input.placeholder = "e.g. hey bot, look at this ('none' clears them)"

    async def on_submit(self, interaction: discord.Interaction):
        chance_val_str = self.chance_input.value.strip()
        keywords_val_str = self.keywords_input.value.strip()
        
        parsed_chance = None
        if chance_val_str:
            try:
                val = int(chance_val_str)
                if not (0 <= val <= 100):
                    raise ValueError()
                parsed_chance = val
            except ValueError:
                await interaction.response.send_message(embed=text_embed("❌ Invalid chance percentage. Must be a number between 0 and 100."), ephemeral=True)
                return
        
        parsed_keywords = None
        if keywords_val_str.lower() == "none":
            parsed_keywords = []
        elif keywords_val_str:
            parsed_keywords = [w.strip().lower() for w in keywords_val_str.split(',') if w.strip()]

        for p in self.participants:
            if parsed_chance is not None:
                p["chance"] = parsed_chance
            if parsed_keywords is not None:
                p["wakewords"] = parsed_keywords
        
        self.view.selected_reactivity_profiles.clear()
        self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()


class ProactivitySettingsModal(ui.Modal, title="Chance & Cooldown"):
    chance_input = ui.TextInput(label="Chance of a round, each roll (0-100%)", placeholder="Default: 10", required=True, max_length=3)
    cooldown_input = ui.TextInput(label="Seconds of quiet before each roll (min 60)", placeholder="Default: 300", required=True, max_length=5)
    def __init__(self, view: 'SessionConfigView'):
        super().__init__()
        self.view = view
        pro = view.session.config.proactivity
        self.chance_input.default = str(pro.get("chance", 10))
        self.cooldown_input.default = str(pro.get("cooldown", 300))
    async def on_submit(self, interaction: discord.Interaction):
        try:
            pro = self.view.session.config.proactivity
            pro["chance"] = max(0, min(100, int(self.chance_input.value)))
            pro["cooldown"] = max(60, int(self.cooldown_input.value))
        except ValueError:
            await interaction.response.send_message(embed=text_embed("Invalid chance or cooldown."), ephemeral=True)
            return
        self.view.cog.session_manager.arm_proactivity(
            self.view.original_interaction.channel_id, self.view.session)
        self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()


class DirectorInstructionsModal(ui.Modal, title="AI Director Instructions"):
    instructions_input = ui.TextInput(label="Instructions (blank = default)", style=discord.TextStyle.paragraph, required=False, max_length=1000)
    def __init__(self, view: 'SessionConfigView'):
        super().__init__()
        self.view = view
        self.instructions_input.default = (view.session.config.proactivity.get("director_instructions")
                                           or DEFAULT_DIRECTOR_INSTRUCTIONS)
    async def on_submit(self, interaction: discord.Interaction):
        # Blank, or the shipped wording left as it was, is "the default": resolved
        # when it runs, so a better wording reaches this session too.
        pro = self.view.session.config.proactivity
        ins_val = self.instructions_input.value.strip()
        if ins_val and ins_val != DEFAULT_DIRECTOR_INSTRUCTIONS:
            pro["director_instructions"] = ins_val
        else:
            pro.pop("director_instructions", None)
        self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()

class CriticSettingsModal(ui.Modal, title="Lookback & Persistence"):
    """The critic's two numbers. Blank is the default, and stays blank in storage."""
    lookback_input = ui.TextInput(label=f"Lookback: replies read ({CRITIC_LOOKBACK_MIN}-{CRITIC_LOOKBACK_MAX})",
                                  placeholder=f"Blank = default ({DEFAULT_CRITIC_LOOKBACK})",
                                  required=False, max_length=2)
    persistence_input = ui.TextInput(
        label=f"Persistence: extra rounds ({CRITIC_PERSISTENCE_MIN}-{CRITIC_PERSISTENCE_MAX})",
        placeholder=f"Blank = default ({DEFAULT_CRITIC_PERSISTENCE})", required=False, max_length=2)

    def __init__(self, view: 'SessionConfigView'):
        super().__init__()
        self.view = view
        self.fields = ((self.lookback_input, "lookback", CRITIC_LOOKBACK_MIN, CRITIC_LOOKBACK_MAX),
                       (self.persistence_input, "persistence", CRITIC_PERSISTENCE_MIN, CRITIC_PERSISTENCE_MAX))
        stored = view.session.config.critic or {}
        for field, key, _low, _high in self.fields:
            if key in stored:
                field.default = str(stored[key])

    async def on_submit(self, interaction: discord.Interaction):
        critic = self.view.session.config.critic
        for field, key, low, high in self.fields:
            value = field.value.strip()
            if not value:
                critic.pop(key, None)
            elif value.isdigit():
                critic[key] = max(low, min(high, int(value)))
            else:
                self.view.notice = f"{key.title()} takes a whole number; it was left as it was."
        self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()


class CriticInstructionsModal(ui.Modal, title="Critic Instructions"):
    instructions_input = ui.TextInput(label="Instructions (blank = default)", style=discord.TextStyle.paragraph,
                                      required=False, max_length=2000,
                                      placeholder="{char_name} becomes the name of the character it screens.")

    def __init__(self, view: 'SessionConfigView'):
        super().__init__()
        self.view = view
        self.default = view.cog.profile_manager._default_critic_instructions()
        self.instructions_input.default = (view.session.config.critic or {}).get("instructions") or self.default

    async def on_submit(self, interaction: discord.Interaction):
        # Blank, or the default left as it was, is "the default": resolved when it runs, so
        # /mod's wording and a better shipped one reach this session too.
        critic = self.view.session.config.critic
        value = self.instructions_input.value.strip()
        if value and value != self.default.strip():
            critic["instructions"] = value
        else:
            critic.pop("instructions", None)
        self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()


class CompactionSettingsModal(ui.Modal, title="Compaction"):
    threshold_input = ui.TextInput(label=f"Compact after N turns ({COMPACTION_THRESHOLD_MIN}-{COMPACTION_THRESHOLD_MAX})", placeholder=f"Default: {COMPACTION_THRESHOLD_DEFAULT}", required=True, max_length=3)
    chunk_input = ui.TextInput(label="Turns to fold each time", placeholder=f"Default: {COMPACTION_CHUNK_DEFAULT}", required=True, max_length=3)
    length_input = ui.TextInput(label=f"Synopsis length in words ({COMPACTION_SYNOPSIS_WORDS_MIN}-{COMPACTION_SYNOPSIS_WORDS_MAX})", placeholder=f"Default: {COMPACTION_SYNOPSIS_WORDS_DEFAULT}", required=False, max_length=3)

    def __init__(self, view: 'SessionConfigView'):
        super().__init__()
        self.view = view
        cfg = resolve_compaction_settings(view.session)
        self.threshold_input.default = str(cfg["threshold"])
        self.chunk_input.default = str(cfg["chunk"])
        # Blank until a length is chosen, so an unset one keeps following the default.
        if "max_words" in (view.session.config.compaction or {}):
            self.length_input.default = str(cfg["max_words"])

    async def on_submit(self, interaction: discord.Interaction):
        try:
            threshold = int(self.threshold_input.value)
            chunk = int(self.chunk_input.value)
            length = int(self.length_input.value) if self.length_input.value.strip() else None
        except ValueError:
            await interaction.response.send_message(embed=text_embed("❌ Turn counts and the length must be whole numbers."), ephemeral=True)
            return

        cfg = self.view.session.config.compaction
        cfg["threshold"] = threshold
        cfg["chunk"] = chunk
        if length is None:
            cfg.pop("max_words", None)
        else:
            cfg["max_words"] = length

        # Re-read through the clamp so the embed shows what will actually run rather
        # than what was typed.
        applied = resolve_compaction_settings(self.view.session)
        cfg["threshold"] = applied["threshold"]
        cfg["chunk"] = applied["chunk"]
        if "max_words" in cfg:
            cfg["max_words"] = applied["max_words"]
        # New settings, so a summariser that failed before gets tried at the next round end.
        self.view.session.runtime.compaction_retry_at = 0.0

        self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()


class CompactNowModal(ui.Modal, title="Compact Now"):
    keep_input = ui.TextInput(label=f"Newest turns to leave unfolded (0-{COMPACT_KEEP_MAX})",
                              default=str(COMPACT_KEEP_DEFAULT), required=True, max_length=3)

    def __init__(self, view: 'SessionConfigView'):
        super().__init__()
        self.view = view

    async def on_submit(self, interaction: discord.Interaction):
        try:
            keep = int(self.keep_input.value)
        except ValueError:
            await interaction.response.send_message(embed=text_embed("❌ The number of turns to keep must be a whole number."), ephemeral=True)
            return
        await self.view._run_manual_compaction(interaction, keep=max(0, min(COMPACT_KEEP_MAX, keep)))


class ResponseLimitModal(ui.Modal, title="Set Response Limit"):
    limit_input = ui.TextInput(label="Max Responses per Round (1-10)", placeholder="Enter a number between 1 and 10 (Default: 10)", required=False, max_length=2)
    def __init__(self, view):
        super().__init__()
        self.view = view
        if view.session.config.max_responses:
            self.limit_input.default = str(view.session.config.max_responses)
    async def on_submit(self, interaction: discord.Interaction):
        val_str = self.limit_input.value.strip()
        if not val_str:
            self.view.session.config.max_responses = 10
        else:
            try:
                val = int(val_str)
                if not (1 <= val <= 10):
                    raise ValueError()
                self.view.session.config.max_responses = val
            except ValueError:
                self.view.notice = f"`{val_str}` is not a number from 1 to 10."
                await interaction.response.defer()
                await self.view.update_display()
                return
        self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()


class SettleWindowModal(ui.Modal, title="Settle Window"):
    """The three settle times. Blank is the shipped default, and stays blank in storage."""
    quiet_input = ui.TextInput(label=f"Quiet gap, seconds (0-{ROUND_SETTLE_QUIET_LIMIT})",
                               placeholder=f"Blank = default ({ROUND_SETTLE_SECONDS:g})",
                               required=False, max_length=5)
    max_input = ui.TextInput(label=f"Maximum wait, seconds (up to {ROUND_SETTLE_WAIT_LIMIT})",
                             placeholder=f"Blank = default ({ROUND_SETTLE_MAX_SECONDS:g})",
                             required=False, max_length=5)
    typing_input = ui.TextInput(label=f"Typing wait, seconds (0-{ROUND_SETTLE_WAIT_LIMIT}, 0 = off)",
                                placeholder=f"Blank = default ({ROUND_SETTLE_TYPING_SECONDS:g})",
                                required=False, max_length=5)

    FIELDS = (("quiet", "Quiet gap", ROUND_SETTLE_QUIET_LIMIT),
              ("max", "Maximum wait", ROUND_SETTLE_WAIT_LIMIT),
              ("typing", "Typing wait", ROUND_SETTLE_WAIT_LIMIT))

    def __init__(self, view: 'SessionConfigView'):
        super().__init__()
        self.view = view
        stored = view.session.config.settle or {}
        for field, (key, _, _) in zip(self._inputs(), self.FIELDS):
            if key in stored:
                field.default = f"{stored[key]:g}"

    def _inputs(self):
        return (self.quiet_input, self.max_input, self.typing_input)

    async def on_submit(self, interaction: discord.Interaction):
        settle, problems = {}, []
        for field, (key, name, limit) in zip(self._inputs(), self.FIELDS):
            text = field.value.strip()
            if not text:
                continue
            try:
                value = round(float(text), 1)
            except ValueError:
                value = None
            # NaN fails both comparisons, so it lands here too.
            if value is None or not 0 <= value <= limit:
                problems.append(f"{name} has to be a number from 0 to {limit}.")
            else:
                settle[key] = value
        if not problems:
            quiet, burst_cap, _ = self.view.cog.session_manager.settle_values(settle)
            if burst_cap < quiet:
                problems.append(f"Maximum wait ({burst_cap:g} s) can't be shorter than the "
                                f"quiet gap ({quiet:g} s).")
        if problems:
            self.view.notice = " ".join(problems)
        else:
            self.view.session.config.settle = settle
            self.view.cog.session_manager._save_multi_profile_sessions()
        await interaction.response.defer()
        await self.view.update_display()

def turn_order(session: Session) -> List[Tuple[Optional[int], str]]:
    """Who speaks in what order, as (seat index, line); a heading's index is None.

    A running round shows its own order as the names, replies and handoffs move it
    (`round_order`, kept by the worker); otherwise the next round's before its roll --
    from the seat after the last speaker (`rotated_cast`), or the cast as seated in
    Random mode. The seat index, plus one, is what `/session swap slot:` takes.
    """
    profiles = session.profiles or []
    seat_of = {(p['owner_id'], p['profile_name']): n for n, p in enumerate(profiles)}

    def line(p, lead):
        n = seat_of.get((p['owner_id'], p['profile_name']))
        how = "Child Bot" if p.get('method') == 'child_bot' else "Webhook"
        state = "skipped" if p.get('is_skipped') else f"{p.get('chance', 100)}%"
        slot = f"slot {n + 1}" if n is not None else "guest" if p.get('ephemeral') else "removed"
        return n, f"{lead} `{p['profile_name']}` · {how} · {state} · {slot}"

    order, at = session.runtime.round_order or ((), 0)
    if session.runtime.is_running and order:
        # A seat removed since the round began is skipped when its turn comes (the worker's
        # `_may_still_speak`), so it is not listed as waiting -- only as having spoken.
        shown = [(i, p) for i, p in enumerate(order)
                 if i <= at or p.get('ephemeral') or (p['owner_id'], p['profile_name']) in seat_of]
        entries = [(None, "**This round**")]
        entries += [line(p, "✓" if i < at else "▶" if i == at else f"{k + 1}.")
                    for k, (i, p) in enumerate(shown)]
        in_round = {(p['owner_id'], p['profile_name']) for p in order}
        rest = [p for p in profiles if (p['owner_id'], p['profile_name']) not in in_round]
        if rest:
            entries.append((None, "**Not in this round**"))
            entries += [line(p, "·") for p in rest]
        return entries

    if session.config.session_mode == 'random':
        return [(None, "**Next round** — random order; a seat named goes first")] + [
            line(p, "·") for p in profiles]
    entries, n = [(None, "**Next round** — each at its chance; a seat named goes first")], 0
    for p in rotated_cast(session):
        n += not p.get('is_skipped')
        entries.append(line(p, "·" if p.get('is_skipped') else f"{n}."))
    return entries


TURN_ORDER_LEGEND = "✓ spoke · ▶ speaking · slot = /session swap slot:"


def silent_seats(cog, channel, profiles, indices) -> Dict[int, str]:
    """{seat index: why that seat does not speak}, for the seats at `indices`, in
    PLACEMENT_LABELS' words. A round skips a seat the placement gate refuses without a word
    in the channel, so the cast listings are where anyone reads why. Asked a page at a time,
    never for a whole 200-seat cast: an uncached answer parses a profile."""
    if channel is None:
        return {}
    reasons = {}
    for n in dict.fromkeys(indices):
        p = profiles[n]
        key = cog.content_rating.profile_block(p['owner_id'], p['profile_name'], channel)
        if key:
            reasons[n] = PLACEMENT_LABELS[key]
    return reasons


class _TurnOrderView(PanelView):
    """A paged turn-order list (`turn_order`) over the channel's live session, re-read on
    every render: the order moves turn by turn, and the dict is replaced by a new session.
    Subclasses build `self.embed` from `self.page` in `render`."""

    def __init__(self, cog, interaction, session, timeout):
        super().__init__(timeout=timeout)
        self.cog = cog
        self.channel_id = interaction.channel_id
        self.session = session
        self.current_page = 0
        self.items_per_page = 20
        self.update_view()

    def update_view(self):
        self.clear_items()
        self.session = self.cog.multi_profile_channels.get(self.channel_id) or self.session
        entries = turn_order(self.session)
        self.num_pages = max(1, (len(entries) - 1) // self.items_per_page + 1)
        self.current_page = min(self.current_page, self.num_pages - 1)
        start = self.current_page * self.items_per_page
        page = entries[start:start + self.items_per_page]
        why = silent_seats(
            self.cog, self.cog.bot.get_channel(self.channel_id), self.session.profiles or [],
            [n for n, _ in page if n is not None])
        self.page = [(n, f"{text} · ⛔ {why[n]}" if n in why else text) for n, text in page]
        self.render()

        async def turn(i, step):
            self.current_page += step
            self.update_view()
            await i.response.edit_message(view=self.framed(self.embed))
        build_pagination_controls(self, self.current_page, self.num_pages, 1, turn)
        add_button(self, "Refresh", lambda i: turn(i, 0), emoji="🔄", row=2)

    def render(self):
        raise NotImplementedError

    def order_text(self) -> str:
        if not self.session.profiles:
            return "*No participants*"
        return "\n".join(text for _, text in self.page)

    def footer(self) -> str:
        return f"Page {self.current_page + 1} of {self.num_pages} · {TURN_ORDER_LEGEND}"


class SessionSwapListView(_TurnOrderView):
    def __init__(self, cog, interaction, session):
        super().__init__(cog, interaction, session, timeout=180)

    def render(self):
        owner_user = self.cog.bot.get_user(self.session.config.owner_id)
        admin_name = owner_user.name if owner_user else "Unknown Admin"
        self.embed = discord.Embed(
            title=f"Current Participants ({len(self.session.profiles or [])})",
            description=f"**Session Admin:** {admin_name}\n\n{self.order_text()}",
            color=discord.Color.purple()
        )
        self.embed.set_footer(text=self.footer())


class SessionView(_TurnOrderView):
    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, session: Session):
        self.channel_name = interaction.channel.name
        super().__init__(cog, interaction, session, timeout=600)

    def render(self):
        session = self.session
        owner_id = session.config.owner_id
        owner = self.cog.bot.get_user(owner_id)
        started = session.config.started
        embed = discord.Embed(title=f"Session Info: #{self.channel_name}",
                              description=self.order_text(), color=discord.Color.gold())
        embed.add_field(name="Status", value="`Live`" if started else "`Draft`", inline=True)
        embed.add_field(name="Session Type", value="Chat Session", inline=True)
        embed.add_field(name="Session Admin", value=owner.name if owner else f"ID: {owner_id}", inline=True)
        embed.add_field(name="Participants", value=str(len(session.profiles or [])), inline=True)
        if session.config.session_prompt:
            prompt_val = session.config.session_prompt
            embed.add_field(name="Master Prompt", value=prompt_val[:200] + "..." if len(prompt_val) > 200 else prompt_val, inline=False)
        pro = session.config.proactivity
        if pro.get("enabled"):
            embed.add_field(name="Proactivity", value=f"**ON** | Chance: {pro.get('chance')}% | Cooldown: {pro.get('cooldown')}s", inline=False)
        embed.set_footer(text=("Draft — start it from /session config. · " if not started else "")
                         + self.footer())
        self.embed = embed

        # dict.fromkeys: a seat called back is in a round twice, and Discord refuses a
        # select with two options of one value.
        options = []
        for n in dict.fromkeys(n for n, _ in self.page if n is not None):
            p = session.profiles[n]
            # Resolved as the save stamps it: a seat seated before stamping has none yet.
            pid = p.get("pid") or self.cog.profile_manager._get_pid_from_name_any(
                p["owner_id"], p["profile_name"])
            options.append(discord.SelectOption(label=f"{n + 1}. {p['profile_name']}"[:100],
                                                value=str(n), description=f"PID: {pid}"[:100]))
        if options:
            self.select = ui.Select(placeholder="Select a participant to view details...", options=options, row=0)
            self.select.callback = self.callback
            self.add_item(self.select)

    async def callback(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True)
        idx = int(self.select.values[0])
        participant = self.session.profiles[idx]
        
        embed = await self.cog.profile_dashboard._build_profile_embed(
            participant['owner_id'], participant['profile_name'], self.channel_id,
            viewer_id=interaction.user.id)
        await interaction.followup.send(embed=embed, ephemeral=True)

class SessionConfigView(PanelView):
    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, session: Session):
        super().__init__(timeout=600)
        self.cog = cog
        self.original_interaction = interaction
        self.session = session
        self.current_tab = "cast"
        self.view_source = 'personal'
        self.current_page = 0
        self.selected_reactivity_profiles = set()
        self._seated_cache = None
        #: The Config tab setting whose screen is open, or None for the tab itself.
        self.config_screen = None
        #: The features ticked on the Features screen, which its buttons set together.
        self.feature_picks = set()
        #: Token Advice is open in place of the tabs.
        self.advice_open = False
        #: One line for the next render only, e.g. a modal value it could not take. Shown
        #: on this message rather than sent as another one below it.
        self.notice = None
        self._load_lists()

    #: Cast sources, in the order the Source dropdown lists them. `session` is last
    #: because it is the only one that cannot add: it lists the characters other people
    #: already have in this cast, so an admin can drop one without being able to see --
    #: or seat -- anything else they own.
    SOURCES = ('personal', 'borrowed', 'system', 'child_bot', 'session')

    SOURCE_LABELS = {
        'personal':  ("Personal", "Profiles you own."),
        'borrowed':  ("Borrowed", "Profiles shared with you."),
        'system':    ("System", "Profiles everyone can seat."),
        'child_bot': ("Child Bots", "Your profiles that have their own bot account."),
        'session':   ("In This Session", "Other members' seated characters — removal only."),
    }

    def _viewer_is_admin(self) -> bool:
        """Whether whoever opened this editor is an administrator (or the bot owner).

        Read per render rather than cached at construction: a view lives for ten
        minutes and a role can be taken away inside one. `guild_permissions` is absent
        on a plain User, which is why this is a getattr rather than an attribute read.
        """
        user = self.original_interaction.user
        if int(getattr(user, "id", 0)) == int(defaultConfig.DISCORD_OWNER_ID):
            return True
        perms = getattr(user, "guild_permissions", None)
        return bool(perms and perms.administrator)

    def _available_sources(self) -> tuple:
        """The sources this viewer may switch to.

        `session` is administrators only, and deliberately not tied to `cast_policy`:
        Open Casting says a member may edit the session, not that they may reach into
        other members' cast entries. A non-admin under Open Casting seats and unseats
        their own characters from the four sources that read their own indexes.
        """
        hidden = set() if self._viewer_is_admin() else {'session'}
        if not self._child_bots_here():
            hidden.add('child_bot')
        return tuple(s for s in self.SOURCES if s not in hidden)

    def _child_bots_here(self) -> bool:
        """Whether the Child Bots source has anything to offer in this server.

        Only the bot owner can have a child bot, so for everyone else this is False
        and the option never appears. A seated one keeps the source open even if its
        bot has left the server: this is the only place its owner can unseat it.
        """
        viewer_id = int(self.original_interaction.user.id)
        if any(p.get('method') == 'child_bot' and int(p.get('owner_id', 0)) == viewer_id
               for p in self.session.profiles):
            return True
        clients = self.cog.child_bot_manager.clients
        guild_id = self.original_interaction.guild_id
        return any(b['owner_id'] == viewer_id and (c := clients.get(bid)) is not None
                   and c.get_guild(guild_id) is not None
                   for bid, b in self.cog.child_bots.items())

    def _load_lists(self):
        user_id = self.original_interaction.user.id
        index = self.cog.profile_manager._get_user_index(user_id)
        # System profiles are addressable by everyone, so everyone can seat one.
        # _is_system_name applies the same personal-and-borrowed-shadow-System
        # precedence as resolution, so a name offered here means the same profile it
        # will mean when the round runs.
        self.lists = {
            'personal': sorted(list(index.get("personal", []))),
            'borrowed': sorted(list(index.get("borrowed", []))),
            'system': sorted(n for n in self.cog.profile_manager._system_index()
                             if self.cog.profile_manager._is_system_name(user_id, n)),
            'child_bot': sorted([b for b in self.cog.child_bots.values() if b['owner_id'] == user_id], key=lambda x: x.get('profile_name', '')),
            # Derived per render by _session_source_items, not cached here: it is a view
            # of the cast, and the cast changes under this editor while it is open.
            'session': [],
        }

    def _session_source_items(self) -> List[Dict]:
        """Seated participants belonging to somebody other than the viewing admin.

        The one source that does not read an index, and the only one whose contents do
        not change when a different admin opens the editor -- it is a view of
        `session['profiles']`, so it shows the same characters to everyone. That is the
        point: every other source is scoped to `original_interaction.user.id`, which is
        why an admin cannot seat, or even see, another member's profiles. This lists
        only what is already in the cast, so it can remove and never add.

        System profiles are excluded. They sit under DISCORD_OWNER_ID and so read as
        "somebody else's" to every admin who is not the bot owner, but they have their
        own source that seats and unseats them properly.
        """
        viewer_id = int(self.original_interaction.user.id)
        system_owner = int(defaultConfig.DISCORD_OWNER_ID)
        items = []
        for p in self.session.profiles:
            owner_id = int(p.get('owner_id', 0))
            if owner_id == viewer_id or owner_id == system_owner:
                continue
            items.append(p)
        return sorted(items, key=lambda p: (str(p.get('profile_name') or '').lower(),
                                            int(p.get('owner_id', 0))))

    def _option_value(self, item) -> str:
        """The select-option value for one source entry.

        Lifted out of the two places that each had their own copy -- the option build
        and the callback's deselection test -- because the `session` source made them
        disagree: its entries are participant dicts rather than name strings, and a
        dict cannot be a select value. Identity is `(owner_id, pid)` there, matching
        `participant_identity`, so the value survives a rename like everything else now
        does.
        """
        if self.view_source == 'child_bot':
            return f"child_{self._bot_id_for(item)}"
        if self.view_source == 'session':
            owner_id, pid = self.cog.session_manager.participant_identity(item)
            return f"{owner_id}:{pid}"
        return item

    def _participant_key(self, participant) -> tuple:
        """Identity of a seated character: `(owner_id, pid)`, ignoring `method`.

        A child bot and a webhook are two voices for one profile, not two characters.
        Seating both put the same persona in the cast twice: it read its own lines as
        someone else's, answered itself every round, and wrote two LTM streams from
        one memory. The dropdown's old check qualified on method, so the pair was the
        one duplicate it could not see.

        Keyed on the PID rather than the name, because a name is not an identity --
        it is a label the owner can change. `_rename_profile` hot-swaps `profile_name`
        across live sessions to paper over that, but it does not persist the swap, so
        a restart in that window brought back a cast entry naming a profile that no
        longer exists. The stored PID survives the rename; the name is repaired from
        it on load.

        Delegates to `SessionManager.participant_identity`, which is the one place
        that answers this -- `/session swap` compares seats too, and a second copy of
        the rule is how the two came to disagree about a renamed profile.
        """
        return self.cog.session_manager.participant_identity(participant)

    async def _turn_page(self, i: discord.Interaction, delta: int):
        """The Cast, Reactivity and critic pages' one page control (`build_pagination_controls`)."""
        self.current_page += delta
        await i.response.defer()
        await self.update_display()

    async def _save_and_repaint(self, i: discord.Interaction):
        self.cog.session_manager._save_multi_profile_sessions()
        await i.response.defer()
        await self.update_display()

    def _add_toggle(self, label: str, enabled: bool, setter, row: int = 0, *,
                    on_off_style: bool = False):
        """A button that flips one session setting and repaints.

        `setter` is handed the new value. `on_off_style` colours the button by the
        state it is in rather than leaving it neutral -- the two standing switches
        (proactivity, the rolling synopsis) read that way; the momentary ones do not.
        """
        async def callback(i: discord.Interaction):
            setter(not enabled)
            await self._save_and_repaint(i)

        style = discord.ButtonStyle.secondary
        if on_off_style:
            style = discord.ButtonStyle.success if enabled else discord.ButtonStyle.danger
        add_button(self, label, callback, style=style, row=row)

    def _add_modal_button(self, label: str, modal_cls, row: int = 0,
                          style: discord.ButtonStyle = discord.ButtonStyle.primary, disabled: bool = False):
        async def callback(i: discord.Interaction):
            await i.response.send_modal(modal_cls(self))
        add_button(self, label, callback, style=style, row=row, disabled=disabled)

    def _seated_index(self) -> Dict[tuple, Dict]:
        """`_participant_key` -> the seated participant, built once per render.

        `_seated` was a linear scan of the cast, and the cast tab asked it once per
        source entry: two partition passes over a 200-profile list against a 200-seat
        cast came to tens of thousands of `participant_identity` calls before a single
        option was built, on a quarter of a vCPU.

        Held only across one render. `_seat_items` keeps it in step as it appends --
        it has to, because it consults the index to spot duplicates inside its own
        batch -- and `_unseat_items` drops it. Anything else that writes
        `session['profiles']` must drop it too, which is why `update_display` clears
        it after re-reading the live session another admin may have moved.
        """
        if self._seated_cache is None:
            self._seated_cache = {self._participant_key(p): p
                                  for p in self.session.profiles}
        return self._seated_cache

    def _seated(self, participant) -> Optional[Dict]:
        """The seated participant matching this one, whichever way it speaks."""
        if not participant:
            return None
        return self._seated_index().get(self._participant_key(participant))

    def _bot_id_for(self, item) -> Optional[str]:
        return next((k for k, v in self.cog.child_bots.items() if v is item), None)

    def _build_participant(self, item) -> Optional[Dict]:
        """The participant dict for one entry of the source currently in view.

        Stamps `pid` here, at the one point that knows which source the entry came
        from and therefore which owner's index resolves it. Everything downstream --
        the duplicate rule, removal, the blueprint -- then compares identities instead
        of spellings, and a participant seated through this editor is shaped like one
        restored from disk rather than missing the field the listing renders.
        """
        if self.view_source == 'session':
            # Already a seated participant -- this source lists the cast, not an index.
            return item

        if self.view_source == 'child_bot':
            bid = self._bot_id_for(item)
            bc = self.cog.child_bots.get(bid) if bid else None
            if not bc:
                return None
            # The child bot's own record carries the profile folder it was launched
            # from, which is the PID; resolving the name again would only agree.
            pid = bc.get('pid') or self.cog.profile_manager._get_pid_from_name(
                int(bc['owner_id']), bc['profile_name'])
            return {"owner_id": bc['owner_id'], "profile_name": bc['profile_name'],
                    "pid": pid, "method": "child_bot", "bot_id": bid,
                    "chance": 100, "wakewords": []}

        # A System profile lives in the bot owner's tree and is seated under the
        # owner's id, matching what /session swap builds for the same name.
        owner_id = (int(defaultConfig.DISCORD_OWNER_ID) if self.view_source == 'system'
                    else self.original_interaction.user.id)
        return {"owner_id": owner_id, "profile_name": item,
                "pid": self.cog.profile_manager._get_pid_from_name(owner_id, item),
                "method": "webhook", "chance": 100, "wakewords": []}

    def _is_selected(self, item) -> bool:
        """Whether this source entry is seated *the way this source seats it*.

        Method-qualified on purpose. The same profile seated the other way reads as
        unselected here, with a description saying so, rather than as a selection
        Unselect Page would then silently remove.
        """
        return self._is_seated_as(self._build_participant(item))

    def _is_seated_as(self, participant) -> bool:
        """`_is_selected` for a caller that has already built the participant."""
        if not participant:
            return False
        existing = self._seated(participant)
        return existing is not None and existing.get('method') == participant.get('method')

    def _live_channel(self):
        """This channel as the gateway keeps it: discord.py updates a cached channel in place,
        so it is current, where the interaction's copy is a snapshot."""
        return (self.cog.bot.get_channel(self.original_interaction.channel_id)
                or self.original_interaction.channel)

    def _seat_items(self, items) -> List[Tuple[str, str]]:
        """Seat each entry that is not already taken. Returns (name, why) for each refused,
        the why to follow the name.

        One add path for all three selection gestures -- a single name, Select Page and
        Select All -- so the cast limit, the duplicate rule and the placement gate cannot
        drift between them. A profile that may not speak here is refused, not seated to be
        skipped every round (`seat_refusal`).
        """
        blocked = []
        index = self._seated_index()
        channel = self._live_channel()
        for item in items:
            if len(self.session.profiles) >= 200:
                break
            participant = self._build_participant(item)
            if not participant:
                continue
            key = self._participant_key(participant)
            existing = index.get(key)
            if existing is not None:
                # Re-selecting something already seated the same way is a no-op, and
                # silent: Select All hits it on every pass. Only the cross-method
                # collision is worth a word.
                if existing.get('method') != participant.get('method'):
                    blocked.append((participant['profile_name'],
                                    "is already in the cast the other way: a profile speaks as "
                                    "a child bot **or** a webhook, not both."))
                continue
            refusal = self.cog.content_rating.seat_refusal(
                participant['owner_id'], participant['profile_name'], channel)
            if refusal:
                blocked.append((participant['profile_name'], refusal))
                continue
            self.session.profiles.append(participant)
            index[key] = participant
        return blocked

    def _unseat_items(self, items) -> None:
        """Unseat each entry that is seated *the way this source seats it*.

        The mirror of `_seat_items`, and it has to share `_is_selected` with it. Both
        removal paths used to filter the cast on a bare `profile_name` drawn from the
        values on the page, and the page is built from the *viewing* admin's own lists
        -- so an entry that merely shared a name with a seated participant removed it.
        Two admins in one channel is the case that bites: the cast is keyed by
        `(owner_id, profile_name)`, so another admin's same-named character was a
        different participant that this filter could not tell apart, and clicking any
        unrelated name silently deleted it. The same hole dropped a webhook-seated
        profile while the child bot source was in view.

        `_is_selected` is already owner-aware and method-qualified -- it is the test
        the labels and option defaults read -- so deselection now means exactly what
        selection means.
        """
        drop = set()
        for item in items:
            if not self._is_selected(item):
                continue
            participant = self._build_participant(item)
            drop.add(self._participant_key(participant))
        if not drop:
            return
        self.session.profiles = [
            p for p in self.session.profiles
            if self._participant_key(p) not in drop]
        self._seated_cache = None

    def _selected_names(self) -> List[str]:
        """The source in view's seated names, for the page modal's names field. Fresh: the
        cast moves under an open editor."""
        self._seated_cache = None
        return [item for item in self.lists[self.view_source] if self._is_selected(item)]

    async def _seat_typed_names(self, text: str, replace: bool) -> str:
        """The page modal's names field: the source in view, seated as typed, through the
        same `_seat_items`/`_unseat_items` the dropdown uses."""
        self._seated_cache = None
        items = self.lists[self.view_source]
        picked, unknown = match_names(text, items)
        if replace:
            keep = set(picked)
            self._unseat_items([item for item in items if item not in keep])
        blocked = self._seat_items(picked)
        await self._cast_changed()
        return "\n\n".join(note for note in (self._not_added(blocked) if blocked else "",
                                             unmatched_note(unknown)) if note)

    async def _cast_changed(self) -> None:
        """Saves a changed cast, and tells a live one's child bots."""
        self.cog.session_manager._save_multi_profile_sessions()
        # Only a live session needs telling. Seating a cast into a draft announces
        # nothing -- Start / Update Session does that for the whole cast at once.
        if self.cog.session_manager.is_started(self.session):
            for p_data in self.session.profiles:
                if p_data.get('method') == 'child_bot':
                    await self.cog.manager_queue.put({
                        "action": "send_to_child", "bot_id": p_data['bot_id'],
                        "payload": {"action": "session_update_add", "channel_id": self.original_interaction.channel_id}
                    })

    @staticmethod
    def _not_added(blocked: List[Tuple[str, str]]) -> str:
        lines = [f"• **{name}** {why}" for name, why in blocked[:5]]
        if len(blocked) > 5:
            lines.append(f"…and {len(blocked) - 5} more.")
        return "**Not added:**\n" + "\n".join(lines)

    #: Tabs a non-administrator may open when Open casting let them in here. Casting is
    #: the whole of what Open casting grants: a member seats and unseats characters, and
    #: everything else on this card -- the master prompt, TTS, reactivity, proactivity,
    #: compaction and the session's own access policy -- is the channel's configuration
    #: and stays the administrators'.
    MEMBER_TABS = ("cast",)

    def _add_nav_buttons(self):
        """The tab bar, greyed rather than hidden for a member under Open casting.

        Greyed and labelled with a lock, not omitted: a member who simply cannot see
        the Reactivity tab has no way to learn that the silence they are getting is a
        setting somebody can change for them. It is the same choice `/start` makes for
        the steps it cannot run.
        """
        tabs = ["cast", "config", "reactivity", "proactivity", "compaction"]
        is_admin = self._viewer_is_admin()
        for tab in tabs:
            locked = not is_admin and tab not in self.MEMBER_TABS
            btn = ui.Button(label=f"🔒 {tab.title()}" if locked else tab.title(),
                            style=discord.ButtonStyle.primary if self.current_tab == tab else discord.ButtonStyle.secondary,
                            row=4, disabled=locked or (self.current_tab == tab))
            def make_cb(t):
                async def cb(i: discord.Interaction):
                    # `disabled` is a client-side hint and this view outlives a role, so
                    # the gate is re-tested where it is acted on rather than trusted from
                    # when the bar was drawn.
                    if t not in self.MEMBER_TABS and not self._viewer_is_admin():
                        await i.response.send_message(
                            embed=text_embed("Only server administrators can change that. Open casting lets "
                            "you seat and unseat characters on the **Cast** tab."),
                            ephemeral=True)
                        return
                    self.current_tab = t; self.current_page = 0
                    self.selected_reactivity_profiles.clear()
                    await i.response.defer(); await self.update_display()
                return cb
            btn.callback = make_cb(tab)
            self.add_item(btn)

    async def update_display(self):
        # Re-read the channel's live session on every render. Two admins can hold this
        # editor open at once -- `active_session_config_views` is keyed by user id and
        # only stops the same user's previous view -- and both mutate the one dict in
        # `multi_profile_channels`. Without this the card keeps drawing the cast as it
        # was when its own owner last clicked, and the next press acts on stale indices.
        live = self.cog.multi_profile_channels.get(self.original_interaction.channel_id)
        if live is not None:
            self.session = live
        self._seated_cache = None

        # An administrator can lose the role with this editor open on a tab a member may
        # not use, so the tab in hand is re-checked on every render the way `view_source`
        # is. Falling back to Cast rather than closing the view keeps whatever they were
        # allowed to do reachable.
        if self.current_tab not in self.MEMBER_TABS and not self._viewer_is_admin():
            self.current_tab = "cast"
            self.current_page = 0
            self.selected_reactivity_profiles.clear()
        if self.current_tab != "config":
            self.config_screen = None

        self.clear_items()
        embed = discord.Embed(title=f"Chat Session: #{self.original_interaction.channel.name}", color=discord.Color.gold())

        advice = self._token_advice()
        if self.config_screen:
            self._render_config_screen(embed)
        elif self.advice_open:
            self._render_token_advice(embed, advice)
        else:
            self._add_nav_buttons()
            # One method per tab. This was a 573-line `update_display` with the five
            # bodies inline; the shared prologue and epilogue below are the whole reason
            # they were ever in one method.
            renderer = {
                "cast": self._render_cast,
                "config": self._render_config,
                "reactivity": self._render_reactivity,
                "proactivity": self._render_proactivity,
                "compaction": self._render_compaction,
            }.get(self.current_tab)
            if renderer:
                renderer(embed)
            self._add_commit_button()
            # Beside Start / Update, on every tab: the cost is worth seeing before committing.
            large = sum(item.size == LARGE for item in advice)
            add_button(self, f"Token Advice · {large}" if large else "Token Advice", self._open_token_advice,
                       emoji="💡", row=3)

        if self.notice:
            embed.add_field(name="⚠️ Not saved", value=self.notice[:1024], inline=False)
            self.notice = None

        # On every tab, because the button is on every tab: the one thing the editor
        # must never leave ambiguous is whether the channel is already live.
        state_note = ("● Live in this channel."
                      if self.cog.session_manager.is_started(self.session)
                      else "○ Draft — nothing runs until you press Start / Update Session.")
        if not self._viewer_is_admin():
            state_note += "  ·  Open casting."
        embed.set_footer(text=TOKEN_ADVICE_FOOTER if self.advice_open else state_note)

        try:
            await self.original_interaction.edit_original_response(view=self.framed(embed))
        except Exception as e:
            print(f"Error updating SessionConfigView: {e}")

    def _render_cast(self, embed: discord.Embed):
        """The cast dropdown: who is seated, and the three gestures that seat them."""
        # A role can be removed while this view is open, and `view_source` is held
        # across renders, so the source in hand is re-checked rather than trusted.
        if self.view_source not in self._available_sources():
            self.view_source = 'personal'
            self.current_page = 0

        if self.view_source == 'session':
            # Derived, not cached: the cast moves under an open editor.
            self.lists['session'] = self._session_source_items()
            embed.description = ("Characters **other members** already have in this cast. "
                                 "Deselecting removes one; nothing here can be added, and no "
                                 "profile of theirs that is not already seated is listed.")
        else:
            embed.description = ("Add or remove participants (200 max). Selecting seats a profile "
                                 "and saves it; **Start / Update Session** is what makes the channel live.")
        active_list = self.lists[self.view_source]

        # `(item, participant)` pairs, built once and carried through to the option
        # loop. Seated entries first, so a long source list opens on the cast.
        selected_pairs, unselected_pairs = [], []
        for item in active_list:
            participant = self._build_participant(item)
            (selected_pairs if self._is_seated_as(participant)
             else unselected_pairs).append((item, participant))

        ordered_pairs = selected_pairs + unselected_pairs
        ordered_list = [item for item, _ in ordered_pairs]

        num_pages = max(1, (len(ordered_list) - 1) // 20 + 1)
        if self.current_page >= num_pages:
            self.current_page = num_pages - 1

        start = self.current_page * 20
        page_pairs = ordered_pairs[start : start + 20]
        page_items = [item for item, _ in page_pairs]

        options = []
        if page_items:
            # Everything in the `session` source is seated by definition, so these
            # only ever read as the removing half. Saying so beats a generic
            # "toggle" on the one source where the toggle has one direction.
            is_session_src = self.view_source == 'session'

            options = bulk_select_options(
                page_pairs, ordered_pairs, lambda pair: self._is_seated_as(pair[1]),
                page_description=("Remove every character on this page from the cast."
                                  if is_session_src
                                  else "Toggle selection for all profiles on this page."),
                all_description=("Remove every other member's character from the cast."
                                 if is_session_src
                                 else "Toggle selection for all profiles in this source."))

            for item, participant in page_pairs:
                val = self._option_value(item)
                name = item.get('profile_name') if isinstance(item, dict) else item
                # `Name [PID]`. Two members can seat characters sharing a name, and
                # the same name can mean different profiles across sources, so the
                # PID is what tells the rows apart -- and it is the identity the
                # cast is now keyed on, so what is shown is what is compared.
                pid = (participant or {}).get('pid')
                lbl = f"{name} [{pid}]" if pid else name

                existing = self._seated(participant)
                is_sel = self._is_seated_as(participant)

                # Seated the other way round: shown, not hidden, so the clash is
                # visible where it is made rather than only after it is refused.
                desc = None
                if self.view_source == 'session':
                    # Whose character this is. get_user misses for anyone the
                    # gateway has not cached, so the id is the fallback -- it is
                    # still enough to tell two same-named characters apart.
                    owner = self.cog.bot.get_user(int(item.get('owner_id', 0)))
                    who = owner.display_name if owner else f"user {item.get('owner_id')}"
                    method_lbl = ("child bot" if item.get('method') == 'child_bot'
                                  else "webhook")
                    desc = f"{who} — speaks as a {method_lbl}. Deselect to remove."
                elif existing is not None and not is_sel:
                    desc = ("Already seated as a child bot." if existing.get('method') == 'child_bot'
                            else "Already seated as a webhook.")

                options.append(discord.SelectOption(label=lbl[:100], value=val[:100],
                                                    description=desc, default=is_sel))
        else:
            options.append(discord.SelectOption(
                label=("No other members have characters here"
                       if self.view_source == 'session' else "No profiles found"),
                value="none"))

        placeholder = ("Deselect to remove another member's character..."
                       if self.view_source == 'session'
                       else f"Select {self.view_source.replace('_', ' ')} profiles...")
        async def cast_cb(i: discord.Interaction):
            if "none" in i.data['values']: await i.response.defer(); return
            # Built during the render this click came from, and another admin may
            # have seated something since. The index is only ever valid for one
            # synchronous stretch.
            self._seated_cache = None
            raw_vals = i.data['values']
            curr_vals = set(raw_vals)

            _value_of = self._option_value

            def _all_seated(scope_items):
                return all(self._is_selected(item) for item in scope_items)

            blocked = []
            if SELECT_PAGE in curr_vals:
                if _all_seated(page_items):
                    self._unseat_items(page_items)
                else:
                    blocked = self._seat_items(page_items)

            elif SELECT_ALL in curr_vals:
                if _all_seated(ordered_list):
                    self._unseat_items(ordered_list)
                else:
                    blocked = self._seat_items(ordered_list)

            else:
                self._unseat_items([item for item in page_items
                                    if _value_of(item) not in curr_vals])

                by_value = {_value_of(item): item for item in page_items}
                blocked = self._seat_items([by_value[v] for v in raw_vals if v in by_value])

            await self._cast_changed()
            await i.response.defer(); await self.update_display()
            if blocked:
                await i.followup.send(embed=text_embed(self._not_added(blocked)), ephemeral=True)
        add_select(self, options, cast_cb, placeholder=placeholder, min_values=0,
                   max_values=len(options) if page_items else 1, row=1,
                   disabled=not page_items)

        # Row 0, above the profile dropdown it filters, read top-down as the whisper
        # viewer's filter is. A select rather than the
        # button that cycled: five sources meant up to four presses to reach one,
        # with no way to see what the others were, and `session` has to be able to
        # disappear for a non-admin rather than be cycled past.
        source_opts = self._available_sources()
        src_sel = ui.Select(
            placeholder=f"Source: {self.SOURCE_LABELS[self.view_source][0]}",
            min_values=1, max_values=1, row=0,
            options=[discord.SelectOption(
                label=self.SOURCE_LABELS[src][0], value=src,
                description=self.SOURCE_LABELS[src][1],
                default=(src == self.view_source)) for src in source_opts])

        async def src_cb(i: discord.Interaction):
            chosen = i.data['values'][0]
            # Re-tested on submit, not just at render: a view outlives a role.
            if chosen not in self._available_sources():
                await i.response.defer()
                await self.update_display()
                return
            self.view_source = chosen
            self.current_page = 0
            await i.response.defer(); await self.update_display()
        src_sel.callback = src_cb
        self.add_item(src_sel)

        if num_pages > 1:
            # The names field only where a name is one entry: the viewer's own indexes and
            # the System one. In Child Bots and In This Session, two can share a name.
            typed = self.view_source in ('personal', 'borrowed', 'system')
            build_pagination_controls(
                self, self.current_page, num_pages, 2, self._turn_page,
                selected=self._selected_names if typed else None,
                on_names=self._seat_typed_names if typed else None)

        # Row 2 now holds at most three pagination controls, so there is room for
        # this beside them. Only rendered when the cast is non-empty -- the dropdown
        # sentinels can only clear the source currently in view, so with a mixed
        # cast there is otherwise no single gesture that empties it.
        #
        # Omitted rather than greyed for a member under Open casting, which is the
        # opposite of the tab bar's choice and for the opposite reason: the tab bar
        # advertises something they can ask an administrator for, whereas this is
        # the one control on the Cast tab that reaches past their own characters and
        # empties everybody's. There is nothing to learn from seeing it, and the
        # dropdown still clears what is theirs.
        if self.session.profiles and self._viewer_is_admin():
            async def clear_cast_cb(i: discord.Interaction):
                # Not drawn for a member, but this view lives ten minutes and a role
                # can go inside one -- so, like the tab bar, it is re-tested here.
                if not self._viewer_is_admin():
                    await i.response.send_message(
                        embed=text_embed("Only server administrators can clear the whole cast. You can "
                        "still unseat your own characters from the dropdown."),
                        ephemeral=True)
                    return
                removed = list(self.session.profiles)
                self.session.profiles = []
                self.cog.session_manager._save_multi_profile_sessions()

                # Child bots hold their own per-channel session state, so dropping
                # them from the list is not enough -- without this they keep the
                # channel registered and go on showing a typing indicator for a
                # session they are no longer part of.
                for p_data in removed:
                    if p_data.get('method') != 'child_bot':
                        continue
                    bot_id = p_data.get('bot_id')
                    if not bot_id:
                        continue
                    await self.cog.manager_queue.put({
                        "action": "send_to_child", "bot_id": bot_id,
                        "payload": {"action": "session_update_remove",
                                    "channel_id": self.original_interaction.channel_id}
                    })
                    await self.cog.manager_queue.put({
                        "action": "send_to_child", "bot_id": bot_id,
                        "payload": {"action": "stop_typing",
                                    "channel_id": self.original_interaction.channel_id}
                    })

                self.current_page = 0
                await i.response.defer()
                await self.update_display()
            add_button(self, f"Clear Cast ({len(self.session.profiles)})", clear_cast_cb,
                       style=discord.ButtonStyle.secondary, row=2)

        profiles = self.session.profiles
        start_p = self.current_page * 20 if len(profiles) > 20 else 0
        shown = range(start_p, min(start_p + 20, len(profiles)))
        why = silent_seats(self.cog, self._live_channel(), profiles, shown)

        def _cast_line(n, p):
            method_lbl = 'Child Bot' if p.get('method') == 'child_bot' else 'Webhook'
            pid = p.get('pid')
            pid_str = f" `[{pid}]`" if pid else ""
            mark = " ⛔" if n in why else ""
            return f"{n + 1}. `{p['profile_name']}`{pid_str} ({method_lbl}){mark}"

        cast_list = "\n".join(_cast_line(n, profiles[n]) for n in shown) or "*No participants*"
        embed.add_field(name="Current Cast", value=cast_list, inline=False)
        # Beside the cast rather than on its lines: that field is near its 1,024 characters.
        if why:
            value = _fit_list([f"`{profiles[n]['profile_name']}`: {w}" for n, w in why.items()], "\n", 1000)
            embed.add_field(name="⛔ Won't speak here", value=value, inline=False)

    def _render_config(self, embed: discord.Embed):
        """Session-wide behaviour: execution mode, master prompt, features, response limit, settle window, cast access."""
        embed.description = "Configure session-wide behavior."
        mp = self.session.config.session_prompt
        response_limit = self.session.config.max_responses
        policy = self.session.config.cast_policy

        embed.add_field(name="Execution Mode", value=f"`{self.session.config.session_mode.title()}`", inline=True)
        embed.add_field(name="Master Prompt", value=f"`{'Set' if mp else 'Not Set'}`", inline=True)
        embed.add_field(name="Cast Access", value=f"`{CAST_POLICY_LABELS.get(policy, policy)}`", inline=True)

        embed.add_field(name="Features", value=f"`{self._config_summary('features')}`", inline=True)
        embed.add_field(name="Response Limit", value=f"`{response_limit}`", inline=True)
        embed.add_field(name="Settle Window", value=f"`{self._config_summary('settle')}`", inline=True)
        
        embed.add_field(name="Master Prompt Content", value=f"```{mp[:500]}```" if mp else "`None`", inline=False)

        # Each setting opens its own screen on this message (`_render_config_screen`).
        add_select(self, [discord.SelectOption(label=label, value=key,
                                               description=self._config_summary(key)[:100])
                          for key, (label, _) in self.CONFIG_SCREENS.items()],
                   self._open_config_screen, placeholder="Change a setting…", row=0)

        # Administrators only, and rendered disabled rather than hidden for everyone
        # else so a member under Open Casting can see the terms they are editing
        # under. It is the control that grants the access: a member who could set it
        # could lock the administrators' own setting back out from under them, and
        # could keep a channel open that an admin had closed.
        viewer_is_admin = self._viewer_is_admin()
        policy_sel = ui.Select(
            placeholder=f"Cast access: {CAST_POLICY_LABELS.get(policy, policy)}"
                        + ("" if viewer_is_admin else " (administrators only)"),
            min_values=1, max_values=1, row=1, disabled=not viewer_is_admin,
            options=[discord.SelectOption(label=lbl, value=val, description=desc,
                                          emoji=emoji, default=(val == policy))
                     for val, lbl, desc, emoji in CAST_POLICIES])

        async def policy_cb(i: discord.Interaction):
            # Re-tested on submit: `disabled` is a client-side hint, and this view
            # outlives the role that rendered it.
            if not self._viewer_is_admin():
                await i.response.send_message(
                    embed=text_embed("Only a server administrator can change who may edit this session."),
                    ephemeral=True)
                return
            self.session.config.cast_policy = i.data['values'][0]
            await self._save_and_repaint(i)
        policy_sel.callback = policy_cb
        self.add_item(policy_sel)

        # Bot owner only, and hidden rather than greyed: it is not a server's setting.
        # Off drops <content_policy> from this session's replies; <hard_limits> stays.
        if int(self.original_interaction.user.id) == int(defaultConfig.DISCORD_OWNER_ID):
            policy_on = self.session.config.content_policy
            self._add_toggle(f"Content Policy: {'ON' if policy_on else 'OFF'}", policy_on,
                             lambda v: setattr(self.session.config, "content_policy", v),
                             row=2, on_off_style=True)

    def _token_advice(self):
        """What this session's settings cost (`token_advice.session_advice`), each seat
        read with its own profile's config."""
        pm = self.cog.profile_manager
        seats = []
        for seat in self.session.profiles:
            borrowed = seat["profile_name"] in pm._get_user_index(seat["owner_id"]).get("borrowed", [])
            seats.append((seat, pm._get_profile_config(seat["owner_id"], seat["profile_name"], borrowed) or {}))
        guild = getattr(self.original_interaction.channel, "guild", None)
        return session_advice(self.session, seats,
                              settle=self.cog.session_manager.settle_window(self.session),
                              compaction=resolve_compaction_settings(self.session),
                              director=director_enabled(self.session.config.proactivity),
                              custom_emojis=bool(getattr(guild, "emojis", None)))

    async def _open_token_advice(self, i: discord.Interaction):
        await i.response.defer()
        # Measured off the log, so it is loaded first, as Start / Update does.
        if not self.session.is_hydrated:
            hydrated = await self.cog.session_manager._ensure_session_hydrated(
                self.original_interaction.channel_id, self.session.config.type)
            if hydrated:
                self.session = hydrated
        self.advice_open = True
        await self.update_display()

    def _advice_where(self, target: str) -> str:
        tab, _, screen = target.partition(":")
        return f"Config → {self.CONFIG_SCREENS[screen][0]}" if screen else f"{tab.title()} tab"

    def _render_token_advice(self, embed: discord.Embed, advice):
        """Token Advice in place of the tabs: what each setting costs, what the cast's replies
        have cost, and -- for an administrator -- a way to each setting. Back returns to the tab."""
        embed.title = f"Token Advice · #{self.original_interaction.channel.name}"
        is_admin = self._viewer_is_admin()
        embed.description = ("What this session's settings cost, largest first."
                             + ("" if is_admin else " A server administrator can change them."))
        for item in advice:
            embed.add_field(name=f"{item.size} {item.heading}"[:256],
                            value=f"{item.text}\n-# {self._advice_where(item.target)}"[:1024], inline=False)
        if not advice:
            embed.add_field(name="Its settings", value="Nothing here costs more than one reply to each "
                            "message would.", inline=False)

        costs = cast_costs(self.session.unified_log or [], self.session.profiles)
        lines = []
        for name, cost in costs[:10]:
            if cost is None:
                lines.append(f"**{name}**: no replies yet")
                continue
            cached = f" ({cost['cached'] * 100 // cost['input']}% cached)" if cost["input"] else ""
            thinking = f" · ~{cost['thinking']:,} thinking" if cost["thinking"] else ""
            lines.append(f"**{name}**: ~{cost['input']:,} in{cached} · ~{cost['output']:,} out{thinking}")
        if len(costs) > 10:
            lines.append(f"…and {len(costs) - 10} more")
        if lines:
            embed.add_field(name="The cast, an average of each one's last 10 replies",
                            value="\n".join(lines)[:1024], inline=False)

        targets = list(dict.fromkeys(item.target for item in advice))
        if is_admin and targets:
            add_select(self, [discord.SelectOption(label=self._advice_where(t)[:100], value=t) for t in targets],
                       self._advice_go, placeholder="Go to a setting…", row=0)

        async def back(i: discord.Interaction):
            self.advice_open = False
            await i.response.defer()
            await self.update_display()
        add_button(self, "◀ Back", back, row=1, style=discord.ButtonStyle.secondary)

    async def _advice_go(self, i: discord.Interaction):
        # Re-tested on the press, as the tab bar is: the view outlives a role.
        if not self._viewer_is_admin():
            await i.response.send_message(embed=text_embed("Only server administrators can change that."), ephemeral=True)
            return
        tab, _, screen = i.data['values'][0].partition(":")
        self.advice_open = False
        self.current_tab, self.config_screen, self.current_page = tab, screen or None, 0
        await i.response.defer()
        await self.update_display()

    #: The Config tab's settings: key -> (label, what the screen says it does).
    CONFIG_SCREENS = {
        "execution": ("Execution Mode",
                      "The order the cast answers in each round.\n\n"
                      "**Sequential** — seat order, starting after whoever spoke last.\n"
                      "**Random** — shuffled every round.\n\n"
                      "Either way, replying to a character or mentioning it puts it first."),
        "prompt": ("Master Prompt",
                   "Standing scene direction every character in the cast reads on every "
                   "turn: the setting, the tone, what is going on. The AI Director reads "
                   "it too."),
        "features": ("Features",
                     "Who may use each of the session's controls. Tick any below, then set them.\n\n"
                     "**Disabled** — nobody, administrators included.\n"
                     "**Admins only** — server administrators. Where every control starts, "
                     "bar Read Reactions, which starts at Everyone.\n"
                     "**Everyone** — anyone who can post here.\n\n"
                     "A reaction someone may not use comes straight back off, and `/whisper` and "
                     "`/trigger` say why. A refused `!image` reaches the cast as an ordinary message. "
                     "Read Reactions takes nothing off: an emoji it does not read stays where it is.\n\n"
                     "**Read Reactions** lets characters see the emoji people leave on messages, on the "
                     "next character's turn. It never starts a turn. Admins only reads "
                     "administrators' alone; Disabled also clears the reactions already read.\n\n"
                     "**Text-to-Speech** voices each reply as an audio clip, for characters with "
                     "speech set up on their own profile; while it is off, nobody here is voiced."),
        "limit": ("Response Limit",
                  "The most characters that answer in one round, 1 to 10. Anyone past the "
                  "limit sits that round out."),
        "settle": ("Settle Window",
                   "How long a round waits before it reads the channel, so a few quick "
                   "messages are answered together rather than one at a time. The "
                   "character's placeholder is already up while it waits.\n\n"
                   "**Quiet gap** — how long the channel has to be quiet after the last "
                   "message. `0` starts the round as soon as the placeholder is up.\n"
                   "**Maximum wait** — the cap while messages keep arriving.\n"
                   "**Typing wait** — how long the first person typing can hold the "
                   "round, so a follow-up still being written makes it in. `0` switches "
                   "this off.\n\n"
                   "Messages sent while a character is replying always go into the next "
                   "round together, whatever this is set to."),
        "server": ("Server Context",
                   "Tells every character in the cast where it is: this server's name, the "
                   "channel's name and topic, and the server's custom emojis, which it can then "
                   "use in its replies.\n\n"
                   "It changes only when the server does, so providers keep caching it. "
                   "Emojis limited to certain roles are left out.\n\n"
                   "While it is on, the characters also see the custom emojis people post, "
                   "up to 4 a round, each once. Off, they read an emoji by its name alone."),
        "timestamps": ("Timestamps",
                       "Whether the cast knows when things happen: the time on every message "
                       "they read, and the current time on their own clock.\n\n"
                       "Off suits a scene set somewhere the real clock does not belong. The "
                       "characters still see who said what, and in what order.\n\n"
                       "Switching it re-sends the conversation in full on the next reply, once."),
        "animated": ("Animated Images",
                     "How the cast sees a GIF someone sends. No model watches an animation, so "
                     "the bot hands them a picture made from it.\n\n"
                     "**Up to 4 frames** — the frames that differ, side by side in one picture: "
                     "a blink shows as two, a GIF that barely moves as one.\n"
                     "**First frame only** — the opening frame alone, larger.\n\n"
                     "Either way it costs one picture. A GIF used for `!image` is always its "
                     "first frame. On a bot without its optional media library, GIFs go to "
                     "the cast as they were sent."),
        "critic": ("Anti-Repetition Critic",
                   "Spots repetition in the cast's recent replies and tells the next one to avoid "
                   "it. Off until you choose a mode.\n\n"
                   "**Lexical** — checks for repeated phrases and openings in-process, and nudges a "
                   "character whose last few replies all end on a question or open with an action: "
                   "no model call, no delay.\n"
                   "**Full** — the same, then asks a model, which also catches repeated ideas and "
                   "tone: one call before most replies, on the server's key."),
    }

    def _config_summary(self, key: str) -> str:
        """A setting's current value, in a few words, for the dropdown and the tab."""
        if key == "execution":
            return self.session.config.session_mode.title()
        if key == "prompt":
            return "Set" if self.session.config.session_prompt else "Not set"
        if key == "features":
            access = [feature_access(self.session, k) for k in SESSION_FEATURES]
            tts = "TTS on" if self.session.config.audio_mode == "on" else "TTS off"
            return " · ".join([f"{access.count(a)} {FEATURE_ACCESS_LABELS[a].lower()}"
                               for a in FEATURE_ACCESS_LABELS if a in access] + [tts])
        if key == "limit":
            return f"{self.session.config.max_responses} per round"
        if key == "server":
            return "On" if self.session.config.server_context else "Off"
        if key == "timestamps":
            return "On" if self.session.config.timestamps else "Off"
        if key == "animated":
            return ANIMATED_IMAGE_MODES[self.session.config.animated_images or "frames"]
        if key == "critic":
            return resolve_critic_settings(self.session)["mode"].title()
        quiet, burst_cap, typing_cap = self.cog.session_manager.settle_window(self.session)
        typing = f"typing {typing_cap:g}s" if typing_cap else "typing off"
        return f"{quiet:g}s quiet · {burst_cap:g}s max · {typing}"

    async def _open_config_screen(self, i: discord.Interaction):
        self.config_screen, self.current_page = i.data['values'][0], 0
        await i.response.defer()
        await self.update_display()

    def _screen_button(self, label: str, action, row: int = 0, **kwargs):
        """A button on a setting's screen: `action()` changes the session, then it saves and
        repaints this message. Re-tests the role on the press, as the tab bar does."""
        async def callback(i: discord.Interaction):
            if self._viewer_is_admin():
                action()
                self.cog.session_manager._save_multi_profile_sessions()
            await i.response.defer()
            await self.update_display()
        add_button(self, label, callback, row=row, **kwargs)

    def _render_config_screen(self, embed: discord.Embed):
        """One Config setting on its own: what it does, where it stands, and its controls.

        Rendered onto the editor's own message, with Back to the tab, the way a profile's
        settings open from its dashboard. Every control and modal here repaints this
        message; nothing sends another one below it.
        """
        key = self.config_screen
        label, about = self.CONFIG_SCREENS[key]
        embed.title = label
        embed.description = about
        session = self.session

        if key == "execution":
            mode = session.config.session_mode
            for value in ("sequential", "random"):
                self._screen_button(
                    value.title(), lambda v=value: setattr(session.config, "session_mode", v),
                    style=discord.ButtonStyle.primary if value == mode else discord.ButtonStyle.secondary,
                    disabled=value == mode)
        elif key == "prompt":
            mp = session.config.session_prompt
            embed.add_field(name="Current", value=f"```{mp[:1000]}```" if mp else "`Not set`",
                            inline=False)
            self._add_modal_button("Edit", SessionPromptModal)
            self._screen_button("Clear", lambda: setattr(session.config, "session_prompt", None),
                                style=discord.ButtonStyle.danger, disabled=not mp)
        elif key == "features":
            self._render_features_screen(embed)
        elif key == "limit":
            embed.add_field(name="Current", value=f"`{session.config.max_responses}` per round",
                            inline=False)
            self._add_modal_button("Edit", ResponseLimitModal)
        elif key == "server":
            on = bool(session.config.server_context)
            self._screen_button(
                f"Server Context: {'On' if on else 'Off'}",
                lambda: setattr(session.config, "server_context", not on),
                style=discord.ButtonStyle.success if on else discord.ButtonStyle.secondary)
        elif key == "timestamps":
            on = bool(session.config.timestamps)
            self._screen_button(
                f"Timestamps: {'On' if on else 'Off'}",
                lambda: setattr(session.config, "timestamps", not on),
                style=discord.ButtonStyle.success if on else discord.ButtonStyle.secondary)
        elif key == "animated":
            # Sparse: the default is stored as nothing, so "unset" survives a new default.
            mode = session.config.animated_images or "frames"
            for value, name in ANIMATED_IMAGE_MODES.items():
                self._screen_button(
                    name, lambda v=value: setattr(session.config, "animated_images",
                                                  None if v == "frames" else v),
                    style=discord.ButtonStyle.primary if value == mode else discord.ButtonStyle.secondary,
                    disabled=value == mode)
        elif key == "settle":
            stored = session.config.settle or {}
            values = self.cog.session_manager.settle_window(session)
            for (field, name), value in zip((("quiet", "Quiet gap"), ("max", "Maximum wait"),
                                             ("typing", "Typing wait")), values):
                shown = "Off" if field == "typing" and not value else f"{value:g} s"
                embed.add_field(name=name, value=f"`{shown}`" + ("" if field in stored else " (default)"),
                                inline=True)
            self._add_modal_button("Edit Values…", SettleWindowModal)
            self._screen_button("Reset to Defaults", lambda: setattr(session.config, "settle", {}),
                                disabled=not stored)
        elif key == "critic":
            self._render_critic_screen(embed)

        async def back(i: discord.Interaction):
            self.config_screen = None
            await i.response.defer()
            await self.update_display()
        add_button(self, "◀ Back", back, row=0, style=discord.ButtonStyle.secondary)

    def _render_features_screen(self, embed: discord.Embed):
        """Every feature and who may use it. The multi-select ticks any number, the buttons
        beside Back set them all at once, and Text-to-Speech -- on or off for the channel,
        not a control anyone uses -- is its own button. Sparse: each feature's own default
        (`FEATURE_DEFAULT_ACCESS`) is stored as nothing, so "unset" survives a new default."""
        session = self.session
        keys = list(SESSION_FEATURES)
        picks = self.feature_picks & set(keys)

        def state(key: str) -> str:
            return FEATURE_ACCESS_LABELS[feature_access(session, key)]

        tts_on = session.config.audio_mode == "on"
        embed.add_field(name="Now", inline=False, value="\n".join(
            [f"{emoji} **{label}**: {state(key)}" for key, (label, emoji, _) in SESSION_FEATURES.items()]
            + [f"🔊 **Text-to-Speech**: {'On' if tts_on else 'Off'}"]))

        def apply(value):
            features = session.config.features
            reading = feature_access(session, "read_reactions")
            for key in picks:
                if value == FEATURE_DEFAULT_ACCESS.get(key, "admins"):
                    features.pop(key, None)
                else:
                    features[key] = value
            # A reaction held under the old setting never commits under one that would not
            # have caught it.
            if feature_access(session, "read_reactions") != reading:
                session.runtime.pending_reactions = {}
        # One shared setting is shown as current; a mixed selection has none.
        shared = {feature_access(session, key) for key in picks}
        current = next(iter(shared)) if len(shared) == 1 else None
        for value, label in FEATURE_ACCESS_LABELS.items():
            self._screen_button(
                label, lambda v=value: apply(v), disabled=not picks or value == current,
                style=discord.ButtonStyle.primary if value == current else discord.ButtonStyle.secondary)

        async def picks_cb(i: discord.Interaction):
            self.feature_picks = resolve_bulk_select(i.data['values'], keys, keys, picks)
            await i.response.defer()
            await self.update_display()
        # Eight fit one page, so only the Select All half of the shared sentinels.
        select_all = bulk_select_options(keys, keys, picks.__contains__,
                                         all_description="Tick every feature, or untick them all.")[1]
        options = [select_all] + [
            discord.SelectOption(label=label, value=key, emoji=emoji, default=key in picks,
                                 description=f"{state(key)} · {about}"[:100])
            for key, (label, emoji, about) in SESSION_FEATURES.items()]
        add_select(self, options, picks_cb, row=1, min_values=0, max_values=len(options),
                   placeholder=f"{len(picks)} ticked" if picks else "Tick features to set…")

        self._screen_button(
            f"Text-to-Speech: {'On' if tts_on else 'Off'}",
            lambda: setattr(session.config, "audio_mode", "off" if tts_on else "on"), row=2, emoji="🔊",
            style=discord.ButtonStyle.success if tts_on else discord.ButtonStyle.secondary)

    def _render_critic_screen(self, embed: discord.Embed):
        """The session's critic: its mode beside Back, how it reads, the seats it screens, and
        Full's prompt and models -- greyed outside Full, with the reason, rather than hidden."""
        session = self.session
        critic = resolve_critic_settings(session)
        full = critic["mode"] == "full"

        def store() -> dict:
            return session.config.critic

        def identity(seat) -> str:
            return self.cog.session_manager.participant_identity(seat)[1]

        cast = session.profiles
        left_out = [p["profile_name"] for p in cast if identity(p) in critic["skip"]]
        embed.add_field(name="Mode", value=f"**`{critic['mode'].upper()}`**" if critic["enabled"] else "`OFF`")
        embed.add_field(name="Scope", value="`Session` · the whole cast's replies" if critic["scope"] == "session"
                        else "`Self` · each its own replies")
        embed.add_field(name="Strictness", value=f"`{critic['strictness'].title()}` · repeats of "
                        f"{CRITIC_STRICTNESS_MIN_GRAM[critic['strictness']]}+ words")
        embed.add_field(name="Lookback", value=f"`{critic['lookback']}` replies")
        embed.add_field(name="Persistence", value=f"`{critic['persistence']}` more rounds")
        embed.add_field(name="Screens", value=(f"All but {', '.join(left_out)}" if left_out else "Everyone")[:1024])
        embed.add_field(name="Full mode", value="\n".join([
            f"Instructions: {'custom' if store().get('instructions') else 'default'}.",
            *chain_lines("Models", *self.cog.api_service.model_chain(
                session.config.critic or {}, "critic_model", session.config.owner_id,
                guild_id=self.original_interaction.guild_id)),
            *([] if full else ["-# Used in Full only."])]), inline=False)

        for mode in CRITIC_MODES:
            self._screen_button(mode.title(), lambda m=mode: store().__setitem__("mode", m),
                                style=discord.ButtonStyle.primary if mode == critic["mode"]
                                else discord.ButtonStyle.secondary, disabled=mode == critic["mode"])
        scope = "self" if critic["scope"] == "session" else "session"
        self._screen_button(f"Scope: {critic['scope'].title()}", lambda: store().__setitem__("scope", scope), row=1)
        levels = CRITIC_STRICTNESS_LEVELS
        stricter = levels[(levels.index(critic["strictness"]) + 1) % len(levels)]
        self._screen_button(f"Strictness: {critic['strictness'].title()}",
                            lambda: store().__setitem__("strictness", stricter), row=1)
        self._add_modal_button("Lookback & Persistence\u2026", CriticSettingsModal, row=1,
                               style=discord.ButtonStyle.secondary)

        # Paged as Reactivity is: 20 a page, after Select Page and Select All.
        pids = [identity(p) for p in cast]
        num_pages = max(1, (len(cast) - 1) // 20 + 1)
        self.current_page = max(0, min(self.current_page, num_pages - 1))
        page = cast[self.current_page * 20:self.current_page * 20 + 20]
        screened = set(pids) - critic["skip"]
        if page:
            async def seats_cb(i: discord.Interaction):
                if not self._viewer_is_admin():
                    await i.response.send_message(
                        embed=text_embed("Only a server administrator can change this session's critic."),
                        ephemeral=True)
                    return
                kept = resolve_bulk_select(i.data["values"], [identity(p) for p in page], pids, screened)
                # Unseated profiles keep their place on the list: seated again, still left out.
                skip = sorted((set(pids) - kept) | (critic["skip"] - set(pids)))
                if skip:
                    store()["skip"] = skip
                else:
                    store().pop("skip", None)
                await self._save_and_repaint(i)
            options = bulk_select_options(page, cast, lambda p: identity(p) in screened,
                                          page_description="Screen, or leave out, everyone on this page.",
                                          all_description="Screen, or leave out, the whole cast.")
            options += [discord.SelectOption(label=p["profile_name"][:100], value=identity(p),
                                             default=identity(p) in screened) for p in page]
            add_select(self, options, seats_cb, row=2, min_values=0, max_values=len(options),
                       placeholder="Untick a character to leave it out")

        self._add_modal_button("Critic Instructions\u2026", CriticInstructionsModal, row=3,
                               style=discord.ButtonStyle.secondary, disabled=not full)

        async def open_models(i: discord.Interaction):
            # Imported here: gui_slot_models adopts ModelPickerMixin from gui_profiles, which imports this module.
            from .gui_slot_models import CriticModelView
            view = CriticModelView(self.cog, self)
            await i.response.edit_message(view=view.framed(view.embed()))
        add_button(self, "Critic Model\u2026", open_models, row=3, disabled=not full)

        if num_pages > 1:
            build_pagination_controls(self, self.current_page, num_pages, 3, self._turn_page)

    def _render_reactivity(self, embed: discord.Embed):
        """Per-participant response chance and wakewords."""
        names_on = self.session.config.name_wakewords
        embed.description = (
            "How likely each character is to answer a message, and which words call it. A reply to a "
            "character is its turn alone, whatever its chance.\n"
            + ("-# A character's **name** is a wakeword too: whoever says it, that character answers next."
               if names_on else "-# Names are **not** wakewords: only the words set below call a character."))
        profiles = self.session.profiles
        total_items = len(profiles)
        num_pages = max(1, (total_items - 1) // 20 + 1)
        
        if self.current_page >= num_pages:
            self.current_page = max(0, num_pages - 1)
            
        start = self.current_page * 20
        page_profiles = profiles[start : start + 20]
        
        # `owner:name` is the option value; `(owner_id, profile_name)` is what the
        # selection is held as. Mapped rather than parsed back, so a name is never
        # split on a colon it happens to contain.
        def _value_of(p):
            return f"{p['owner_id']}:{p['profile_name']}"

        by_value = {_value_of(p): (p['owner_id'], p['profile_name']) for p in profiles}
        page_values = [_value_of(p) for p in page_profiles]

        options = []
        if page_profiles:
            options = bulk_select_options(
                page_profiles, profiles,
                lambda p: (p['owner_id'], p['profile_name']) in self.selected_reactivity_profiles,
                all_description="Toggle selection for all profiles.")

            for p in page_profiles:
                p_key = (p['owner_id'], p['profile_name'])
                is_checked = p_key in self.selected_reactivity_profiles
                options.append(discord.SelectOption(
                    label=f"{p['profile_name']} (Chance: {p.get('chance', 100)}%)",
                    value=_value_of(p),
                    default=is_checked
                ))
        else:
            options.append(discord.SelectOption(label="No profiles found", value="none"))

        async def react_select_cb(i: discord.Interaction):
            if "none" in i.data['values']: await i.response.defer(); return
            chosen = resolve_bulk_select(
                i.data['values'], page_values, list(by_value),
                {v for v, k in by_value.items()
                 if k in self.selected_reactivity_profiles})
            self.selected_reactivity_profiles = {by_value[v] for v in chosen
                                                 if v in by_value}

            await i.response.defer()
            await self.update_display()
        add_select(self, options, react_select_cb,
                   placeholder="Select participant(s) to edit...", min_values=0,
                   max_values=len(options) if page_profiles else 1, row=0,
                   disabled=not page_profiles)

        react_lines = []
        for idx, p in enumerate(page_profiles, start=start + 1):
            p_key = (p['owner_id'], p['profile_name'])
            marker = "✅ " if p_key in self.selected_reactivity_profiles else ""
            react_lines.append(f"{idx}. {marker}**{p['profile_name']}**: {p.get('chance', 100)}% (Wakewords: {', '.join(p.get('wakewords', [])) or 'None'})")
        react_list = "\n".join(react_lines)
        embed.add_field(name="Reactivity Stats", value=react_list or "*No participants*", inline=False)

        if num_pages > 1:
            build_pagination_controls(self, self.current_page, num_pages, 1, self._turn_page)

        selected_count = len(self.selected_reactivity_profiles)
        btn_label = "Bulk Edit" if selected_count > 1 else "Edit"
        btn_style = discord.ButtonStyle.primary if selected_count > 0 else discord.ButtonStyle.secondary
        btn_disabled = (selected_count == 0)
        
        async def edit_callback(i: discord.Interaction):
            targets = []
            for p in profiles:
                p_key = (p['owner_id'], p['profile_name'])
                if p_key in self.selected_reactivity_profiles:
                    targets.append(p)
            
            if not targets:
                await i.response.send_message(embed=text_embed("❌ No profiles selected."), ephemeral=True)
                return
                
            modal = ReactivitySettingsModal(self, targets)
            await i.response.send_modal(modal)
        add_button(self, btn_label, edit_callback, style=btn_style, row=2,
                   disabled=btn_disabled)

        async def names_callback(i: discord.Interaction):
            if self._viewer_is_admin():
                self.session.config.name_wakewords = not names_on
                self.cog.session_manager._save_multi_profile_sessions()
            await i.response.defer()
            await self.update_display()
        add_button(self, f"Names as Wakewords: {'On' if names_on else 'Off'}", names_callback,
                   style=discord.ButtonStyle.success if names_on else discord.ButtonStyle.secondary,
                   row=2)

    def _render_proactivity(self, embed: discord.Embed):
        """Characters speaking unprompted: the quiet-channel round, the Director's note for it,
        and follow-ups. One field and one button row each, its switch first."""
        pro = self.session.config.proactivity
        enabled, dir_on, follow_ups_on = pro.get("enabled", False), director_enabled(pro), bool(pro.get("follow_ups"))
        channel_id = self.original_interaction.channel_id

        def on(flag):
            return "**`ON`**" if flag else "`OFF`"

        embed.description = "Characters speak up on their own when the channel goes quiet."
        embed.add_field(name="Proactivity", value=(
            f"{on(enabled)} · `{pro.get('chance', 10)}%` chance after every "
            f"`{quiet_label(pro.get('cooldown', 300))}` of quiet.\n-# Any message starts the wait over."),
            inline=False)
        embed.add_field(name="AI Director", value="\n".join([
            f"{on(dir_on)} · Gives each proactive round a scene event to react to. "
            f"Instructions: {'custom' if pro.get('director_instructions') else 'default'}.",
            *chain_lines("Models", *self.cog.api_service.model_chain(
                director_model_config(pro), "director_model", self.session.config.owner_id,
                guild_id=self.original_interaction.guild_id)),
            *([] if enabled else ["-# Idle while Proactivity is off."])]), inline=False)
        embed.add_field(name="Follow-ups", value=(
            f"{on(follow_ups_on)} · A character may come back to someone later: when they next speak, "
            "or after a minute's quiet. Works without Proactivity.\n"
            "-# About 160 tokens of rules on every reply, in the cached part of the prompt."), inline=False)

        def set_proactivity(flag: bool):
            self.session.config.proactivity["enabled"] = flag
            self.cog.session_manager.arm_proactivity(channel_id, self.session)
        self._add_toggle(f"Proactivity: {'ON' if enabled else 'OFF'}", enabled, set_proactivity, row=0, on_off_style=True)
        self._add_modal_button("Chance & Cooldown\u2026", ProactivitySettingsModal, row=0,
                               style=discord.ButtonStyle.secondary)

        def set_director(flag: bool):
            self.session.config.proactivity["director_enabled"] = flag
        self._add_toggle(f"Director: {'ON' if dir_on else 'OFF'}", dir_on, set_director, row=1, on_off_style=True)
        self._add_modal_button("Director Instructions\u2026", DirectorInstructionsModal, row=1,
                               style=discord.ButtonStyle.secondary)

        async def open_director_models(i: discord.Interaction):
            # Imported here: gui_slot_models adopts ModelPickerMixin from gui_profiles, which imports this module.
            from .gui_slot_models import DirectorModelView
            view = DirectorModelView(self.cog, self)
            await i.response.edit_message(view=view.framed(view.embed()))
        add_button(self, "Director Model\u2026", open_director_models, row=1)

        def set_follow_ups(flag: bool):
            self.session.config.proactivity["follow_ups"] = flag
            # A follow-up already waiting keeps the clock with Proactivity off.
            self.cog.session_manager.arm_proactivity(channel_id, self.session)
        self._add_toggle(f"Follow-ups: {'ON' if follow_ups_on else 'OFF'}", follow_ups_on, set_follow_ups,
                         row=2, on_off_style=True)

    def _render_compaction(self, embed: discord.Embed):
        """The rolling synopsis: how a long scene is folded down."""
        cfg = resolve_compaction_settings(self.session)
        enabled = cfg["enabled"]
        embed.description = (
            "Summarises the oldest turns of a long scene, so the cast keeps track of it "
            "after it leaves Short-Term Memory.\n"
            "-# Folded turns are hidden from prompts, not deleted; turning this off brings "
            "them back. Whispers are never summarised."
        )
        embed.add_field(name="Status", value="**`ON`**" if enabled else "`OFF`", inline=True)
        embed.add_field(name="Trigger", value=f"Every `{cfg['threshold']}` turns, or `{cfg['idle_threshold']}` "
                                              "once the channel goes quiet", inline=True)
        embed.add_field(name="Fold Size", value=f"`{cfg['chunk']}` turns", inline=True)
        embed.add_field(name="Length", value=f"About `{cfg['max_words']}` words", inline=True)
        embed.add_field(name="Models", value="\n".join(chain_lines("Summariser", *self.cog.api_service.model_chain(
            compaction_model_config(self.session), "compaction_model", self.session.config.owner_id,
            guild_id=self.original_interaction.guild_id))), inline=False)

        log = self.session.unified_log or []
        visible = sum(
            1 for t in log
            if not t.get("type") and not t.get("compacted") and not t.get("is_hidden")
        )
        folded = sum(1 for t in log if t.get("compacted"))
        synopses = sum(1 for t in log if t.get("type") == "synopsis")
        embed.add_field(
            name="This Session",
            value=(
                f"`{visible}` live turn(s) \u2022 `{folded}` folded \u2022 "
                f"`{synopses}` synopsis block(s)"
            ),
            inline=False,
        )
        if synopses:
            latest = self._latest_synopsis()
            if latest:
                # A field holds 1024 characters and a synopsis runs to 800 words, so this is a
                # preview, cut where a reader can see it is. Read Synopsis shows all of it.
                preview = latest if len(latest) <= 900 else latest[:900].rsplit(" ", 1)[0] + " \u2026"
                embed.add_field(name="Latest Synopsis", value=f"```{preview}```", inline=False)

        self._add_toggle(
            "Toggle Compaction", enabled,
            lambda on: self.session.config.compaction.__setitem__("enabled", on),
            on_off_style=True)
        self._add_modal_button("Edit Settings", CompactionSettingsModal)

        async def open_summariser_models(i: discord.Interaction):
            from .gui_slot_models import CompactionModelView
            view = CompactionModelView(self.cog, self)
            await i.response.edit_message(view=view.framed(view.embed()))
        add_button(self, "Summariser Model\u2026", open_summariser_models)

        # One-off actions, a row below the standing switch: the same as /compact.
        self._add_modal_button("Compact Now", CompactNowModal, row=1, style=discord.ButtonStyle.secondary)

        async def uncompact(i: discord.Interaction):
            await self._run_manual_compaction(i, undo=True)
        add_button(self, "Uncompact", uncompact, row=1, disabled=not (folded or synopses))

        async def read_synopsis(i: discord.Interaction):
            # Read at the press: a round may have folded a newer one since the tab was drawn.
            embeds = [discord.Embed(description=chunk, color=discord.Color.blurple())
                      for chunk in _yield_message_chunks(self._latest_synopsis() or "(none)", 4096)]
            embeds[0].title = "Latest Synopsis"
            await i.response.send_message(embed=embeds[0], ephemeral=True)
            for embed in embeds[1:]:
                await i.followup.send(embed=embed, ephemeral=True)
        add_button(self, "\U0001F4DC Read Synopsis", read_synopsis, row=1,
                   style=discord.ButtonStyle.secondary, disabled=not synopses)

    def _latest_synopsis(self) -> str:
        return next((t.get("content", "") for t in reversed(self.session.unified_log or [])
                     if t.get("type") == "synopsis"), "")

    async def _run_manual_compaction(self, i: discord.Interaction, **kwargs):
        # Re-tested where it is acted on, as the tab bar is: this spends summariser calls,
        # and the view outlives a role.
        if not self._viewer_is_admin():
            await i.response.send_message(embed=text_embed("Only server administrators can compact a session."), ephemeral=True)
            return
        undo = kwargs.get("undo")
        await send_status(i, "Unfolding the synopsis..." if undo else "Folding the conversation into its synopsis...")
        try:
            message = await self.cog.generation_service.manual_compaction(
                self.original_interaction.channel_id, **kwargs,
                progress=lambda text: update_status(i, text))
        except Exception as e:
            # Settled whatever happened, as /compact is: Discord's bare "thinking..." used to
            # sit here with no word of progress, and for good if the run raised.
            print(f"Compaction tab failed in channel {self.original_interaction.channel_id}: "
                  f"{type(e).__name__}: {e}")
            message = "❌ Compaction failed partway. Anything already folded is kept."
        await settle_status(i, message)
        await self.update_display()


    def _add_commit_button(self):
        """The Start / Update Session button, on every tab.

        Seating and starting are two different acts. The cast dropdown applies and
        saves the moment a name is chosen -- it has to, because reactivity, wakewords
        and per-participant chance all read `session['profiles']` and would otherwise
        have nobody to edit -- but a seated cast is a draft. Nothing in the channel
        runs until this is pressed; `SessionManager.is_started` is the gate every
        trigger path asks.

        What it does that nothing else does:

        * Marks the session started, which is the whole point -- once whoever starts the
          server's first session has confirmed its members were told (`refuse_uninformed`).
        * Settles any seated profile's stale content rating.
        * Persists the blueprint. A session woken as a shell by `_ensure_session_shell`
          is in memory only until something saves it, and an unstarted empty shell is
          deliberately never written at all.
        * Hydrates a dehydrated session, so the transcript is loaded before the first
          message rather than during it.
        * Tells **every** child bot in the cast that it is in this channel. The cast
          dropdown only announces on a live session, so a bot that arrived with a
          restored blueprint, or through `/session swap`, was never told.

        An empty cast is allowed. A started session with nobody in it is a valid
        state -- the channel keeps its transcript and its settings, and simply has no
        one to answer.
        """
        started = self.cog.session_manager.is_started(self.session)
        async def commit(i: discord.Interaction):
            # Starting, not updating: a session already live has been asked about.
            was_started = self.cog.session_manager.is_started(self.session)
            if not was_started and await refuse_uninformed(self.cog, i, commit):
                return
            # Already answered when it is the informed prompt's press carrying on.
            if not i.response.is_done():
                await i.response.defer()

            self.session.config.started = True
            self.cog.session_manager._save_multi_profile_sessions()

            # A profile edited since it was judged -- an import, a restore, a bulk apply --
            # is settled before it runs here. Here rather than in the per-turn gate: it
            # hashes the whole persona. Fire-and-forget, since a stale verdict only errs
            # towards the previous, stricter answer while the recheck lands.
            for owner_id, name in {(p["owner_id"], p["profile_name"])
                                   for p in self.session.profiles}:
                asyncio.create_task(self.cog.content_rating.resolve_stale_rating(owner_id, name))

            if not self.session.is_hydrated:
                hydrated = await self.cog.session_manager._ensure_session_hydrated(
                    self.original_interaction.channel_id, self.session.config.type)
                if hydrated:
                    hydrated.config.started = True
                    self.session = hydrated

            channel_id = self.original_interaction.channel_id
            self.cog.session_manager.arm_proactivity(channel_id, self.session)
            for p in self.session.profiles:
                if p.get("method") != "child_bot" or not p.get("bot_id"):
                    continue
                await self.cog.manager_queue.put({
                    "action": "send_to_child", "bot_id": p["bot_id"],
                    "payload": {"action": "session_update_add", "channel_id": channel_id}})

            await self.update_display()

            count = len(self.session.profiles)
            if not count:
                note = "Session is live, but the cast is empty — nobody will answer."
            else:
                note = f"Session is live with {count} participant(s)."
            # The moment an admin is here and able to fix it; nothing else tells them.
            from .gui_start import _child_bot_gaps, _missing_permissions, _permission_warning
            mine = _missing_permissions(i)
            children = _child_bot_gaps(self.cog, i.guild, channel_id, self.session.profiles)
            if mine or children:
                note += "\n\n" + _permission_warning(mine, children)
            await i.followup.send(embed=text_embed(("▶️ " if not was_started else "🔄 ") + note), ephemeral=True)
        add_button(self, "▶️ Update Session" if started else "▶️ Start Session", commit,
                   style=discord.ButtonStyle.success, row=3)


#: The audit's projection prices the next reply at the average of the profile's own last
#: few in the session, and falls back to this when it has too few to average.
ASSUMED_OUTPUT_TOKENS = 300
OUTPUT_SAMPLE_SIZE = 20
OUTPUT_SAMPLE_MIN = 3


def _bare_model(name) -> str:
    """A model id as a turn's `meta["model"]` records it: no routing prefix."""
    text = str(name or "")
    for prefix in ("models/", "OPENROUTER/", "GOOGLE/", "OLLAMA/"):
        text = text.removeprefix(prefix)
    return text


def recent_output_tokens(log: List[Dict[str, Any]], speaker_pid, model) -> Tuple[Optional[int], int, bool]:
    """(average billed output, replies averaged, whether all were on `model`) for one speaker.

    The last OUTPUT_SAMPLE_SIZE replies on `model` when there are at least
    OUTPUT_SAMPLE_MIN of them, else the last that many on any model -- verbosity and
    thinking both change with the model, so its own replies are the better guide. None
    when there are too few either way. A mean rather than a median: this prices a
    turn, and a profile that is usually brief but sometimes long costs its mean.
    Replies that recorded no output (failures, turns from before token counts) are
    skipped. Walks back by index: the log is the session's whole history.
    """
    bare = _bare_model(model)
    same: List[int] = []
    any_model: List[int] = []
    for idx in range(len(log) - 1, -1, -1):
        turn = log[idx]
        if turn.get("is_user") or turn.get("speaker_pid") != speaker_pid:
            continue
        meta = turn.get("meta")
        if not isinstance(meta, dict):
            continue
        out = billable_output_tokens(meta)
        if out <= 0:
            continue
        if len(any_model) < OUTPUT_SAMPLE_SIZE:
            any_model.append(out)
        if _bare_model(meta.get("model")) == bare:
            same.append(out)
            if len(same) == OUTPUT_SAMPLE_SIZE:
                break
    for sample, on_model in ((same, True), (any_model, False)):
        if len(sample) >= OUTPUT_SAMPLE_MIN:
            return round(sum(sample) / len(sample)), len(sample), on_model
    return None, 0, False


def turn_timestamp(turn: dict) -> str:
    """When a turn happened, as a Discord timestamp shown in the viewer's own timezone.

    `turn_posted_at` is the shared answer, so the viewer, the log's order and a
    regeneration cannot disagree about when a turn happened. A regenerated turn keeps
    that moment and records the rewrite as `edited_at`, which is shown beside it: the
    two are different facts and the reply is still where it was in the channel.
    """
    when = turn_posted_at(turn)
    if not when:
        return "`not recorded`"
    shown = f"<t:{int(when.timestamp())}:f>"
    try:
        edited = datetime.datetime.fromisoformat(str(turn["edited_at"]))
        shown += f" (regenerated <t:{int(edited.timestamp())}:R>)"
    except (KeyError, TypeError, ValueError):
        pass
    return shown


#: How the critic reached its verdict, for the inspector's second line. "cache" is a
#: constraint carried over by `critic_persistence` from an earlier round, which is
#: worth showing plainly: it is the one source that costs nothing *and* did not
#: re-examine this turn's history.
_CRITIC_SOURCE_LABELS = {
    "lexical": "Local lexical scan (no API call)",
    "model": "Critic model pass",
    "cache": "Carried over from an earlier round",
}


#: What the variety nudge saw, for the inspector (VARIETY_HINTS keys).
_VARIETY_HINT_LABELS = {"question": "recent replies all ended on a question",
                        "opening": "recent replies all opened with an action"}


def critic_field(meta: dict) -> Optional[str]:
    """The critic's verdict for one turn, or None if it was not running.

    Absent key means the profile had the critic off for that turn, or the turn
    predates the audit record -- both render as nothing rather than as an empty
    verdict, which is the same contract `neuro_state` has.
    """
    critic = meta.get("critic")
    if not isinstance(critic, dict):
        return None

    mode = critic.get("mode", "unknown")
    scope = critic.get("scope", "self")
    strictness = critic.get("strictness", "normal")
    lookback = critic.get("lookback", 0)
    source = critic.get("source")
    text = (critic.get("text") or "").strip()

    lines = [
        f"├── Configuration: `{mode}` / scope `{scope}` / `{strictness}` "
        f"over `{lookback}` turns",
        f"├── Verdict: `{_CRITIC_SOURCE_LABELS.get(source, 'Pass -- no repetition found')}`",
    ]
    if critic.get("hint") in _VARIETY_HINT_LABELS:
        lines.append(f"├── Variety hint: `{_VARIETY_HINT_LABELS[critic['hint']]}`")
    if text:
        # The constraint is already capped at CRITIC_AUDIT_TEXT_MAX on write. The
        # trim here is for the field as a whole: the two lines above eat into the
        # same 1024 characters Discord allows.
        head = "\n".join(lines) + "\n└── Constraint injected:\n"
        room = 1024 - len(head) - 10
        body = text if len(text) <= room else text[:max(0, room - 3)] + "..."
        return f"{head}```\n{body}\n```"
    return "\n".join(lines[:-1] + [lines[-1].replace("├──", "└──")])


def grounding_urls(meta: dict) -> List[str]:
    """A turn's web sources, each once, in the order the model cited them."""
    return list(dict.fromkeys(u for u in meta.get("grounding_sources") or [] if u))


def add_generation_fields(embed: discord.Embed, cog, turn: dict) -> None:
    """What one generated turn cost and what went into it.

    The Turn Inspector in `/session audit` and the View Generation Trace context menu
    both render a turn here. They used to render the same `meta` separately and had
    drifted: the trace showed no tokens, cost, tier or critic, and the audit showed no
    fallback, memory event or neuro state. A new `meta` key gets shown once, here.
    """
    meta = turn.get("meta") or {}
    model = f"`{meta.get('model', 'Unknown')}`"
    if meta.get("fallback"):
        model += " *(fallback)*"
    i_tok = meta.get("input_tokens", 0)
    cached = meta.get("cached_tokens") or 0
    i_split = f" (Cached: `{cached:,}`)" if cached else ""
    o_tok = billable_output_tokens(meta)
    # Thinking as the provider counted it where it did (Google), else the
    # estimate from the visible summary. Either way, part of the output.
    think = meta.get("thinking_tokens") or 0
    r_split = (f"Thinking: `{think:,}`" if think
               else f"Reasoning: `{meta.get('reasoning_tokens', 0):,}`")
    cost, billed = cog.api_service.turn_cost(meta)
    # The served tier, not the requested one: OpenRouter routes a model
    # with no endpoint at the asked-for tier normally, so the request is
    # not evidence of what ran.
    tier = meta.get("service_tier")
    tier_line = f"├── Service Tier: `{tier}`\n" if tier else ""
    # Likewise the host that served it, which a pin only prefers.
    served_by = meta.get("served_by")
    if served_by:
        tier_line += f"├── Served By: `{served_by}`\n"
    cost_line = (f"Turn Cost: `~${cost:.6f} USD` (estimated)" if not billed
                 else f"Turn Cost: `${cost:.6f} USD` (billed)")

    embed.add_field(name="Turn Telemetry", value=f"├── Profile: `{turn.get('profile_name')}`\n├── Mimic ID: `{turn.get('speaker_pid')}`\n├── Timestamp: {turn_timestamp(turn)}\n├── Model Used: {model}\n{tier_line}├── Duration: `{meta.get('duration', 0.0)}s`\n├── Input Tokens: `{i_tok:,}`{i_split}\n├── Output Tokens: `{o_tok:,}` ({r_split})\n└── {cost_line}", inline=False)

    recalled = len(meta.get("ltms_recalled") or [])
    # A count since one capture can store several; True on turns from before that.
    made = int(meta.get("ltm_created") or 0)
    created = f" · `{made} new memor{'y' if made == 1 else 'ies'} saved`" if made else ""
    trained = meta.get("training_recalled", 0)
    grounded = len(grounding_urls(meta))
    embed.add_field(name="Context Injections", value=f"├── LTM Archive: `{recalled} memories`{created}\n├── Training Examples: `{trained} injected`\n└── Web Grounding: `{grounded} sources`", inline=False)

    # Only on a turn that ran into it. A reply whose model read the attachment itself has
    # nothing to say here, and the field would otherwise read as a fault on every turn.
    dropped = meta.get("media_dropped")
    if dropped:
        describer = meta.get("media_described_by")
        # Always On described them before anything was sent; otherwise a model refused them.
        lines = [f"├── {str(dropped).capitalize()} " + (
            "described before sending (Always On)" if meta.get("media_up_front")
            else "not readable by this model")]
        if describer:
            lines.append(f"├── Described by: `{clean_model_name(describer)}`")
            lines.append(f"└── Description Tokens: `{meta.get('media_description_tokens', 0):,}`")
        else:
            lines.append("└── Sent as a note naming the file")
        embed.add_field(name="Unreadable Attachments", value="\n".join(lines), inline=False)

    critic = critic_field(meta)
    if critic:
        embed.add_field(name="Anti-Repetition Critic", value=critic, inline=False)

    # Only on a turn that made one, like the field above: a declaration is offered on
    # every turn and reached for on very few, so a permanent "0 calls" line would be
    # noise on almost all of them. What it answers is whether the character actually
    # asks, what it asks, and whether its own archive can answer -- the three things
    # that decide whether a recall threshold is set anywhere near right.
    called = meta.get("function_calls")
    if called:
        lines = [f"\u251c\u2500\u2500 `{entry}`" for entry in called]
        lines[-1] = lines[-1].replace("\u251c\u2500\u2500", "\u2514\u2500\u2500", 1)
        # `_capped` since the last request forbids calls: the character answered with
        # what it had. `_truncated` is what turns logged before that carry.
        note = ("*budget reached; answered without asking again*" if meta.get("function_calls_capped")
                else "*budget reached; the last answer was not sent back*"
                if meta.get("function_calls_truncated") else None)
        if note:
            lines.append(f"\u2514\u2500\u2500 {note}")
            lines[-2] = lines[-2].replace("\u2514\u2500\u2500", "\u251c\u2500\u2500", 1)
        embed.add_field(name="Function Calls", value="\n".join(lines), inline=False)

    # Only on a turn that flagged: how often each model does is the one thing Creation
    # Mode "When flagged" cannot show from anywhere else.
    if meta.get("ltm_flag"):
        embed.add_field(name="Long-Term Memory", value="\u2514\u2500\u2500 Flagged this reply as worth remembering",
                        inline=False)

    follow_up = meta.get("follow_up")
    if isinstance(follow_up, dict) or meta.get("follow_up_answered"):
        lines = []
        if meta.get("follow_up_answered"):
            lines.append("Was reminded of one it set earlier")
        if isinstance(follow_up, dict):
            lines.append(f"Set one for **{follow_up.get('name') or 'someone'}**, due <t:{int(follow_up.get('due', 0))}:R>: "
                         f"{str(follow_up.get('note', ''))[:300]}")
        embed.add_field(name="Follow-ups", value="\n".join(
            ("└── " if n == len(lines) - 1 else "├── ") + line
            for n, line in enumerate(lines)), inline=False)

    neuro = meta.get("neuro_state")
    if isinstance(neuro, dict) and neuro:
        embed.add_field(name="Neuro Engine", value=(
            f"├── Dopamine: `{neuro.get('dopamine', 0)}`\n"
            f"├── Cortisol: `{neuro.get('cortisol', 0)}`\n"
            f"├── Oxytocin: `{neuro.get('oxytocin', 0)}`\n"
            f"└── Adrenaline: `{neuro.get('adrenaline', 0)}`"), inline=False)


def last_user_message_id(log: list, before: int) -> Optional[int]:
    """The id of the latest user message logged ahead of `log[before]`, if any.

    Not "the message this replied to": a profile can speak after another profile, on a
    timer or on a wakeword, and the log does not record which. The trace labels it
    for what it is. Typed turns are skipped: a whisper is a user turn nobody else saw,
    and the trace is open to anyone.
    """
    for idx in range(before - 1, -1, -1):
        turn = log[idx]
        if turn.get("is_user") and not turn.get("type") and turn.get("message_ids"):
            try:
                return int(turn["message_ids"][-1])
            except (TypeError, ValueError):
                return None
    return None


class GenerationTraceView(PanelView):
    """The "View Generation Trace" context menu: one generated turn, with its recalled
    memories and web sources a button away.

    The summary is `add_generation_fields`, which the audit's Turn Inspector also shows.
    The memories page is the profile owner's alone: it is their profile's long-term
    memory, not the conversation, and this menu is open to anyone who can right-click
    the reply. Web sources come out of the public conversation, like the critic's
    constraint that `/session audit` already shows to anyone in the channel.
    """

    #: A message holds 4,000 characters, title and heading included; the rest of a long list
    #: is counted, not cut.
    _PAGE_ROOM = 3700

    def __init__(self, cog, interaction: discord.Interaction, turn: dict,
                 prompt_url: Optional[str] = None, signature: Optional[str] = None):
        super().__init__(timeout=300)
        self.cog = cog
        self.original_interaction = interaction
        self.turn = turn
        self.prompt_url = prompt_url
        #: `trace_signature`'s answer, handed in only when the bot owner opened the trace.
        self.signature = signature
        owner = turn.get("owner_id")
        self.is_owner = owner is not None and str(owner) == str(interaction.user.id)
        self.page = "summary"
        self._build_view()

    @property
    def _meta(self) -> dict:
        return self.turn.get("meta") or {}

    def _build_view(self):
        self.clear_items()
        memories = len(self._meta.get("ltms_recalled") or [])
        sources = len(grounding_urls(self._meta))
        pages = (
            ("summary", "Summary", False),
            ("memories", f"Memories ({memories})" + ("" if self.is_owner else " · owner only"),
             not memories or not self.is_owner),
            ("sources", f"Web Sources ({sources})", not sources),
        )
        for page, label, unavailable in pages:
            current = page == self.page
            add_button(self, label, self._page_callback(page), row=0,
                       style=discord.ButtonStyle.primary if current else discord.ButtonStyle.secondary,
                       disabled=current or unavailable)

    def _page_callback(self, page: str):
        async def callback(interaction: discord.Interaction):
            # Re-checked on press: the button is disabled for anyone else, but a
            # disabled flag is a rendering hint, not a permission.
            if page == "memories" and not self.is_owner:
                await interaction.response.send_message(
                    embed=text_embed("Only this profile's owner can see the memories it recalled."), ephemeral=True)
                return
            self.page = page
            self._build_view()
            await interaction.response.edit_message(view=self.framed(self.build_embed()))
        return callback

    @classmethod
    def _numbered(cls, lines: List[str]) -> str:
        out, used = [], 0
        for n, line in enumerate(lines, 1):
            entry = f"{n}. {line}"
            if used + len(entry) + 1 > cls._PAGE_ROOM:
                out.append(f"*...and {len(lines) - n + 1} more.*")
                break
            out.append(entry)
            used += len(entry) + 1
        return "\n".join(out)

    @staticmethod
    def _source_link(url: str) -> str:
        host = (urllib.parse.urlsplit(url).hostname or "link").removeprefix("www.")
        # Google records a search result as its own redirect link, so the host names
        # Google rather than the page, and the page's title is not stored with the turn.
        label = "Google Search result" if host.endswith("vertexaisearch.cloud.google.com") else host
        return f"[{label}]({url.replace('(', '%28').replace(')', '%29')})"

    def build_embed(self) -> discord.Embed:
        embed = discord.Embed(title=f"Generation Trace: {self.turn.get('profile_name', 'Unknown')}",
                              color=discord.Color.blurple())
        if self.page == "memories" and self.is_owner:
            memories = [discord.utils.escape_markdown(str(m))
                        for m in self._meta.get("ltms_recalled") or []]
            # "reached the character", not "added to the prompt": a memory fetched by
            # Memory Search arrives as a function result and is never in the prompt at all.
            embed.description = ("**Recalled memories**, as they reached the character "
                                 "(first 100 characters each):\n\n" + self._numbered(memories))
        elif self.page == "sources":
            links = [self._source_link(u) for u in grounding_urls(self._meta)]
            embed.description = "**Web sources** the reply was grounded on:\n\n" + self._numbered(links)
        else:
            if self.prompt_url:
                embed.description = f"[Latest user message before this reply]({self.prompt_url})"
            add_generation_fields(embed, self.cog, self.turn)
            if self.signature:
                embed.add_field(name="Signature (bot owner only)", value=self.signature[:1024], inline=False)
        return embed


class SessionAuditView(PanelView):
    def __init__(self, cog, interaction: discord.Interaction, session: Session, channel_id: int):
        super().__init__(timeout=600)
        self.cog = cog
        self.original_interaction = interaction
        self.session = session
        self.channel_id = channel_id
        self.mode = "overview"
        self.selected_turn_id = None
        self.simulate_profile_key = None
        self.batch_start_id = None
        self.batch_end_id = None
        self.current_page = 0
        self.num_pages = 1
        
        self.all_turns = self.session.unified_log or []
        if self.all_turns:
            self.selected_turn_id = self.all_turns[-1].get("turn_id")
            self.batch_start_id = self.all_turns[0].get("turn_id")
            self.batch_end_id = self.all_turns[-1].get("turn_id")
            self.current_page = max(0, (len(self.all_turns) - 1) // 20)
            
        profiles = self.session.profiles
        if profiles:
            self.simulate_profile_key = f"{profiles[0]['owner_id']}:{profiles[0]['profile_name']}"

        self._build_view()

    _SYSTEM_KIND_LABELS = {"synopsis": "Synopsis", "director": "Director's Note", "note": "System note",
                           "reaction": "Reactions"}

    @staticmethod
    def _system_kind(turn: dict) -> Optional[str]:
        """"synopsis", "director", "note" or "reaction" for a turn nobody spoke, else None.

        These carry no profile name, so they were listed as "Bot" with a preview of "No text
        content" -- the preview strips everything inside `<system_note>`, which is all a note
        is -- and inspected as a model reply with no model and no tokens.
        """
        if turn.get("type") in ("synopsis", "reaction"):
            return turn["type"]
        if turn.get("speaker_pid") == "SYSTEM" and not turn.get("type"):
            return "director" if "Director's Note:" in (turn.get("content") or "") else "note"
        return None

    def _resolve_turn_speaker_name(self, turn: dict) -> str:
        kind = self._system_kind(turn)
        if kind == "synopsis":
            return f"Synopsis ({turn.get('covers', 0)} turns)"
        if kind:
            return self._SYSTEM_KIND_LABELS[kind]
        if turn.get("is_user"):
            name = turn.get("display_name")
            if not name and turn.get("speaker_pid", "").isdigit():
                u_obj = self.cog.bot.get_user(int(turn.get("speaker_pid")))
                if u_obj: name = u_obj.name
            if not name:
                import re
                m = re.search(r'<([^>]+)>', turn.get("content", ""))
                if m: name = m.group(1)
            return name or f"User ({turn.get('speaker_pid', 'Unknown')})"
        return turn.get("profile_name", "Bot")

    def _extract_turn_preview(self, turn: dict) -> str:
        content = turn.get("content", "")
        import re
        if turn.get("type") == "reaction":
            # `😂 ×2 · :partyblob:`: a reaction turn has no content, only its entries.
            content = " · ".join(f"{emoji} ×{len(names)}" if len(names) > 1 else emoji
                                 for _, emoji, names, *_ in turn.get("reactions") or ())
        # The preview is 15 characters, and each pattern below scans to the end per tag it
        # cannot close -- quadratic, on the loop, over a turn that may hold a 40 KB file.
        content = content[:2000]
        if self._system_kind(turn):
            # A note is its tags' contents, so only the tags go.
            content = re.sub(r"</?[^>]+>", "", content).replace("Director's Note:", "")
            clean_text = " ".join(content.split()) or "No text content"
            return f"{clean_text[:15]}..." if len(clean_text) > 15 else clean_text
        # Was a hand-copied duplicate of SYSTEM_XML_TAGS that had to be edited in
        # lockstep with constants.py; a tag added there but missed here leaked into
        # this preview. Use the one list.
        tags_pattern = "|".join(SYSTEM_XML_TAGS)
        clean_text = re.sub(rf'<({tags_pattern})>.*?</\1>', '', content, flags=re.DOTALL | re.IGNORECASE)
        clean_text = re.sub(rf'</?({tags_pattern})>', '', clean_text, flags=re.IGNORECASE)
        clean_text = re.sub(r'<[^>]+>\s*\[ID:[^\]]+\]\s*\[[^\]]+\]:\s*', '', clean_text)
        clean_text = re.sub(r'</?[^>]+>', '', clean_text)
        clean_text = re.sub(r'\(\s*Thought Initiated:.*?\)\s*', '', clean_text)
        clean_text = " ".join(clean_text.split()).strip()
        
        if not clean_text:
            clean_text = "No text content"
        
        if len(clean_text) > 15:
            return f"{clean_text[:15]}..."
        return clean_text

    def _build_view(self):
        self.clear_items()
        
        # Row 0: Modes (Simulator before Turn Inspector)
        modes = [("Overview", "overview"), ("Simulator", "simulator"), ("Turn Inspector", "inspector"), ("Batch Calculator", "batch")]
        for label, val in modes:
            btn = ui.Button(label=label, style=discord.ButtonStyle.primary if self.mode == val else discord.ButtonStyle.secondary, row=0, disabled=(self.mode == val))
            def make_cb(target_mode):
                async def nav_cb(i: discord.Interaction):
                    self.mode = target_mode
                    self._build_view()
                    await i.response.edit_message(view=self.framed(self._build_embed()))
                return nav_cb
            btn.callback = make_cb(val)
            self.add_item(btn)

        # Contextual Dropdowns
        if self.mode == "inspector":
            self.all_turns = self.session.unified_log or []
            self._add_paged_select(
                self.all_turns, "Select a turn to inspect...", "selected_turn_id",
                self._turn_option, nav_suffix=" of turns", always_show_jump=True)

        elif self.mode == "simulator":
            self._add_paged_select(
                self.session.profiles or [],
                "Select a profile to simulate next turn...", "simulate_profile_key",
                lambda p, _idx, current: discord.SelectOption(
                    label=p['profile_name'][:100],
                    value=f"{p['owner_id']}:{p['profile_name']}",
                    default=(f"{p['owner_id']}:{p['profile_name']}" == current)),
                nav_suffix=" of profiles")

        elif self.mode == "batch":
            self.all_turns = self.session.unified_log or []
            # Two selects over one shared page cursor: turning the page on either moves
            # both, which is why they are built from the same item list and page state.
            self._add_paged_select(self.all_turns, "Select Start Turn...", "batch_start_id",
                                   self._turn_option, row=1)
            self._add_paged_select(self.all_turns, "Select End Turn...", "batch_end_id",
                                   self._turn_option, row=2)

    def _turn_option(self, t: dict, abs_index: int, current) -> discord.SelectOption:
        display = self._resolve_turn_speaker_name(t)
        preview = self._extract_turn_preview(t)
        folded = " [folded]" if t.get("compacted") else ""
        label = f"Turn #{abs_index + 1}{folded} - {display} ({preview})"
        return discord.SelectOption(label=label[:100], value=t.get("turn_id"),
                                    default=(t.get("turn_id") == current))

    def _add_paged_select(self, items, placeholder, attr, option_for, *, row=1,
                          per_page=20, nav_suffix="", always_show_jump=False):
        """Attach one paginated dropdown, page controls included.

        Written once and called four times. Each of the four used to carry its own copy
        of the page-option construction and a 16-line prev/next/jump/select callback,
        differing only in the item list, the attribute the choice lands in, and the
        wording of the nav descriptions.

        `attr` is the name of the view attribute the selection is stored on; page state
        is shared across every select on the view, so the two batch dropdowns turn
        together exactly as they did before.

        `always_show_jump` preserves an inconsistency in the original: the inspector
        offered the jump row even with a single page, while the other three hid it.
        """
        self.num_pages = max(1, (len(items) - 1) // per_page + 1)
        self.current_page = max(0, min(self.current_page, self.num_pages - 1))

        start = self.current_page * per_page
        page_items = items[start : start + per_page]

        opts = paged_nav_options(self.current_page, self.num_pages, nav_suffix=nav_suffix,
                                 always_show_jump=always_show_jump)

        current = getattr(self, attr)
        for idx, item in enumerate(page_items):
            opts.append(option_for(item, start + idx, current))

        if not opts:
            return

        async def sel_cb(i: discord.Interaction):
            val = i.data['values'][0]
            if val == "jump_page":
                await i.response.send_modal(self._page_jump_modal())
                return
            if val == "prev_page":
                self.current_page -= 1
            elif val == "next_page":
                self.current_page += 1
            else:
                setattr(self, attr, val)
            self._build_view()
            await i.response.edit_message(view=self.framed(self._build_embed()))
        add_select(self, opts, sel_cb, placeholder=placeholder, row=row)
    def _page_jump_modal(self) -> PageJumpModal:
        """Built here rather than at each of the four buttons that send it."""
        async def _jump(i: discord.Interaction, page: int):
            self.current_page = page
            self._build_view()
            await i.response.defer()
            await i.edit_original_response(view=self.framed(self._build_embed()))

        return PageJumpModal(self.num_pages, _jump, zero_indexed=True)

    def _add_system_turn_fields(self, embed: discord.Embed, turn: dict, log: list) -> None:
        """The inspector for a turn nobody spoke: what it is, when, and whether the model
        is given it -- which, for a synopsis, is the question that matters."""
        import re
        kind = self._system_kind(turn)
        content = turn.get("content") or ""
        lines = [f"├── Kind: `{self._SYSTEM_KIND_LABELS[kind]}`",
                 f"├── Timestamp: {turn_timestamp(turn)}"]
        synopsis_on = compaction_enabled(self.session)

        if kind == "synopsis":
            latest = next((t for t in reversed(log) if t.get("type") == "synopsis"), None)
            if not synopsis_on:
                sent = "No -- the rolling synopsis is off"
            elif latest is not turn:
                sent = "No -- a later synopsis replaced it"
            else:
                sent = "Yes -- in the system instruction of every reply"
            lines += [f"├── Covers: `{turn.get('covers', 0)}` turns",
                      f"├── Sent: {sent}",
                      f"└── Adds per reply: `~{_estimate_text_tokens(content):,}` tokens"]
            text = content
        elif kind == "reaction":
            lines.append("└── Sent: In the conversation, each line while the message it names "
                         "is inside a profile's Short-Term Memory")
            text = "\n".join(reaction_lines(turn, turn_numbers(log)))
        else:
            if turn.get("is_hidden"):
                sent = "No -- muted"
            elif turn.get("compacted") and synopsis_on:
                sent = "No -- folded into a synopsis"
            else:
                sent = "In the conversation, while inside a profile's Short-Term Memory"
            lines.append(f"└── Sent: {sent}")
            text = re.sub(r"</?(system_note|internal_note)>", "", content).strip()

        embed.add_field(name="System Turn", value="\n".join(lines), inline=False)
        text = text.replace("```", "'''")
        body = text if len(text) <= 1000 else text[:997] + "..."
        embed.add_field(name="Text", value=f"```\n{body}\n```" if body else "`(empty)`", inline=False)

    def _add_follow_ups_field(self, embed: discord.Embed, log: list):
        """The session's follow-ups: how many were set and raised, and each still waiting --
        due ones waiting for their person to speak. Shown once the switch or the log has any."""
        seats = [(p, p.get("pid") or self.cog.profile_manager._get_pid_from_name_any(p['owner_id'], p['profile_name']))
                 for p in self.session.profiles or []]
        made, raised, waiting = follow_ups.summary(log, seats, time.time())
        if not (made or follow_ups.enabled(self.session)):
            return
        lines = [f"Set: `{made}` · Raised: `{raised}` · Waiting: `{len(waiting)}`"]
        for n, (seat, record) in enumerate(waiting):
            line = (f"**{seat['profile_name']}** → **{record.get('name') or 'someone'}**, due "
                    f"<t:{int(record.get('due', 0))}:R>: {str(record.get('note', ''))[:80]}")
            if sum(len(l) + 5 for l in lines) + len(line) > 950:
                lines.append(f"…and {len(waiting) - n} more")
                break
            lines.append(line)
        embed.add_field(name="3. Follow-ups", value="\n".join(
            ("└── " if n == len(lines) - 1 else "├── ") + line for n, line in enumerate(lines)), inline=False)

    def _build_embed(self) -> discord.Embed:
        try:
            embed = discord.Embed(title=f"Chat Session Diagnostic: #{self.original_interaction.channel.name}", color=discord.Color.brand_green())
            log = self.session.unified_log

            if self.mode == "overview":
                total_in = 0
                total_cached = 0
                total_out = 0
                total_cost = 0.0
                estimated = False
                durations = []
                
                for t in log:
                    if not t.get("is_user"):
                        meta = t.get("meta") or {}
                        i_toks = meta.get("input_tokens", 0)
                        o_toks = billable_output_tokens(meta)
                        total_in += i_toks
                        total_cached += meta.get("cached_tokens") or 0
                        total_out += o_toks
                        cost, billed = self.cog.api_service.turn_cost(meta)
                        total_cost += cost
                        estimated = estimated or not billed
                        dur = meta.get("duration")
                        if dur: durations.append(dur)
                
                embed.description = "Session Overview"
                cost_line = (f"Estimated Session API Cost: `~${total_cost:.4f} USD`" if estimated
                             else f"Session API Cost (billed): `${total_cost:.4f} USD`")
                embed.add_field(name="1. Overall Session Telemetry", value=f"├── Active Participants: `{len(self.session.profiles)}` Profiles\n├── Total Session Turns: `{len(log)}`\n├── Total Input Tokens Processed: `{total_in:,}`{f' (Cached: `{total_cached:,}`)' if total_cached else ''}\n├── Total Output Tokens Generated: `{total_out:,}`\n└── {cost_line}", inline=False)
                
                avg_lat = sum(durations) / len(durations) if durations else 0.0
                embed.add_field(name="2. System Health Checks", value=f"└── Model Latency Average: `{avg_lat:.2f}s`", inline=False)
                self._add_follow_ups_field(embed, log)

            elif self.mode == "inspector":
                target = next((t for t in log if t.get("turn_id") == self.selected_turn_id), None)
                if target and target.get("compacted"):
                    embed.description = ("Folded into a synopsis: left out of prompts while the "
                                         "rolling synopsis is on.")
                if not target:
                    embed.description = "Select a turn to inspect."
                elif self._system_kind(target):
                    self._add_system_turn_fields(embed, target, log)
                elif target.get("is_user"):
                    speaker_name = self._resolve_turn_speaker_name(target)
                    # The reply as a reader without it in view gets it: the costlier form.
                    content = with_reply(target.get("content", ""), target, datetime.timezone.utc,
                                         {}, turn_lookup(log))
                    if target.get("url_context"):
                        content += f"\n<document_context>\n{target.get('url_context')}\n</document_context>"
                    input_tokens = _estimate_text_tokens(content)
                    # The id the profiles see in this user's history header.
                    speaker_id = str(target.get("speaker_pid") or "")
                    mimic_id = _get_user_hash(int(speaker_id)) if speaker_id.isdigit() else "unknown"

                    embed.add_field(
                        name="Payload Data",
                        value=(f"├── User: `{speaker_name}`\n├── User ID: `{speaker_id}`\n"
                               f"├── Mimic ID: `{mimic_id}`\n├── Timestamp: {turn_timestamp(target)}\n"
                               f"└── Input Tokens: `{input_tokens:,}`"),
                        inline=False
                    )
                else:
                    add_generation_fields(embed, self.cog, target)

            elif self.mode == "simulator":
                if not self.simulate_profile_key:
                    embed.description = "Select a profile to simulate."
                else:
                    try:
                        o_id_str, p_name = self.simulate_profile_key.split(":", 1)
                        o_id = int(o_id_str)
                        
                        p_idx = self.cog.profile_manager._get_user_index(o_id)
                        is_b = p_name in p_idx.get("borrowed", [])
                        p_cfg = self.cog.profile_manager._get_profile_config(o_id, p_name, is_b) or {}
                        # With the function blocks the reply would carry, or the estimate
                        # is short by them on every profile that has one.
                        sys_instr, turn_context, _, _, _, _, prim_mod, _ = self.cog.generation_service._construct_system_instructions(
                            o_id, p_name, self.channel_id, is_multi_profile=True,
                            functions=functions_for(p_cfg))
                        prim_mod = resolve_auto_model(self.cog, prim_mod)
                        sys_toks = _estimate_text_tokens(sys_instr + "\n\n" + (turn_context or ""))

                        # The window the next reply would actually get. The last N raw
                        # entries counted folded, muted and synopsis turns and other
                        # participants' whispers, none of which the prompt carries.
                        bot_pid = self.cog.profile_manager._get_pid_from_name_any(o_id, p_name)
                        history = build_history_for_participant(
                            log, bot_pid, p_cfg, len(self.session.profiles) or 1,
                            hide_folded=compaction_enabled(self.session), timestamps=timestamps_shown(self.session))
                        hist_str = "\n".join(part for content in history
                                             for part in content.get("parts", []) if isinstance(part, str))
                        hist_toks = _estimate_text_tokens(hist_str)
                        
                        total_est = sys_toks + hist_toks
                        avg_out, averaged, on_model = recent_output_tokens(log, bot_pid, prim_mod)
                        out_est = avg_out if avg_out is not None else ASSUMED_OUTPUT_TOKENS
                        if avg_out is None:
                            out_note = (f"Assuming ~{ASSUMED_OUTPUT_TOKENS:,} output tokens; this "
                                        f"profile has too few replies here to average")
                        else:
                            out_note = (f"Assuming ~{out_est:,} output tokens: the average of this "
                                        f"profile's last {averaged} "
                                        f"repl{'y' if averaged == 1 else 'ies'}"
                                        + (" on this model" if on_model else ", on any model"))
                        est_cost = self.cog.api_service._calculate_turn_cost(prim_mod, total_est, out_est)
                        
                        embed.add_field(name="Pre-Inference Budget Estimate (Per Turn)", value=f"├── Target: `{p_name}`\n├── Expected Model: `{prim_mod}`\n├── System & Instructions: `~{sys_toks:,} tokens`\n├── STM History Buffer: `~{hist_toks:,} tokens`\n└── **ESTIMATED INPUT TOTAL**: `~{total_est:,} tokens`", inline=False)
                        # The projection is the rate table, which only knows standard
                        # rates for a listed model id. Say so when the profile has asked
                        # for a tier, rather than quoting a number the turn will not cost.
                        pinned, tier = openrouter_routing(self.cog, p_cfg, prim_mod)
                        # `_instantiate_model`'s test, not `model_provider`'s: a bare
                        # `google/...` id goes to OpenRouter.
                        name = str(prim_mod or "")
                        if name.startswith("GOOGLE/") or "/" not in name:
                            # Google's tiers have fixed shares of the rate table, so the
                            # projection can price one rather than caveat it.
                            google_tier = resolve_google_service_tier(p_cfg)
                            est_cost *= SERVICE_TIER_RATE_SHARE.get(google_tier, 1.0)
                            tier_note = (f"\n*(Priced at the `{google_tier}` tier.)*"
                                         if google_tier else "")
                        elif pinned:
                            tier_note = (f"\n*(Priced at standard rates; this model is pinned to "
                                         f"`{pinned}`, so the billed figure may differ.)*")
                        elif tier:
                            tier_note = (f"\n*(Priced at standard rates; this model is sent at the "
                                         f"`{tier}` tier, so the billed figure will differ.)*")
                        else:
                            tier_note = ""
                        embed.add_field(name="Financial Projection", value=f"Projected cost for next generation: `~${est_cost:.6f} USD`\n*({out_note})*{tier_note}", inline=False)
                    except Exception as e:
                        embed.description = f"Simulation failed: {e}"

            elif self.mode == "batch":
                if not self.batch_start_id or not self.batch_end_id:
                    embed.description = "Select start and end turns to calculate."
                else:
                    s_idx = next((i for i, t in enumerate(log) if t.get("turn_id") == self.batch_start_id), -1)
                    e_idx = next((i for i, t in enumerate(log) if t.get("turn_id") == self.batch_end_id), -1)
                    
                    if s_idx == -1 or e_idx == -1 or s_idx > e_idx:
                        embed.description = "Invalid range selection. Start turn must occur before End turn."
                    else:
                        batch_turns = log[s_idx:e_idx+1]
                        
                        total_in = 0
                        total_out = 0
                        total_cost = 0.0
                        estimated = False
                        models_used = {}
                        bot_turns = 0
                        
                        for t in batch_turns:
                            if not t.get("is_user"):
                                meta = t.get("meta") or {}
                                m = meta.get("model", "Unknown")
                                i_toks = meta.get("input_tokens", 0)
                                o_toks = billable_output_tokens(meta)
                                
                                total_in += i_toks
                                total_out += o_toks
                                cost, billed = self.cog.api_service.turn_cost(meta)
                                total_cost += cost
                                estimated = estimated or not billed
                                
                                models_used[m] = models_used.get(m, 0) + 1
                                bot_turns += 1
                                
                        dist_str = "\n".join([f"├── {m}: `{c}/{bot_turns} turns`" for m, c in models_used.items()])
                        if not dist_str: dist_str = "├── No bot generations in range."
                        
                        range_cost = (f"Combined Range Cost: `~${total_cost:.6f} USD`" if estimated
                                      else f"Combined Range Cost (billed): `${total_cost:.6f} USD`")
                        embed.add_field(name="Batch Execution Totals", value=f"├── Turns Evaluated: `{len(batch_turns)}`\n├── Cumulative Input Tokens: `{total_in:,}`\n├── Cumulative Output Tokens: `{total_out:,}`\n└── {range_cost}", inline=False)
                        embed.add_field(name="Model Distribution", value=dist_str, inline=False)

            return embed
        except Exception as e:
            import traceback
            err_trace = traceback.format_exc()
            print(f"Error building audit embed: {err_trace}")
            err_embed = discord.Embed(title="Audit Error", description=f"An error occurred while building the telemetry report:\n```\n{e}\n```", color=discord.Color.red())
            return err_embed

