from ..utils.constants import *

import asyncio
import pathlib
import re
import aiohttp
import time
import discord
from discord import ui
import datetime
from collections import Counter
from string import Formatter
from typing import TYPE_CHECKING, Dict, List, Set, Tuple, Optional, get_args
from ..managers.storage_manager import IOManager
from ..managers.server_manager import record_lifted
from ..managers.subscriptions import ACTIVE, period_usage, row_summary, tier_name, used_share
from ..utils.helpers import (_sanitise_filename, birth_time, is_real_model, prune_openrouter_endpoints,
                             resolve_openrouter_endpoint, resolve_thinking_params, subscription_curated,
                             split_turn, system_model, system_settings)
from ..utils.loop_probe import rss_bytes, snapshot as loop_probe_snapshot
from ..utils import signatures
from ..utils.user_defaults import auto_wording, model_slot_defaults, other_provider
from .base_components import (INTO_V2, PanelView, TabbedView, add_button, add_select,
                              build_confirm_view, closed_panel, invalidate_model_cache, panel)

if TYPE_CHECKING:
    # This only runs during "hinting" and prevents the circular crash
    from ..MimicCog import MimicCog

from .gui_profiles import (ModelPickerMixin, OpenRouterHostView, ProfileManageView,
                           SingleProfileThinkingView, ThinkingPickerMixin)
from .base_components import text_embed
from ..managers.session_state import Session
from ..services.generation.speak import TRAILING_CREDIT
from ..services.help_service import HELP_DEFAULTS, HELP_LIMITS, HELP_SETTINGS_KEY, help_settings

class ModBaseView(TabbedView):
    """Base for every /mod tab.

    target_user_id is the moderated user, and every tab carries it so a trip out
    to Stats or Docs and back to Profiles does not lose it. Nothing but the
    Profiles tab reads it; the rest exist only to ferry it.
    """

    REBUILD = "_build_view"

    TABS = (
        ("Stats", "stats", lambda v: ModStatsView(v.cog, v.original_interaction, target_user_id=v.target_user_id)),
        ("Profiles", "profiles", lambda v: ModProfilesView(v.cog, v.original_interaction, target_user_id=v.target_user_id)),
        ("Prompts", "prompts", lambda v: ModPromptsView(v.cog, v.original_interaction, target_user_id=v.target_user_id)),
        ("Docs", "docs", lambda v: ModDocsView(v.cog, v.original_interaction, target_user_id=v.target_user_id)),
        ("Blacklist", "blacklist", lambda v: ModBlacklistView(v.cog, v.original_interaction, target_user_id=v.target_user_id)),
    )

    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, current_tab: str,
                 target_user_id: Optional[int] = None):
        # Set before the nav bar is built: the tab factories read it off self.
        self.target_user_id = target_user_id
        super().__init__(cog, interaction, current_tab)


class ModDocsCreateModal(ui.Modal, title="Create Document"):
    category = ui.TextInput(label="Category (Subfolder)", placeholder="e.g. apis, commands", required=True, max_length=50)
    filename = ui.TextInput(label="File Name (without .txt)", placeholder="e.g. google_gemini", required=True, max_length=50)
    content = ui.TextInput(label="Content", style=discord.TextStyle.paragraph, required=True, max_length=4000)
    
    def __init__(self, view):
        super().__init__()
        self.parent_view = view
        
    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer()
        cat = _sanitise_filename(self.category.value.strip().lower())
        name = _sanitise_filename(self.filename.value.strip().lower())
        if not cat or not name:
            await interaction.followup.send(embed=text_embed("Invalid category or file name."), ephemeral=True)
            return
        
        target_dir = os.path.join(DOCS_DIR, cat)
        os.makedirs(target_dir, exist_ok=True)
        filepath = os.path.join(target_dir, f"{name}.txt")
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(self.content.value)
            
        self.parent_view.cog.bot.loop.create_task(self.parent_view.cog.help_service._load_and_embed_docs())
        
        self.parent_view.selected_category = cat
        self.parent_view.selected_file = f"{name}.txt"
        self.parent_view._build_view()
        await self.parent_view.update_display()

class ModDocsEditModal(ui.Modal, title="Edit Document"):
    """A document across as many fields as it needs, as `ModPromptModal` splits a prompt:
    Discord refuses a modal whose text is longer than its field, and a third of the shipped
    documents ran past one field's 4,000 characters, so Edit did nothing on them."""

    def __init__(self, view, current_content):
        super().__init__()
        self.parent_view = view
        chunks, self.joiners = _split_prompt_for_modal(current_content)
        self.parts: List[ui.TextInput] = []
        for idx, chunk in enumerate(chunks, start=1):
            field = ui.TextInput(
                label="Content" if len(chunks) == 1 else f"Content, part {idx} of {len(chunks)}",
                style=discord.TextStyle.paragraph, default=chunk, required=idx == 1,
                max_length=MODAL_TEXT_INPUT_MAX)
            self.parts.append(field)
            self.add_item(field)

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer()
        cat = self.parent_view.selected_category
        name = self.parent_view.selected_file
        filepath = os.path.join(DOCS_DIR, cat, name)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(_join_prompt_parts([part.value for part in self.parts], self.joiners))

        self.parent_view.cog.bot.loop.create_task(self.parent_view.cog.help_service._load_and_embed_docs())

        self.parent_view._build_view()
        await self.parent_view.update_display()


#: Retrieval's settings as the modal asks for them: (key, label).
_RETRIEVAL_FIELDS = (
    ("threshold", "Help Mode threshold (0 to 1)"),
    ("guide_threshold", "MimicGuide threshold (0 to 1)"),
    ("top_docs", "Documents per answer (1 to 10)"),
)


class ModHelpRetrievalModal(ui.Modal, title="Help Mode Retrieval"):
    """`help_settings`, which every lookup reads at the call: a save reaches the next turn.
    Stored sparse, as the System Models file is, so a value left alone follows the build."""

    def __init__(self, view):
        super().__init__()
        self.parent_view = view
        current = help_settings(view.cog)
        self.fields: Dict[str, ui.TextInput] = {}
        for key, label in _RETRIEVAL_FIELDS:
            field = ui.TextInput(label=label, default=str(current[key]), required=False, max_length=6,
                                 placeholder=f"Blank for {HELP_DEFAULTS[key]}")
            self.fields[key] = field
            self.add_item(field)

    async def on_submit(self, interaction: discord.Interaction):
        stored = {}
        for key, label in _RETRIEVAL_FIELDS:
            raw = self.fields[key].value.strip()
            if not raw:
                continue
            low, high = HELP_LIMITS[key]
            try:
                value = int(raw) if key == "top_docs" else float(raw)
            except ValueError:
                value = None
            # Written so NaN fails too: it compares False with everything.
            if value is None or not low <= value <= high:
                await interaction.response.send_message(embed=text_embed(
                    f"Nothing was saved. {label.split(' (')[0]} takes a number from {low} to {high}."),
                    ephemeral=True)
                return
            if value != HELP_DEFAULTS[key]:
                stored[key] = value
        cog = self.parent_view.cog
        if stored:
            cog.system_models[HELP_SETTINGS_KEY] = stored
        else:
            cog.system_models.pop(HELP_SETTINGS_KEY, None)
        cog.server_manager._save_system_models()
        await interaction.response.defer()
        self.parent_view._build_view()
        await self.parent_view.update_display()


class ModDocsView(ModBaseView):
    def __init__(self, cog, interaction, target_user_id: Optional[int] = None):
        super().__init__(cog, interaction, "docs", target_user_id=target_user_id)
        self.selected_category = None
        self.selected_file = None
        self.current_page = 0
        self._build_view()

    def _build_view(self):
        self.clear_items()
        
        # 1. Scan Categories (Subfolders)
        categories = []
        if os.path.exists(DOCS_DIR):
            categories = sorted([d for d in os.listdir(DOCS_DIR) if os.path.isdir(os.path.join(DOCS_DIR, d))])
            
        if categories and not self.selected_category:
            self.selected_category = categories[0]
            
        # 2. Build Category Dropdown
        if categories:
            cat_opts = [discord.SelectOption(label=cat.upper(), value=cat, default=(cat == self.selected_category)) for cat in categories[:25]]
            async def cat_cb(i: discord.Interaction):
                self.selected_category = i.data['values'][0]
                self.selected_file = None
                self.current_page = 0
                self._build_view()
                await i.response.defer()
                await self.update_display()
            add_select(self, cat_opts, cat_cb, placeholder="Select Category...", row=0)

        # 3. Scan Files within Selected Category
        files = []
        if self.selected_category:
            cat_dir = os.path.join(DOCS_DIR, self.selected_category)
            if os.path.exists(cat_dir):
                files = sorted([f for f in os.listdir(cat_dir) if f.endswith(".txt")])
                
        if files and not self.selected_file:
            self.selected_file = files[0]

        # 4. Build File Dropdown with Sliding Window Pagination
        if files:
            num_pages = (len(files) - 1) // DROPDOWN_MAX_OPTIONS + 1
            if self.current_page >= num_pages: self.current_page = max(0, num_pages - 1)
            
            start = self.current_page * DROPDOWN_MAX_OPTIONS
            page_files = files[start : start + DROPDOWN_MAX_OPTIONS]
            
            file_opts = []
            for f in page_files:
                label = f.replace(".txt", "").replace("_", " ").title()
                file_opts.append(discord.SelectOption(label=label[:100], value=f, default=(f == self.selected_file)))
                
            async def file_cb(i: discord.Interaction):
                self.selected_file = i.data['values'][0]
                self._build_view()
                await i.response.defer()
                await self.update_display()
            add_select(self, file_opts, file_cb, placeholder="Select Document...", row=1)

            if num_pages > 1:
                self._add_page_controls(num_pages, 2, repaint=False)

        # 5. Build Action Buttons
        action_row = 3 if len(files) > DROPDOWN_MAX_OPTIONS else 2
        
        async def create_cb(i: discord.Interaction):
            await i.response.send_modal(ModDocsCreateModal(self))
        add_button(self, "Create New", create_cb, style=discord.ButtonStyle.green, row=action_row)

        async def edit_cb(i: discord.Interaction):
            filepath = os.path.join(DOCS_DIR, self.selected_category, self.selected_file)
            content = ""
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
            if len(content) > MODAL_PROMPT_CAPACITY:
                await i.response.send_message(embed=text_embed(
                    f"`{self.selected_file}` is {len(content):,} characters, more than the "
                    f"{MODAL_PROMPT_CAPACITY:,} a Discord form holds. Edit it on disk, in "
                    f"`{os.path.join(DOCS_DIR, self.selected_category)}`."), ephemeral=True)
                return
            await i.response.send_modal(ModDocsEditModal(self, content))
        add_button(self, "Edit", edit_cb, style=discord.ButtonStyle.primary, row=action_row,
                   disabled=not self.selected_file)

        async def delete_cb(i: discord.Interaction):
            async def confirm_action(confirm_i: discord.Interaction):
                filepath = os.path.join(DOCS_DIR, self.selected_category, self.selected_file)
                if os.path.exists(filepath):
                    os.remove(filepath)

                # Re-index
                self.cog.bot.loop.create_task(self.cog.help_service._load_and_embed_docs())

                self.selected_file = None
                self._build_view()
                await confirm_i.response.edit_message(view=closed_panel("Deleted successfully."))
                await self.update_display()

            confirm_view = build_confirm_view("Confirm Delete", confirm_action, i)
            await i.response.send_message(
                view=confirm_view.framed(text_embed(f"Are you sure you want to delete `{self.selected_file}`?")),
                ephemeral=True)
        add_button(self, "Delete", delete_cb, style=discord.ButtonStyle.danger, row=action_row,
                   disabled=not self.selected_file)

        async def retrieval_cb(i: discord.Interaction):
            await i.response.send_modal(ModHelpRetrievalModal(self))
        add_button(self, "Retrieval\u2026", retrieval_cb, row=action_row)

        self._add_nav_buttons()

    def _get_embed(self) -> discord.Embed:
        embed = discord.Embed(title="Global System Documentation", color=discord.Color.dark_magenta())
        
        if self.selected_file and self.selected_category:
            filepath = os.path.join(DOCS_DIR, self.selected_category, self.selected_file)
            content = "No content."
            if os.path.exists(filepath):
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read().strip()
                except Exception as e:
                    content = f"Error reading file: {e}"
            
            clean_name = self.selected_file.replace(".txt", "").replace("_", " ").title()
            embed.set_author(name=f"Category: {self.selected_category.upper()} | Document: {clean_name}")
            
            if len(content) > 2048:
                embed.description = content[:2045] + "..."
            else:
                embed.description = content
        else:
            embed.description = "No documentation files found. Click 'Create New' to build your first RAG shard."

        settings = help_settings(self.cog)
        embed.add_field(name="Retrieval", inline=False, value=(
            f"A Help Mode profile is given a document when it scores at least "
            f"**{settings['threshold']}** against the message, and MimicGuide at "
            f"**{settings['guide_threshold']}**. Up to **{settings['top_docs']}** documents a reply."))
        return embed

    async def update_display(self):
        await self.original_interaction.edit_original_response(view=self.framed(self._get_embed()))

def _parse_block_duration(raw: str) -> Optional[float]:
    """"7d" / "12h" / "30m" -> an absolute epoch time. Blank or "0" means permanent.

    Returns None for permanent *and* for anything unparseable, because the two want the
    same outcome: a block the operator has to lift by hand. A typo must never shorten a
    block, and there is no reading of "7x" that is safer than "until I say otherwise".
    """
    raw = (raw or "").strip().lower()
    if not raw or raw == "0":
        return None
    units = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
    unit = units.get(raw[-1])
    if unit is None:
        return None
    try:
        amount = float(raw[:-1])
    except ValueError:
        return None
    if amount <= 0:
        return None
    return time.time() + amount * unit


class ModBlockUserModal(ui.Modal):
    user_id_input = ui.TextInput(label="Discord User ID", required=True, max_length=25)
    reason_input = ui.TextInput(label="Reason", required=False, max_length=300,
                                style=discord.TextStyle.paragraph,
                                placeholder="Your note. Never shown to them.")
    duration_input = ui.TextInput(label="Duration (30m / 12h / 7d — blank = permanent)",
                                  required=False, max_length=10)

    def __init__(self, view, scope: str):
        super().__init__(title=f"Block User — {BLACKLIST_SCOPE_LABELS[scope]}")
        self.parent_view = view
        self.scope = scope

    async def on_submit(self, i: discord.Interaction):
        uid_str = self.user_id_input.value.strip()
        if not uid_str.isdigit():
            await i.response.send_message(embed=text_embed("Invalid ID. Must be numeric."), ephemeral=True)
            return

        uid = int(uid_str)
        if uid == int(defaultConfig.DISCORD_OWNER_ID):
            # Nothing else in the dashboard can be undone from a locked-out account.
            await i.response.send_message(
                embed=text_embed("You cannot block the bot owner — nothing would be left to unblock it with."),
                ephemeral=True)
            return

        self.parent_view.cog.server_manager.block_user(
            uid, scope=self.scope, reason=self.reason_input.value.strip(),
            by=i.user.id, until=_parse_block_duration(self.duration_input.value))

        self.parent_view.selected_id = uid
        self.parent_view.mode = "users"
        self.parent_view._build_view()
        await i.response.edit_message(view=self.parent_view.framed(self.parent_view._get_embed()))


class ModBlockGuildModal(ui.Modal):
    guild_id_input = ui.TextInput(label="Discord Server ID", required=True, max_length=25)
    reason_input = ui.TextInput(label="Reason", required=False, max_length=300,
                                style=discord.TextStyle.paragraph)

    def __init__(self, view, action: str):
        super().__init__(title="Block Server — " + ("Leave" if action == GUILD_BLOCK_LEAVE
                                                    else "Quarantine"))
        self.parent_view = view
        self.action = action

    async def on_submit(self, i: discord.Interaction):
        gid_str = self.guild_id_input.value.strip()
        if not gid_str.isdigit():
            await i.response.send_message(embed=text_embed("Invalid ID. Must be numeric."), ephemeral=True)
            return

        gid = int(gid_str)
        cog = self.parent_view.cog
        cog.server_manager.block_guild(gid, action=self.action,
                                       reason=self.reason_input.value.strip(), by=i.user.id)

        self.parent_view.selected_id = gid
        self.parent_view.mode = "guilds"
        self.parent_view._build_view()
        await i.response.edit_message(view=self.parent_view.framed(self.parent_view._get_embed()))

        # After the repaint, not before: leaving tears down sessions and talks to every
        # child bot, and the dashboard should not sit on an unacknowledged interaction
        # for the length of that.
        if self.action == GUILD_BLOCK_LEAVE:
            guild = cog.bot.get_guild(gid)
            if guild:
                await cog.server_manager.leave_blocked_guild(guild)
            else:
                await cog.server_manager.children_leave(gid)


class ModBanEffectsView(PanelView):
    """The opt-in half of a ban: what to do about the things that outlive the person.

    Blocking someone stops them talking to the bot. It does not stop their child bots
    speaking, their published profiles being borrowed, or the sessions their profiles
    are seated in from rotating -- none of those paths asks who owns them. Each is a
    separate decision because each has a different cost, and unpublishing in particular
    cannot be undone from here.
    """

    def __init__(self, cog, user_id: int):
        super().__init__(timeout=300)
        self.cog = cog
        self.user_id = user_id
        self.effects = {"stop_bots": False, "unpublish": False, "suspend_sessions": False}
        self._build_view()

    LABELS = (("stop_bots", "Stop their child bots"),
              ("unpublish", "Unpublish from Public Library"),
              ("suspend_sessions", "Suspend sessions they are seated in"))

    def _build_view(self):
        self.clear_items()
        for key, label in self.LABELS:
            async def cb(i: discord.Interaction, key=key):
                self.effects[key] = not self.effects[key]
                self._build_view()
                await i.response.edit_message(view=self)
            add_button(self, f"{'☑' if self.effects[key] else '☐'} {label}", cb,
                       row=self.LABELS.index((key, label)),
                       style=(discord.ButtonStyle.primary if self.effects[key]
                              else discord.ButtonStyle.secondary))

        async def apply_cb(i: discord.Interaction):
            await i.response.defer()
            applied = await self.cog.server_manager.apply_ban_effects(
                self.user_id, **self.effects)
            await i.edit_original_response(
                view=closed_panel("\n".join(applied) if applied else "Nothing selected."))

        add_button(self, "Apply", apply_cb, row=3, style=discord.ButtonStyle.danger,
                   disabled=not any(self.effects.values()))


class ModBlacklistView(ModBaseView):
    """Users and servers, in one screen.

    The two lists are the same shape and the same gestures, and a server block is
    something the operator reaches for in the same moment as a user block -- one guild
    inviting fresh accounts is the case a per-user list cannot answer on its own.
    """

    #: The record's sections, in the order the mode button cycles them. These are the
    #: record's own section keys, not display names -- see _records.
    MODES = ("users", "guilds", "strikes")
    MODE_LABELS = {"users": "Users", "guilds": "Servers", "strikes": "Strikes"}

    def __init__(self, cog, interaction, target_user_id: Optional[int] = None):
        super().__init__(cog, interaction, "blacklist", target_user_id=target_user_id)
        self.mode = self.MODES[0]
        self.selected_id = None
        self.current_page = 0
        self._build_view()

    def _records(self) -> Dict[str, Dict]:
        """The mode is the record key, deliberately -- a second spelling for the same
        thing renders an empty list rather than an error."""
        return self.cog.blacklist_records.get(self.mode, {})

    def _entry(self, entry_id: int) -> Optional[Dict]:
        return self._records().get(str(entry_id))

    def _label_for(self, entry_id: int, entry: Dict) -> str:
        if self.mode == "strikes":
            user = self.cog.bot.get_user(entry_id)
            live = len(self.cog.server_manager.active_strikes(entry_id))
            return f"⚠️ {user.name if user else 'Unknown User'} ({entry_id}) · {live} of {STRIKE_THRESHOLD}"
        if self.mode == "users":
            user = self.cog.bot.get_user(entry_id)
            name = user.name if user else "Unknown User"
            marker = "⏳" if entry.get("until") else ""
        else:
            guild = self.cog.bot.get_guild(entry_id)
            name = guild.name if guild else "Unknown Server"
            marker = "🚪" if entry.get("action") == GUILD_BLOCK_LEAVE else "🔇"
        if record_lifted(entry):
            marker = "✔️"
        return f"{marker} {name} ({entry_id})".strip()

    def _build_view(self):
        self.clear_items()
        is_users = self.mode == "users"
        following = self.MODES[(self.MODES.index(self.mode) + 1) % len(self.MODES)]

        async def mode_cb(i: discord.Interaction):
            self.mode = following
            self.selected_id = None
            self.current_page = 0
            self._build_view()
            await i.response.edit_message(view=self.framed(self._get_embed()))
        add_button(self, f"{self.MODE_LABELS[following]} ▶", mode_cb, row=0,
                   style=discord.ButtonStyle.secondary)

        if is_users:
            for scope in BLACKLIST_SCOPES:
                async def block_cb(i: discord.Interaction, scope=scope):
                    await i.response.send_modal(ModBlockUserModal(self, scope))
                add_button(self, f"Block ({BLACKLIST_SCOPE_LABELS[scope]})", block_cb, row=0,
                           style=discord.ButtonStyle.primary)
        elif self.mode == "guilds":
            for action in GUILD_BLOCK_ACTIONS:
                async def gblock_cb(i: discord.Interaction, action=action):
                    await i.response.send_modal(ModBlockGuildModal(self, action))
                add_button(self, "Block (Leave)" if action == GUILD_BLOCK_LEAVE
                           else "Block (Quarantine)", gblock_cb, row=0,
                           style=discord.ButtonStyle.primary)

        entries = sorted(self._records().items(), key=lambda kv: kv[0])
        if entries:
            num_pages = (len(entries) - 1) // DROPDOWN_MAX_OPTIONS + 1
            if self.current_page >= num_pages:
                self.current_page = max(0, num_pages - 1)

            start = self.current_page * DROPDOWN_MAX_OPTIONS
            options = []
            for id_str, entry in entries[start:start + DROPDOWN_MAX_OPTIONS]:
                try:
                    entry_id = int(id_str)
                except ValueError:
                    continue
                options.append(discord.SelectOption(
                    label=self._label_for(entry_id, entry)[:100], value=id_str,
                    default=(self.selected_id == entry_id)))

            if options:
                async def sel_cb(i: discord.Interaction):
                    self.selected_id = int(i.data['values'][0])
                    self._build_view()
                    await i.response.edit_message(view=self.framed(self._get_embed()))
                add_select(self, options, sel_cb, row=1, placeholder={
                    "users": "Select a blocked user...", "guilds": "Select a blocked server...",
                    "strikes": "Select an account with strikes..."}[self.mode])

            if num_pages > 1:
                self._add_page_controls(num_pages, 2)

        async def remove_cb(i: discord.Interaction):
            if self.selected_id is not None:
                if self.mode == "strikes":
                    self.cog.server_manager.remove_strikes(self.selected_id)
                elif is_users:
                    self.cog.server_manager.unblock_user(self.selected_id)
                else:
                    self.cog.server_manager.unblock_guild(self.selected_id)
            self.selected_id = None
            self._build_view()
            await i.response.edit_message(view=self.framed(self._get_embed()))
        add_button(self, "Remove", remove_cb, row=3, style=discord.ButtonStyle.danger,
                   disabled=self.selected_id is None)

        if is_users:
            async def effects_cb(i: discord.Interaction):
                await i.response.send_message(
                    view=ModBanEffectsView(self.cog, self.selected_id).framed(text_embed(
                        f"Effects to apply for `{self.selected_id}`. None of these is undone "
                        f"by unblocking them.")), ephemeral=True)
            add_button(self, "Ban Effects...", effects_cb, row=3,
                       disabled=self.selected_id is None)

        self._add_nav_buttons()

    def _get_embed(self):
        if self.mode == "strikes":
            return self._strikes_embed()
        is_users = self.mode == "users"
        embed = discord.Embed(
            title="Blocked Users" if is_users else "Blocked Servers",
            color=discord.Color.dark_red())

        entry = self._entry(self.selected_id) if self.selected_id is not None else None
        if entry:
            lines = [f"**{self._label_for(self.selected_id, entry)}**"]
            if is_users:
                lines.append("Scope: "
                             f"`{BLACKLIST_SCOPE_LABELS.get(entry.get('scope'), 'Full block')}`")
            else:
                lines.append("Action: "
                             f"`{GUILD_BLOCK_LABELS.get(entry.get('action'), 'Leave the server')}`")
            lines.append(f"Reason: {entry.get('reason') or '*none recorded*'}")
            if entry.get("at"):
                lines.append(f"Blocked: `{entry['at'][:19].replace('T', ' ')} UTC`")
            if entry.get("by"):
                lines.append(f"By: <@{entry['by']}>")
            if record_lifted(entry):
                until = int(entry["until"])
                lines.append(f"Lifted: <t:{until}:R> · record deleted "
                             f"<t:{until + BLACKLIST_LIFTED_RETENTION_SECONDS}:R>")
                lines.append("\nUse 'Remove' to delete this record now.")
            else:
                if entry.get("until"):
                    lines.append(f"Lifts: <t:{int(entry['until'])}:R>")
                lines.append("\nUse 'Remove' to lift this block. Its record is kept "
                             f"{BLACKLIST_LIFTED_RETENTION_SECONDS // 86400} days, as the "
                             "Privacy Policy says.")
            embed.description = "\n".join(lines)
        else:
            lifted = sum(record_lifted(e) for e in self._records().values())
            total = len(self._records()) - lifted
            kept = f" · ✔️ lifted, kept on file: **{lifted}**" if lifted else ""
            if is_users:
                embed.description = (
                    f"Blocked users: **{total}**{kept}\n\n"
                    "A blocked user is never told. They keep `/data`, `/terms`, `/billing`, `/privacy`, and a "
                    "`/settings` page showing that they are restricted and the dates — "
                    "not the reason, and not who set it.\n\n"
                    f"**{BLACKLIST_SCOPE_LABELS[BLACKLIST_SCOPE_GENERATION]}** is enforced "
                    "as a full block for now: most commands can reach a model call.\n\n"
                    "Blocks may be temporary; they lift on their own within 30 seconds of "
                    "expiring.")
            else:
                embed.description = (
                    f"Blocked servers: **{total}**{kept}\n\n"
                    "🚪 **Leave** — departs now, on re-invite, and on boot; child bots go "
                    "too.\n"
                    "🔇 **Quarantine** — stays, generates nothing. Reversible without a "
                    "re-invite.")
        return embed

    def _strikes_embed(self) -> discord.Embed:
        embed = discord.Embed(title="Strikes", color=discord.Color.dark_red())
        sm = self.cog.server_manager
        if self.selected_id is not None:
            user = self.cog.bot.get_user(self.selected_id)
            lines = [f"**{user.name if user else 'Unknown User'}** (`{self.selected_id}`)"]
            for strike in sm.active_strikes(self.selected_id):
                lines.append(f"• `{strike['name']}` (`{strike['pid']}`) — refused <t:{int(strike['at'])}:D>, "
                             f"expires <t:{int(strike['at'] + STRIKE_LIFETIME_SECONDS)}:D>")
            lines.append("\nUse 'Remove' to remove all of this account's strikes. A block they "
                         "caused stays until you lift it under Users.")
            embed.description = "\n".join(lines)
            return embed
        embed.description = (
            f"Accounts with strikes: **{len(self._records())}**\n\n"
            "A strike lands when one of an account's profiles is Refused by its content rating "
            f"-- once per profile -- and lasts {STRIKE_LIFETIME_SECONDS // 86400} days. At "
            f"{STRIKE_THRESHOLD} the account is blocked automatically, with no end date, until "
            "you lift it. Clear Refusal under a profile's Content Safety removes its strike. "
            "The account sees its strike count in `/settings`.")
        return embed

    async def update_display(self):
        await self.original_interaction.edit_original_response(view=self.framed(self._get_embed()))


#: Read at import, which is boot: close enough for an uptime line.
_STARTED_AT = time.time()

#: How often an open Stats → Overview repaints itself.
_OVERVIEW_REFRESH_SECONDS = 30

UNREGISTERED_LABEL = "⚠️ Not registered"


UserRow = Tuple[int, Optional[str], int, int, Optional[float]]


def _user_row(name: str) -> UserRow:
    """(id, provider, personal, borrowed, joined) for one user directory. Run off the loop.

    `joined` is `about.registered_at`, else the directory's birth time (None if the
    filesystem will not say) -- the case for everyone who registered before the stamp.

    `provider` is None for a directory that predates `/start` -- data, but never registered,
    so locked out of creating more until they run it. Listed, not skipped: a mod who cannot
    see them cannot tell them why.

    `is_registered`'s test against the raw `index.json`, never `_get_user_index`: that
    caches each one, pushing every active user out of the LRU, and may repair -- a
    stats screen must not write.
    """
    index = IOManager.read_json(os.path.join(USERS_DIR, name, "index.json"))
    if not isinstance(index, dict):
        index = {}
    about = index.get("about")
    about = about if isinstance(about, dict) else {}
    provider = about.get("provider")
    return (int(name), provider if provider in PROVIDER_CHOICES else None,
            len(index.get("personal") or {}), len(index.get("borrowed") or {}),
            about.get("registered_at") or birth_time(os.path.join(USERS_DIR, name)))


def _scan_users() -> List[UserRow]:
    """`_user_row` for every user directory. Run off the loop."""
    if not os.path.isdir(USERS_DIR):
        return []
    return [_user_row(name) for name in os.listdir(USERS_DIR) if name.isdigit()]


def _find_user_row(user_id: int) -> Optional[UserRow]:
    """One user's row, or None when the instance holds nothing for them. Run off the loop."""
    return _user_row(str(user_id)) if os.path.isdir(os.path.join(USERS_DIR, str(user_id))) else None


def _last_written(dirs: Dict[int, str]) -> Dict[int, float]:
    """Channel -> when its session log was last written, for each that has one. Run off
    the loop. The log outlives a restart, where `session_last_accessed` does not."""
    out = {}
    for channel_id, folder in dirs.items():
        times = [os.path.getmtime(p) for p in (os.path.join(folder, "session_log.json.gz"),
                                                os.path.join(folder, "session_log.hot.json.gz"))
                 if os.path.exists(p)]
        if times:
            out[channel_id] = max(times)
    return out


def _date(snowflake: int) -> str:
    # The viewer's date, as the <t:R> beside it is: a strftime here is UTC's, a day out for half the world.
    return f"<t:{int(discord.utils.snowflake_time(snowflake).timestamp())}:d>"


def _plural(n: int, word: str) -> str:
    return f"`{n}` {word}{'' if n == 1 else 's'}"


def _block_line(entry: Optional[Dict], label: Optional[str]) -> str:
    """A block record as one line of a detail page; the Blacklist tab has the rest."""
    if not entry:
        return "Not blocked"
    if record_lifted(entry):
        return "Block lifted, record kept"
    until = f" until <t:{int(entry['until'])}:R>" if entry.get("until") else ""
    reason = f" — {entry['reason']}" if entry.get("reason") else ""
    return f"⛔ **{label or 'Blocked'}**{until}{reason}"


#: Rows per Servers/Users page: within a select's 25, and ~3.8k of an embed's 4096 with
#: every server name at the 100-character maximum.
_LIST_ROWS = 20
#: Session lines per page of a server's detail, at ~150 characters a line.
_SESSION_ROWS = 15
#: Each list's orders, the first its default. Cycled by the sort button.
_SORTS = {"Servers": ("Newest", "Most sessions", "Most members"),
          "Users": ("Most profiles", "Newest"),
          "Subscribed Users": ("Newest", "Most used")}


def _count_chatters(sm, now: float) -> str:
    """Who has spoken in the server session logs still on disk: counts only, no ids or text.
    Decrypts every log, so it runs off the loop and only when asked for. Logs are trimmed
    and idle ones deleted, so "ever" is a floor. Global Chat is not counted."""
    last_seen: Dict[str, float] = {}
    servers: Dict[str, set] = {}
    unreadable = 0
    for path in pathlib.Path(SERVERS_DIR).glob("*/sessions/*/*/session_log.json.gz"):
        hot_path = path.with_name("session_log.hot.json.gz")
        try:
            cold = sm._decode_session_file(path)
            hot = sm._decode_session_file(hot_path) if hot_path.exists() else None
            log, _ = sm._reconcile_log_segments(cold, hot)
        except Exception:
            unreadable += 1
            continue
        for turn in log or ():
            user = str(turn.get("speaker_pid", ""))
            if not turn.get("is_user") or not user.isdigit():
                continue
            # Dated by the message's snowflake; a whisper has none and counts as undated.
            sent = max((discord.utils.snowflake_time(m).timestamp()
                        for m in turn.get("message_ids") or ()), default=0)
            last_seen[user] = max(sent, last_seen.get(user, 0))
            servers.setdefault(path.parents[3].name, set()).add(user)

    registered = {str(row[0]) for row in _scan_users() if row[1]}
    recent = lambda days: sum(now - seen <= days * 86400 for seen in last_seen.values())
    per_server = ", ".join(map(str, sorted(map(len, servers.values()), reverse=True)))
    return (f"**People who have chatted:** `{len(last_seen)}`\n"
            f"In the last 30 days `{recent(30)}` · last 7 days `{recent(7)}`\n"
            f"Of them registered `{len(last_seen.keys() & registered)}` of `{len(registered)}` registered\n"
            f"**Servers with any chat:** `{len(servers)}`\n"
            f"Chatters in each: {per_server[:3000] or 'none'}"
            + (f"\nLogs that would not read: `{unreadable}`" if unreadable else "")
            + "\n-# From session logs still kept, so a minimum. Global Chat is not counted.")


class ModCuratedModelsModal(ui.Modal, title="Subscription Models"):
    """The text models every MimicAI subscription runs, one OpenRouter ID a line, in order:
    System Models' Swap model on its Subscription Models tab. Kept as the tab's `models`
    (`subscription_curated`): empty, or the shipped list, is none."""
    models_input = ui.TextInput(
        label="OpenRouter model IDs, one a line", style=discord.TextStyle.paragraph,
        required=False, max_length=2000,
        placeholder="First: the default Primary. Second: the default Fallback. Empty: the shipped list.")

    def __init__(self, view):
        super().__init__()
        self.parent_view = view
        self.models_input.default = "\n".join(
            m.removeprefix("OPENROUTER/") for m in subscription_curated(view.cog, "primary_model"))

    async def on_submit(self, i: discord.Interaction):
        cog = self.parent_view.cog
        ids = list(dict.fromkeys(line.strip().removeprefix("OPENROUTER/")
                                 for line in self.models_input.value.splitlines() if line.strip()))
        catalogue = cog.api_service.catalogue
        # Unknown, trains on prompts, or not a text model. An unsynced catalogue judges nothing.
        refused = [m for m in ids if (catalogue.models and m not in catalogue.models)
                   or not catalogue.open_to_all(m) or not catalogue.outputs_text_only(m)]
        if refused or len(ids) >= DROPDOWN_MAX_OPTIONS:
            why = (f"Not saved: {', '.join(f'`{m}`' for m in refused)[:1500]} "
                   "isn't an OpenRouter text model that some host serves without training on prompts."
                   if refused else f"Not saved: a profile's dropdown holds {DROPDOWN_MAX_OPTIONS - 1} at most.")
            await i.response.send_message(embed=text_embed(why), ephemeral=True)
            return
        chosen = [f"OPENROUTER/{m}" for m in ids]
        view = self.parent_view
        view._put_settings({"models": chosen if chosen and tuple(chosen) != SUBSCRIPTION_TEXT_MODELS else None})
        view._prune_pins()
        view._build_view()
        await i.response.edit_message(**view._picker_render())


class ModFindModal(ui.Modal, title="Find by ID"):
    id_input = ui.TextInput(label="Server, user or channel ID", required=True, max_length=25)

    def __init__(self, view):
        super().__init__()
        self.parent_view = view

    async def on_submit(self, i: discord.Interaction):
        raw = self.id_input.value.strip()
        found = self.parent_view._resolve_id(int(raw)) if raw.isdigit() else None
        if found is None:
            await i.response.send_message(embed=text_embed(
                f"Nothing on this instance answers to `{raw[:25]}`: not a server the bot is in "
                "or holds data for, a session's channel, or a user it knows."), ephemeral=True)
            return
        await self.parent_view.open_detail(i, *found)


class ModReadyMadeModal(ui.Modal, title="Ready-Made Character"):
    name_input = ui.TextInput(label="Your profile's name (blank for none)", required=False,
                              max_length=100)

    def __init__(self, cog):
        super().__init__()
        self.cog = cog
        pid = cog.system_models.get(READY_MADE_KEY)
        if pid:
            owner = int(defaultConfig.DISCORD_OWNER_ID)
            self.name_input.default = cog.profile_manager._get_name_from_pid(owner, pid)

    async def on_submit(self, i: discord.Interaction):
        owner = int(defaultConfig.DISCORD_OWNER_ID)
        name = self.name_input.value.strip().lower()
        if not name:
            self.cog.system_models.pop(READY_MADE_KEY, None)
            text = "`/start` now hands out the Library's most borrowed character."
        else:
            pid = self.cog.profile_manager._get_pid_from_name(owner, name)
            index = self.cog.profile_manager._get_user_index(owner)
            # Converting leaves both: the System one is meant, and the refusal says to rename.
            pid = index.get("system", {}).get(name, pid)
            refusal = self.cog.sharing.ready_made_refusal(pid) if pid else "You have no profile by that name."
            if refusal:
                await i.response.send_message(embed=text_embed(refusal), ephemeral=True)
                return
            self.cog.system_models[READY_MADE_KEY] = pid
            text = f"`/start` now hands out `{name}`."
        self.cog.server_manager._save_system_models()
        await i.response.send_message(embed=text_embed(text), ephemeral=True)


class ModStatsView(ModBaseView):
    """The instance at a glance, its servers and users as lists, and a page for any one of
    them -- picked from a list, from another detail page, or by ID.

    Detail pages stack in `trail`: Back returns to the page that opened this one, and
    finally to the list page the first was picked from. Nothing here writes, bar the
    controls that say so.
    """

    CATEGORIES = ("Overview", "Servers", "Users", "Subscribed Users")

    def __init__(self, cog, interaction, target_user_id: Optional[int] = None):
        super().__init__(cog, interaction, "stats", target_user_id=target_user_id)
        self.selected_category = "Overview"
        self.current_page = 0
        self.sort = {category: orders[0] for category, orders in _SORTS.items()}
        #: ("guild" | "user", id) for each open detail page, the visible one last.
        self.trail: List[Tuple[str, int]] = []
        self._list_page = 0
        # Read from disk when Users is first opened, not on every /mod.
        self._users: Optional[List[UserRow]] = None
        # Read as a detail page opens, so a repaint (a page turn, Back) reads nothing.
        self._user_rows: Dict[int, Optional[UserRow]] = {}
        self._names: Dict[int, str] = {}
        self._last_active: Dict[int, float] = {}
        self._refresher: Optional[asyncio.Task] = None
        self._build_view()

    # --- reading ------------------------------------------------------------------

    def _name(self, user_id) -> str:
        if not user_id:
            return "?"
        user = self.cog.bot.get_user(int(user_id))
        return self._names.get(int(user_id)) or (user.name if user else str(user_id))

    def _who(self, user_id) -> str:
        name = self._name(user_id)
        return f"**{name}** (`{user_id}`)" if name != str(user_id) else f"`{user_id}`"

    def _sessions_by_guild(self) -> Dict[int, List[int]]:
        """Server id -> its session channels. Through `_session_server`, so an archived
        thread counts under the server its blueprint is filed in; `get_channel` loses it."""
        by_guild: Dict[int, List[int]] = {}
        for channel_id in self.cog.multi_profile_channels:
            home = self.cog.session_manager._session_server(channel_id)
            if home:
                by_guild.setdefault(int(home), []).append(channel_id)
        return by_guild

    def _resolve_id(self, ident: int) -> Optional[Tuple[str, int]]:
        """What a pasted ID names: a server, a session's channel (as its server), a cached
        channel (likewise), or a user. None when the instance knows none of them."""
        bot = self.cog.bot
        if bot.get_guild(ident) or os.path.isdir(os.path.join(SERVERS_DIR, str(ident))):
            return "guild", ident
        if ident in self.cog.multi_profile_channels:
            home = self.cog.session_manager._session_server(ident)
            if home:
                return "guild", int(home)
        guild = getattr(bot.get_channel(ident), "guild", None)
        if guild:
            return "guild", guild.id
        if bot.get_user(ident) or os.path.isdir(os.path.join(USERS_DIR, str(ident))):
            return "user", ident
        return None

    async def open_detail(self, i: discord.Interaction, kind: str, ident: int):
        """Push a detail page and paint it, reading what it shows first, off the loop.
        A page already on the trail is returned to, so a server → owner → server round
        trip cannot grow it."""
        await i.response.defer()
        if not self.trail:
            self._list_page = self.current_page
        if (kind, ident) in self.trail:
            del self.trail[self.trail.index((kind, ident)):]
        self.trail.append((kind, ident))
        self.current_page = 0
        if kind == "user":
            await self._load_user(ident)
            channels = [ch for ch, s in self.cog.multi_profile_channels.items()
                        if s.config.owner_id == ident]
        else:
            channels = self._sessions_by_guild().get(ident, [])
        await self._load_last_active(channels)
        self._build_view()
        await self.update_display()

    async def _load_user(self, user_id: int):
        if user_id not in self._user_rows:
            self._user_rows[user_id] = await asyncio.to_thread(_find_user_row, user_id)
        if user_id not in self._names and self.cog.bot.get_user(user_id) is None:
            try:
                self._names[user_id] = (await self.cog.bot.fetch_user(user_id)).name
            except discord.HTTPException:
                pass

    async def _load_last_active(self, channels: List[int]):
        """The later of the log's last write and the last trigger this process saw."""
        sm = self.cog.session_manager
        dirs = {}
        for channel_id in channels:
            session = self.cog.multi_profile_channels.get(channel_id)
            try:
                dirs[channel_id] = str(sm._get_session_dir_path(
                    (channel_id, None, None), session.config.type if session else "multi"))
            except ValueError:
                pass
        written = await asyncio.to_thread(_last_written, dirs)
        for channel_id in channels:
            seen = max(written.get(channel_id, 0), self.cog.session_last_accessed.get(channel_id, 0))
            if seen:
                self._last_active[channel_id] = seen

    # --- controls -----------------------------------------------------------------

    def _build_view(self):
        self.clear_items()
        if self.trail:
            self._build_detail()
        else:
            self._build_list()
        self._add_nav_buttons()

    async def _repaint(self, i: discord.Interaction):
        self._build_view()
        await i.response.edit_message(view=self.framed(self._get_embed()))

    def _add_find_button(self, row: int):
        async def find_cb(i: discord.Interaction):
            await i.response.send_modal(ModFindModal(self))
        add_button(self, "Find by ID…", find_cb, row=row, emoji="🔎")

    def _build_list(self):
        cat_opts = [discord.SelectOption(label=cat, value=cat, default=(cat == self.selected_category))
                    for cat in self.CATEGORIES
                    if cat != "Subscribed Users" or self.cog.subscriptions.enabled]

        async def cat_cb(i: discord.Interaction):
            await i.response.defer()
            self.selected_category = i.data['values'][0]
            self.current_page = 0
            if self.selected_category == "Users" and self._users is None:
                self._users = await asyncio.to_thread(_scan_users)
            self._build_view()
            await self.update_display()
        add_select(self, cat_opts, cat_cb, placeholder="Select Category...", row=0)

        category = self.selected_category
        if category == "Overview":
            self._add_find_button(1)
            self._add_wipe_button(1)

            async def chatters_cb(i: discord.Interaction):
                await i.response.defer(ephemeral=True, thinking=True)
                text = await asyncio.to_thread(_count_chatters, self.cog.session_manager, time.time())
                await i.followup.send(embed=text_embed(text), ephemeral=True)
            add_button(self, "Count Chatters", chatters_cb, row=1, emoji="💬")

            async def ready_cb(i: discord.Interaction):
                await i.response.send_modal(ModReadyMadeModal(self.cog))
            add_button(self, "Ready-Made Character", ready_cb, row=1, emoji="🎭")
            return

        rows = self._rows()
        num_pages = max(1, -(-len(rows) // _LIST_ROWS))
        self.current_page = min(self.current_page, num_pages - 1)
        page = rows[self.current_page * _LIST_ROWS:(self.current_page + 1) * _LIST_ROWS]
        kind = "guild" if category == "Servers" else "user"
        if page:
            async def pick_cb(i: discord.Interaction):
                await self.open_detail(i, kind, int(i.data['values'][0]))
            add_select(self, [discord.SelectOption(label=label[:100], value=str(rid),
                                                   description=desc[:100])
                              for rid, _line, label, desc in page],
                       pick_cb, row=1, placeholder=f"Inspect a {'server' if kind == 'guild' else 'user'}...")

        self._add_page_controls(num_pages, 2)
        orders = _SORTS[category]
        following = orders[(orders.index(self.sort[category]) + 1) % len(orders)]

        async def sort_cb(i: discord.Interaction):
            self.sort[category] = following
            self.current_page = 0
            await self._repaint(i)
        add_button(self, f"{following} ▶", sort_cb, row=2)
        self._add_find_button(2)
        if category == "Subscribed Users":
            async def curated_cb(i: discord.Interaction):
                view = ModSystemModelsView(self.cog, self.original_interaction, self.target_user_id,
                                           category="subscription")
                await i.response.edit_message(**view._picker_render())
            add_button(self, "Subscription Models…", curated_cb, row=3, emoji="⭐")
            paused = self.cog.subscriptions.paused

            async def pause_cb(i: discord.Interaction):
                problem = await self.cog.subscriptions.set_paused(not paused)
                await self._repaint(i)
                if problem:
                    await i.followup.send(embed=text_embed(problem), ephemeral=True)
            add_button(self, "Resume Sales" if paused else "Pause New Sales", pause_cb, row=3,
                       emoji="▶️" if paused else "⏸️",
                       style=discord.ButtonStyle.success if paused else discord.ButtonStyle.secondary)

    def _build_detail(self):
        kind, ident = self.trail[-1]

        async def back_cb(i: discord.Interaction):
            self.trail.pop()
            self.current_page = 0 if self.trail else self._list_page
            await self._repaint(i)
        add_button(self, "◀ Back", back_cb, row=0)
        self._add_find_button(0)
        if kind == "user" and self.cog.subscriptions.enabled:
            async def subscription_cb(i: discord.Interaction):
                view = ModSubscriptionView(self.cog, ident)
                await i.response.send_message(view=view.framed(view.embed()), ephemeral=True)
            add_button(self, "Subscription", subscription_cb, row=0, emoji="⭐")
        if kind == "guild":
            self._build_guild(ident)
        else:
            self._build_user(ident)

    def _blacklist_modal(self, modal_cls, arg, mode: str, ident: int):
        """A block modal with the ID filled in. Lands on the Blacklist tab with the new
        record open, where its reason, Ban Effects and Remove already live."""
        blacklist = ModBlacklistView(self.cog, self.original_interaction,
                                     target_user_id=self.target_user_id)
        blacklist.mode = mode
        modal = modal_cls(blacklist, arg)
        (modal.guild_id_input if mode == "guilds" else modal.user_id_input).default = str(ident)
        return modal

    def _build_guild(self, gid: int):
        guild = self.cog.bot.get_guild(gid)
        channels = self._sessions_by_guild().get(gid, [])
        num_pages = max(1, -(-len(channels) // _SESSION_ROWS))
        self.current_page = min(self.current_page, num_pages - 1)
        self._add_page_controls(num_pages, 1)

        entry = self.cog.server_manager.guild_block_entry(gid)
        if entry and not record_lifted(entry):
            async def lift_cb(i: discord.Interaction):
                self.cog.server_manager.unblock_guild(gid)
                await self._repaint(i)
            add_button(self, "Lift Block", lift_cb, row=2, style=discord.ButtonStyle.success)
        else:
            for action in GUILD_BLOCK_ACTIONS:
                async def block_cb(i: discord.Interaction, action=action):
                    await i.response.send_modal(
                        self._blacklist_modal(ModBlockGuildModal, action, "guilds", gid))
                add_button(self, "Block (Leave)" if action == GUILD_BLOCK_LEAVE
                           else "Block (Quarantine)", block_cb, row=2,
                           style=discord.ButtonStyle.danger)

        name = guild.name if guild else f"server {gid}"

        async def suspend_cb(i: discord.Interaction):
            async def confirm(confirm_i: discord.Interaction):
                await confirm_i.response.edit_message(view=panel(
                    text_embed(f"Suspending {_plural(len(channels), 'session')} in **{name}**...")))
                sm = self.cog.session_manager
                done = 0
                for channel_id in channels:
                    if await sm.suspend_channel_session(channel_id):
                        done += 1
                    await asyncio.sleep(0)    # yield between channels, as suspend_all_sessions does
                sm._save_multi_profile_sessions()    # once: it rewrites every server index
                await confirm_i.edit_original_response(
                    view=closed_panel(f"**Suspended {_plural(done, 'session')} in {name}.**"))
                self._build_view()
                await self.update_display()

            await i.response.send_message(
                view=build_confirm_view("Suspend Sessions", confirm, i).framed(
                    text_embed(f"**Suspend every session in {name}?**\n"
                               f"{_plural(len(channels), 'session')} torn down exactly as `/end` "
                               "does: chat logs deleted, child bots told to drop the channel. "
                               "Profiles, memories and settings are untouched.\n\nThis cannot be undone.")),
                ephemeral=True)
        add_button(self, f"Suspend Sessions ({len(channels)})", suspend_cb, row=2,
                   style=discord.ButtonStyle.danger, disabled=not channels)

        roles: Dict[int, List[str]] = {}
        if guild and guild.owner_id:
            roles[guild.owner_id] = ["Server owner"]
        owned = Counter(self.cog.multi_profile_channels[ch].config.owner_id for ch in channels)
        for uid, n in owned.most_common():
            if uid:
                roles.setdefault(int(uid), []).append(f"owns {n} session{'' if n == 1 else 's'} here")
        if roles:
            async def person_cb(i: discord.Interaction):
                await self.open_detail(i, "user", int(i.data['values'][0]))
            add_select(self, [discord.SelectOption(label=self._name(uid)[:100], value=str(uid),
                                                   description=" · ".join(r)[:100])
                              for uid, r in list(roles.items())[:DROPDOWN_MAX_OPTIONS]],
                       person_cb, row=3, placeholder="Inspect a person...")

    def _build_user(self, uid: int):
        known = self._user_rows.get(uid) is not None

        async def profiles_cb(i: discord.Interaction):
            await i.response.defer()
            await ModProfilesView(self.cog, self.original_interaction, target_user_id=uid).update_display()
        add_button(self, "Manage Profiles ▸", profiles_cb, row=2,
                   style=discord.ButtonStyle.primary, disabled=not known)

        entry = self.cog.server_manager.blacklist_entry(uid)
        if entry and not record_lifted(entry):
            async def lift_cb(i: discord.Interaction):
                self.cog.server_manager.unblock_user(uid)
                await self._repaint(i)
            add_button(self, "Lift Block", lift_cb, row=2, style=discord.ButtonStyle.success)
        else:
            for scope in BLACKLIST_SCOPES:
                async def block_cb(i: discord.Interaction, scope=scope):
                    await i.response.send_modal(
                        self._blacklist_modal(ModBlockUserModal, scope, "users", uid))
                add_button(self, f"Block ({BLACKLIST_SCOPE_LABELS[scope]})", block_cb, row=2,
                           style=discord.ButtonStyle.danger)

        async def effects_cb(i: discord.Interaction):
            await i.response.send_message(
                view=ModBanEffectsView(self.cog, uid).framed(text_embed(
                    f"Effects to apply for `{uid}`. None of these is undone by unblocking them.")),
                ephemeral=True)
        add_button(self, "Ban Effects...", effects_cb, row=2)

        servers = {g.id: "Server owner" for g in self.cog.bot.guilds if g.owner_id == uid}
        for gid, chs in self._sessions_by_guild().items():
            n = sum(self.cog.multi_profile_channels[ch].config.owner_id == uid for ch in chs)
            if n:
                servers[gid] = " · ".join(filter(None, (servers.get(gid),
                                                        f"owns {n} session{'' if n == 1 else 's'}")))
        if servers:
            async def server_cb(i: discord.Interaction):
                await self.open_detail(i, "guild", int(i.data['values'][0]))
            options = []
            for gid, why in list(servers.items())[:DROPDOWN_MAX_OPTIONS]:
                guild = self.cog.bot.get_guild(gid)
                options.append(discord.SelectOption(label=(guild.name if guild else str(gid))[:100],
                                                    value=str(gid), description=why[:100]))
            add_select(self, options, server_cb, row=3, placeholder="Inspect a server...")

    def _add_wipe_button(self, row: int):
        """Instance-wide `/end`.

        The per-channel command only reaches the channel it is typed in, so recovering
        from a bad deploy meant visiting every session by hand. This runs the same
        teardown across every channel the bot holds a session for.
        """
        live = len(self.cog.multi_profile_channels)
        # Never disabled at zero live sessions: the disk sweep still has work to do
        # when every session is dehydrated or its channel has gone uncached.
        async def wipe_cb(i: discord.Interaction):
            async def confirm(confirm_i: discord.Interaction):
                await confirm_i.response.edit_message(
                    view=panel(text_embed(f"Suspending `{live}` session(s) across every server...")))
                channels, guilds, swept = await self.cog.session_manager.suspend_all_sessions()
                await confirm_i.edit_original_response(
                    view=closed_panel(f"**Global suspend complete.**\n"
                             f"• Live sessions suspended: `{channels}`\n"
                             f"• Servers affected: `{guilds}`\n"
                             f"• Session log directories removed: `{swept}`\n\n"
                             "Every channel is now silent until a session is configured again."))
                # The button's count is now stale -- repaint the dashboard rather than
                # leave a live-looking control behind on it.
                self._build_view()
                await self.update_display()

            await i.response.send_message(
                view=build_confirm_view("Wipe Every Session", confirm, i).framed(text_embed(
                f"**Suspend every session on this instance?**\n"
                f"`{live}` live channel session(s) will be torn down exactly as `/end` does: "
                "chat logs deleted, child bots told to drop the channel, Freewill triggers "
                "disabled. Any session log left on disk for a channel the bot can no longer "
                "see is swept too. Profiles, memories and settings are untouched.\n\n"
                "This cannot be undone.")), ephemeral=True)
        add_button(self, f"Wipe All Sessions ({live})", wipe_cb, style=discord.ButtonStyle.danger,
                   row=row)

    # --- rendering ----------------------------------------------------------------

    def _rows(self) -> List[Tuple[int, str, str, str]]:
        """(id, line, option label, option description) per row of the open list, in its
        current order."""
        out = []
        if self.selected_category == "Servers":
            now = discord.utils.utcnow()
            counts = {gid: len(chs) for gid, chs in self._sessions_by_guild().items()}
            key = {"Newest": lambda g: (g.me and g.me.joined_at) or now,
                   "Most sessions": lambda g: counts.get(g.id, 0),
                   "Most members": lambda g: g.member_count or 0}[self.sort["Servers"]]
            for j, guild in enumerate(sorted(self.cog.bot.guilds, key=key, reverse=True), start=1):
                joined = guild.me.joined_at.strftime("%d/%m/%Y") if (guild.me and guild.me.joined_at) else "Unknown"
                members, sessions = guild.member_count or "?", counts.get(guild.id, 0)
                out.append((guild.id,
                            f"{j}. **{guild.name}** · `{guild.id}`\n"
                            f"Members `{members}` · Sessions `{sessions}` · Joined `{joined}`",
                            guild.name, f"{sessions} sessions · {members} members · joined {joined}"))
            return out

        if self.selected_category == "Subscribed Users":
            key = ((lambda item: item[1].get("since", 0)) if self.sort["Subscribed Users"] == "Newest"
                   else (lambda item: used_share(item[1])))
            for j, (uid, row) in enumerate(sorted(self.cog.subscriptions.everyone().items(),
                                                  key=key, reverse=True), start=1):
                user = self.cog.bot.get_user(int(uid))
                name, summary = user.name if user else "Unknown User", row_summary(row)
                when = (f" · cancelled, ends <t:{int(row['ends'])}:d>" if row.get("ends")
                        else f" · since <t:{int(row.get('since', 0))}:d>")
                out.append((int(uid), f"{j}. **{name}** · `{uid}`\n{summary}{when}", name, summary))
            return out

        key = ((lambda r: (r[2], r[3])) if self.sort["Users"] == "Most profiles"
               else (lambda r: r[4] or 0))
        for j, (uid, provider, personal, borrowed, joined) in enumerate(
                sorted(self._users or [], key=key, reverse=True), start=1):
            user = self.cog.bot.get_user(uid)
            when = (datetime.datetime.fromtimestamp(joined, datetime.timezone.utc).strftime("%d/%m/%Y")
                    if joined else "Unknown")
            plan = PROVIDER_CHOICES.get(provider, UNREGISTERED_LABEL)
            out.append((uid,
                        f"{j}. **{user.name if user else 'Unknown User'}** · `{uid}`\n"
                        f"{plan} · Personal `{personal}` · Borrowed `{borrowed}` · Joined `{when}`",
                        user.name if user else str(uid),
                        f"{plan} · {personal} personal · {borrowed} borrowed · joined {when}"))
        return out

    def _get_embed(self):
        if self.trail:
            kind, ident = self.trail[-1]
            return self._guild_embed(ident) if kind == "guild" else self._user_embed(ident)
        embed = discord.Embed(title="MimicAI Statistics", color=discord.Color.gold())
        if self.selected_category == "Overview":
            return self._overview(embed)
        rows = self._rows()
        start = self.current_page * _LIST_ROWS
        embed.description = ("\n\n".join(line for _id, line, _l, _d in rows[start:start + _LIST_ROWS])
                             or {"Servers": "No server data available.",
                                 "Subscribed Users": "Nobody subscribes yet."}.get(self.selected_category,
                                                                                   "No users."))
        embed.set_footer(text=f"Sorted by {self.sort[self.selected_category].lower()} · "
                              "pick one below to inspect it")
        if self.selected_category == "Users" and self._users is not None:
            embed.add_field(name="Users", inline=False, value=self._users_summary())
        if self.selected_category == "Subscribed Users":
            self._subscriptions_fields(embed)
        return embed

    def _subscriptions_fields(self, embed: discord.Embed) -> None:
        subs = self.cog.subscriptions
        rows = subs.everyone().values()
        active = Counter(r.get("tier") for r in rows if r.get("status") == ACTIVE)
        value = (f"Active `{active.total()}` — "
                 + " · ".join(f"{tier_name(t)} `{active[t]}`" for t in SUBSCRIPTION_TIERS)
                 + f" · Lapsed `{len(rows) - active.total()}`")
        value += ("\n⏸️ **New sales paused.** Subscribers keep theirs, and can still manage and cancel."
                  if subs.paused else "\nNew sales open.")
        if subs.credit is not None:
            short = subs.credit < (subs.unused or 0)
            value += (f"\n{'⚠️ ' if short else ''}US${subs.credit:.2f} on the account, "
                      f"US${subs.unused or 0:.2f} of allowance unspent")
        embed.add_field(name="Subscriptions", value=value, inline=False)

    def _users_summary(self) -> str:
        by_provider = Counter(r[1] for r in self._users)
        unregistered = by_provider.pop(None, 0)
        return (f"Registered `{by_provider.total()}` — "
                + " · ".join(f"{PROVIDER_CHOICES[p]} `{n}`" for p, n in by_provider.most_common())
                + (f" · {UNREGISTERED_LABEL} `{unregistered}`" if unregistered else "") + "\n"
                f"Personal profiles `{sum(r[2] for r in self._users)}` · "
                f"Borrows `{sum(r[3] for r in self._users)}`")

    def _overview(self, embed: discord.Embed) -> discord.Embed:
        sm = self.cog.session_manager
        sessions = list(self.cog.multi_profile_channels.values())
        started = [s for s in sessions if sm.is_started(s)]
        clients = self.cog.child_bot_manager.clients.values()
        rss = rss_bytes()
        probe = loop_probe_snapshot()
        instance = (f"Up since <t:{int(_STARTED_AT)}:R>"
                    + (f" · Memory `{rss / 2**20:.0f} MB`" if rss else "")
                    + (f" (peak `{probe['rss_peak'] / 2**20:.0f} MB`)" if probe["enabled"] and probe["rss_peak"] else "")
                    + f"\nChild bots `{sum(c.is_ready() for c in clients)}` online of `{len(self.cog.child_bots)}`")
        if probe["enabled"]:
            instance += (f"\nLoop: worst stall `{probe['max_lag'] * 1000:.0f} ms`"
                         + (f" <t:{int(probe['max_lag_at'])}:R>" if probe["max_lag_at"] else "")
                         + f" · stalls `{probe['stalls']}` · critical `{probe['critical']}`")
        embed.add_field(name="Instance", inline=False, value=instance)

        embed.add_field(name="Sessions", inline=False, value=(
            f"`{len(sessions)}` configured · `{len(started)}` started · "
            f"`{sum(s.is_hydrated for s in sessions)}` in memory · "
            f"`{sum(bool(s.config.proactivity.get('enabled')) for s in started)}` proactive · "
            f"`{sum(s.runtime.is_running for s in sessions)}` replying now"))

        guilds = self.cog.bot.guilds
        week_ago = discord.utils.utcnow() - datetime.timedelta(days=7)
        embed.add_field(name="Reach", inline=False, value=(
            f"`{len(guilds)}` servers · `{sum(g.member_count or 0 for g in guilds):,}` members · "
            f"`{sum(bool(g.me and g.me.joined_at and g.me.joined_at > week_ago) for g in guilds)}` "
            "joined in the last 7 days"))
        embed.add_field(name="Setup, last 14 days", inline=False, value=self.cog.setup_counts.summary(14))

        busiest = sorted(self._sessions_by_guild().items(), key=lambda kv: len(kv[1]), reverse=True)[:3]
        if busiest:
            embed.add_field(name="Most sessions", inline=False, value="\n".join(
                f"**{getattr(self.cog.bot.get_guild(gid), 'name', gid)}** · `{len(chs)}` sessions · "
                f"`{getattr(self.cog.bot.get_guild(gid), 'member_count', '?')}` members"
                for gid, chs in busiest))

        records = self.cog.blacklist_records
        active = lambda section: sum(not record_lifted(e) for e in records.get(section, {}).values())
        embed.add_field(name="Moderation", inline=False, value=(
            f"Blocked users `{active('users')}` · Blocked servers `{active('guilds')}` · "
            f"Accounts with strikes `{len(records.get('strikes', {}))}`\n"
            "Review queue: **Profiles** tab"))

        embed.add_field(name="Users", inline=False, value=(
            self._users_summary() if self._users is not None
            else "Open **Users** to count them: it reads every account's index."))
        return embed

    def _guild_embed(self, gid: int) -> discord.Embed:
        guild = self.cog.bot.get_guild(gid)
        st = self.cog.storage_manager
        embed = discord.Embed(title=guild.name if guild else "Server not joined",
                              color=discord.Color.gold())
        lines = [f"`{gid}` · Created {_date(gid)}"]
        if guild:
            joined = guild.me.joined_at if guild.me else None
            lines.append(f"Owner {self._who(guild.owner_id)} · Members `{guild.member_count or '?'}`"
                         + (f" · Joined <t:{int(joined.timestamp())}:d> (<t:{int(joined.timestamp())}:R>)" if joined else ""))
            here = sum(c.get_guild(gid) is not None for c in self.cog.child_bot_manager.clients.values())
            lines.append(f"Child bots here `{here}` of `{len(self.cog.child_bots)}`")
        else:
            lines.append("The bot is not in this server. What it left on this instance is below.")

        holders = [f"{MODEL_PROVIDERS[p]} from {self._who(pointer[0])}"
                   for p in MODEL_PROVIDERS if (pointer := st._guild_key_pointer(gid, p))]
        if st.guild_has_text_key(gid):
            lines.append("Server key ✅ " + (", ".join(holders) or "assigned"))
        else:
            lines.append(("Server key ❌ the Google key is held back by its data policy"
                          if st.gemini_blocked_for_guild(gid) else "Server key ❌ none, so no session here can reply")
                         # A key saved and never assigned here: how often that is the cause.
                         + (" · the owner holds one, unassigned"
                            if guild and st.usable_key_slot(guild.owner_id, gid) else ""))
        entry = self.cog.server_manager.guild_block_entry(gid)
        lines.append(_block_line(entry, GUILD_BLOCK_LABELS.get((entry or {}).get("action"))))

        channels = sorted(self._sessions_by_guild().get(gid, []),
                          key=lambda ch: self._last_active.get(ch, 0), reverse=True)
        sessions = [self.cog.multi_profile_channels[ch] for ch in channels]
        sm = self.cog.session_manager
        started = [s for s in sessions if sm.is_started(s)]
        lines.append(f"\n**Sessions** `{len(sessions)}` · `{len(started)}` started · "
                     f"`{sum(s.is_hydrated for s in sessions)}` in memory · "
                     f"`{sum(bool(s.config.proactivity.get('enabled')) for s in started)}` proactive")
        start = self.current_page * _SESSION_ROWS
        for channel_id in channels[start:start + _SESSION_ROWS]:
            lines.append(self._session_line(channel_id, self.cog.multi_profile_channels[channel_id]))
        if not sessions:
            lines.append("*None.*")
        embed.description = "\n".join(lines)[:4096]
        embed.set_footer(text="Latest activity first · in memory = log loaded, evicted after 5 idle minutes")
        return embed

    def _session_line(self, channel_id: int, session: Session) -> str:
        channel = self.cog.bot.get_channel(channel_id)
        # Bold: a name like `🤖・┆chat` otherwise reads as two fields of this line.
        where = f"**#{channel.name}**" if channel else f"`{channel_id}`"
        cast = ", ".join(p.get("profile_name", "?") for p in session.profiles) or "*empty cast*"
        flags = [word for word, on in (
            ("draft", not self.cog.session_manager.is_started(session)),
            ("in memory", session.is_hydrated),
            ("proactive", (session.config.proactivity or {}).get("enabled")),
            ("replying", session.runtime.is_running)) if on]
        seen = self._last_active.get(channel_id)
        return (f"{where} · {self._name(session.config.owner_id)} · {cast[:80]}"
                + (f" · <t:{int(seen)}:R>" if seen else "")
                + "".join(f" · *{f}*" for f in flags))

    def _user_embed(self, uid: int) -> discord.Embed:
        row = self._user_rows.get(uid)
        embed = discord.Embed(title=self._name(uid), color=discord.Color.gold())
        lines = [f"`{uid}` · Account created {_date(uid)}"]
        if row:
            _, provider, personal, borrowed, joined = row
            when = f"<t:{int(joined)}:d>" if joined else "`Unknown`"
            lines.append(f"{PROVIDER_CHOICES.get(provider, UNREGISTERED_LABEL)} · Registered {when} · "
                         f"Personal `{personal}` · Borrowed `{borrowed}`")
        else:
            lines.append("No data on this instance: never registered, or deleted their data.")
        sm = self.cog.server_manager
        entry = sm.blacklist_entry(uid)
        lines.append(f"Strikes `{len(sm.active_strikes(uid))}` of `{STRIKE_THRESHOLD}` · "
                     + _block_line(entry, BLACKLIST_SCOPE_LABELS.get((entry or {}).get("scope"))))
        sub = self.cog.subscriptions.row(uid) if self.cog.subscriptions.enabled else None
        if sub:
            lines.append(f"Subscription: {row_summary(sub)}")

        owns = [g for g in self.cog.bot.guilds if g.owner_id == uid]
        if owns:
            lines.append("Owns " + ", ".join(f"**{g.name}**" for g in owns[:10])
                         + (f" and `{len(owns) - 10}` more" if len(owns) > 10 else ""))

        own = [(ch, s) for ch, s in self.cog.multi_profile_channels.items() if s.config.owner_id == uid]
        seated = sum(s.config.owner_id != uid and any(p.get("owner_id") == uid for p in s.profiles)
                     for s in self.cog.multi_profile_channels.values())
        lines.append(f"\n**Sessions** owns `{len(own)}` · has a character seated in `{seated}` more")
        for channel_id, session in own[:10]:
            home = self.cog.session_manager._session_server(channel_id)
            server = getattr(self.cog.bot.get_guild(int(home)) if home else None, "name", home or "?")
            lines.append(f"**{server}** › {self._session_line(channel_id, session)}")
        if len(own) > 10:
            lines.append(f"…and `{len(own) - 10}` more: inspect a server below")
        embed.description = "\n".join(lines)[:4096]
        return embed

    async def update_display(self):
        await self.original_interaction.edit_original_response(view=self.framed(self._get_embed()))
        if self._refresher is None:
            self._refresher = asyncio.create_task(self._refresh_overview())

    async def _refresh_overview(self):
        """Repaints Overview while it is on screen, until the view stops (timeout, or a tab
        switch). Everything Overview shows is in memory, so a tick reads no disk."""
        while not self.is_finished():
            await asyncio.sleep(_OVERVIEW_REFRESH_SECONDS)
            if self.is_finished() or self.trail or self.selected_category != "Overview":
                continue
            try:
                await self.original_interaction.edit_original_response(view=self.framed(self._get_embed()))
            except aiohttp.ClientError:
                continue  # a dropped connection, not an HTTP answer: the next tick tries again
            except discord.HTTPException:
                return  # the interaction token lapsed (15 minutes) or the panel was dismissed


class ModProfilesModal(ui.Modal, title="Enter User ID"):
    user_id_input = ui.TextInput(label="Discord User ID", required=True)
    def __init__(self, view):
        super().__init__()
        self.parent_view = view
    async def on_submit(self, i: discord.Interaction):
        uid_str = self.user_id_input.value.strip()
        if not uid_str.isdigit():
            await i.response.send_message(embed=text_embed("Invalid ID. Must be numeric."), ephemeral=True)
            return
        self.parent_view.target_user_id = int(uid_str)
        # Reset the page, or switching from a user with four pages of profiles to one
        # with a single page lands on an empty window.
        self.parent_view.current_page = 0
        self.parent_view._build_view()
        await i.response.edit_message(view=self.parent_view.framed(self.parent_view._get_embed()))

_MESSAGE_LINK = re.compile(r"https://(?:\w+\.)?discord(?:app)?\.com/channels/(?:\d+|@me)/(\d+)/(\d+)")


async def _posted_by_us(cog, message: discord.Message) -> bool:
    """Whether this bot, one of its channel webhooks or one of its child bots posted
    `message`. A signature is trusted for that alone: in anyone else's message it was
    copied, and says nothing about the words beside it."""
    if message.author.id == cog.bot.user.id or str(message.author.id) in cog.child_bots:
        return True
    if not message.webhook_id:
        return False
    if message.application_id and message.application_id == cog.bot.application_id:
        return True
    try:
        webhook = await cog.bot.fetch_webhook(message.webhook_id)
    except discord.HTTPException:
        return False
    return webhook.user is not None and webhook.user.id == cog.bot.user.id


_NOT_OURS = ("That message was not posted by this bot, its webhooks or its child bots. Any "
             "signature in it was copied and says nothing about the words beside it.")
#: How much of a traced message is quoted under the answer: enough to know it is the one.
_TRACE_QUOTE = 600


def message_texts(message) -> List[str]:
    """A message's words as posted: its content, or a Components V2 message's text displays
    in order. A Global Chat card is V2, so its token ends the last of them, its status line."""
    if message.content:
        return [message.content]
    texts = []

    def walk(components):
        for c in components:
            if isinstance(c, discord.TextDisplay):
                texts.append(c.content)
            walk(getattr(c, "children", ()))   # a container, a section, an action row

    walk(getattr(message, "components", ()))
    return texts


#: Most user messages `_before_it` lists, and how much of each.
_TRACE_BEFORE, _TRACE_BEFORE_CHARS = 5, 160


def _posted(cog, message: discord.Message) -> str:
    """Where, when and by what a message was posted: all of it on the message itself."""
    if message.webhook_id:
        by = "a webhook"
    elif str(message.author.id) in cog.child_bots:
        by = "a child bot"
    else:
        by = "the bot itself"
    guild, channel = message.guild, message.channel
    where = (f"{discord.utils.escape_markdown(guild.name)} · " if guild else "") + getattr(channel, "mention", "")
    when = f"<t:{int(message.created_at.timestamp())}:F>"
    if message.edited_at:
        when += f", edited <t:{int(message.edited_at.timestamp())}:R>"
    return f"**Posted:** {when} in {where} by {by} · [Jump]({message.jump_url})"


async def _before_it(cog, message: discord.Message) -> str:
    """The user messages logged just ahead of this reply, while the session still holds it.

    Not who it answered: the log does not say (`last_user_message_id`). A whisper is a
    typed turn and stays out, as it does from the audit's trace."""
    log = await cog._log_for_channel(message.channel.id)
    at = next((n for n, t in enumerate(log) if message.id in (t.get("message_ids") or ())),
              None) if isinstance(log, list) else None
    if at is None or log[at].get("is_user"):
        return ("**Before it:** the session no longer holds this message, so who it followed is "
                "not known. The log is purged after 30 idle days and by `/purge`.")
    before = []
    for turn in reversed(log[:at]):
        if turn.get("is_user"):
            if not turn.get("type") and turn.get("message_ids"):
                before.append(turn)
                if len(before) == _TRACE_BEFORE:
                    break
        elif before:
            break
    if not before:
        return "**Before it:** no user message is logged ahead of it."
    lines = []
    for turn in reversed(before):
        body = (split_turn(turn.get("content", "")) or (None, turn.get("content", ""), None))[1]
        said = " ".join(signatures.unsign(body).split())
        said = said if len(said) <= _TRACE_BEFORE_CHARS else said[:_TRACE_BEFORE_CHARS] + "…"
        url = message.channel.get_partial_message(int(turn["message_ids"][-1])).jump_url
        lines.append(f"• <@{turn.get('speaker_pid')}> ([↗]({url})): {said}")
    return ("**Before it:** the latest user messages ahead of the reply, oldest first. The log "
            "does not record which one it answered.\n" + "\n".join(lines))


async def trace_message(cog, link: str) -> Tuple[str, Optional[discord.Message], Optional[int]]:
    """`trace_signature` for a pasted message link; the message when it is ours to remove,
    quoted under the answer so what Delete Message would take is seen first; and who ran
    the character, when the signature named a real account."""
    m = _MESSAGE_LINK.search(link or "")
    if not m:
        return ("That is not a message link. In Discord, open the message's menu and choose "
                "Copy Message Link."), None, None
    try:
        channel = cog.bot.get_channel(int(m[1])) or await cog.bot.fetch_channel(int(m[1]))
        message = await channel.fetch_message(int(m[2]))
    except (discord.HTTPException, AttributeError) as e:
        return f"Could not fetch that message: {e}", None, None
    if not await _posted_by_us(cog, message):
        return _NOT_OURS, None, None
    text, runner = await _trace_runner(cog, message, posted_by_us=True)
    text += "\n" + _posted(cog, message) + "\n" + await _before_it(cog, message)
    quote = signatures.unsign("\n".join(message_texts(message))).strip()
    if quote:
        text += "\n>>> " + (quote if len(quote) <= _TRACE_QUOTE else quote[:_TRACE_QUOTE] + "…")
    return text, message, runner


async def trace_signature(cog, message: discord.Message, *, posted_by_us: bool = False) -> str:
    """Who ran the character behind `message`, and which profile, from its signature.
    The bot owner's alone: `/mod` -> Trace Message, or the owner's View Generation Trace."""
    return (await _trace_runner(cog, message, posted_by_us=posted_by_us))[0]


async def _trace_runner(cog, message: discord.Message, *, posted_by_us: bool = False
                        ) -> Tuple[str, Optional[int]]:
    """`trace_signature`'s answer, and the account it named: None when it named nobody."""
    if not posted_by_us and not await _posted_by_us(cog, message):
        return _NOT_OURS, None
    root = getattr(cog.fernet, "signing", None)
    texts = message_texts(message)
    found = root and texts and signatures.read(root, message.guild.id if message.guild else 0, texts[-1])
    unreadable = ("That message carries no signature this instance can read: it was sent before "
                  "signatures, is a placeholder, or was signed with another key.")
    if not found:
        return unreadable, None
    user_id, pid = found
    # The token carries no check of its own: one made with another key still reads as a
    # well-formed answer about 2% of the time. Discord settles it. A misread's user ID is
    # a random number, and about one in a billion of those is an account.
    note = ""
    try:
        cog.bot.get_user(user_id) or await cog.bot.fetch_user(user_id)
    except discord.NotFound:
        return unreadable, None
    except discord.HTTPException:
        # No `-# `: this also lands in an embed field, which shows the marker as typed.
        note = ("\n⚠️ Discord could not confirm that account just now, so this is unverified: "
                "a signature made with another key reads as an answer about 2% of the time. Try again.")
    what = await asyncio.to_thread(cog.profile_manager.describe_signature, user_id, pid)
    # Whose words these are, if not the runner's: the line ends the message, past the quote.
    credit = TRAILING_CREDIT.search(signatures.unsign(texts[-1]).removesuffix("\n\u200b"))
    if credit:
        note = f"\n**Credit on the message:** {credit[1]}{note}"
    return f"**Ran by:** <@{user_id}> ({user_id})\n**Profile:** `{pid}` -- {what}{note}", user_id


class ModTraceModal(ui.Modal, title="Trace a Message"):
    link_input = ui.TextInput(label="Message link", placeholder="https://discord.com/channels/...",
                              max_length=200)

    def __init__(self, cog, profiles_view):
        super().__init__()
        self.cog, self.profiles_view = cog, profiles_view

    async def on_submit(self, i: discord.Interaction):
        await i.response.defer(ephemeral=True, thinking=True)
        text, message, runner = await trace_message(self.cog, self.link_input.value)
        reply = ({"view": TraceTakedownView(self.cog, message, runner, self.profiles_view)
                  .framed(text_embed(text))} if message else {"embed": text_embed(text)})
        await i.followup.send(**reply, ephemeral=True)


class TraceTakedownView(PanelView):
    """Under a traced message: removes it as a moderator deleting it would, so its turn leaves
    the session log too (`on_turn_messages_deleted`). The report's 7 days (Terms, Section 3)
    from one screen. Pressed twice: the quote above it is what goes."""

    def __init__(self, cog, message: discord.Message, runner: Optional[int] = None, profiles_view=None):
        super().__init__(timeout=600)
        self.cog, self.message, self.armed = cog, message, False
        self.runner, self.profiles_view = runner, profiles_view
        self.button = add_button(self, "Delete Message", self._delete, emoji="🗑️",
                                 style=discord.ButtonStyle.danger)
        if runner and profiles_view:
            add_button(self, "Open Runner's Profiles", self._open_runner, emoji="👤")

    async def _open_runner(self, i: discord.Interaction):
        """The Profiles tab the trace began on, pointed at whoever ran the character."""
        await i.response.defer()
        view = self.profiles_view
        view.target_user_id, view.current_page = self.runner, 0
        view._build_view()
        try:
            await view.original_interaction.edit_original_response(view=view.framed(view._get_embed()))
        except discord.HTTPException:
            await i.followup.send(embed=text_embed(
                f"The Profiles tab has closed. Open /mod and enter `{self.runner}`."), ephemeral=True)
            return
        await i.followup.send(embed=text_embed(f"The Profiles tab now shows <@{self.runner}>."), ephemeral=True)

    async def _delete(self, i: discord.Interaction):
        if not self.armed:
            self.armed = True
            self.button.label = "Confirm: delete it"
            await i.response.edit_message(view=self)
            return
        await i.response.defer()
        channel = self.message.channel
        me = getattr(getattr(channel, "guild", None), "me", None)
        try:
            if me is not None and channel.permissions_for(me).manage_messages:
                await self.message.delete()
                gone = True
            else:
                # Without Manage Messages: through the webhook, or the child bot, that posted it.
                gone = await self.cog.generation_service._delete_own_message(channel, self.message.id)
        except discord.NotFound:
            gone = True
        except discord.HTTPException:
            gone = False
        # Only the delete goes: the runner's profiles stay a button away.
        self.remove_item(self.button)
        await i.edit_original_response(view=self)
        await i.followup.send(embed=text_embed(
            "Deleted. Its turn leaves the session log too." if gone else
            "Discord would not delete it. A moderator of that server can remove it."), ephemeral=True)


#: Why a refusal waits on the operator, as the Review Queue says it.
_REVIEW_WORDING = {"disputed": "second model disagreed", "unconfirmed": "second model could not answer",
                   "appealed": "owner appealed"}


class ModProfilesView(ModBaseView):
    def __init__(self, cog, interaction, target_user_id: Optional[int] = None):
        super().__init__(cog, interaction, "profiles", target_user_id=target_user_id)
        self.current_page = 0
        #: `refused_profiles`' rows -- (owner_id, name, listed at, why flagged, why a refusal
        #: awaits review) -- once Review Queue has
        #: been pressed. Read in a thread on the press: each entry is checked against its
        #: profile's own rating.
        self.refused_rows: Optional[List[Tuple[int, str, int, Optional[str], Optional[str]]]] = None
        self._build_view()

    def _resolve_profiles(self) -> List[str]:
        """Every profile name the moderated user can be managed through, sorted.

        System (class X) profiles are included: they live in the bot owner's own
        index, so this only ever yields any when the moderated user is the owner,
        but leaving them out made them unreachable from /mod entirely.
        """
        if not self.target_user_id:
            return []
        index = self.cog.profile_manager._get_user_index(self.target_user_id)
        names = set(index.get("personal", [])) | set(index.get("borrowed", [])) | set(index.get("system", []))
        return sorted(names)

    def _build_view(self):
        self.clear_items()
        
        async def enter_cb(i: discord.Interaction):
            await i.response.send_modal(ModProfilesModal(self))
        add_button(self, "Enter User ID", enter_cb, style=discord.ButtonStyle.success, row=0)

        if self.target_user_id and self.cog.subscriptions.enabled:
            async def subscription_cb(i: discord.Interaction):
                view = ModSubscriptionView(self.cog, self.target_user_id)
                await i.response.send_message(view=view.framed(view.embed()), ephemeral=True)
            add_button(self, "Subscription", subscription_cb, row=0, emoji="⭐")

        # Instance-wide maintenance, deliberately manual. Nothing runs this on boot:
        # it is a one-off baseline reset the operator performs once, which is why no
        # rating record carries a schema marker recording whether it has happened.
        async def reset_cb(i: discord.Interaction):
            async def confirm(confirm_i: discord.Interaction):
                await confirm_i.response.edit_message(
                    view=panel(text_embed("Resetting every content rating on this instance...")))
                counts = await asyncio.to_thread(
                    self.cog.content_rating.reset_all_content_ratings)

                delisted = counts["delisted"]
                lines = [
                    "**Reset complete.**",
                    f"• Profiles scanned: `{counts['scanned']}`",
                    f"• Reset to Unrated: `{counts['reset']}`",
                    f"• Borrowed profiles skipped: `{counts['skipped_borrowed']}`",
                    f"• Legacy `safety_level` fields stripped: `{counts['legacy_fields']}`",
                    f"• Public Library entries delisted: `{len(delisted)}`",
                ]
                if counts["errors"]:
                    lines.append(f"• ⚠️ Errors: `{counts['errors']}` (see the console log)")
                lines.append("\nEvery profile is now Unrated. Owners re-submit from "
                             "`/profile manage` -> Home -> Content Safety.")
                await confirm_i.edit_original_response(view=closed_panel("\n".join(lines)))

            await i.response.send_message(
                view=build_confirm_view("Reset Everything", confirm, i).framed(text_embed(
                "**Reset every content rating on this instance?**\n"
                "Every profile becomes **Unrated**, and the entire Public Library is delisted, "
                "because an Unrated profile cannot be published. Existing borrows keep working. "
                "A Not Allowed or Refused profile is held instead: it still runs nowhere until "
                "it is rated again.\n\n"
                "Owners re-submit their own profiles afterwards.\n\n"
                "This cannot be undone.")), ephemeral=True)
        add_button(self, "Reset All Content Ratings", reset_cb, style=discord.ButtonStyle.danger,
                   row=0)

        # Refusals awaiting review -- the second model disagreed or could not answer, or the
        # owner appealed -- and profiles no model gave a verdict for: the operator's review
        # queue. Opening one lands on its dashboard in mod view, where Content Safety offers
        # Clear or Uphold, or a verdict for a flagged one.
        async def refused_cb(i: discord.Interaction):
            await i.response.defer()
            self.refused_rows = await asyncio.to_thread(self.cog.content_rating.refused_profiles)
            self._build_view()
            await i.edit_original_response(view=self.framed(self._get_embed()))
        add_button(self, "Review Queue", refused_cb, style=discord.ButtonStyle.secondary,
                   row=0, emoji="⛔")

        # Who ran the character behind a message, from its signature (MESSAGE_SIGNATURES.md).
        async def trace_cb(i: discord.Interaction):
            await i.response.send_modal(ModTraceModal(self.cog, self))
        add_button(self, "Trace Message", trace_cb, row=0, emoji="🔍")

        if self.refused_rows:
            async def refused_sel(i: discord.Interaction):
                owner, _, pname = i.data['values'][0].partition(":")
                self.target_user_id = int(owner)
                await self._open_dashboard(i, pname, False)
            options = []
            for owner, name, at, flagged, review in self.refused_rows[:DROPDOWN_MAX_OPTIONS]:
                user = self.cog.bot.get_user(owner)
                day = f"{datetime.datetime.fromtimestamp(at, datetime.timezone.utc):%Y-%m-%d}"
                options.append(discord.SelectOption(
                    label=f"{name} — {user.name if user else owner}"[:100], value=f"{owner}:{name}",
                    emoji="⚠️" if flagged else "⛔",
                    description=(f"Flagged {day}: {flagged}" if flagged
                                 else f"Refused {day}: {_REVIEW_WORDING.get(review, review)}")[:100]))
            add_select(self, options, refused_sel, placeholder="Review a profile...", row=3)
        
        if self.target_user_id:
            index = self.cog.profile_manager._get_user_index(self.target_user_id)
            profiles = self._resolve_profiles()
            
            if profiles:
                num_pages = (len(profiles) - 1) // DROPDOWN_MAX_OPTIONS + 1
                if self.current_page >= num_pages: self.current_page = max(0, num_pages - 1)
                
                start = self.current_page * DROPDOWN_MAX_OPTIONS
                page_items = profiles[start : start + DROPDOWN_MAX_OPTIONS]
                
                options = [discord.SelectOption(label=p[:100], value=p[:100]) for p in page_items]
                async def sel_cb(i: discord.Interaction):
                    pname = i.data['values'][0]
                    await self._open_dashboard(i, pname, pname in index.get("borrowed", []))
                add_select(self, options, sel_cb, placeholder="Select a profile to manage...",
                           row=1)

                if num_pages > 1:
                    self._add_page_controls(num_pages, 2)

        self._add_nav_buttons()

    async def _open_dashboard(self, i: discord.Interaction, pname: str, is_borrowed: bool):
        """`pname`'s dashboard in a message of its own under this list, which stays to pick
        the next from. The list is redrawn after, for the owner a review pick switched to, and
        so the pick clears."""
        await i.response.defer(ephemeral=True, thinking=True)
        dashboard = await ProfileManageView(self.cog, i, pname, is_borrowed,
                                            target_user_id=self.target_user_id, is_mod_view=True).render()
        await i.edit_original_response(**INTO_V2, view=dashboard)
        self._build_view()
        await self.original_interaction.edit_original_response(view=self.framed(self._get_embed()))

    def _get_embed(self):
        embed = discord.Embed(title="Moderator Profile Dashboard", color=discord.Color.red())
        if self.refused_rows is not None:
            flagged = sum(1 for row in self.refused_rows if row[3])
            embed.add_field(
                name="⛔ Review queue",
                value=(f"**{len(self.refused_rows) - flagged}** refused and **{flagged}** flagged, "
                       "oldest first.\n⛔ One model found it sexualises a minor or a real "
                       "person, and the second disagreed or could not answer, or its owner "
                       "appealed. It runs nowhere; Uphold it under Content Safety to strike "
                       "it, or Clear it.\n⚠️ No rating "
                       "model gave a verdict; it stays Pending until you rate or refuse it there."
                       if self.refused_rows else "None awaiting review."),
                inline=False)
        if not self.target_user_id:
            embed.description = "Click the button below to enter a User ID to manage."
            return embed

        user = self.cog.bot.get_user(self.target_user_id)
        uname = user.name if user else "Unknown"
        profiles = self._resolve_profiles()
        if profiles:
            embed.description = (f"Managing User: **{uname}** (`{self.target_user_id}`)\n"
                                 f"**{len(profiles)}** profile(s). Select one below.")
        else:
            embed.description = (f"Managing User: **{uname}** (`{self.target_user_id}`)\n"
                                 "This user has no profiles — check the ID, or they have not "
                                 "created any yet.")
        return embed

    async def update_display(self):
        await self.original_interaction.edit_original_response(view=self.framed(self._get_embed()))

class ModSubscriptionView(PanelView):
    """The moderated user's MimicAI subscription: grant a tier, revoke it, reconcile everyone.

    A grant is how Phase 1 is tested live and how a subscription is comped. Each change
    reconciles that user at once (`SubscriptionStore.grant`), so the key exists, or is gone,
    by the time this repaints. Opened from `/mod` -> Profiles on a targeted user, and from a
    user's page in Stats (Subscribed Users lists everyone with a record).
    """

    def __init__(self, cog, user_id: int):
        super().__init__(timeout=300)
        self.cog, self.user_id = cog, user_id
        self.result: Optional[str] = None
        self._build()

    def embed(self) -> discord.Embed:
        subs = self.cog.subscriptions
        row, grant = subs.row(self.user_id) or {}, subs.grant_of(self.user_id)
        user = self.cog.bot.get_user(self.user_id)
        e = discord.Embed(title="MimicAI Subscription", colour=discord.Colour.gold(),
                          description=f"**{user.name if user else 'Unknown'}** (`{self.user_id}`)")
        if row:
            value = f"`{row.get('status', '?')}` since <t:{int(row.get('since', 0))}:d>, `{tier_name(row.get('tier'))}`"
            if row.get("ends"):
                value += f", cancelled: ends <t:{row['ends']}:d>"
            if row.get("period"):  # a refund's 7 days count from here
                value += f"\nThis period began <t:{int(row['period'])}:d>"
            if row.get("limit") is not None:
                used, available = period_usage(row)
                value += f"\nUS${used:.2f} used this period, of US${available:.2f}"
                if row.get("synced"):
                    value += f" (as of <t:{int(row['synced'])}:R>)"
            e.add_field(name="Record", value=value, inline=False)
        e.add_field(name="Grant", value=f"`{tier_name(grant['tier'])}`" if grant else "None", inline=False)
        if subs.credit is not None:
            short = subs.credit < (subs.unused or 0)
            e.add_field(name="Account float", value=(
                f"{'⚠️ ' if short else ''}US${subs.credit:.2f} on the account, US${subs.unused or 0:.2f} "
                f"of allowance unspent (last full run <t:{int(subs.last_run or 0)}:R>)"), inline=False)
        if subs.last_error:
            e.add_field(name="Last error", value=subs.last_error[:1024], inline=False)
        if self.result:
            e.add_field(name="Result", value=self.result[:1024], inline=False)
        return e

    def _build(self):
        self.clear_items()
        options = [discord.SelectOption(label=f"Grant {tier_name(tier)} (US${allowance:.2f})", value=tier)
                   for tier, allowance in SUBSCRIPTION_TIERS.items()]
        add_select(self, options, self._grant_cb, placeholder="Grant a tier...", row=0)
        if self.cog.subscriptions.grant_of(self.user_id):
            add_button(self, "Revoke Grant", self._revoke_cb, style=discord.ButtonStyle.danger, row=1)
        add_button(self, "Reconcile Everyone", self._reconcile_cb, row=1)

    async def _act(self, i: discord.Interaction, work) -> None:
        await i.response.defer()
        self.result = await work() or "Done."
        self._build()
        await i.edit_original_response(view=self.framed(self.embed()))

    async def _grant_cb(self, i: discord.Interaction):
        await self._act(i, lambda: self.cog.subscriptions.grant(self.user_id, i.data["values"][0]))

    async def _revoke_cb(self, i: discord.Interaction):
        await self._act(i, lambda: self.cog.subscriptions.revoke(self.user_id))

    async def _reconcile_cb(self, i: discord.Interaction):
        await self._act(i, lambda: self.cog.subscriptions.reconcile())


# --- Global prompt metadata -------------------------------------------------
#
# Every entry is (label, key, default_text). The placeholder table below records
# how each prompt is consumed downstream, which the edit modal validates against
# before saving -- see _validate_prompt_placeholders.

# Prompts are grouped because there are more of them than a single Discord select
# can hold (25 options), and the list is still growing.
MOD_PROMPT_CATEGORIES = [
    ("Core Instructions", [
        ("Session Rules", "CONTEXT_RULES", DEFAULT_SESSION_RULES),
        ("Enhance Awareness", "ENHANCE_AWARENESS", DEFAULT_ENHANCE_AWARENESS),
        ("Enhanced Roleplay Formatting", "ROLEPLAY_FORMATTING", DEFAULT_ROLEPLAY_FORMATTING),
        ("Internal Monologue", "INTERNAL_MONOLOGUE", DEFAULT_INTERNAL_MONOLOGUE),
        ("Current Time", "TIME_CONTEXT", DEFAULT_CURRENT_TIME),
        ("Birthday Context", "BIRTHDAY_CONTEXT", DEFAULT_BIRTHDAY_CONTEXT),
        ("Negative Constraints", "NEGATIVE_CONSTRAINTS", DEFAULT_NEGATIVE_CONSTRAINTS),
        ("Training Data Injection", "TRAINING_DATA_INJECTION", DEFAULT_TRAINING_DATA_INJECTION),
        ("Neuro-Endocrine Engine", "NEURO_DEFINITION", DEFAULT_NEURO_DEFINITION),
        ("Neuro-Endocrine State", "NEURO_ENGINE", DEFAULT_NEURO_INSTRUCTION),
        ("Bonds", "BOND_DEFINITION", DEFAULT_BOND_DEFINITION),
        ("Bond State", "BOND_STATE", DEFAULT_BOND_INSTRUCTION),
        ("Content Policy", "CONTENT_POLICY", DEFAULT_CONTENT_POLICY),
        ("Hard Limits (every channel)", "HARD_LIMITS", DEFAULT_HARD_LIMITS),
    ]),
    ("Turn Flow", [
        ("Whisper Injection", "WHISPER_INJECTION", DEFAULT_WHISPER_INJECTION),
        ("Whisper Recap", "WHISPER_RECAP", DEFAULT_WHISPER_RECAP),
        ("Kickstart: Start", "KICKSTART_START", DEFAULT_KICKSTART_START),
        ("Kickstart: Continue", "KICKSTART_CONTINUE", DEFAULT_KICKSTART_CONTINUE),
        ("Kickstart: Idle", "KICKSTART_IDLE", DEFAULT_KICKSTART_IDLE),
        ("Kickstart: Unanswered", "KICKSTART_UNANSWERED", DEFAULT_KICKSTART_UNANSWERED),
        ("AI Director Prompt", "DIRECTOR_USER_PROMPT", DEFAULT_DIRECTOR_USER_PROMPT),
        ("Follow-ups: Rules", "FOLLOW_UP_RULES", DEFAULT_FOLLOW_UP_RULES),
        ("Follow-ups: Reminder", "FOLLOW_UP_DUE", DEFAULT_FOLLOW_UP_DUE),
        ("Speak: Re-voice (strict)", "SPEAK_REWRITE_STRICT", DEFAULT_SPEAK_REWRITE_STRICT),
        ("Speak: Re-voice (loose)", "SPEAK_REWRITE_LOOSE", DEFAULT_SPEAK_REWRITE_LOOSE),
        ("Session Synopsis: System", "SESSION_SYNOPSIS", DEFAULT_SESSION_SYNOPSIS_PROMPT),
        ("Session Synopsis: User", "SESSION_SYNOPSIS_USER", DEFAULT_SESSION_SYNOPSIS_USER_PROMPT),
    ]),
    ("Image Generation", [
        ("Image: Present (own)", "IMAGE_PRESENT", DEFAULT_IMAGE_PRESENT),
        ("Image: Present (other's)", "IMAGE_PRESENT_OTHER", DEFAULT_IMAGE_PRESENT_OTHER),
        ("Image: Failed", "IMAGE_FAILED", DEFAULT_IMAGE_FAILED),
        ("Image: Appearance Preamble", "IMAGE_APPEARANCE", DEFAULT_IMAGE_APPEARANCE),
        ("Image: Grounding Preamble", "IMAGE_GROUNDING", DEFAULT_IMAGE_GROUNDING),
    ]),
    ("Grounding & Critics", [
        # RAG (tool mode): what the character is told, and what the researcher is told.
        ("Web Search \u00b7 Character Brief", "SEARCH_INSTRUCTION", DEFAULT_SEARCH_INSTRUCTION),
        ("Web Search \u00b7 Researcher", "WEB_SEARCH_RESEARCH", DEFAULT_WEB_SEARCH_RESEARCH),
        # Web Search before every round: the gate that decides and searches in front of
        # every round, and the image grounding's Web Search (Visual).
        ("Web Search Gate (Text)", "WEB_GROUNDING_TEXT", DEFAULT_WEB_GROUNDING_TEXT),
        ("Web Search Gate (Visual)", "WEB_GROUNDING_VISUAL", DEFAULT_WEB_GROUNDING_VISUAL),
        ("Web Search Gate Payload", "GROUNDING_RAG_PAYLOAD", DEFAULT_GROUNDING_RAG_PAYLOAD),
        ("Attachment Describer (Simulated vision)", "MEDIA_DESCRIPTION", DEFAULT_MEDIA_DESCRIPTION),
        ("Critic", "ANTI_REPETITION", DEFAULT_ANTI_REPETITION_PROMPT),
        ("Content Classifier", "CONTENT_CLASSIFIER", DEFAULT_CONTENT_CLASSIFIER_PROMPT),
        ("Content Classifier · Minor Check", "CONTENT_CONFIRMER", DEFAULT_CONTENT_CONFIRMER_PROMPT),
        ("Content Classifier · Real Person Check", "CONTENT_CONFIRMER_REAL_PERSON",
         DEFAULT_REAL_PERSON_CONFIRMER_PROMPT),
    ]),
    ("Memory & Training", [
        ("LTM Summarization", "LTM_SUMMARIZATION_INSTRUCTIONS", DEFAULT_LTM_SUMMARIZATION_INSTRUCTIONS),
        # Read by prompt_builder since Memory Search shipped, but never listed here, so
        # the one prompt an operator would most want to retune was unreachable.
        ("Recalled Memories", "ARCHIVE_CONTEXT", DEFAULT_ARCHIVE_CONTEXT),
        ("Memory Search \u00b7 Character Brief", "RECALL_INSTRUCTION", DEFAULT_RECALL_INSTRUCTION),
        ("Memory Flag \u00b7 Character Brief", "MEMORY_CAPTURE_INSTRUCTION", DEFAULT_MEMORY_CAPTURE_INSTRUCTION),
        ("Memory Flag \u00b7 Written Note", "MEMORY_WRITTEN_NOTE", DEFAULT_MEMORY_WRITTEN_NOTE),
        ("Training Analyst", "TRAINING_ANALYST", DEFAULT_TRAINING_ANALYST_PROMPT),
    ]),
    ("Bot Utilities", [
        ("Profile Generator", "PROFILE_GENERATOR", DEFAULT_PROFILE_GENERATOR_PROMPT),
        ("Character Card Import", "CARD_IMPORT", DEFAULT_CARD_IMPORT_PROMPT),
        ("Help Mode Protocol", "HELP_MODE_INJECTION", DEFAULT_HELP_MODE_INJECTION),
    ]),
]

# Flattened (label, key, default), in category order.
MOD_PROMPT_DEFINITIONS = [entry for _cat, entries in MOD_PROMPT_CATEGORIES for entry in entries]

# key -> (required placeholder names, substitution mode).
#
# "format" prompts are passed through str.format() at generation time, so an
# unknown field name or an unbalanced brace in a moderator's custom text raises
# KeyError/ValueError deep inside the turn path -- for CONTEXT_RULES that is
# every turn of every profile. "replace" prompts go through str.replace() and so
# tolerate stray braces; only the presence of the placeholder matters.
# Keys absent from this table are consumed verbatim and need no validation.
MOD_PROMPT_PLACEHOLDERS: Dict[str, Tuple[Set[str], str]] = {
    "CONTEXT_RULES": ({"profile_id_placeholder"}, "format"),
    "TIME_CONTEXT": ({"time_str"}, "format"),
    "BIRTHDAY_CONTEXT": ({"birthdays"}, "format"),
    "MEMORY_WRITTEN_NOTE": ({"when"}, "format"),
    "ARCHIVE_CONTEXT": ({"memories"}, "format"),
    "NEGATIVE_CONSTRAINTS": ({"constraints"}, "format"),
    "TRAINING_DATA_INJECTION": ({"examples_block"}, "format"),
    "NEURO_ENGINE": ({"d", "c", "o", "a"}, "format"),
    "BOND_STATE": ({"bonds"}, "format"),
    "WHISPER_INJECTION": ({"whisper_content"}, "format"),
    "WHISPER_RECAP": ({"whispers"}, "format"),
    "DIRECTOR_USER_PROMPT": ({"history"}, "format"),
    "FOLLOW_UP_DUE": ({"name", "id", "note"}, "format"),
    "SPEAK_REWRITE_STRICT": ({"source_text"}, "format"),
    "SPEAK_REWRITE_LOOSE": ({"source_text"}, "format"),
    "SESSION_SYNOPSIS": ({"max_words", "max_facts"}, "format"),
    "SESSION_SYNOPSIS_USER": ({"previous_synopsis", "transcript"}, "format"),
    "IMAGE_PRESENT": ({"prompt"}, "format"),
    "IMAGE_PRESENT_OTHER": ({"name", "prompt"}, "format"),
    "IMAGE_FAILED": ({"prompt", "reason"}, "format"),
    "IMAGE_APPEARANCE": ({"appearance", "prompt"}, "format"),
    "IMAGE_GROUNDING": ({"prompt", "grounding"}, "format"),
    "GROUNDING_RAG_PAYLOAD": ({"transcript", "query"}, "format"),
    "ANTI_REPETITION": ({"char_name"}, "format"),
    "TRAINING_ANALYST": ({"verbosity", "examples_block"}, "format"),
    "PROFILE_GENERATOR": ({"prompt"}, "format"),
    "CARD_IMPORT": ({"prompt"}, "format"),
    "HELP_MODE_INJECTION": ({"docs"}, "replace"),
}

# Discord's own ceilings: a text input holds 4000 characters and a modal holds
# five components.
MODAL_TEXT_INPUT_MAX = 4000
MODAL_MAX_TEXT_INPUTS = 5
MODAL_PROMPT_CAPACITY = MODAL_TEXT_INPUT_MAX * MODAL_MAX_TEXT_INPUTS


def _split_prompt_for_modal(text: str, max_len: int = MODAL_TEXT_INPUT_MAX,
                            max_parts: int = MODAL_MAX_TEXT_INPUTS) -> Tuple[List[str], List[str]]:
    """Splits text into at most max_parts chunks of at most max_len characters.

    Prompts outgrew the single 4000-character text input this modal used to be,
    and Discord rejects a modal whose default value exceeds the field's
    max_length -- an over-long entry could not be opened at all. The worst
    offender was DEFAULT_HELP_MODE_INJECTION, which carried the whole dashboard
    tree inline; that tree is now generated and substituted at injection time, so
    the default fits comfortably again. The split stays because an operator
    override is free to grow past the limit.

    Cuts are preferred at line boundaries. Returns (chunks, joiners), where
    joiners[i] is the text consumed between chunks[i] and chunks[i + 1] -- a
    newline for a line-boundary cut, empty for a hard cut inside an over-long
    line -- so interleaving the two reproduces the input exactly.
    """
    if len(text) <= max_len:
        return [text], []

    chunks: List[str] = []
    joiners: List[str] = []
    remaining = text

    while len(remaining) > max_len and len(chunks) < max_parts - 1:
        # +1 so a newline sitting exactly on the boundary is still a clean cut.
        cut = remaining[:max_len + 1].rfind("\n")
        if cut <= 0:
            chunks.append(remaining[:max_len])
            joiners.append("")
            remaining = remaining[max_len:]
        else:
            chunks.append(remaining[:cut])
            joiners.append("\n")
            remaining = remaining[cut + 1:]

    chunks.append(remaining)
    return chunks, joiners


def _join_prompt_parts(chunks: List[str], joiners: List[str]) -> str:
    """Inverse of _split_prompt_for_modal."""
    out = []
    for i, chunk in enumerate(chunks):
        out.append(chunk)
        if i < len(joiners):
            out.append(joiners[i])
    return "".join(out)


def _validate_prompt_placeholders(key: str, text: str) -> Optional[str]:
    """Returns an error message if text would break its consumer, else None."""
    spec = MOD_PROMPT_PLACEHOLDERS.get(key)
    if not spec:
        return None
    required, mode = spec

    if mode == "replace":
        missing = sorted(f"{{{name}}}" for name in required if f"{{{name}}}" not in text)
        if missing:
            return f"This prompt must still contain {', '.join(f'`{m}`' for m in missing)}."
        return None

    try:
        found = {field for _, field, _, _ in Formatter().parse(text) if field is not None}
    except ValueError as e:
        return (f"Unbalanced or malformed braces: {e}. "
                "Write `{{` and `}}` for a literal brace.")

    unknown = sorted(f for f in found if f not in required)
    if unknown:
        allowed = ", ".join(f"`{{{name}}}`" for name in sorted(required))
        bad = ", ".join(f"`{{{f}}}`" for f in unknown)
        return (f"Unknown placeholder(s) {bad}. This prompt only accepts {allowed}. "
                "Write `{{` and `}}` for a literal brace.")

    missing = sorted(f"{{{name}}}" for name in required if name not in found)
    if missing:
        return f"This prompt must still contain {', '.join(f'`{m}`' for m in missing)}."
    return None


class ModPromptModal(ui.Modal, title="Edit Global Prompt"):
    def __init__(self, view, key, default_text):
        super().__init__()
        self.parent_view = view
        self.key = key

        curr_val = self.parent_view.cog.global_prompts.get(key, default_text)
        chunks, self.joiners = _split_prompt_for_modal(curr_val)

        self.prompt_inputs: List[ui.TextInput] = []
        total = len(chunks)
        for idx, chunk in enumerate(chunks, start=1):
            label = "Prompt (blank to reset to default)" if total == 1 else f"Prompt — part {idx} of {total}"
            field = ui.TextInput(
                label=label[:45],
                style=discord.TextStyle.paragraph,
                default=chunk,
                required=False,
                max_length=MODAL_TEXT_INPUT_MAX,
            )
            self.prompt_inputs.append(field)
            self.add_item(field)

    async def on_submit(self, i: discord.Interaction):
        val = _join_prompt_parts([f.value for f in self.prompt_inputs], self.joiners).strip()

        if val:
            error = _validate_prompt_placeholders(self.key, val)
            if error:
                await i.response.send_message(
                    embed=text_embed(f"❌ `{self.key}` was **not** saved.\n{error}"), ephemeral=True)
                return
            self.parent_view.cog.global_prompts[self.key] = val
        else:
            self.parent_view.cog.global_prompts.pop(self.key, None)

        self.parent_view.cog.server_manager._save_global_prompts()
        action = "Updated" if val else "Reset to default"
        await i.response.send_message(embed=text_embed(f"{action} `{self.key}` successfully."), ephemeral=True)

        # Repaint the dashboard so the customised/default markers reflect the save.
        self.parent_view._build_view()
        await self.parent_view.update_display()

class ModPromptsView(ModBaseView):
    def __init__(self, cog, interaction, target_user_id: Optional[int] = None):
        super().__init__(cog, interaction, "prompts", target_user_id=target_user_id)
        self.selected_category = MOD_PROMPT_CATEGORIES[0][0]
        self._build_view()

    def _entries_for_category(self):
        return next((entries for cat, entries in MOD_PROMPT_CATEGORIES if cat == self.selected_category),
                    MOD_PROMPT_CATEGORIES[0][1])

    def _build_view(self):
        self.clear_items()

        # Category select (row 0). There are more prompts than one Discord select
        # can hold, so the list is grouped rather than paginated -- a prompt keeps
        # a stable home instead of drifting between pages as entries are added.
        cat_opts = []
        for cat, entries in MOD_PROMPT_CATEGORIES:
            n_custom = sum(1 for _l, k, _d in entries if k in self.cog.global_prompts)
            cat_opts.append(discord.SelectOption(
                label=cat,
                value=cat,
                description=f"{len(entries)} prompt(s), {n_custom} customised",
                default=(cat == self.selected_category),
            ))
        async def cat_cb(i: discord.Interaction):
            self.selected_category = i.data['values'][0]
            self._build_view()
            await i.response.edit_message(view=self.framed(self._get_embed()))
        add_select(self, cat_opts, cat_cb, placeholder="Select a category...", row=0)

        # Prompt select (row 1)
        entries = self._entries_for_category()
        options = []
        for lbl, key, _default in entries:
            is_overridden = key in self.cog.global_prompts
            options.append(discord.SelectOption(
                label=lbl[:100],
                value=key,
                description="Customised" if is_overridden else "Default",
                emoji="✏️" if is_overridden else None,
            ))

        async def sel_cb(i: discord.Interaction):
            key = i.data['values'][0]
            default_text = next(d for _l, k, d in MOD_PROMPT_DEFINITIONS if k == key)
            current = self.cog.global_prompts.get(key, default_text)

            # A stored prompt longer than the modal can hold could only arrive by
            # hand-editing system_prompts.json; opening it anyway would silently
            # truncate the tail on save.
            if len(current) > MODAL_PROMPT_CAPACITY:
                await i.response.send_message(
                    embed=text_embed(f"❌ `{key}` is {len(current):,} characters, which exceeds the "
                    f"{MODAL_PROMPT_CAPACITY:,}-character limit a Discord modal can hold. "
                    "Shorten it in `mod/system_prompts.json` before editing it here."),
                    ephemeral=True)
                return

            await i.response.send_modal(ModPromptModal(self, key, default_text))
        add_select(self, options, sel_cb, placeholder="Select a prompt to edit...", row=1)

        async def models_cb(i: discord.Interaction):
            view = ModSystemModelsView(self.cog, self.original_interaction, target_user_id=self.target_user_id)
            await i.response.edit_message(**view._picker_render())
        add_button(self, "System Models\u2026", models_cb, style=discord.ButtonStyle.primary, row=2)
        self._add_nav_buttons()

    def _get_embed(self):
        overridden = [lbl for lbl, key, _ in MOD_PROMPT_DEFINITIONS if key in self.cog.global_prompts]
        embed = discord.Embed(
            title="Global System Prompts",
            description=("Modify the internal hardcoded instructions. Leave a prompt completely "
                         "blank to revert to its default value.\n"
                         "-# The models no profile chooses are under **System Models…**."),
            color=discord.Color.purple(),
        )

        entries = self._entries_for_category()
        lines = []
        for lbl, key, default in entries:
            current = self.cog.global_prompts.get(key)
            mark = "✏️" if current is not None else "▫️"
            lines.append(f"{mark} **{lbl}** — {len(current if current is not None else default):,} chars")
        embed.add_field(name=self.selected_category, value="\n".join(lines), inline=False)

        embed.add_field(
            name=f"Customised overall ({len(overridden)}/{len(MOD_PROMPT_DEFINITIONS)})",
            value=(", ".join(overridden) if overridden
                   else "None — every prompt is running its built-in default."),
            inline=False,
        )
        return embed

    async def update_display(self):
        await self.original_interaction.edit_original_response(view=self.framed(self._get_embed()))


# --- System Models ------------------------------------------------------------

def _slots(*pairs) -> tuple:
    """(key, wording) pairs as the picker's triples. The shipped value depends on whose
    chain is shown, so it is `ModSystemModelsView._shipped`'s to answer, not the table's."""
    return tuple((key, wording, None) for key, wording in pairs)


#: A System profile's slots are that profile's own config; every other key is the file's.
_PROFILE_KEYS = ("primary_model", "fallback_model", "ollama_host_url")

#: The tabs whose models are sent images, so a model that cannot read one breaks them.
_IMAGE_READERS = ("describer", "classifier")

#: The categories shipping a chain per provider preference, which the audience button switches.
_BY_PROVIDER_CATEGORIES = ("describer", "classifier", "generator", "guide",
                           "compaction", "critic", "director")

#: MimicAI Auto, one category per tier and slot: each is a Primary and a Fallback. Response's
#: tab is the tier's own `auto_<tier>`; the others follow it, as AUTO_TIER_TABS names them.
#: (tab, wording, description, tier, slot).
_AUTO_SLOT_TABS = {
    "grounding_rag_model": ("Grounding", "The researcher behind RAG web searches."),
    "ltm_model": ("LTM", "Turns conversations into long-term memories."),
}
_AUTO_TABS = tuple(
    tab for tier, _wording, desc in AUTO_TIERS
    for tab in ((AUTO_TIER_TABS[tier, "primary_model"], auto_wording(AUTO_MODEL_PREFIX + tier), desc,
                 tier, "primary_model"),
                *((AUTO_TIER_TABS[tier, slot], f"{auto_wording(AUTO_MODEL_PREFIX + tier)} · {wording}",
                   slot_desc, tier, slot) for slot, (wording, slot_desc) in _AUTO_SLOT_TABS.items())))
_AUTO_CATEGORIES = {tab: tier for tab, _w, _d, tier, _slot in _AUTO_TABS}
_AUTO_KEYS = frozenset(key for keys in AUTO_TIER_KEYS.values() for key in keys)
_AUTO_NOTE = ("OpenRouter models only. Every profile on this tier runs your choice from its next "
              "reply, sent with this tier's Hosts rather than its own, and any Thinking set "
              "here in place of its own.")
_AUTO_UNSET_NOTE = (" A Primary of None stops offering the tier, and refuses the profiles already "
                    "on it until one is set.")
_AUTO_SLOT_NOTES = {"grounding_rag_model": " Pick a model that calls the web search: one that "
                                           "answers without searching does so silently."}

#: Why a tab greys its Thinking or Hosts: what its models are sent carries neither.
#: An embedding has no reasoning, and its OpenRouter hosts are chosen per task type
#: (`embeddings._OPENROUTER_TASKS`), which a pin would override. A key check is a one-token
#: ping on Google's API with the pasted key.
_NO_THINKING = {"embedding": "Thinking: embeddings take none",
                "key_check": "Thinking: a key check sends none"}
_NO_HOSTS = {"embedding": "Hosts: fixed per task for embeddings",
             "key_check": "Hosts: Google only"}


async def _noop(interaction: discord.Interaction):
    await interaction.response.defer()


def _budget_wording(budget, short: bool = False) -> str:
    return ("Dyn" if short else "Dynamic") if budget == -1 else str(budget)


#: What each category tells the operator before they choose.
_SYSTEM_MODEL_NOTES = {
    "describer": "Pick models that read images -- and audio, for voice messages to be described.",
    "classifier": ("Sees the persona and the avatar, so pick models that read images. Runs on the "
                   "profile owner's own key alone, never yours: a user with none is not rated."),
    "generator": ("Writes `/profile generate` drafts and sorts imported character cards, on the "
                  "user's own key. A user's Override Defaults for Response win over these."),
    "guide": ("Answers `/help` → Ask MimicGuide on the asker's own key, with the models for the "
              "provider they chose. Persona, instructions and sampling come from the MimicGuide "
              "profile. MimicGuide seated in a channel uses the System Profiles tab's models."),
    **{category: ("What a session runs when its own `/session` choice, Thinking and Hosts leave a "
                  f"setting unset, for owners who prefer this provider, on the session owner's key. {what}")
       for category, what in (
           ("compaction", "A session's synopsis is replaced each fold, so pick a model that keeps the "
                          "Standing facts list."),
           ("critic", "Only Full mode calls it."),
           ("director", "Only a session with its Director on calls it."))},
    "embedding": ("⚠️ Changing this degrades recall of **every existing memory and "
                  "training example**. A Google model also runs through OpenRouter's `google/` "
                  "copy; any other OpenRouter model runs on OpenRouter keys only."),
    "system": "Saved to the System profile itself. Its other settings are in `/profile`.",
    "key_check": ("Called on Google's API with the pasted key, so Google models only. The billing "
                  "check must be one an unbilled key is refused: an image model."),
    "subscription": ("Every text slot a MimicAI subscription pays for picks among these: the first "
                     "is the default Primary, the second the default Fallback. Thinking set here "
                     "replaces a profile's own for its replies, and Hosts its own for every "
                     "call. Images are read, and profiles rated, by their own fixed models."),
    **{tab: _AUTO_NOTE + _AUTO_SLOT_NOTES.get(slot, "")
            + (" New profiles on OpenRouter start on this tier." if tier == "free" else _AUTO_UNSET_NOTE)
       for tab, _w, _d, tier, slot in _AUTO_TABS},
}


class ModSystemModelsView(ModelPickerMixin, PanelView):
    """The models no profile chooses, as Models presents a profile's.

    Opened from the Prompts tab onto the same message, with a Back, as Thinking opens from
    Models: /mod's nav bar is a full row of five, and a picker needs every row it has.
    """
    strip_on_timeout = True

    _CATEGORY_LABELS = (
        ("describer", "Attachment Describer", "Reads an attachment for a profile whose models cannot."),
        ("classifier", "Content Classifier", "Rates every profile Allowed or Not Allowed."),
        ("generator", "Profile Generator", "Drafts profiles, and sorts imported character cards."),
        ("guide", "Ask MimicGuide", "Answers /help questions from the docs, on the asker's key."),
        ("compaction", "Compaction", "Folds a session's old turns into its rolling synopsis."),
        ("critic", "Critic", "Reads each reply in Full mode, for the next one."),
        ("director", "AI Director", "Writes the note for each proactive round."),
        ("embedding", "Embeddings", "The vectors behind memory, training-example and /help recall."),
        ("system", "System Profiles", "The models behind each System profile's replies."),
        ("key_check", "Key Checks", "Tests a pasted Gemini key, then whether it has billing."),
        *((tab, wording, desc) for tab, wording, desc, _tier, _slot in _AUTO_TABS),
        ("subscription", "Subscription Models", "The text models a MimicAI subscription runs."),
    )
    _CATEGORY_KEYS = {
        "describer": _slots(("describer_model", "Primary"), ("describer_fallback_model", "Fallback")),
        "classifier": _slots(("classifier_model", "Primary"), ("classifier_fallback_model", "Fallback")),
        "generator": _slots(("generator_model", "Primary"), ("generator_fallback_model", "Fallback")),
        "guide": _slots(*zip(GUIDE_KEYS, ("Primary", "Fallback"))),
        "compaction": _slots(*zip(("compaction_model", "compaction_fallback_model"), ("Primary", "Fallback"))),
        "critic": _slots(*zip(("critic_model", "critic_fallback_model"), ("Primary", "Fallback"))),
        "director": _slots(*zip(("director_model", "director_fallback_model"), ("Primary", "Fallback"))),
        "embedding": _slots(("embedding_model", "Embedding Model")),
        "system": _slots(("primary_model", "Primary"), ("fallback_model", "Fallback")),
        "key_check": _slots(("key_check_model", "Validity Check"),
                            ("key_tier_probe_model", "Billing Check")),
        **{tab: _slots(*zip(AUTO_TIER_KEYS[tier, slot], ("Primary", "Fallback")))
           for tab, _w, _d, tier, slot in _AUTO_TABS},
        # The list's first two, which Thinking names. Swap model edits the list.
        "subscription": _slots(("subscription_primary", "Default Primary"),
                               ("subscription_fallback", "Default Fallback")),
    }
    #: Everything but the System profiles runs for every user, and Ollama answers the bot
    #: owner's own profiles only -- which the System profiles are.
    _NO_OLLAMA_CATEGORIES = ("describer", "classifier", "generator", "guide", "compaction", "critic",
                             "director", "embedding", "key_check")
    _NO_RETRY_KEYS = ("describer_fallback_model", "classifier_fallback_model", "generator_fallback_model",
                      GUIDE_KEYS[1], *SESSION_SLOT_PAIRS.values(),
                      *(key for (tier, _slot), keys in AUTO_TIER_KEYS.items()
                        for key in keys if tier != "free" or key != keys[0]))
    #: No tab has a row to spare for a browse list: two slots and two button rows fill
    #: Discord's five, the System Profiles tab spends one on choosing its profile, and no
    #: list holds embedding models. The model list pages on its own.
    _BROWSE_ROW_AVAILABLE = False

    is_borrowed = False

    def __init__(self, cog, interaction: discord.Interaction, target_user_id: Optional[int] = None,
                 category: str = "describer"):
        super().__init__(timeout=600)
        self.cog = cog
        if not cog.subscriptions.enabled:
            self._CATEGORY_LABELS = tuple(c for c in self._CATEGORY_LABELS if c[0] != "subscription")
        self.original_interaction = interaction
        self.user_id = interaction.user.id
        self.target_user_id = target_user_id
        self.view_mode = self.preferred_api(cog, self.user_id)
        #: Whose chain the describer and classifier tabs show: the users preferring Google,
        #: or OpenRouter. Opens on the operator's own side.
        self.audience = "openrouter" if self.view_mode == "openrouter" else "gemini"
        self.category = category
        #: Back returns where this opened: Stats' Subscribed Users, else Prompts.
        self.from_stats = category == "subscription"
        self.ollama_working = None
        #: An embedding model waiting on the warning, or None.
        self.pending_embedding: Optional[str] = None
        #: The System profile the System Profiles tab edits; OllamaHostModal reads it too.
        self.profile_name = "mimicguide"
        self.cog.profile_manager._get_or_create_system_profile(self.profile_name)
        self._build_view()

    # --- Where a slot's value lives ------------------------------------------

    def _system_profiles(self) -> List[str]:
        # ponytail: the first 25 by name, one dropdown's worth; page them if an instance
        # ever holds more.
        return sorted(self.cog.profile_manager._system_index())[:25]

    def _system_config(self) -> Dict:
        return self.cog.profile_manager._get_profile_config(self.user_id, self.profile_name, False) or {}

    def _value(self, key: str) -> str:
        if self.category == "subscription":
            curated = subscription_curated(self.cog, "primary_model")
            n = key == "subscription_fallback"
            return curated[n] if n < len(curated) else NO_FALLBACK
        if key in _PROFILE_KEYS:
            # An unset slot runs what the owner's provider ships, as `model_chain` reads it.
            return self._system_config().get(key) or model_slot_defaults(
                self.cog.user_settings.provider_preference(self.user_id)).get(key)
        return system_model(self.cog, key, self.audience)

    def _shipped(self, key: str) -> str:
        """What Reset puts back: a new System profile's model, else the build's for this audience."""
        if self.category == "subscription":
            return SUBSCRIPTION_TEXT_MODELS[key == "subscription_fallback"]
        if key in _PROFILE_KEYS:
            return SYSTEM_PROFILE_FALLBACK_MODEL if key == "fallback_model" else SYSTEM_PROFILE_MODEL
        return SYSTEM_MODEL_DEFAULTS.get(key) or SYSTEM_MODEL_DEFAULTS_BY_PROVIDER[self.audience][key]

    def _save_changes(self, key: str, value):
        if key in _PROFILE_KEYS:
            config = self._system_config()
            config[key] = value
            # A pin goes when its model leaves the profile, as Models prunes one.
            if "openrouter_endpoints" in config:
                prune_openrouter_endpoints(config)
            self.cog.profile_manager._save_profile_config(self.user_id, self.profile_name, config, False)
            invalidate_model_cache(self.cog, self.user_id, self.profile_name)
        elif value == self._value(key):
            return
        elif key == "embedding_model":
            # Not written until the warning is confirmed -- see `_build_view`.
            self.pending_embedding = value
        else:
            self._store(key, value)

    def _store(self, key: str, value: str):
        """Sparse: the shipped value is no override, so the file holds only what differs --
        a per-preference key under its audience's name, dropped with the last of them."""
        shared = key in SYSTEM_MODEL_DEFAULTS
        section = self.cog.system_models if shared else self.cog.system_models.setdefault(self.audience, {})
        if value == self._shipped(key):
            section.pop(key, None)
        else:
            section[key] = value
        if not shared and not section:
            self.cog.system_models.pop(self.audience, None)
        self.cog.server_manager._save_system_models()
        if key in _AUTO_KEYS:
            self._store_auto_pins(self.cog.system_models.get(AUTO_ENDPOINTS_KEY) or {})
        elif self.category in _BY_PROVIDER_CATEGORIES:
            self._prune_pins()

    # --- Copy to... ----------------------------------------------------

    def _bot_settings(self) -> Dict:
        """What ModThinkingView asks of any parent: a bot-wide tab has nothing beneath it."""
        return {}

    def _copy_targets(self) -> Tuple[List[str], Dict[str, str]]:
        """The tabs this one's models can be copied onto, and why each other is left out:
        the by-provider tabs, which share one audience and refuse Ollama alike, bar an image
        reader that would be handed a model the catalogue says cannot read one."""
        models = [self._value(key) for key, _wording, _default in self._CATEGORY_KEYS[self.category]]
        blind = self._blind(models)
        targets, refused = [], {}
        for category in _BY_PROVIDER_CATEGORIES:
            if category == self.category:
                continue
            if blind and category in _IMAGE_READERS:
                refused[category] = f"`{blind[0]}` cannot read images"
            else:
                targets.append(category)
        return targets, refused

    def copy_to(self, targets: List[str]):
        """Writes this tab's models, Thinking and Hosts onto each of `targets`, as if chosen
        there: sparse against what each ships, a Thinking key this tab leaves unset cleared on
        the target, and a pin kept only for a model the target now runs. Every other tab setting
        stays. Swaps `self.category` for each write, which `_store` and `_put_settings` read, and
        puts it back: nothing awaits in between."""
        source = self.category
        models = [self._value(key) for key, _wording, _default in self._CATEGORY_KEYS[source]]
        settings = self._settings()
        thinking = {key: settings.get(key) for pair in THINKING_SLOT_KEYS["response"].values() for key in pair}
        pins = settings.get("openrouter_endpoints") or {}
        try:
            for target in targets:
                self.category = target
                for (key, _wording, _default), value in zip(self._CATEGORY_KEYS[target], models):
                    self._save_changes(key, value)
                held = {self.strip_prefix(m) for m in models}
                self._put_settings({**thinking, "openrouter_endpoints": {m: t for m, t in pins.items() if m in held}})
        finally:
            self.category = source

    def _add_copy_button(self, row: int):
        async def copy_cb(i: discord.Interaction):
            await i.response.edit_message(**ModCopyView(self)._render())

        add_button(self, "Copy to…", copy_cb, row=row)

    # --- A tab's own Thinking and Hosts ---------------------------------

    def _settings(self) -> Dict:
        """This tab's thinking and Hosts, under a profile's key names: the System
        profile's own config, else the file's entry for the tab -- under its audience's name
        where the tab ships a chain per preference. Read only; `_put_settings` writes."""
        if self.category == "system":
            return self._system_config()
        return system_settings(self.cog, self.category,
                               self.audience if self.category in _BY_PROVIDER_CATEGORIES else None)

    def _put_settings(self, changes: Dict):
        """Applies `changes` to this tab's settings, sparse as `_store` is: None or an empty
        value is no key, a tab left with none is no entry, and no change writes nothing."""
        system = self.category == "system"
        target = self._system_config() if system else dict(self._settings())
        before = dict(target)
        for key, value in changes.items():
            if value is None or value == "" or value == {}:
                target.pop(key, None)
            else:
                target[key] = value
        if target == before:
            return
        if system:
            self.cog.profile_manager._save_profile_config(self.user_id, self.profile_name, target, False)
            invalidate_model_cache(self.cog, self.user_id, self.profile_name)
            return
        files = self.cog.system_models
        side = self.audience if self.category in _BY_PROVIDER_CATEGORIES else None
        section = dict(files.get(side) or {}) if side else files
        if target:
            section[self.category] = target
        else:
            section.pop(self.category, None)
        if side and section:
            files[side] = section
        elif side:
            files.pop(side, None)
        self.cog.server_manager._save_system_models()

    def _prune_pins(self):
        """Drops a pin whose model has left this tab, as `prune_openrouter_endpoints` does a
        profile's."""
        pins = self._settings().get("openrouter_endpoints") or {}
        held = set(self._pinnable_openrouter_models())
        if any(model not in held for model in pins):
            self._put_settings({"openrouter_endpoints": {m: t for m, t in pins.items() if m in held}})

    def _tab_wording(self) -> str:
        wording = next(l for v, l, _d in self._CATEGORY_LABELS if v == self.category)
        if self.category in _BY_PROVIDER_CATEGORIES:
            return f"{wording} \u00b7 {MODEL_PROVIDERS[self.audience]} users"
        return wording

    def _tab_footer(self) -> str:
        if self.category == "system":
            return f"{self.profile_name} \u00b7 changes save as you make them"
        return f"Bot-wide \u00b7 {self._tab_wording()} \u00b7 changes save as you make them"

    def _thinking_line(self) -> Optional[str]:
        """The tab's thinking, Primary then Fallback, as it runs; None where it takes none."""
        if self.category in _NO_THINKING:
            return None
        settings, parts = self._settings(), []
        for role, label in (("primary", "Primary"), ("fallback", "Fallback")):
            if self._overrides_own():
                level_key, budget_key = THINKING_SLOT_KEYS["response"][role]
                level, budget = settings.get(level_key), settings.get(budget_key)
                parts.append(f"{label} `Each profile's own`" if level is None and budget is None else
                             f"{label} `{level.title() if level else 'Own'}`/"
                             f"`{'Own' if budget is None else _budget_wording(budget, short=True)}`")
                continue
            if self.category == "system":
                r = resolve_thinking_params(settings, "response", role, cog=self.cog)
            else:
                r = resolve_thinking_params(settings, self.category, role, cog=self.cog)
            parts.append(f"{label} `{r['thinking_level'].title()}`/"
                         f"`{_budget_wording(r['thinking_budget'], short=True)}`")
        return " \u2192 ".join(parts)

    def _add_thinking_button(self, row: int):
        """Thinking, on every tab -- greyed where the tab's models take none. The System
        profiles open their own, every slot of them, as Models does."""
        if self.category in _NO_THINKING:
            add_button(self, _NO_THINKING[self.category], _noop, row=row, disabled=True)
            return

        async def think_cb(i: discord.Interaction):
            if self.category == "system":
                view = SingleProfileThinkingView(self.cog, self.original_interaction, self.profile_name,
                                                 user_id=self.user_id, parent_model_view=self)
            else:
                view = ModThinkingView(self)
            await i.response.edit_message(**view._render())

        lit = self.category != "system" and any(
            self._settings().get(key) is not None
            for pair in THINKING_SLOT_KEYS["response"].values() for key in pair)
        add_button(self, "Thinking\u2026", think_cb, row=row,
                   style=discord.ButtonStyle.blurple if lit else discord.ButtonStyle.secondary)

    # --- MimicAI Auto's Hosts -------------------------------------------

    def _auto_tier(self) -> Optional[str]:
        return _AUTO_CATEGORIES.get(self.category)

    def _overrides_own(self) -> bool:
        """Whether this tab's Thinking stands in for each profile's own, unset meaning theirs:
        an Auto tier's, and the subscription's."""
        return self._auto_tier() is not None or self.category == "subscription"

    def _put(self, key: str, value: Dict):
        """Sparse, as `_store`: an empty mapping is no entry."""
        if value:
            self.cog.system_models[key] = value
        else:
            self.cog.system_models.pop(key, None)
        self.cog.server_manager._save_system_models()

    def _auto_pins(self) -> Dict[str, str]:
        pins = self.cog.system_models.get(AUTO_ENDPOINTS_KEY)
        return dict(pins) if isinstance(pins, dict) else {}

    def _store_auto_pins(self, pins: Dict[str, str]):
        """Kept only for a model some tier still runs, as `prune_openrouter_endpoints` keeps a
        profile's, so a model swapped out does not leave its pin behind."""
        held = {str(system_model(self.cog, key)).removeprefix("OPENROUTER/") for key in _AUTO_KEYS}
        self._put(AUTO_ENDPOINTS_KEY, {m: tag for m, tag in pins.items() if m in held})

    def _pinnable_slots(self) -> List[tuple]:
        if self.category == "subscription":
            return [(f"model_{n}", f"Model {n}", m)
                    for n, m in enumerate(subscription_curated(self.cog, "primary_model"), start=1)]
        return [(key, wording, self._value(key)) for key, wording, _d in self._CATEGORY_KEYS[self.category]]

    def _add_openrouter_buttons(self, *, row: int):
        """Hosts, on every tab -- greyed where the tab's models take none. Auto's are
        the owner's per tier; every other tab's are its own (ModHostView)."""
        if self.category in _NO_HOSTS:
            add_button(self, _NO_HOSTS[self.category], _noop, row=row, disabled=True)
            return
        auto = self._auto_tier() is not None
        pins = {"openrouter_endpoints": self._auto_pins()} if auto else self._settings()
        lit = any(resolve_openrouter_endpoint(pins, m) for m in self._pinnable_openrouter_models())
        self._add_hosts_button(row=row, view_cls=ModAutoHostView if auto else ModHostView, lit=lit)

    def _is_changed(self, key: str) -> bool:
        if self.category == "subscription":
            return "models" in self._settings()
        return self._value(key) != self._shipped(key)

    # --- Mixin contract ------------------------------------------------------

    def _ollama_host_url(self) -> Optional[str]:
        return self._system_config().get("ollama_host_url")

    def _get_selection_feedback_message(self) -> str:
        """Unused -- this view renders an embed -- but named by the mixin."""
        return ""

    def _api_modes(self) -> List[str]:
        # The key checks are raw calls to Google's API with the key being checked, and
        # MimicAI Auto runs on OpenRouter keys.
        if self.category == "key_check":
            return ["google"]
        if self._overrides_own():
            return ["openrouter"]
        # Every API, whatever keys the bot owner holds: these run on other people's.
        return ["google", "openrouter"] + (["ollama"] if self._may_use_ollama()
                                           and self.category not in self._NO_OLLAMA_CATEGORIES else [])

    def _allows_no_fallback(self, target_config_key: str) -> bool:
        return target_config_key in self._NO_RETRY_KEYS

    def _tier_applies(self) -> bool:
        """Never on the API row: every tab carries Hosts beside its Thinking, whatever
        API it is browsing, so `_build_view` adds it."""
        return False

    def _get_top_models(self, provider: str, target_config_key: str) -> List[str]:
        if target_config_key == "key_tier_probe_model":
            return list(get_args(IMAGE_MODELS))
        return super()._get_top_models(provider, target_config_key)

    def _create_model_options(self, current_val: str, target_config_key: str) -> List[discord.SelectOption]:
        if target_config_key != "embedding_model":
            return super()._create_model_options(current_val, target_config_key)
        # Neither tab's list is embedding models: typed, or the shipped one.
        opts = [discord.SelectOption(label="Custom Model...", value="custom_option",
                                     description="Enter manually via modal"),
                discord.SelectOption(label=f"Current: {self.strip_prefix(current_val)}"[:100],
                                     value=current_val, default=True)]
        if current_val != EMBEDDING_MODEL_NAME:
            opts.append(discord.SelectOption(
                label=f"Shipped: {self.strip_prefix(EMBEDDING_MODEL_NAME)}"[:100],
                value=EMBEDDING_MODEL_NAME))
        return opts

    def refuse_custom_model(self, key: str, value: str) -> Optional[str]:
        """What CustomModelModal asks before the profile rules. See `_NO_OLLAMA_CATEGORIES`."""
        if key in _PROFILE_KEYS:
            return None
        if value.startswith("OLLAMA/"):
            return ("Ollama can't hold a system model: these run for every user, and Ollama "
                    "answers the bot owner's own profiles only.")
        if key in _AUTO_KEYS and not value.startswith("OPENROUTER/"):
            return "MimicAI Auto runs on OpenRouter keys, so its tiers take OpenRouter models."
        if key in ("key_check_model", "key_tier_probe_model") and not value.startswith("GOOGLE/"):
            return "The key checks call Google's API with the pasted key, so they take a Google model."
        return None

    # --- Rendering -----------------------------------------------------------

    def _blind(self, models) -> List[str]:
        """The OpenRouter models among `models` the catalogue says cannot read an image."""
        blind = []
        for value in models:
            if not str(value).startswith("OPENROUTER/"):
                continue
            info = self.cog.api_service.catalogue.models.get(self.strip_prefix(value))
            if info is not None and not info.image_input:
                blind.append(self.strip_prefix(value))
        return blind

    def _blind_models(self) -> List[str]:
        """This tab's OpenRouter models the catalogue says cannot read an image."""
        if self.category not in _IMAGE_READERS:
            return []
        return self._blind(self._value(key) for key, _wording, _default in self._CATEGORY_KEYS[self.category])

    def embed(self) -> discord.Embed:
        if self.pending_embedding is not None:
            return discord.Embed(
                title="Change the Embedding Model?", colour=discord.Colour.red(),
                description=(
                    f"`{self.strip_prefix(self._value('embedding_model'))}` → "
                    f"`{self.strip_prefix(self.pending_embedding)}`\n\n"
                    "Every memory and training example on this bot was embedded by the current "
                    "model, and a stored vector does not record which model made it. After the "
                    "change, recall compares new queries against old vectors and returns poor "
                    "matches **with no error**, until each one is saved again. Nothing "
                    "re-embeds them.\n\n"
                    "The `/help` documentation re-embeds itself straight away, on your key."))

        wording, description = next((l, d) for v, l, d in self._CATEGORY_LABELS if v == self.category)
        whose = ""
        if self.category in _BY_PROVIDER_CATEGORIES:
            whose = (f"Showing the chain for profiles whose owner prefers "
                     f"**{MODEL_PROVIDERS[self.audience]}**.\n")
        elif self.category == "system":
            whose = f"Editing **{self.profile_name}**.\n"
        e = discord.Embed(title="System Models", colour=discord.Colour.purple(),
                          description=f"**{wording}** — {description}\n{whose}"
                                      f"-# {_SYSTEM_MODEL_NOTES[self.category]}")
        if self.category == "subscription":
            mark = " ✏️" if self._is_changed("") else ""
            e.add_field(name=f"Models{mark}", inline=False, value="\n".join(
                f"{n}. `{self.strip_prefix(m)}`" + {1: " (default Primary)", 2: " (default Fallback)"}.get(n, "")
                for n, m in enumerate(subscription_curated(self.cog, "primary_model"), start=1))[:1024])
        else:
            for key, slot, _default in self._CATEGORY_KEYS[self.category]:
                mark = " ✏️" if self._is_changed(key) else ""
                e.add_field(name=f"{slot}{mark}", value=f"`{self.display_model(self._value(key))}`", inline=True)
        thinking = self._thinking_line()
        if thinking:
            e.add_field(name="Thinking", value=thinking, inline=False)
        blind = self._blind_models()
        if blind:
            e.add_field(name="⚠️ Cannot read images", inline=False,
                        value=", ".join(f"`{m}`" for m in blind) + " -- the chain passes over "
                              f"{'them' if len(blind) > 1 else 'it'} whenever there is a file to read.")
        # ponytail: the first six of a subscription's list, inside an embed's 25 fields.
        self._add_openrouter_details(e, [(slot, value) for _k, slot, value in self._pinnable_slots()][:6])
        e.set_footer(text="Bot-wide · ✏️ differs from the shipped model · saves as you choose")
        return e

    def _add_system_profile_select(self, row: int):
        names = self._system_profiles()
        if self.profile_name not in names:
            # Converted back to a personal profile, or deleted, since this screen opened.
            self.profile_name = "mimicguide" if "mimicguide" in names else names[0]
        select = ui.Select(placeholder="Choose a System profile...", row=row, options=[
            discord.SelectOption(label=f"Profile: {name}"[:100], value=name,
                                 default=(name == self.profile_name)) for name in names])

        async def callback(i: discord.Interaction):
            self.profile_name = select.values[0]
            # Each profile names its own Ollama host.
            self.ollama_working = None
            self._build_view()
            await i.response.edit_message(**self._picker_render())

        select.callback = callback
        self.add_item(select)

    def _build_view(self):
        self.clear_items()

        if self.pending_embedding is not None:
            async def confirm_cb(i: discord.Interaction):
                self._store("embedding_model", self.pending_embedding)
                self.pending_embedding = None
                # As a Docs edit does: the documentation is the one archive that can be
                # rebuilt from its source.
                self.cog.bot.loop.create_task(self.cog.help_service._load_and_embed_docs())
                self._build_view()
                await i.response.edit_message(**self._picker_render())

            async def cancel_cb(i: discord.Interaction):
                self.pending_embedding = None
                self._build_view()
                await i.response.edit_message(**self._picker_render())

            add_button(self, "Change Embedding Model", confirm_cb, style=discord.ButtonStyle.danger, row=0)
            add_button(self, "Cancel", cancel_cb, row=0)
            return

        if self.view_mode not in self._api_modes():
            self.view_mode = self._api_modes()[0]

        self._add_category_select(0)
        row = 1
        if self.category == "system":
            self._add_system_profile_select(row)
            row += 1
        slots = self._CATEGORY_KEYS[self.category]
        subscription = self.category == "subscription"
        for key, wording, _default in () if subscription else slots:
            self.add_item(self.GenericModelSelect(
                f"Select {wording} Model...", self._create_model_options(self._value(key), key), row, key))
            row += 1

        # Every tab but System Profiles has two rows left: the API row, then the tab's own
        # Thinking and Hosts with Reset and Back. System Profiles has one for all of
        # them, so its Ollama tab leaves off Hosts, which pins OpenRouter models, and
        # the Ollama Guide, which the profile's own Models offers, to fit Discord's five.
        last_row = row if self.category == "system" else row + 1
        crowded = self.category == "system" and self.view_mode == "ollama"

        if self.category in _BY_PROVIDER_CATEGORIES:
            async def audience_cb(i: discord.Interaction):
                self.audience = other_provider(self.audience)
                # The models a side ships are that side's, so the list follows it.
                self.view_mode = "openrouter" if self.audience == "openrouter" else "google"
                self._build_view()
                await i.response.edit_message(**self._picker_render())

            add_button(self, f"For: {MODEL_PROVIDERS[self.audience]} users", audience_cb,
                       style=discord.ButtonStyle.success, row=row)

        if subscription:
            async def swap_cb(i: discord.Interaction):
                await i.response.send_modal(ModCuratedModelsModal(self))
            add_button(self, "Swap model…", swap_cb, row=row, style=discord.ButtonStyle.primary)
        else:
            self._add_api_buttons(row=row, guide=not crowded)
        self._add_thinking_button(last_row)
        if not crowded:
            self._add_openrouter_buttons(row=last_row)
        if self.category in _BY_PROVIDER_CATEGORIES:
            self._add_copy_button(last_row)

        async def reset_cb(i: discord.Interaction):
            if subscription:
                self._put_settings({"models": None})
                self._prune_pins()
            # Through `_save_changes`, so resetting the embedding model is warned about too.
            for key, _wording, _default in () if subscription else slots:
                self._save_changes(key, self._shipped(key))
            self._build_view()
            await i.response.edit_message(**self._picker_render())

        add_button(self, "Reset to Shipped", reset_cb, row=last_row,
                   disabled=not any(self._is_changed(key) for key, _w, _d in slots))

        async def back_cb(i: discord.Interaction):
            if self.from_stats:
                view = ModStatsView(self.cog, self.original_interaction, target_user_id=self.target_user_id)
                view.selected_category = "Subscribed Users"
                view._build_view()
            else:
                view = ModPromptsView(self.cog, self.original_interaction, target_user_id=self.target_user_id)
            await i.response.edit_message(view=view.framed(view._get_embed()))

        add_button(self, "Back", back_cb, row=last_row)


class ModThinkingView(ThinkingPickerMixin, PanelView):
    """Thinking for one System Models tab, bot-wide: how hard its Primary and its Fallback
    reason. Opened onto the same message with a Back, as from Models.

    Kept under the response slot's keys in the tab's own settings (`helpers.system_settings`).
    A describer, classifier or generator tab resolves them as its own slot, whose shipped
    default an unset key reads. An Auto tab's stand in for each profile's own on that tier
    (`helpers.auto_thinking`), so unset is "Unchanged": the profile keeps its own.
    """

    def __init__(self, parent: ModSystemModelsView):
        super().__init__(timeout=600)
        self.parent = parent
        self.cog = parent.cog
        self.user_id = parent.user_id
        self.slot = parent.category
        # Other screens host this too (the Director's models), so not `_overrides_own`.
        self._OFFERS_UNCHANGED = parent._auto_tier() is not None or parent.category == "subscription"
        self._build_view()

    def _slot_keys(self, role: str = "primary"):
        return THINKING_SLOT_KEYS["response"][role]

    def _slot_model(self, _slot: str, role: str = "primary"):
        keys = self.parent._CATEGORY_KEYS[self.parent.category]
        return self.parent._value(keys[role == "fallback"][0])

    def _current(self, key: str):
        return self.parent._settings().get(key)

    def _write(self, key: str, value):
        self.parent._put_settings({key: value})

    def _render(self) -> Dict:
        return {"view": self.framed(self.embed())}

    def _all_keys(self) -> List[str]:
        return [key for role, _label in self._ROLE_LABELS for key in self._slot_keys(role)]

    def embed(self) -> discord.Embed:
        parent, settings = self.parent, self.parent._settings()
        auto = self._OFFERS_UNCHANGED
        e = discord.Embed(title="Thinking / Reasoning", colour=discord.Colour.purple())
        e.description = f"**{parent._tab_wording()}** \u2014 " + (
            ("set here, each runs in place of a profile's own for a reply a subscription pays for; "
             "left Unchanged, the profile keeps its own." if parent.category == "subscription" else
             "set here, each runs in place of a profile's own on this tier; left Unchanged, the "
             "profile keeps its own.") if auto else
            "effort and budget are stored per model, so a cheap fallback need not think as hard "
            "as the primary it stands in for.")
        own = "`Each profile's own`"
        for role, label in self._ROLE_LABELS:
            level_key, budget_key = self._slot_keys(role)
            if auto:
                level, budget = settings.get(level_key), settings.get(budget_key)
                effort = f"`{level.title()}`" if level else own
                spend = own if budget is None else f"`{_budget_wording(budget)}`"
            else:
                bot = parent._bot_settings()
                r = resolve_thinking_params({**bot, **settings}, self.slot, role, cog=self.cog)
                unset = " *(shipped)*" if role == "primary" else " *(inherited)*"
                effort = f"`{r['thinking_level'].title()}`" + (
                    "" if settings.get(level_key) else " *(bot default)*" if bot.get(level_key) else unset)
                spend = (f"`{_budget_wording(r['thinking_budget'])}`" + (
                    "" if settings.get(budget_key) is not None
                    else " *(bot default)*" if bot.get(budget_key) is not None else unset))
            model = self._slot_model(self.slot, role)
            note = f"This model {self._caps_note(role)}." if is_real_model(model) else "No model set."
            e.add_field(name=f"{label} \u2014 {parent.display_model(model)}"[:256], inline=False,
                        value=f"Effort: {effort}\nBudget: {spend}\n-# {note}")
        e.set_footer(text=parent._tab_footer())
        return e

    def _build_view(self):
        self.clear_items()
        self._add_level_select("primary", 0)
        self._add_level_select("fallback", 1)
        self._add_budget_button(2)

        async def reset_cb(i: discord.Interaction):
            self.parent._put_settings(dict.fromkeys(self._all_keys()))
            self._build_view()
            await i.response.edit_message(**self._render())

        add_button(self, "Reset to Profiles' Own" if self._OFFERS_UNCHANGED else "Reset to Shipped",
                   reset_cb, row=2, disabled=all(self._current(k) is None for k in self._all_keys()))

        async def back_cb(i: discord.Interaction):
            self.parent._build_view()
            await i.response.edit_message(**self.parent._picker_render())

        add_button(self, "\u2190 Back to Models", back_cb, row=2)


class ModCopyView(PanelView):
    """Copy to...: one System Models tab's Primary, Fallback, Thinking and Hosts written onto
    others, for the tabs that run the same model. Opened onto the same message with a Back, as
    Thinking is. The targets are `ModSystemModelsView._copy_targets`; the write is `copy_to`."""

    def __init__(self, parent: ModSystemModelsView):
        super().__init__(timeout=600)
        self.parent = parent
        self.cog = parent.cog
        self.user_id = parent.user_id
        self.targets, self.refused = parent._copy_targets()
        self.picked: List[str] = []
        self.done: Optional[str] = None
        self._build_view()

    def _label(self, category: str) -> str:
        return next(label for value, label, _desc in self.parent._CATEGORY_LABELS if value == category)

    def _render(self) -> Dict:
        return {"view": self.framed(self.embed())}

    def embed(self) -> discord.Embed:
        parent = self.parent
        e = discord.Embed(title="Copy to…", colour=discord.Colour.purple(), description=(
            f"**{parent._tab_wording()}** — writes this tab's models, Thinking and Hosts onto the "
            "tabs you pick, replacing theirs. Anything else on those tabs stays."))
        for key, slot, _default in parent._CATEGORY_KEYS[parent.category]:
            e.add_field(name=slot, value=f"`{parent.display_model(parent._value(key))}`", inline=True)
        e.add_field(name="Thinking", value=parent._thinking_line(), inline=False)
        pins = parent._settings().get("openrouter_endpoints") or {}
        if pins:
            e.add_field(name="Hosts", inline=False, value="\n".join(f"`{m}` → `{t}`" for m, t in pins.items())[:1024])
        if self.refused:
            e.add_field(name="Not offered", inline=False, value="\n".join(
                f"{self._label(c)}: {why}" for c, why in self.refused.items()))
        if self.done:
            e.add_field(name="Copied", value=self.done, inline=False)
        e.set_footer(text=parent._tab_footer())
        return e

    def _build_view(self):
        self.clear_items()
        select = ui.Select(placeholder="Copy onto…", min_values=1, max_values=len(self.targets), row=0, options=[
            discord.SelectOption(label=self._label(c), value=c, default=c in self.picked) for c in self.targets])

        async def pick_cb(i: discord.Interaction):
            self.picked = list(select.values)
            self._build_view()
            await i.response.edit_message(**self._render())

        select.callback = pick_cb
        self.add_item(select)

        async def copy_cb(i: discord.Interaction):
            self.parent.copy_to(self.picked)
            self.done = "Onto " + ", ".join(self._label(c) for c in self.picked) + "."
            self.picked = []
            self._build_view()
            await i.response.edit_message(**self._render())

        add_button(self, "Copy", copy_cb, row=1, style=discord.ButtonStyle.primary, disabled=not self.picked)

        async def back_cb(i: discord.Interaction):
            self.parent._build_view()
            await i.response.edit_message(**self.parent._picker_render())

        add_button(self, "\u2190 Back to Models", back_cb, row=1)


class ModHostView(OpenRouterHostView):
    """Hosts for a System Models tab other than MimicAI Auto's: its own pins, kept as a profile
    keeps them -- on the System profile itself, or in the file under the tab
    (`helpers.system_settings`), where the describer, classifier and generator read
    them at the call."""

    def _chosen(self, model_id: str) -> str:
        return resolve_openrouter_endpoint(self.parent._settings(), model_id) or self._AUTO

    def _choose(self, model_id: str, chosen: str):
        pins = dict(self.parent._settings().get("openrouter_endpoints") or {})
        if chosen == self._AUTO:
            pins.pop(model_id, None)
        else:
            pins[model_id] = chosen
        self.parent._put_settings({"openrouter_endpoints": pins})

    def _footer(self) -> str:
        return self.parent._tab_footer()


class ModAutoHostView(OpenRouterHostView):
    """Hosts for one MimicAI Auto tier, bot-wide: what every profile on it is sent
    with. Pins are the owner's, keyed by model id across the tiers as a profile's are
    across its slots, and read at the call by `helpers.openrouter_routing`."""


    def _chosen(self, model_id: str) -> str:
        return (resolve_openrouter_endpoint({"openrouter_endpoints": self.parent._auto_pins()}, model_id)
                or self._AUTO)

    def _choose(self, model_id: str, chosen: str):
        pins = self.parent._auto_pins()
        if chosen == self._AUTO:
            pins.pop(model_id, None)
        else:
            pins[model_id] = chosen
        self.parent._store_auto_pins(pins)

    def _footer(self) -> str:
        return (f"Bot-wide \u00b7 {auto_wording(AUTO_MODEL_PREFIX + self.parent._auto_tier())} "
                "\u00b7 changes save as you make them")
