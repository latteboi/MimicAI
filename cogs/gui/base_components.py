import asyncio
import fnmatch
import re
import time
import traceback

import discord
from discord import ui
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from ..utils.constants import (CAST_POLICY_OPEN, CAST_REFUSAL, MEMBERS_INFORMED_PROMPT,
                               NOT_REGISTERED, PLACEHOLDER_EMOJI, TOPGG_LINKS,
                               defaultConfig)
from ..utils.helpers import suppress_link_previews

def build_tab_nav_bar(target_view: ui.View, current_tab: str, tabs, row: int = 4):
    """Attaches a row of tab-navigation buttons to target_view.

    Each entry in tabs is (label, tab_key, async_callback). The button for the
    currently active tab is styled primary and disabled; all others are secondary.
    """
    for label, tab_key, callback in tabs:
        add_button(target_view, label, callback, row=row,
                   style=(discord.ButtonStyle.primary if current_tab == tab_key
                          else discord.ButtonStyle.secondary),
                   disabled=(current_tab == tab_key))

def add_button(view: ui.View, label: str, callback, *, row: int = 0,
               style: discord.ButtonStyle = discord.ButtonStyle.secondary,
               disabled: bool = False, emoji=None, custom_id: Optional[str] = None):
    """Construct a button, wire its callback and add it, in one call.

    The `btn = ui.Button(...)` / `btn.callback = cb` / `add_item(btn)` triple was
    written out roughly 140 times across this package. Returns the button for the few
    callers that keep a reference to it.
    """
    btn = ui.Button(label=label, style=style, row=row, disabled=disabled,
                    emoji=emoji, custom_id=custom_id)
    btn.callback = callback
    view.add_item(btn)
    return btn



def add_topgg_links(view: ui.View, row: Optional[int] = None) -> ui.View:
    """The Top.gg vote and review links, as buttons on `view` -- see `TOPGG_LINKS` for where."""
    for label, url in TOPGG_LINKS:
        view.add_item(ui.Button(label=label, url=url, row=row))
    return view

def add_select(view: ui.View, options, callback, *, row: int = 0,
               placeholder: Optional[str] = None, min_values: int = 1,
               max_values: int = 1, disabled: bool = False,
               custom_id: Optional[str] = None):
    """`add_button`'s counterpart for a string select."""
    # Not passed as custom_id=None: ui.Select type-checks it and rejects None, where
    # ui.Button quietly generates one.
    extra = {"custom_id": custom_id} if custom_id else {}
    select = ui.Select(options=options, row=row, placeholder=placeholder,
                       min_values=min_values, max_values=max_values,
                       disabled=disabled, **extra)
    select.callback = callback
    view.add_item(select)
    return select


async def redraw_select(interaction: discord.Interaction, original: discord.Interaction, view: ui.View):
    """Clear a select's pick after it answered somewhere else (a modal, a new message).

    The pick stays on screen until its message is redrawn, and Discord sends nothing when
    the same option is picked again, so a cancelled form could not be reopened without
    picking another row first. A pick that already redrew its message is left alone.
    """
    if interaction.response.type in (discord.InteractionResponseType.modal,
                                     discord.InteractionResponseType.channel_message,
                                     discord.InteractionResponseType.deferred_channel_message):
        try:
            await original.edit_original_response(view=view)
        except discord.HTTPException:
            pass  # past the token's fifteen minutes: only the stale pick remains


def text_embed(text: str, title: Optional[str] = None) -> discord.Embed:
    """A reply as every answer here is drawn: one embed, the text as its description, cut
    to an embed's 4096 characters. A plain-text reply is the one thing this replaces."""
    return discord.Embed(title=title, description=text[:4096], colour=discord.Colour.blurple())


DISMISS = "-# You may dismiss this interface."


def dismissible(embed: discord.Embed) -> discord.Embed:
    """`embed` closing an ephemeral message whose controls are gone: the dismiss line in
    subtext under its text. On a line of its own -- `-#` is subtext only at a line's start."""
    text = (embed.description or "")[:4095 - len(DISMISS)]
    embed.description = f"{text}\n{DISMISS}" if text else DISMISS
    return embed


def closed_embed(title: Optional[str], description: str = "") -> discord.Embed:
    """What a spent prompt is left showing once it has been answered, cancelled or expired."""
    return dismissible(discord.Embed(title=title, description=description, colour=discord.Colour.dark_grey()))


def build_confirm_view(button_label: str, on_confirm,
                       interaction: Optional[discord.Interaction] = None,
                       style: discord.ButtonStyle = discord.ButtonStyle.danger,
                       also: Optional[Tuple[str, Any]] = None) -> 'PanelView':
    """A danger-styled confirm button and a Cancel, timeout=60, sent as
    `view=build_confirm_view(...).framed(prompt)`. Given the `interaction` that sent the
    prompt, an unanswered one closes to say nothing changed rather than leaving a button that
    silently does nothing. `on_confirm` answers on the prompt's message, which is V2.
    `also` is a second way to go ahead, `(label, callback)`."""
    view = PanelView(timeout=60)

    async def confirm(i: discord.Interaction):
        view.stop()
        await on_confirm(i)

    async def go_also(i: discord.Interaction):
        view.stop()
        await also[1](i)

    async def cancel(i: discord.Interaction):
        view.stop()
        await i.response.edit_message(view=panel(closed_embed("Cancelled", "Nothing was changed.")))

    async def expire():
        if interaction is None:
            return
        try:
            await interaction.edit_original_response(
                view=panel(closed_embed("This prompt has expired", "Nothing was changed.")))
        except discord.HTTPException:
            pass

    view.on_timeout = expire
    add_button(view, button_label, confirm, style=style)
    if also:
        add_button(view, also[0], go_also, style=discord.ButtonStyle.primary)
    add_button(view, "Cancel", cancel)
    return view

async def refuse_unregistered(cog, interaction: discord.Interaction) -> bool:
    """True, having said so, when this user has not set up through `/start`.

    The gate in front of every command and button that would create a user's own data --
    see `UserSettings.is_registered`. Answers however far the interaction has got.
    """
    if cog.user_settings.is_registered(interaction.user.id):
        return False
    if interaction.response.is_done():
        await interaction.followup.send(embed=text_embed(NOT_REGISTERED), ephemeral=True)
    else:
        await interaction.response.send_message(embed=text_embed(NOT_REGISTERED), ephemeral=True)
    return True



def cast_refusal(cog, interaction: discord.Interaction) -> Optional[str]:
    """Why this member may not change this channel's cast, or None: administrators and the
    bot owner always, anyone else only where an administrator set Open casting.

    Read through `cast_policy_for_channel`, which must not wake or create a session: the
    check would otherwise invent the session that answers it. In a server only."""
    if (interaction.user.guild_permissions.administrator
            or interaction.user.id == int(defaultConfig.DISCORD_OWNER_ID)):
        return None
    if cog.session_manager.cast_policy_for_channel(
            interaction.guild_id, interaction.channel_id) == CAST_POLICY_OPEN:
        return None
    return CAST_REFUSAL

async def refuse_uninformed(cog, interaction: discord.Interaction, proceed) -> bool:
    """True, having asked, when nobody has yet confirmed this server's members were told.

    Asked of whoever starts a session in a server, once for the server: every path that
    takes a channel from no session, or a draft, to a running one asks this first (the
    cast editor's Start, `/swap`'s new session, MimicGuide in `/help`). Confirming
    records who and when in the server's index, then runs `proceed(i)` -- the path's own
    entry again, handed the confirm press, which finds the server informed and carries on.
    The press answers by closing the prompt, so `proceed` must answer through `followup`.
    Terms 3.
    """
    guild = interaction.guild
    if guild is None:
        return False
    server_id = str(guild.id)
    if cog.server_manager._get_server_index(server_id).get("members_informed"):
        return False

    async def confirm(i: discord.Interaction):
        index = cog.server_manager._get_server_index(server_id)
        index["members_informed"] = {"by": i.user.id, "at": time.time()}
        await asyncio.to_thread(cog.server_manager._save_server_index, server_id, index)
        cog.setup_counts.add("first_sessions")
        await i.response.edit_message(view=panel(closed_embed("Thank you", "Going ahead.")))
        await proceed(i)

    embed = text_embed(MEMBERS_INFORMED_PROMPT.format(server=guild.name), title="Before characters run here")
    await _reply(interaction, view=build_confirm_view("I've told them, go ahead", confirm, interaction,
                                                      style=discord.ButtonStyle.success).framed(embed))
    return True


async def _reply(interaction: discord.Interaction, **kwargs):
    """An ephemeral answer, whether or not the interaction was already answered."""
    if interaction.response.is_done():
        await interaction.followup.send(**kwargs, ephemeral=True)
    else:
        await interaction.response.send_message(**kwargs, ephemeral=True)

async def report_form_error(interaction: discord.Interaction, form: str, error: Exception,
                            message: str = "Form error.") -> None:
    """A modal's `on_error`: log it, then tell the user while the interaction still allows.

    A submit that arrives after Discord's 3 s window fails its first `defer` (10062), and a
    `followup` on an interaction never answered is 10015: raised here, it escaped as "Task
    exception was never retrieved". An expired interaction leaves nowhere to say it.

    That and a connection Discord reset are not the form's fault, and their tracebacks
    are thirty lines of aiohttp: one line each.
    """
    print(f"{form} error: {error}")
    if getattr(error, "code", None) != 10062 and not isinstance(error, ConnectionError):
        traceback.print_exception(error)
    try:
        await _reply(interaction, embed=text_embed(message))
    except (discord.HTTPException, ConnectionError):
        pass

async def send_status(interaction: discord.Interaction, text: str) -> None:
    """Our own "is thinking...": an ephemeral embed saying what a slow command is doing.

    Discord draws "<bot> is thinking..." for a defer and takes no text for it, so this is
    the response itself. The reply must then *replace* it, through `settle_status`: a
    followup would leave this sitting above it, and a view's timeout edits the original
    response, which has to be that reply.

    It ticks as a reply's placeholder does: every ten seconds the embed shows how long the
    command has run, so a slow model call does not look stalled.

    From a button press it takes over that button's message, so a confirm prompt becomes
    its own progress and then its result. That message is Components V2, so the status and
    the reply are drawn in V2 too (`_status_draw`).
    """
    if getattr(interaction, "type", None) is discord.InteractionType.component:
        interaction.extras["status_v2"] = True
        await interaction.response.edit_message(**_status_draw(interaction, _status_embed(text)))
    else:
        await interaction.response.send_message(embed=_status_embed(text), ephemeral=True)
    interaction.extras["status"] = [text, time.monotonic()]
    interaction.extras["status_ticker"] = asyncio.create_task(_tick_status(interaction))


def _status_draw(interaction: discord.Interaction, embed: discord.Embed) -> dict:
    """The edit drawing `embed` over the status: in V2 on a message that is V2."""
    return {"view": panel(embed)} if interaction.extras.get("status_v2") else {"embed": embed}


def _status_embed(text: str, elapsed: float = 0.0) -> discord.Embed:
    description = f"{PLACEHOLDER_EMOJI} {text}"
    if elapsed >= 10:
        description += f"\n-# {int(elapsed) // 60}:{int(elapsed) % 60:02d}"
    return discord.Embed(description=description, colour=discord.Colour.blurple())


def _status_now(interaction: discord.Interaction) -> discord.Embed:
    """The status as it stands: its latest text, and how long the command has run."""
    text, started = interaction.extras["status"]
    return _status_embed(text, time.monotonic() - started)


async def _tick_status(interaction: discord.Interaction) -> None:
    """Redraws the status every ten seconds until `settle_status` cancels it. Bounded by the
    interaction token's fifteen minutes, and ended by the first edit that fails, so a
    command that died without settling stops ticking too."""
    for _ in range(15 * 6):
        await asyncio.sleep(10)
        try:
            await interaction.edit_original_response(**_status_draw(interaction, _status_now(interaction)))
        except Exception:
            return


async def update_status(interaction: discord.Interaction, text: str) -> None:
    """Rewrites `send_status`'s embed as a slow command moves on, keeping its running time.
    Progress only: a failed edit is not the command's failure, so it is swallowed."""
    interaction.extras.setdefault("status", [text, time.monotonic()])[0] = text
    try:
        await interaction.edit_original_response(**_status_draw(interaction, _status_now(interaction)))
    except discord.HTTPException:
        pass


async def settle_status(interaction: discord.Interaction, content: Optional[str] = None, *,
                        embed: Optional[discord.Embed] = None, view=discord.utils.MISSING) -> None:
    """Replace `send_status`'s embed with the reply -- what the first followup after a defer does.

    Text arrives in the status's own embed, so the reply takes its place rather than
    jumping to bare text, and gets an embed's 4096 characters where a message stops at
    2000. A longer Ask MimicGuide answer used to fail this edit and leave the status spinning.

    A screen (`view`, a `PanelView`) turns the status into V2 under the embed's words; the
    status that is V2 already takes the reply in V2 whatever it is.
    """
    ticker = interaction.extras.pop("status_ticker", None)
    if ticker is not None:
        ticker.cancel()
        # Waited out, so no tick is still being written when the reply is.
        await asyncio.wait((ticker,))
    if content is not None and embed is None:
        embed, content = text_embed(content), None
    if isinstance(view, PanelView):
        into = {} if interaction.extras.get("status_v2") else INTO_V2
        await interaction.edit_original_response(**into, view=view.framed(embed) if embed else view)
    elif interaction.extras.get("status_v2"):
        await interaction.edit_original_response(view=panel(embed or text_embed("")))
    else:
        await interaction.edit_original_response(content=content, embed=embed, view=view)


def invalidate_model_cache(cog, user_id: int, profile_name: Optional[str] = None):
    """Drop cached model instances so the next turn rebuilds them from the edited config.

    A cached model carries the system instruction and sampling parameters it was built
    with, so every in-place profile write has to evict it or the setting only takes
    effect once the LRU forgets it.

    Eight call sites had grown four different key predicates: two dropped
    `channel_models` and left `channel_model_last_profile_key` behind, and two widened
    to every profile the user owns in order to change one character's timezone. Keys are
    `(channel_id, owner_id, profile_name)`, with older two-element entries still in the
    cache -- naming a profile narrows to that character, omitting it clears the user.
    """
    stale = [k for k in cog.channel_models
             if isinstance(k, tuple) and len(k) >= 2 and k[1] == user_id
             and (profile_name is None or (len(k) >= 3 and k[2] == profile_name))]
    for k in stale:
        cog.channel_models.pop(k, None)
        cog.channel_model_last_profile_key.pop(k, None)

def compute_window_slice(center_index: int, total_items: int, window_size: int = 25):
    """Computes a [start, end) slice of window_size items centered on center_index (a 0-based
    index into the total_items-length sequence), clamped so the window never runs past either end."""
    half_window = window_size // 2
    start = max(0, center_index - half_window)
    end = start + window_size
    if end > total_items:
        end = total_items
        start = max(0, end - window_size)
    return start, end

class BlockedGuard:
    """Refuses a component interaction from a blocked user, and says nothing.

    `Cog.interaction_check` gates app commands and nothing else -- discord.py routes a
    button or a select to the *view*, which has its own check. So every view in this
    package answered a blacklisted user, and on a public one that is a live hole: the
    Reply button under a global chat embed drives a generation with no command in sight,
    and `is_locked` is a host control, not an access control.

    Tests `generation_blocked`, so both block scopes stop here. Returning False without
    responding is the whole refusal: Discord shows "This interaction failed", and nothing
    here spends a request explaining it.

    `block_exempt`, on the class or on one instance, opens a view anyway. It belongs only
    on what `BLACKLIST_EXEMPT_COMMANDS` opens -- `PrivacyDashboardView`, and the `/terms`
    browser -- and never on anything that can reach a model call.

    Mix in ahead of `ui.View` so this wins the MRO. A view that needs its own check must
    call `await super().interaction_check(interaction)` first and honour a False.

    Reads `self.cog`, which every view in this package takes as its first constructor
    argument. One that has no cog fails **open**, the same way `PanelView.on_timeout`
    returns quietly with no `original_interaction`; `tests/test_blacklist_enforcement.py`
    is what makes that safe, by refusing to let a view miss the guard silently.
    """

    block_exempt = False

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        cog = getattr(self, "cog", None)
        # A screen of their own from before Delete My Account: pressing it would write the
        # account back. Public messages stay usable, and so does /data, to delete again.
        deleted = cog and not self.block_exempt and getattr(cog, "deleted_accounts", {}).get(interaction.user.id)
        message = interaction.message if deleted else None
        if message and message.flags.ephemeral and message.created_at < deleted:
            await interaction.response.send_message(embed=text_embed(
                "This screen is from before you deleted your account. Run the command again."), ephemeral=True)
            return False
        if cog is None or interaction.user.id not in cog.generation_blocked:
            return True
        return self.block_exempt


#: The two bulk sentinels a paginated multi-select carries above its real options.
#: What an edit turning an embed message into Components V2 clears. discord.py sets the flag
#: for a `LayoutView`; Discord refuses it beside content or embeds the message still holds.
INTO_V2 = {"content": None, "embeds": [], "attachments": []}

#: Discord's cap on the words in one Components V2 message, across all its text displays.
V2_TEXT_LIMIT = 4000


def fit_texts(texts: Sequence[str], limit: int = V2_TEXT_LIMIT) -> List[str]:
    """`texts` cut to `limit` characters between them, every one past a shared ceiling cut to
    it: a V2 message over its 4,000 is refused whole, where an embed cut each field to its own
    1,024. One ceiling, so a short text keeps all its words and no long one loses its heading."""
    texts = list(texts)
    budget, left = limit, len(texts)
    for length in sorted(map(len, texts)):
        if length * left > budget:
            break
        budget, left = budget - length, left - 1
    if not left:
        return texts
    cap = budget // left
    return [t if len(t) <= cap else t[:max(0, cap - 1)] + "…" for t in texts]


def embed_panel(embed: discord.Embed, *, limit: int = V2_TEXT_LIMIT, room: int = 40,
                ruled: bool = False) -> ui.Container:
    """An embed's words as a V2 panel. Fields stack -- V2 has no columns -- and blank spacer
    fields are dropped; a thumbnail, else the author's icon, sits beside the title and
    description, and the image under the fields.

    `room` is the components the panel may use of the message's 40: past it, the fields share
    one text display rather than one each. `ruled` draws a `###` heading for each field's name
    and a rule between sections, as the profile dashboard does."""
    author = f"-# {embed.author.name}" if embed.author.name else ""
    head = "\n".join(filter(None, (author, f"## {embed.title}" if embed.title else "",
                                   embed.description or "")))
    blank = lambda text: not (text or "").strip("\u200b ")
    named = "### {}\n{}" if ruled else "**{}**\n{}"
    fields = [field.value if blank(field.name) else named.format(field.name, field.value)
              for field in embed.fields if not (blank(field.name) and blank(field.value))]
    foot = " \u00b7 ".join(filter(None, (embed.footer.text,
                                    embed.timestamp and f"<t:{int(embed.timestamp.timestamp())}:f>")))
    head, *fields = fit_texts([head, *fields, *([f"-# {foot}"] if foot else [])], limit)
    foot, fields = (fields[-1:], fields[:-1]) if foot else ([], fields)
    side = embed.thumbnail.url or embed.author.icon_url
    used = 1 + (3 if head and side else bool(head)) + len(fields) + len(foot) + bool(embed.image.url)
    # A rule before each of the fields and the foot, so it costs a component apiece.
    if ruled:
        used += len(fields) + len(foot)
    if used > room and len(fields) > 1:
        fields = ["\n\n".join(fields)]
    panel = ui.Container(accent_colour=embed.colour)
    if head and side:
        panel.add_item(ui.Section(ui.TextDisplay(head), accessory=ui.Thumbnail(side)))
    elif head:
        panel.add_item(ui.TextDisplay(head))
    for text in fields:
        if ruled:
            panel.add_item(ui.Separator())
        panel.add_item(ui.TextDisplay(text))
    if embed.image.url:
        panel.add_item(ui.MediaGallery(discord.MediaGalleryItem(embed.image.url)))
    for text in foot:
        if ruled:
            panel.add_item(ui.Separator())
        panel.add_item(ui.TextDisplay(text))
    return panel


class PanelView(BlockedGuard, ui.LayoutView):
    """A screen written as an embed over rows of controls, drawn in Components V2.

    Every screen with controls is one, and its message never takes an embed again. Controls go
    in as on a `ui.View`, `add_button(self, ..., row=n)`: a row named keeps it, and one without
    takes the first row with room, as a `ui.View` places it. Each row becomes an action row
    under the panel. `framed(embed)` puts the embed's words above them and returns the view, so
    a repaint is `edit_message(view=self.framed(embed))`.

    On timeout the words stay and the controls go (`strip_on_timeout`): a V2 message with
    nothing in it is refused, so `view=None` cannot close one. Reads `self.original_interaction`.
    """

    #: Whether a timeout takes the controls down, editing through `original_interaction`. On
    #: only where that is this screen's own message: a screen opened in a message of its own
    #: is often handed its parent's interaction, and stripping through it would paint this
    #: panel over the parent.
    strip_on_timeout = False
    #: Said under the words once a timeout has taken the controls away.
    timeout_message: Optional[str] = None
    #: Whether the words are drawn as the profile dashboard's are: a heading and a rule per field.
    ruled = False

    def __init__(self, *, timeout: Optional[float] = 180):
        self._panel: Optional[ui.Container] = None
        self._note: Optional[str] = None
        self._shown_embed: Optional[discord.Embed] = None
        self._grid: Dict[int, list] = {}
        super().__init__(timeout=timeout)

    def add_item(self, item: ui.Item):
        if item._is_v2():
            return super().add_item(item)
        row = item.row
        if row is None:
            row = next((n for n in range(5)
                        if sum(i.width for i in self._grid.get(n, ())) + item.width <= 5), None)
            if row is None:
                raise ValueError("could not find open space for item")
        self._grid.setdefault(row, []).append(item)
        self._lay_out()
        return self

    def remove_item(self, item: ui.Item):
        if item._is_v2():
            return super().remove_item(item)
        self._grid = {n: kept for n, items in self._grid.items()
                      if (kept := [i for i in items if i is not item])}
        self._lay_out()
        return self

    def clear_items(self):
        self._grid = {}
        self._lay_out()
        return self

    def _lay_out(self, controls: bool = True):
        super().clear_items()
        if self._note:
            super().add_item(ui.TextDisplay(self._note))
        if self._panel is not None:
            super().add_item(self._panel)
        if controls:
            for n in sorted(self._grid):
                super().add_item(ui.ActionRow(*self._grid[n]))

    def compose(self, blocks: list, embed: discord.Embed, *,
                note: Optional[str] = None) -> 'PanelView':
        """A panel with controls inside it, beside what they change. `blocks` in order: a str
        of words, None for a rule, (words, accessory) for a button or thumbnail beside them,
        or an ActionRow. `embed` supplies the colour, and is what a timeout falls back to."""
        self._shown_embed, self._note = embed, note
        texts = iter(fit_texts([b if isinstance(b, str) else b[0] for b in blocks
                                if isinstance(b, (str, tuple))], V2_TEXT_LIMIT - len(note or "")))
        panel = ui.Container(accent_colour=embed.colour)
        for block in blocks:
            if block is None:
                panel.add_item(ui.Separator())
            elif isinstance(block, str):
                panel.add_item(ui.TextDisplay(next(texts)))
            elif isinstance(block, tuple):
                panel.add_item(ui.Section(ui.TextDisplay(next(texts)), accessory=block[1]))
            else:
                panel.add_item(block)
        self._panel = panel
        self._lay_out()
        return self

    def lift(self, item: ui.Item) -> ui.Item:
        """Takes `item` out of the rows under the panel to go inside it: a button as it is,
        to sit beside words; a dropdown in a row of its own."""
        self.remove_item(item)
        return item if isinstance(item, ui.Button) else ui.ActionRow(item)

    def compose_fields(self, embed: discord.Embed, *, lead: Sequence = (),
                       under: Optional[Dict[str, ui.ActionRow]] = None, beside: Sequence = (),
                       skip: Sequence[str] = (), note: Optional[str] = None) -> 'PanelView':
        """`embed` as a panel holding its controls, a rule between blocks: `lead` rows under
        the heading, then each of `under`'s fields with its row (or the row alone, with no
        such field), then `beside`'s (words, button) pairs, then the fields left, less `skip`."""
        fields = {f.name: f.value for f in embed.fields}
        named = lambda name, value: (value if not name.strip("\u200b ") else
                                     f"**{name}**\n{value}" if "\n" in value else f"**{name}**: {value}")
        heading = "\n".join(filter(None, (f"## {embed.title}", embed.description)))
        blocks = [heading, *lead]
        for name, row in (under or {}).items():
            blocks += [None, named(name, fields[name]) if name in fields else f"**{name}**", row]
        if beside:
            blocks += [None, *beside]
        rest = [named(n, v) for n, v in fields.items() if n not in (under or {}) and n not in skip]
        if rest:
            blocks += [None, "\n\n".join(rest)]
        if embed.footer.text:
            blocks.append(f"-# {embed.footer.text}")
        return self.compose(blocks, embed, note=note)

    @property
    def controls(self) -> list:
        """The buttons and selects, row by row: what `children` lists on a `ui.View`. Here
        `children` is the panel and the action rows holding them."""
        inside = self._panel.walk_children() if self._panel is not None else ()
        return ([item for item in inside if isinstance(item, (ui.Button, ui.Select))]
                + [item for n in sorted(self._grid) for item in self._grid[n]])

    def framed(self, embed: discord.Embed, *, limit: int = V2_TEXT_LIMIT,
               note: Optional[str] = None) -> 'PanelView':
        """`note`, if given, sits above the panel for this draw only: what an embed of its own
        stacked over the screen's used to say."""
        self._shown_embed, self._note = embed, note and note[:limit // 4]
        self._panel = embed_panel(embed, limit=limit - len(self._note or ""), ruled=self.ruled,
                                  room=40 - bool(note) - len(self._grid) - len(self.controls))
        self._lay_out()
        return self

    async def on_timeout(self):
        interaction = getattr(self, "original_interaction", None)
        if not self.strip_on_timeout or self._panel is None or interaction is None:
            return
        self._grid = {}
        note = self.timeout_message and closed_embed("Expired", self.timeout_message)
        if note:
            PanelView.framed(self, self._shown_embed,
                             limit=V2_TEXT_LIMIT - len(note.description) - len(note.title) - 3)
        else:
            PanelView.framed(self, self._shown_embed)
        self._lay_out(controls=False)
        if note:
            # Below what the panel showed, not over it: an expired draft is still worth
            # reading, and copying out of.
            super().add_item(embed_panel(note))
        try:
            await interaction.edit_original_response(view=self)
        except discord.HTTPException:
            pass   # gone, or past the token's fifteen minutes


def panel(embed: discord.Embed) -> PanelView:
    """`embed`'s words alone on a V2 message: what one shows once its controls are gone."""
    return PanelView(timeout=None).framed(embed)


def closed_panel(text: str) -> ui.LayoutView:
    """`dismissible(text_embed(text))` for a V2 message, which can take no embed: what one
    shows once its controls are gone."""
    return panel(dismissible(text_embed(text)))


SELECT_PAGE = "toggle_page"
SELECT_ALL = "toggle_all"


def bulk_select_options(page_items, all_items, is_selected, *,
                        page_description="Toggle selection for all profiles on this page.",
                        all_description="Toggle selection for all profiles in this source."):
    """The two "Select Page" / "Select All" sentinels, labelled for the current state.

    `is_selected` is called per item. Each label reads as the *undoing* half once its
    scope is fully selected, which is what makes one click reversible by the same click.
    """
    page_selected = bool(page_items) and all(is_selected(i) for i in page_items)
    all_selected = bool(all_items) and all(is_selected(i) for i in all_items)
    return [
        discord.SelectOption(
            label="Unselect Page" if page_selected else "Select Page",
            value=SELECT_PAGE, description=page_description, emoji="\U0001F4C4"),
        discord.SelectOption(
            label="Unselect All" if all_selected else "Select All",
            value=SELECT_ALL, description=all_description, emoji="\U0001F4DA"),
    ]


def resolve_bulk_select(values, page_values, all_values, selected):
    """Apply one multi-select submission to `selected`, returning the new set.

    Four copies of this rule had grown across the package -- the bulk profile picker,
    the share manager and both of the session editor's pickers -- and each had to
    rediscover the part that is not obvious: **a submission only restates the page it
    was made on**. Discord sends the values of the visible options and nothing else, so
    a selection made on page 1 is absent from page 2's payload and must survive it. A
    copy that forgets drops every off-page choice on the next click.

    The sentinels short-circuit and never combine with names: picking "Select All"
    alongside three entries is one gesture with one meaning.
    """
    values, page_values = set(values), set(page_values)
    selected = set(selected)

    if SELECT_PAGE in values:
        return selected - page_values if page_values <= selected else selected | page_values
    if SELECT_ALL in values:
        everything = set(all_values)
        return selected - everything if everything <= selected else selected | everything

    # Only this page's membership is being restated; other pages are not in the payload.
    return (selected - page_values) | (values - {"none"})


class ReportErrorMixin:
    """Tells the user when a control raised, instead of the interaction just dying.

    discord.py's default `on_error` logs and returns, so a failed button looks exactly
    like a button that does nothing. Two views carried a byte-identical copy of this;
    the message is deliberately generic because it is reached from every control.
    """

    error_message = "An unexpected error occurred with this view."

    async def on_error(self, interaction: discord.Interaction, error: Exception, item: ui.Item):
        print(f"Error in {type(self).__name__}: {error}")
        traceback.print_exc()
        try:
            if interaction.response.is_done():
                await interaction.followup.send(embed=text_embed(self.error_message), ephemeral=True)
            else:
                await interaction.response.send_message(embed=text_embed(self.error_message), ephemeral=True)
        except Exception:
            # The interaction token can be dead by the time we get here; there is
            # nowhere left to report to, and raising out of an error handler is worse.
            pass


class TabbedView(PanelView):
    strip_on_timeout = True

    """Base for a screen whose tabs are sibling views: /settings, /mod. The hub's tabs are
    Components V2, so they have their own (`gui_hub.HubBaseView`).

    Each of the three carried its own copy of this constructor and a nav method per
    tab whose body -- defer, construct the sibling, repaint -- differed only in the
    class it named. Subclasses declare `TABS` instead:

        TABS = (("Stats", "stats", lambda v: ModStatsView(v.cog, v.original_interaction)),)

    The factory is handed the view it is navigating away from, so a screen that
    ferries state between its tabs (the moderated user id, say) reads it off there.
    """

    #: ((label, tab_key, factory), ...) in the order the nav bar renders them.
    TABS: tuple = ()

    #: The method that re-renders this screen's controls. Named two ways across the
    #: adopters, and probing for it would silently pick the wrong one on a screen
    #: that grew both.
    REBUILD = "setup_items"

    def __init__(self, cog, interaction: discord.Interaction, current_tab: str):
        super().__init__(timeout=600)
        self.cog = cog
        self.original_interaction = interaction
        self.user_id = interaction.user.id
        self.current_tab = current_tab
        self._add_nav_buttons()

    def _add_nav_buttons(self):
        self.attach_nav(self, self.current_tab, source=self)

    @classmethod
    def _tabs_for(cls, source) -> tuple:
        """The tabs `source`'s viewer is shown. Override to hide one from some viewers."""
        return cls.TABS

    @classmethod
    def attach_nav(cls, target_view: ui.View, current_tab: str, *, source):
        """Render this screen's nav bar onto `target_view`.

        `source` is what the tab factories read: the view itself.
        """
        def nav(factory):
            async def callback(i: discord.Interaction):
                await i.response.defer()
                await factory(source).update_display()
                # The view left behind is still live, on the same interaction: unstopped,
                # its timeout (or a timer, like Stats' refresh) later edits the new tab.
                target_view.stop()
            return callback

        build_tab_nav_bar(target_view, current_tab,
                          [(label, key, nav(factory)) for label, key, factory in cls._tabs_for(source)])

    def _add_page_controls(self, num_pages: int, row: int, *, repaint: bool = True):
        """Attach the page buttons.

        `repaint=True` edits the message in place off the click; `repaint=False`
        defers and repaints through `update_display`.
        """
        build_pagination_controls(self, self.current_page, num_pages, row,
                                  lambda i, delta: self._turn_page(i, delta, repaint))

    async def _turn_page(self, i: discord.Interaction, delta: int, repaint: bool = False):
        self.current_page += delta
        getattr(self, self.REBUILD)()
        if repaint:
            await i.response.edit_message(view=self.framed(self._get_embed()))
        else:
            await i.response.defer()
            await self.update_display()


def match_names(text: str, names: Sequence[str]) -> Tuple[List[str], List[str]]:
    """The `names` a typed list picks, in order, and each word that picks none.

    A whole line that is a name is that name, so an older name holding a space survives
    being prefilled. Otherwise a line splits on spaces and commas, which no name made
    today contains, and each word is the name itself, else the one name equal to it
    ignoring case, else a wildcard (`Luna*`): no name holds `*`, `?` or `[` either.
    """
    exact = set(names)
    folded: Dict[str, List[str]] = {}
    for name in names:
        folded.setdefault(name.lower(), []).append(name)
    picked, unknown = [], []
    for line in text.splitlines():
        line = line.strip()
        for word in ([line] if line in exact else re.split(r"[\s,]+", line)):
            if not word:
                continue
            if word in exact:
                hits = [word]
            elif len(folded.get(word.lower(), ())) == 1:
                hits = folded[word.lower()]
            elif any(c in word for c in "*?["):
                hits = [n for n in names if fnmatch.fnmatchcase(n.lower(), word.lower())]
            else:
                hits = []
            if hits:
                picked.extend(hits)
            else:
                unknown.append(word)
    return list(dict.fromkeys(picked)), unknown


def unmatched_note(unknown: Sequence[str]) -> str:
    """What `match_names` could not place, for the reply after a names field."""
    if not unknown:
        return ""
    shown = ", ".join(f"`{w[:40]}`" for w in unknown[:10])
    more = f" and {len(unknown) - 10} more" if len(unknown) > 10 else ""
    return f"**Not in this list:** {shown}{more}"


class PageJumpModal(ui.Modal):
    """Jump-to-page prompt for any paginated view.

    Replaces three near-identical copies (session audit, data manager, public library)
    that differed only in where they read the page count from, whether their page
    counter was 0- or 1-based, and how they repainted afterwards -- all three now
    arrive as arguments.

    on_jump is awaited as on_jump(interaction, page), with page already converted to
    the caller's indexing convention -- or None, when only the names field was used.

    `on_names` adds that field to a multi-select of names, prefilled with `selected`:
    awaited as on_names(text, replace) before on_jump repaints, it returns a note for
    the user or "". The field mirrors the selection, so `replace` is True -- unless the
    selection is too long to prefill, when the field only adds: saved as an empty
    field, it would have deselected everything it could not show.
    """

    def __init__(self, max_pages: int, on_jump: Callable[..., Awaitable[None]], *,
                 title: str = "Jump to Page", label: str = "Page Number",
                 zero_indexed: bool = False, selected: Sequence[str] = (),
                 on_names: Optional[Callable[[str, bool], Awaitable[str]]] = None):
        super().__init__(title=title)
        self.max_pages = max(1, int(max_pages or 1))
        self.on_jump = on_jump
        self.zero_indexed = zero_indexed
        self.on_names = on_names
        self.page_input = ui.TextInput(
            label=label,
            placeholder=f"Enter a number between 1 and {self.max_pages}",
            required=on_names is None,
            min_length=0 if on_names else 1,
            max_length=5,
        )
        self.add_item(self.page_input)
        if on_names:
            prefill = "\n".join(selected)
            self.replace = len(prefill) <= 4000
            self.prefill = prefill if self.replace else ""
            self.names_input = ui.TextInput(
                label="Selected" if self.replace else "Add (too many selected to list)",
                style=discord.TextStyle.paragraph, required=False, max_length=4000,
                default=self.prefill or None,
                placeholder="One per line, or separated by commas. Luna* is every name starting Luna.")
            self.add_item(self.names_input)

    async def on_submit(self, interaction: discord.Interaction):
        # Parsing is validated separately from running on_jump on purpose. The copies
        # this replaces wrapped both in one try/except ValueError, so a ValueError
        # raised anywhere downstream in the repaint was reported to the user as
        # "please enter a valid number".
        raw = (self.page_input.value or "").strip()
        page = None
        if raw or not self.on_names:
            try:
                page = int(raw)
            except ValueError:
                page = None
            if page is None or page < 1 or page > self.max_pages:
                await interaction.response.send_message(
                    embed=text_embed(f"❌ Please enter a valid number between 1 and {self.max_pages}."),
                    ephemeral=True,
                )
                return

        note = ""
        # Untouched, the field restates the selection: nothing to apply, nothing to save.
        if self.on_names and (self.names_input.value or "") != self.prefill:
            note = await self.on_names(self.names_input.value or "", self.replace)

        if page is not None and self.zero_indexed:
            page -= 1
        await self.on_jump(interaction, page)
        if note:
            await interaction.followup.send(embed=text_embed(note), ephemeral=True)


#: The values of the three page controls a paginated dropdown carries above its items.
PAGE_NAV_VALUES = ("prev_page", "jump_page", "next_page")


def paged_nav_options(current_page: int, num_pages: int, *, values=PAGE_NAV_VALUES,
                      nav_suffix: str = "", always_show_jump: bool = False):
    """Previous / Page n of m (jump) / Next, each only when there is somewhere to go.

    The first options of every paginated dropdown -- the session audit's and the model
    pickers' alike. `values` lets two paginated dropdowns on one view tell their controls
    apart.
    """
    prev_value, jump_value, next_value = values
    options = []
    if current_page > 0:
        options.append(discord.SelectOption(label="◀ Previous Page", value=prev_value,
                                            description=f"Navigate to previous page{nav_suffix}"))
    if always_show_jump or num_pages > 1:
        options.append(discord.SelectOption(label=f"📄 Page {current_page + 1}/{num_pages} (Jump)",
                                            value=jump_value, description="Click to jump to a page number"))
    if current_page < num_pages - 1:
        options.append(discord.SelectOption(label="▶ Next Page", value=next_value,
                                            description=f"Navigate to next page{nav_suffix}"))
    return options


def build_pagination_controls(view: ui.View, current_page: int, num_pages: int, row: int,
                              turn: Callable[[discord.Interaction, int], Awaitable[None]], *,
                              selected: Optional[Callable[[], Sequence[str]]] = None,
                              on_names: Optional[Callable[[str, bool], Awaitable[str]]] = None):
    """◀ n/m ▶ under a paged list, the middle button asking for a page number.

    `turn(interaction, delta)` moves the page by `delta` and repaints. A jump is a turn by
    the distance to the page asked for, so a screen writes one callback and gets all three.
    It may be handed the modal's submission, which edits the same message a click would.

    `on_names` gives a multi-select of names the modal's names field (`PageJumpModal`),
    prefilled from `selected()` -- read at the click, not the render, so a selection
    another admin moved since is not written back over theirs.
    """
    if num_pages <= 1:
        return

    async def jump(i: discord.Interaction):
        async def to_page(submitted: discord.Interaction, page: Optional[int]):
            await turn(submitted, 0 if page is None else page - current_page)
        await i.response.send_modal(PageJumpModal(
            num_pages, to_page, zero_indexed=True,
            selected=selected() if on_names and selected else (), on_names=on_names))

    add_button(view, "◀", lambda i: turn(i, -1), row=row, disabled=current_page == 0)
    add_button(view, f"{'🔎 ' if on_names else ''}{current_page + 1}/{num_pages}", jump, row=row)
    add_button(view, "▶", lambda i: turn(i, 1), row=row, disabled=current_page >= num_pages - 1)

class ConfigModal(ui.Modal):
    def __init__(self, cog, profile_name, is_borrowed, title, fields, parser, callback=None, target_user_id=None):
        super().__init__(title=title[:45])
        self.cog = cog
        self.profile_name = profile_name
        self.is_borrowed = is_borrowed
        self.parser = parser
        self.callback = callback
        self.target_user_id = target_user_id
        # A field is a TextInput's kwargs, or an item already built -- a tick in its Label.
        for f in fields:
            self.add_item(f if isinstance(f, ui.Item) else ui.TextInput(**f))

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            raw_values = {c.custom_id: c.value for c in self.walk_children()
                          if isinstance(c, (ui.TextInput, ui.Checkbox))}
            updates = self.parser(raw_values)
            config_updates = updates.get("config", {})
            prompt_updates = updates.get("prompts", {})
        except ValueError as e:
            await interaction.followup.send(embed=text_embed(f"❌ **Invalid Input:** {suppress_link_previews(str(e))}"), ephemeral=True)
            return
        except Exception:
            await interaction.followup.send(embed=text_embed("❌ Error parsing input."), ephemeral=True)
            return

        uid = self.target_user_id or interaction.user.id

        if self.profile_name == "BULK_APPLY":
            if self.callback: await self.callback(interaction, updates)
            return

        if config_updates:
            target = self.cog.profile_manager._get_profile_config(uid, self.profile_name, self.is_borrowed)
            if target:
                target.update(config_updates)
                self.cog.profile_manager._save_profile_config(uid, self.profile_name, target, self.is_borrowed)
                invalidate_model_cache(self.cog, uid, self.profile_name)

        prompts_saved = False
        if prompt_updates and not self.is_borrowed:
            prompts = self.cog.profile_manager._get_profile_prompts(uid, self.profile_name)
            if prompts:
                prompts.update(prompt_updates)
                self.cog.profile_manager._save_profile_prompts(uid, self.profile_name, prompts)
                prompts_saved = True

        await interaction.followup.send(embed=text_embed(f"✅ Settings updated for '{self.profile_name}'."), ephemeral=True)
        if self.callback: await self.callback(interaction)
        if prompts_saved:
            # The image prompt is rated text. Deferred: gui_profiles imports this module.
            from .gui_profiles import maybe_prompt_rating_after_edit
            await maybe_prompt_rating_after_edit(self.cog, interaction, uid, self.profile_name)

class ActionTextInputModal(ui.Modal):
    def __init__(self, title: str, label: str, placeholder: str, on_submit_callback, default: Optional[str] = None, required: bool = True):
        super().__init__(title=title)
        self.on_submit_callback = on_submit_callback
        self.input = ui.TextInput(
            label=label,
            placeholder=placeholder,
            default=default,
            style=discord.TextStyle.paragraph,
            required=required
        )
        self.add_item(self.input)

    async def on_submit(self, interaction: discord.Interaction):
        await self.on_submit_callback(interaction, self.input.value)

def split_page(title: str, text: str, room: int) -> Dict[str, str]:
    """`text` as pages of at most `room` characters, cut between paragraphs where it can, else
    between lines: {title: text} when it fits, else "title (1/2)", "title (2/2)"... An embed
    held 4,096 characters; a V2 message holds 4,000 across everything on it."""
    if len(text) <= room:
        return {title: text}
    parts, rest = [], text
    while len(rest) > room:
        cut = rest.rfind("\n\n", 0, room)
        if cut < room // 2:
            cut = rest.rfind("\n", 0, room)
        if cut <= 0:
            cut = room
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip("\n")
    parts.append(rest)
    return {f"{title} ({n}/{len(parts)})"[:100]: part for n, part in enumerate(parts, 1)}


class DropdownContentView(PanelView):
    """A reader: a category dropdown, a page dropdown, and the page. A page longer than a V2
    message holds is split into parts (`split_page`), each a page of its own."""

    #: What the author line, the title and the footer may take of a page's 4,000.
    _FRAME = 300

    def __init__(self, content_dict: dict, title: str, links: Sequence[Tuple[str, str]] = (),
                 start_category: Optional[str] = None,
                 start_page: Optional[str] = None, footer: Optional[str] = None):
        super().__init__(timeout=600)
        room = V2_TEXT_LIMIT - self._FRAME - len(title) - len(footer or "")
        content_dict = {cat: {name: text for page, body in pages.items()
                              for name, text in split_page(page, body, room).items()}
                        for cat, pages in content_dict.items()}
        if start_category in content_dict and start_page not in content_dict[start_category]:
            # A "Read more" names the page, not its parts: open on the first.
            start_page = next((p for p in content_dict[start_category]
                               if p.startswith(f"{start_page} (1/")), start_page)
        self.content_dict = content_dict
        self.footer = footer
        self.view_title = title
        #: (label, url) link buttons under the dropdowns.
        self.links = links

        # `start_category` / `start_page` open the browser on one page rather than at
        # the beginning, which is what lets a "Read more" button elsewhere hand the
        # reader the paragraph it was talking about instead of the table of contents.
        # Validated rather than trusted: a caller naming a page that has since been
        # renamed opens the guide at the top, which is a worse answer but not a crash.
        self.selected_category = (start_category if start_category in self.content_dict
                                  else list(self.content_dict.keys())[0])
        pages = self.content_dict[self.selected_category]
        self.selected_page = start_page if start_page in pages else list(pages.keys())[0]
        self._build_view()

    def _build_view(self):
        self.clear_items()
        
        cat_options = [discord.SelectOption(label=cat[:100], value=cat[:100], default=(cat == self.selected_category)) for cat in self.content_dict.keys()]
        async def cat_callback(interaction: discord.Interaction):
            self.selected_category = interaction.data['values'][0]
            self.selected_page = list(self.content_dict[self.selected_category].keys())[0]
            self._build_view()
            await interaction.response.edit_message(view=self.framed(self.get_embed()))
        if len(cat_options) > 1:
            add_select(self, cat_options, cat_callback, placeholder="Select Category...", row=0)
        
        page_options = [discord.SelectOption(label=page[:100], value=page[:100], default=(page == self.selected_page)) for page in self.content_dict[self.selected_category].keys()]
        async def page_callback(interaction: discord.Interaction):
            self.selected_page = interaction.data['values'][0]
            self._build_view()
            await interaction.response.edit_message(view=self.framed(self.get_embed()))
        add_select(self, page_options, page_callback, placeholder="Select Page...", row=1)

        for label, url in self.links:
            self.add_item(ui.Button(label=label, url=url, row=2))

    def get_embed(self) -> discord.Embed:
        content = self.content_dict[self.selected_category][self.selected_page]
        embed = discord.Embed(title=self.selected_page, description=content, color=discord.Color.blurple())
        embed.set_author(name=self.view_title)
        if self.footer:
            embed.set_footer(text=self.footer)
        return embed

    def render(self) -> 'DropdownContentView':
        """The reader on its current page: `send_message(view=reader.render())`."""
        return self.framed(self.get_embed())

class BaseBulkProfileView(PanelView):
    def __init__(self, cog, user_id, include_borrowed=True, timeout=300, exclude_public=False):
        super().__init__(timeout=timeout)
        self.cog = cog
        self.user_id = user_id
        self.include_borrowed = include_borrowed
        self.exclude_public = exclude_public
        self.selected_profiles = set()
        self.current_page = 0
        self.view_source = 'personal'
        self._load_profile_lists()

    def _load_profile_lists(self):
        """Reads the profile index into the two source lists and their cached options.

        Split out of `__init__` so a view whose scope can change after construction --
        the bulk wizard, where Personal/Borrowed/Both is chosen as a first step -- can
        re-scope in place instead of rebuilding the view object and losing the message
        it is attached to.
        """
        index = self.cog.profile_manager._get_user_index(self.user_id)
        self.personal_profiles = sorted(list(index.get("personal", [])))

        # Profiles held in the Public Library can be withheld from a setting that would
        # invalidate their listing. Resolved in a single pass over the public index
        # rather than a _is_profile_public call per profile.
        self.excluded_public = []
        if self.exclude_public:
            published = {d["profile_name"]
                         for d in self.cog.library._iter_public_entries(self.user_id)}
            self.excluded_public = [n for n in self.personal_profiles if n in published]
            self.personal_profiles = [n for n in self.personal_profiles if n not in published]

        self.borrowed_profiles = sorted(list(index.get("borrowed", []))) if self.include_borrowed else []

        # Pre-compute options once to save massive UI overhead
        self._cached_personal_opts = [discord.SelectOption(label=p, value=p) for p in self.personal_profiles]
        self._cached_borrowed_opts = [discord.SelectOption(label=p, value=p) for p in self.borrowed_profiles]

    async def _edit(self, interaction: discord.Interaction):
        """Re-renders this view onto the message it already occupies.

        A hook rather than a literal `edit_message(content=...)` repeated at each of
        the five call sites below, because the bulk wizard renders as an embed: without
        it, paging or selecting a profile would replace that embed with a plain-text
        selection summary.
        """
        await interaction.response.edit_message(
            view=self.framed(text_embed(self._get_selection_feedback_message())))

    def _get_active_list(self):
        return self.personal_profiles if self.view_source == 'personal' else self.borrowed_profiles

    def _build_profile_select_ui(self, row=1):
        active_list = self._get_active_list()
        cached_opts = self._cached_personal_opts if self.view_source == 'personal' else self._cached_borrowed_opts
        
        per_page = 23
        num_pages = max(1, (len(active_list) - 1) // per_page + 1)
        if self.current_page >= num_pages: self.current_page = max(0, num_pages - 1)
        start = self.current_page * per_page
        
        page_items = active_list[start : start + per_page]
        page_opts = cached_opts[start : start + per_page]
        
        options = []
        if page_items:
            options = bulk_select_options(page_items, active_list,
                                          lambda p: p in self.selected_profiles)
            # Default state set directly on the cached objects
            for opt in page_opts:
                opt.default = (opt.value in self.selected_profiles)
                options.append(opt)
        else:
            options = [discord.SelectOption(label="No profiles found", value="none", default=False)]

        placeholder = f"Select {self.view_source} profiles..."
        add_select(self, options, self.profile_select_callback, placeholder=placeholder,
                   min_values=0, max_values=len(options) if page_items else 1, row=row,
                   disabled=not page_items, custom_id="profile_select")

        btn_row = row + 1
        
        # No standalone page counter, and none baked into the Source label either:
        # build_pagination_controls already puts one between the arrows, so both of
        # those were a second copy of the same number sitting next to the first. It
        # also frees the slot that used to take this row to its five-button cap.
        if self.include_borrowed:
            style = discord.ButtonStyle.blurple if self.view_source == 'personal' else discord.ButtonStyle.green
            add_button(self, f"Source: {self.view_source.title()}", self.toggle_source_callback,
                       style=style, row=btn_row, custom_id="toggle_source")

        async def turn(i: discord.Interaction, delta: int):
            self.current_page += delta
            self._build_view()
            await self._edit(i)

        build_pagination_controls(self, self.current_page, num_pages, btn_row, turn,
                                  selected=lambda: sorted(self.selected_profiles),
                                  on_names=self._select_typed_names)

        # Only when there is something to clear. "Select All" across both sources is
        # one click, and undoing it by paging through every page to unselect is not;
        # the dropdown sentinels only ever toggle the source currently in view.
        if self.selected_profiles:
            add_button(self, "Clear", self.clear_selection_callback,
                       style=discord.ButtonStyle.secondary, row=btn_row,
                       custom_id="clear_selection")

    async def _select_typed_names(self, text: str, replace: bool) -> str:
        """The page modal's names field. Matched across both sources whichever is in view,
        as the selection spans them -- a borrow may not take a personal profile's name."""
        picked, unknown = match_names(text, self.personal_profiles + self.borrowed_profiles)
        self.selected_profiles = set(picked) if replace else set(self.selected_profiles) | set(picked)
        return unmatched_note(unknown)

    async def clear_selection_callback(self, interaction: discord.Interaction):
        """Drops the whole selection, both sources, every page."""
        self.selected_profiles.clear()
        self._build_view()
        await self._edit(interaction)

    async def toggle_source_callback(self, interaction: discord.Interaction):
        self.view_source = 'borrowed' if self.view_source == 'personal' else 'personal'
        self.current_page = 0
        self._build_view()
        await self._edit(interaction)

    async def profile_select_callback(self, interaction: discord.Interaction):
        per_page = 23
        active_list = self._get_active_list()
        start = self.current_page * per_page
        self.selected_profiles = resolve_bulk_select(
            interaction.data.get('values', []),
            active_list[start : start + per_page], active_list, self.selected_profiles)

        self._build_view()
        await self._edit(interaction)

    def _get_selection_feedback_message(self) -> str:
        count = len(self.selected_profiles)
        if count == 0: return "Select profiles to apply the action to."
        profile_list = sorted(list(self.selected_profiles))
        message = f"**Selected Profiles ({count}):**\n" + "\n".join(f"- `{name}`" for name in profile_list[:10])
        if count > 10: message += f"\n...and {count - 10} more."
        return message
    
    def _build_view(self):
        raise NotImplementedError
