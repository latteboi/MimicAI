import os
import io
import re
import time
import uuid
import base64
import asyncio
import traceback
from typing import Dict, Any, Optional, Tuple, List

import discord
from discord import app_commands
from discord.ext import commands

from ..utils.constants import (
    PLACEHOLDER_EMOJI, IMAGE_QUEUE_PRIORITY, STATUS_SEARCHING_WEB,
    DEFAULT_IMAGE_APPEARANCE, DEFAULT_IMAGE_GROUNDING, DEFAULT_IMAGE_MODEL,
    IMAGE_OUTPUT_KEYS, IMAGE_SAMPLING_KEYS, PROFILE_MESSAGE_MAX_LENGTH,
)
from ..utils.constants import IMAGE_REF_ATTACHED, IMAGE_REF_REPLIED, SAFETY_SETTINGS
from ..utils.helpers import (_split_into_sentences_with_abbreviations,
                             _yield_message_chunks, apply_typing_cursor, attachment_mime, image_command_prompt, image_rag_enabled,
                             typing_cursor_cost, upload_too_large)
from ..utils.attachment_limits import over_attachment_limit
from ..utils.http_client import get_capped, get_shared_client
from .storage_manager import IOManager
from .session_manager import NEW_SESSION_COMPACTION
from ..gui.base_components import refuse_unregistered, text_embed

MAX_EMOJI_SIZE_BYTES = 256 * 1024  # Discord's limit on an uploaded emoji, app or guild.
# The placeholder to fall back to when a custom one cannot be made to render on a child.
# Not PLACEHOLDER_EMOJI: that is the value this whole path exists to translate, and it is
# itself a custom mention whenever the deployment has set one.
UNRESOLVABLE_EMOJI_FALLBACK = "\u23f3"
# One typing beat shows for ten seconds; the loop re-sends inside that. The cap is the
# backstop for a loop nothing stopped, so it is longer than any turn but not unbounded.
TYPING_REFRESH_SECONDS = 7.0
TYPING_MAX_SECONDS = 300.0


def _cancel_typing(typing_tasks: Dict[Tuple[str, int], asyncio.Task], key: Tuple[str, int]) -> None:
    task = typing_tasks.pop(key, None)
    if task:
        task.cancel()


class ChildBotManager:
    """Owns in-process child bot client instances, command trees, presence synchronization,
    and direct Discord API delivery without subprocesses or WebSocket IPC.
    """

    def __init__(self, cog):
        self.cog = cog
        self.clients: Dict[str, commands.Bot] = {}
        self.bot_tasks: Dict[str, asyncio.Task] = {}
        self.typing_tasks: Dict[Tuple[str, int], asyncio.Task] = {}
        self.pending_toggles: Dict[str, Dict[str, Any]] = {}
        self.queue_worker_task: Optional[asyncio.Task] = None
        # bot_id -> {source emoji as the parent writes it: what that child can render}.
        # One or two entries per child -- a profile has one placeholder -- and dropped
        # with the client in shutdown_bot.
        self.child_emoji_map: Dict[str, Dict[str, str]] = {}
        # Signature of the profile shards the last _load_child_bots() scan was built
        # from. See _profiles_scan_signature for why this is safe to trust.
        self._child_bot_scan_signature: Optional[Tuple] = None
        # (bot_id, message_id) -> the newest edit not yet applied (None: one is in flight).
        # A key is present exactly while _apply_edits runs for it, so it drains itself.
        self._pending_edits: Dict[Tuple[str, Any], Optional[Dict[str, Any]]] = {}

    def _is_borrow_of(self, borrower_id: int, borrow_name: str, owner_id: int, source_pid: Optional[str]) -> bool:
        """Whether borrower_id's borrow `borrow_name` was made from owner_id's profile `source_pid`.

        By PID. The borrow's `original_profile_name` is a snapshot, so matching it against
        the bot's profile name stopped finding every borrow once the author renamed the
        profile, and found a borrow of a different profile once the old name was reused.
        """
        if not source_pid:
            return False
        b_data = self.cog.profile_manager._get_profile_config(borrower_id, borrow_name, True) or {}
        try:
            same_owner = int(b_data.get("original_owner_id", 0)) == int(owner_id)
        except (TypeError, ValueError):
            return False
        return same_owner and b_data.get("original_pid") == source_pid

    def _find_borrowed_name_for_owner(self, author_id: int, original_owner_id: int, source_pid: Optional[str]) -> Optional[str]:
        """The name under which author_id has borrowed original_owner_id's profile `source_pid`, if any."""
        author_index = self.cog.profile_manager._get_user_index(author_id)
        for b_name in author_index.get("borrowed", []):
            if self._is_borrow_of(author_id, b_name, original_owner_id, source_pid):
                return b_name
        return None

    #: What a child bot tells someone it may not speak for here (`_speaker_for`): sent
    #: to the hub only when the hub lists it (`_refusal`).
    BORROW_FIRST = ("The owner of this bot's profile is not in this server, and you have not "
                    "borrowed the profile. Borrow it from `/profile hub` first.")
    NOT_BORROWABLE = ("The owner of this bot's profile is not in this server, and the profile is "
                      "not available to borrow, so the bot cannot speak here.")

    def _refusal(self, bot_config: Dict) -> str:
        listed = self.cog.library._find_public_entry_id(bot_config['owner_id'], bot_config.get('pid'))
        return self.BORROW_FIRST if listed else self.NOT_BORROWABLE

    def _speaker_for(self, bot_config: Dict, guild_id: Optional[int],
                     user_id: Optional[int]) -> Optional[Tuple[int, str]]:
        """(owner, profile name) this bot speaks as for `user_id` in this server, or None.

        Its owner's own profile while the owner is a member here, or a System profile,
        which is everyone's. Anywhere else, only `user_id`'s own borrow of it: inviting
        a child bot must not hand a stranger's server the character it speaks for. A
        server the parent cannot see counts as one the owner is not in.
        """
        owner, name = bot_config['owner_id'], bot_config['profile_name']
        guild = self.cog.bot.get_guild(guild_id) if guild_id else None
        if ((guild is not None and guild.get_member(owner))
                or self.cog.profile_manager._pid_class(bot_config.get('pid')) == "system"):
            return owner, name
        if user_id is None:
            return None
        borrowed = self._find_borrowed_name_for_owner(user_id, owner, bot_config.get('pid'))
        return (user_id, borrowed) if borrowed else None

    def _profiles_scan_signature(self) -> Tuple:
        """A cheap fingerprint of every profile shard on disk.

        _load_child_bots has to open, decrypt, zstd-decompress and parse every
        profile.json.gz just to find the handful that carry a child_bot key. Boot calls
        it three times within milliseconds (cog __init__, on_ready, then
        start_all_child_bots), and every child-bot create/delete calls it again.

        stat() is orders of magnitude cheaper than that pipeline, and writes go through
        IOManager's atomic temp-file + os.replace, which always moves mtime. So if the
        (path, mtime_ns, size) tuple of every shard is unchanged, the parsed result is
        unchanged too, and the scan can be skipped outright.

        Unlike an index file this holds no state of its own and cannot drift: a shard
        that changes always changes the signature.
        """
        entries = []
        users_dir = self.cog.USERS_DIR
        if not os.path.isdir(users_dir):
            return ()
        for user_id_str in sorted(os.listdir(users_dir)):
            if not user_id_str.isdigit():
                continue
            profiles_dir = os.path.join(users_dir, user_id_str, "profiles")
            if not os.path.isdir(profiles_dir):
                continue
            for pid_folder in sorted(os.listdir(profiles_dir)):
                profile_file = os.path.join(profiles_dir, pid_folder, "profile.json.gz")
                try:
                    st = os.stat(profile_file)
                except OSError:
                    continue
                entries.append((profile_file, user_id_str, pid_folder,
                                st.st_mtime_ns, st.st_size))
        return tuple(entries)

    def _load_child_bots(self, force: bool = False):
        """Rebuilds cog.child_bots from the profile shards, skipping the work when
        nothing on disk has changed since the last scan. Pass force=True to rescan
        regardless.
        """
        signature = self._profiles_scan_signature()
        if not force and signature == self._child_bot_scan_signature:
            return

        child_bots: Dict[str, Dict[str, Any]] = {}
        by_owner_profile: Dict[Tuple[int, str], str] = {}

        for path, user_id_str, pid_folder, _mtime, _size in signature:
            # Cached, and these are the same entries _get_profile_by_pid wants: the
            # signature changing means *one* profile moved, but the rescan re-reads
            # every profile on disk, so without this a single edit costs a full
            # decrypt of the lot. With it, one cold read and the rest warm.
            profile_data = IOManager.read_json_gzip_cached(path, self.cog.fernet)
            if not profile_data or not profile_data.get("child_bot"):
                continue
            bot_data = profile_data["child_bot"]
            if not isinstance(bot_data, dict) or "bot_id" not in bot_data:
                continue
            bot_data["owner_id"] = int(user_id_str)
            bot_data["profile_name"] = profile_data.get("name", pid_folder)
            bot_data["pid"] = pid_folder
            child_bots[bot_data["bot_id"]] = bot_data
            by_owner_profile[(bot_data["owner_id"], bot_data["profile_name"])] = bot_data["bot_id"]

        # Swap in only once the scan has completed, so a failure part-way through
        # leaves the previous (working) mapping in place rather than a partial one.
        self.cog.child_bots = child_bots
        self.cog.child_bots_by_owner_profile = by_owner_profile
        self._child_bot_scan_signature = signature

    async def start_all_child_bots(self):
        """Launches all configured child bots directly into the shared asyncio event loop.

        Reads `cog.child_bots` as the caller last loaded it -- on_ready, its only caller,
        loads first, off the loop."""
        if not self.queue_worker_task or self.queue_worker_task.done():
            self.queue_worker_task = asyncio.create_task(self._manager_queue_listener())

        for bot_id, config in list(self.cog.child_bots.items()):
            if bot_id in self.clients:
                continue
            try:
                token_encrypted = config.get("token_encrypted")
                if not token_encrypted:
                    continue
                try:
                    token = self.cog.fernet.decrypt(token_encrypted.encode()).decode()
                except Exception:
                    token = token_encrypted

                await self.launch_bot(
                    bot_id=bot_id,
                    token=token,
                    owner_id=config.get("owner_id"),
                    profile_name=config.get("profile_name"),
                    profile_id=config.get("pid"),
                    presence=config.get("presence")
                )
            except Exception as e:
                print(f"[ChildBotManager] Failed to launch child bot {bot_id}: {e}")

    async def launch_bot(self, bot_id: str, token: str, owner_id: Optional[int] = None, profile_name: Optional[str] = None, profile_id: Optional[str] = None, presence: Optional[Dict] = None):
        """Instantiates a dedicated discord client running concurrently in the main event loop."""
        if bot_id in self.clients:
            return

        intents = discord.Intents.none()
        intents.guilds = True

        # max_messages=None for the same reason as the parent in BotManager, and it
        # matters more here: every child bot is another commands.Bot in this same
        # process, so the default 1000-message deque would be paid once per child.
        # Intents.none() means they receive no MESSAGE_CREATE to cache anyway -- this
        # keeps that true if the intents are ever widened.
        # allowed_mentions as the parent's, in BotManager: no @everyone or role pings.
        child = commands.Bot(command_prefix="!", intents=intents, max_messages=None,
                             allowed_mentions=discord.AllowedMentions(everyone=False, roles=False))
        self.clients[bot_id] = child
        parent_name = self.cog.bot.user.name if self.cog.bot.user else "MimicAI"
        parent_id = self.cog.bot.user.id if self.cog.bot.user else 0

        # Every child bot is its own CommandTree, and a tree with no on_error falls
        # through to the library default: it logs "Ignoring exception in command" and
        # never acknowledges the interaction, so a non-admin pressing /toggle waited out
        # Discord's three-second timeout and was told the bot did not respond. The
        # parent's cog_app_command_error covers the parent's tree only -- these commands
        # are registered on `child.tree` and are reached by neither it nor the cog.
        @child.tree.error
        async def on_child_command_error(interaction: discord.Interaction, error: app_commands.AppCommandError):
            if isinstance(error, app_commands.MissingPermissions):
                msg = "You need the **Server Administrator** permission to use this command."
            elif isinstance(error, app_commands.CheckFailure):
                msg = "You do not have the required permissions to use this command."
            elif isinstance(error, app_commands.CommandOnCooldown):
                msg = f"This command is on cooldown. Please try again in {int(error.retry_after)} second(s)."
            else:
                print(f"[ChildBotManager] Unhandled command error on bot {bot_id}: {error}")
                traceback.print_exc()
                msg = "An unexpected error occurred. Please report this to the bot owner."

            # /toggle defers before it can fail, so the reply has to go wherever the
            # interaction currently is; a dead one is nothing more we can do about.
            try:
                if interaction.response.is_done():
                    await interaction.followup.send(embed=text_embed(msg), ephemeral=True)
                else:
                    await interaction.response.send_message(embed=text_embed(msg), ephemeral=True)
            except (discord.NotFound, discord.HTTPException):
                pass

        # The parent's command block lives on its cog, which this tree is outside of: a
        # blocked user gets nothing here either (`_refused_by_blacklist`).
        async def refuse_blocked(interaction: discord.Interaction) -> bool:
            return interaction.user.id not in self.cog.generation_blocked
        child.tree.interaction_check = refuse_blocked

        # A child invited to a blocked server without the parent never meets
        # `leave_blocked_guild`, which walks the parent's servers.
        async def leave_if_blocked(guild: discord.Guild):
            if guild.id in self.cog.blocked_guilds_leave:
                try:
                    await guild.leave()
                except discord.HTTPException as e:
                    print(f"[GuildBlock] Child bot {bot_id} could not leave {guild.id}: {e}")
        child.add_listener(leave_if_blocked, "on_guild_join")

        # --- Register Commands ---
        @child.tree.command(name="whoami", description="Displays information about this bot's identity.")
        async def whoami(interaction: discord.Interaction):
            embed = discord.Embed(
                title=f"Bot Identity: {child.user.name}",
                description=f"Managed by {parent_name}.",
                color=discord.Color.blue()
            )
            embed.set_thumbnail(url=child.user.display_avatar.url)
            owner_mention = f"<@{owner_id}>" if owner_id else "Unknown"
            embed.add_field(name="Profile Owner", value=owner_mention, inline=True)
            embed.add_field(name="Profile ID", value=str(profile_id) if profile_id else "Unknown", inline=True)
            embed.add_field(name="Profile Name", value=str(profile_name) if profile_name else "Unknown", inline=True)

            if owner_id and interaction.user.id == int(owner_id):
                class InProcessPresenceView(discord.ui.View):
                    def __init__(view_self, b_id):
                        super().__init__(timeout=120)
                        view_self.b_id = b_id

                        status_options = [
                            discord.SelectOption(label="Online", value="online", emoji="🟢"),
                            discord.SelectOption(label="Idle", value="idle", emoji="🌙"),
                            discord.SelectOption(label="Do Not Disturb", value="dnd", emoji="⛔"),
                            discord.SelectOption(label="Invisible", value="invisible", emoji="🔘")
                        ]
                        view_self.status_select = discord.ui.Select(placeholder="Change Online Status...", options=status_options, row=0)
                        view_self.status_select.callback = view_self.status_callback
                        view_self.add_item(view_self.status_select)

                        activity_options = [
                            discord.SelectOption(label="Playing...", value="playing", emoji="🎮"),
                            discord.SelectOption(label="Watching...", value="watching", emoji="📺"),
                            discord.SelectOption(label="Listening to...", value="listening", emoji="🎧"),
                            discord.SelectOption(label="Competing in...", value="competing", emoji="🏆"),
                            discord.SelectOption(label="Streaming...", value="streaming", emoji="🟪")
                        ]
                        view_self.act_select = discord.ui.Select(placeholder="Set Activity Type...", options=activity_options, row=1)
                        view_self.act_select.callback = view_self.act_callback
                        view_self.add_item(view_self.act_select)

                        clear_btn = discord.ui.Button(label="Clear Activity", style=discord.ButtonStyle.danger, row=2)
                        clear_btn.callback = view_self.clear_callback
                        view_self.add_item(clear_btn)

                    async def status_callback(view_self, i: discord.Interaction):
                        status_map = {"online": discord.Status.online, "idle": discord.Status.idle, "dnd": discord.Status.dnd, "invisible": discord.Status.invisible}
                        val = view_self.status_select.values[0]
                        act = child.activity
                        await child.change_presence(status=status_map[val], activity=act)
                        await self.handle_child_bot_presence({"bot_id": view_self.b_id, "presence": {"status": val}})
                        await i.response.send_message(embed=text_embed(f"Status changed to **{val.title()}**."), ephemeral=True)

                    async def act_callback(view_self, i: discord.Interaction):
                        val = view_self.act_select.values[0]

                        class InProcessActModal(discord.ui.Modal, title="Set Activity Details"):
                            text_in = discord.ui.TextInput(label="Activity Text", placeholder="e.g. the conversation", required=True, max_length=128)

                            def __init__(modal_self, b_id, atype):
                                super().__init__()
                                modal_self.b_id = b_id
                                modal_self.atype = atype
                                if atype == "streaming":
                                    modal_self.url_in = discord.ui.TextInput(label="Twitch/YouTube URL", placeholder="https://twitch.tv/example", required=True)
                                    modal_self.add_item(modal_self.url_in)

                            async def on_submit(modal_self, mi: discord.Interaction):
                                text = modal_self.text_in.value.strip()
                                url = getattr(modal_self, "url_in", None)
                                url_val = url.value.strip() if url else None

                                act_classes = {"playing": discord.ActivityType.playing, "watching": discord.ActivityType.watching, "listening": discord.ActivityType.listening, "competing": discord.ActivityType.competing}
                                if modal_self.atype == "streaming":
                                    act = discord.Streaming(name=text, url=url_val)
                                else:
                                    act = discord.Activity(type=act_classes[modal_self.atype], name=text)

                                stat = child.status
                                await child.change_presence(status=stat, activity=act)
                                await self.handle_child_bot_presence({"bot_id": modal_self.b_id, "presence": {"activity_type": modal_self.atype, "activity_text": text, "activity_url": url_val}})
                                await mi.response.send_message(embed=text_embed(f"Activity set to **{modal_self.atype.title()} {text}**."), ephemeral=True)

                        await i.response.send_modal(InProcessActModal(view_self.b_id, val))

                    async def clear_callback(view_self, i: discord.Interaction):
                        stat = child.status
                        await child.change_presence(status=stat, activity=None)
                        await self.handle_child_bot_presence({"bot_id": view_self.b_id, "presence": {"activity_type": None, "activity_text": None, "activity_url": None}})
                        await i.response.send_message(embed=text_embed("Activity cleared."), ephemeral=True)

                await interaction.response.send_message(embed=embed, view=InProcessPresenceView(bot_id), ephemeral=True)
            else:
                await interaction.response.send_message(embed=embed, ephemeral=True)

        @child.tree.command(name="toggle", description="Toggles this bot's participation in this channel (Admin Only).")
        @app_commands.checks.has_permissions(administrator=True)
        async def toggle(interaction: discord.Interaction):
            if parent_id and interaction.guild:
                try:
                    await interaction.guild.fetch_member(parent_id)
                except discord.NotFound:
                    await interaction.response.send_message(embed=text_embed("You need to invite MimicAI (parent bot) to this server to use child bots."), ephemeral=True)
                    return
                except Exception:
                    await interaction.response.send_message(embed=text_embed("An error occurred while verifying parent bot presence."), ephemeral=True)
                    return
            # It writes a session the toggling admin owns.
            if await refuse_unregistered(self.cog, interaction):
                return

            await interaction.response.defer(ephemeral=True)
            correlation_id = str(uuid.uuid4())

            toggle_data = {
                "action": "toggle_session_participation",
                "bot_id": bot_id,
                "channel_id": interaction.channel_id,
                "guild_id": interaction.guild_id,
                "user_id": interaction.user.id,
                "correlation_id": correlation_id
            }

            res = await self.handle_child_bot_toggle(toggle_data)
            await interaction.followup.send(embed=text_embed(res or "Updated channel participation."), ephemeral=True)

        # Background runner task
        async def runner():
            try:
                async def enforce_bio_loop():
                    await child.wait_until_ready()
                    while not child.is_closed():
                        try:
                            app_info = await child.application_info()
                            sig = f"Managed by {parent_name}."
                            if not app_info.description or sig not in app_info.description:
                                new_desc = (app_info.description or "")
                                if len(new_desc) + len(sig) > 400:
                                    new_desc = new_desc[:400 - len(sig)]
                                new_desc += sig
                                await child.http.request(discord.http.Route('PATCH', '/applications/@me'), json={'description': new_desc})
                        except Exception as e:
                            print(f"[ChildBotManager] Could not enforce bio for {bot_id}: {e}")
                        await asyncio.sleep(3600)

                async def on_ready_sync():
                    await child.wait_until_ready()
                    for guild in list(child.guilds):
                        await leave_if_blocked(guild)
                    try:
                        if presence:
                            status_val = presence.get("status", "online")
                            status_map = {"online": discord.Status.online, "idle": discord.Status.idle, "dnd": discord.Status.dnd, "invisible": discord.Status.invisible}
                            atype = presence.get("activity_type")
                            text = presence.get("activity_text")
                            url = presence.get("activity_url")
                            act = None
                            if atype and text:
                                act_classes = {"playing": discord.ActivityType.playing, "watching": discord.ActivityType.watching, "listening": discord.ActivityType.listening, "competing": discord.ActivityType.competing}
                                if atype == "streaming":
                                    act = discord.Streaming(name=text, url=url)
                                elif atype in act_classes:
                                    act = discord.Activity(type=act_classes[atype], name=text)

                            await child.change_presence(status=status_map.get(status_val, discord.Status.online), activity=act)

                        await child.tree.sync()
                    except Exception as e:
                        print(f"[ChildBotManager] {bot_id} sync failed: {e}")

                # Use standard asyncio.create_task on the active event loop instead of child.loop
                asyncio.create_task(enforce_bio_loop())
                asyncio.create_task(on_ready_sync())
                await child.start(token)
            except asyncio.CancelledError:
                pass
            except Exception as e:
                print(f"[ChildBotManager] Child bot {bot_id} failed: {e}")
            finally:
                self.clients.pop(bot_id, None)

        self.bot_tasks[bot_id] = asyncio.create_task(runner())

    # --- Emoji identity -------------------------------------------------------

    async def resolve_emoji_for_child(self, bot_id: str, emoji: str) -> str:
        """`emoji` in the form this child application can actually render.

        A custom emoji is an id, and an id belongs to one guild or to one application.
        Every child bot is a *separate* application with its own token, in none of the
        parent's guilds and owning none of the parent's application emojis -- so posting
        the parent's `<a:name:id>` verbatim puts that literal text in the channel, which
        is the whole quirk. There is no shared id to reach for: the same picture has to
        exist under each application's own id.

        So: unicode passes through untouched, an emoji from a guild the child is also in
        passes through untouched, and anything left is mirrored once onto the child's own
        application. Discord keeps application emojis, so a restart finds the mirror by
        name instead of uploading it again.

        Whatever cannot be mirrored resolves to a plain hourglass. A placeholder that is
        the wrong picture still reads as "working on it"; raw `<a:name:123>` markup in
        the channel reads as a bug, which is what it is.
        """
        if not emoji or not (emoji.startswith("<") and emoji.endswith(">")):
            return emoji

        bot_id = str(bot_id)
        cached = self.child_emoji_map.get(bot_id, {}).get(emoji)
        if cached is not None:
            return cached

        child = self.clients.get(bot_id)
        if not child or not child.is_ready():
            # Nothing will be sent through this client anyway -- execute_send returns
            # early on exactly this test -- and a not-yet-ready client's guild cache
            # cannot answer the question below, so this must not be remembered.
            return emoji

        try:
            partial = discord.PartialEmoji.from_str(emoji)
        except Exception:
            return emoji
        if partial.id is None:
            return emoji

        # get_emoji reads this client's own guild caches: a hit means the child shares a
        # server with the emoji and may use it as it stands. Children run with
        # Intents.guilds, so those caches are populated.
        if child.get_emoji(partial.id) is not None:
            resolved = emoji
        else:
            resolved = await self._mirror_emoji_to_child(child, partial) or UNRESOLVABLE_EMOJI_FALLBACK

        # Failures are cached too. The causes -- the application's emoji list is full,
        # the image is gone, the token cannot upload -- do not clear on their own, and
        # retrying per placeholder edit means one upload attempt every ten seconds for
        # the life of the round. A restart is the retry.
        self.child_emoji_map.setdefault(bot_id, {})[emoji] = resolved
        return resolved

    async def _mirror_emoji_to_child(self, child: commands.Bot, partial: discord.PartialEmoji) -> Optional[str]:
        """Copies one emoji onto `child`'s own application. Returns its new mention.

        The name is derived from the source id rather than copied, so it is stable across
        restarts (this is how the mirror is found again) and cannot collide with a
        different emoji that happens to share a name.
        """
        stem = re.sub(r"[^A-Za-z0-9_]", "", partial.name or "")[:23] or "mimic"
        name = f"{stem}_{str(partial.id)[-8:]}"

        try:
            for existing in await child.fetch_application_emojis():
                if existing.name == name:
                    return str(existing)
        except Exception as e:
            print(f"[ChildBotManager] Could not list application emojis for {child.user}: {e}")
            return None

        try:
            # 128 is Discord's own emoji size. An animated source over the 256 KB upload
            # limit at 128 is retried at 96 before it is given up for a still picture.
            # `<:name:id>` carries no animated flag (the Generation Visual modal writes it
            # that way unless the user typed `a:`), and a main-bot message still animates
            # because the client knows the emoji. Read from the markup alone, the mirror
            # was the still PNG. The CDN answers 415 to `.gif` for a static emoji, so ask
            # for the GIF first and fall back to the PNG.
            base = f"https://cdn.discordapp.com/emojis/{partial.id}"
            resp = None
            for ext, size in (("gif", 128), ("gif", 96), ("png", 128)):
                if ext == "gif" and resp is not None and resp.status_code != 200:
                    continue  # not animated: the second GIF size would 415 too
                resp = await get_capped(get_shared_client(), f"{base}.{ext}?size={size}",
                                        MAX_EMOJI_SIZE_BYTES, timeout=15.0)
                if resp.content is not None:
                    break
            else:
                return None
            created = await child.create_application_emoji(name=name, image=resp.content)
            return str(created)
        except Exception as e:
            print(f"[ChildBotManager] Could not mirror emoji {partial} to {child.user}: {e}")
            return None

    async def shutdown_bot(self, bot_id: str):
        """Gracefully disconnects and terminates an in-process child bot client."""
        bot_id_str = str(bot_id)
        child = self.clients.get(bot_id_str)
        if child:
            try:
                await child.change_presence(status=discord.Status.offline)
                await child.close()
            except Exception:
                pass
            self.clients.pop(bot_id_str, None)
        self.child_emoji_map.pop(bot_id_str, None)

        task = self.bot_tasks.get(bot_id_str)
        if task and not task.done():
            task.cancel()
            self.bot_tasks.pop(bot_id_str, None)

    async def shutdown_all(self):
        """Terminates all running child bot instances."""
        if self.queue_worker_task and not self.queue_worker_task.done():
            self.queue_worker_task.cancel()
        for bot_id in list(self.clients.keys()):
            await self.shutdown_bot(bot_id)

    async def _manager_queue_listener(self):
        """Asynchronously consumes manager queue instructions for cog interoperability."""
        while True:
            try:
                command = await self.cog.manager_queue.get()
                action = command.get("action")

                if action == "launch_bot":
                    bot_id = str(command.get("bot_id"))
                    token = command.get("token")
                    cfg = command.get("config") or {}
                    self.cog.child_bots[bot_id] = cfg
                    await self.launch_bot(
                        bot_id=bot_id,
                        token=token,
                        owner_id=cfg.get("owner_id"),
                        profile_name=cfg.get("profile_name"),
                        profile_id=cfg.get("pid"),
                        presence=cfg.get("presence")
                    )

                elif action == "shutdown_bot":
                    bot_id = str(command.get("bot_id"))
                    self.cog.child_bots.pop(bot_id, None)
                    await self.shutdown_bot(bot_id)

                elif action == "send_to_child":
                    bot_id = str(command.get("bot_id"))
                    payload = command.get("payload", {})
                    child_action = payload.get("action")

                    if child_action == "send_message":
                        asyncio.create_task(self.execute_send(bot_id, payload))
                    elif child_action == "regenerate_message":
                        self._queue_edit(bot_id, payload)
                    elif child_action == "delete_message":
                        asyncio.create_task(self.execute_delete(bot_id, payload))
                    elif child_action == "start_typing":
                        # Awaited, not a task: it never suspends, and as a task a stop_typing
                        # queued right behind it ran first and left a loop nothing stopped.
                        await self.execute_typing(bot_id, payload)
                    elif child_action == "stop_typing":
                        ch_id = payload.get("channel_id")
                        t_key = (bot_id, ch_id)
                        if t_key in self.typing_tasks:
                            self.typing_tasks[t_key].cancel()
                            self.typing_tasks.pop(t_key, None)

            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[ChildBotManager] Queue listener error: {e}")

    async def stop_typing(self, bot_id: str, channel_id: int):
        """Immediately stops the typing loop for a given child bot and channel."""
        task_key = (str(bot_id), channel_id)
        if task_key in self.typing_tasks:
            self.typing_tasks[task_key].cancel()
            self.typing_tasks.pop(task_key, None)

    def _signer(self, bot_id: str, payload: Dict[str, Any]) -> Optional[Tuple[int, str]]:
        """Whose a child bot's message is, for its signature: the seat the producer names
        (`payload["signer"]`, owner ID and profile name -- a borrower's seat on someone
        else's bot), else the profile the bot speaks as. An explicit `"signer": None` is a
        placeholder or status line, which says nothing of the character's: unsigned."""
        if "signer" in payload and payload["signer"] is None:
            return None
        owner_id, name = payload.get("signer") or (None, None)
        if owner_id is not None and name:
            return int(owner_id), name
        cfg = self.cog.child_bots.get(str(bot_id)) or {}
        if cfg.get("owner_id") and cfg.get("profile_name"):
            return cfg["owner_id"], cfg["profile_name"]
        return None

    async def execute_send(self, bot_id: str, payload: Dict[str, Any]) -> List[discord.Message]:
        channel_id = payload.get("channel_id")
        task_key = (str(bot_id), channel_id)
        bot = self.clients.get(str(bot_id))
        content = payload.get("content", "")
        realistic_typing = payload.get("realistic_typing", False)
        # A paced reply sleeps before its first post: the indicator stays up through that
        # (stopped below, just before the post), where any other send posts at once.
        if not (realistic_typing and content.strip()) or not bot or not bot.is_ready():
            _cancel_typing(self.typing_tasks, task_key)
        if not bot or not bot.is_ready():
            return []

        attachment_data = payload.get("attachment")
        typing_cps = payload.get("typing_cps", 30.0)
        typing_max_delay = payload.get("typing_max_delay", 2.5)
        typing_mode = payload.get("typing_mode", "sentence")
        # Resolved by the producer, not here: this manager is handed a payload, not a
        # profile, and the webhook path resolves the same two values off the config.
        cursor_mode = payload.get("typing_cursor", "off")
        # The identity is the exception -- the producer cannot know it. The cursor is the
        # same custom emoji as the placeholder, and a child bot cannot render the
        # parent's copy of it.
        cursor_emoji = await self.resolve_emoji_for_child(
            bot_id, payload.get("typing_cursor_emoji") or "")
        reply_to_id = payload.get("reply_to_id")
        ping = payload.get("ping", False)

        try:
            channel = bot.get_channel(channel_id) or await bot.fetch_channel(channel_id)
        except Exception:
            channel = None
        if not channel:
            _cancel_typing(self.typing_tasks, task_key)
            return []

        signer = self._signer(bot_id, payload)

        def wire(text: str) -> str:
            return self.cog.profile_manager.signed(channel, signer, text)

        file_to_send = None
        if attachment_data:
            # Three accepted shapes, cheapest first. `path` and `data` exist because
            # the producer and this consumer are the *same process* -- child bots run
            # as asyncio tasks in the main event loop, and manager_queue is a plain
            # in-process asyncio.Queue -- so base64 was never buying transport safety,
            # only a 4/3 blow-up and three simultaneous copies of the payload.
            #
            #   path -- discord.File opens it and aiohttp streams from the handle, so
            #           a generated image is never resident in Python at all.
            #   data -- raw bytes, for payloads already in memory (audio, thoughts).
            #   data_base64 -- legacy shape, still honoured.
            filename = attachment_data.get('filename', 'attachment.png')
            try:
                if attachment_data.get('path'):
                    file_to_send = discord.File(attachment_data['path'], filename=filename)
                elif attachment_data.get('data') is not None:
                    file_to_send = discord.File(io.BytesIO(attachment_data['data']), filename=filename)
                else:
                    file_to_send = discord.File(
                        io.BytesIO(base64.b64decode(attachment_data['data_base64'])), filename=filename
                    )
            except Exception as e:
                print(f"[ChildBotManager] Bot {bot_id} attachment decode error: {e}")

        sent_messages: List[discord.Message] = []
        try:
            # Handle attachment-only delivery with no text body
            if not content.strip() and file_to_send:
                kwargs = {"file": file_to_send}
                if token := wire(""):
                    kwargs["content"] = token
                if reply_to_id:
                    try:
                        ref_msg = await channel.fetch_message(reply_to_id)
                        m = await ref_msg.reply(mention_author=ping, **kwargs)
                    except Exception:
                        m = await channel.send(**kwargs)
                else:
                    m = await channel.send(**kwargs)
                sent_messages.append(m)
                return sent_messages

            if realistic_typing and content.strip():
                # See DeliveryMixin: the standard send's parts, sentences paced inside each,
                # the marker on every step but a part's last.
                cursor_room = typing_cursor_cost(cursor_mode, cursor_emoji)
                last_edit_time = 0

                try:
                    typing_cps_float = float(typing_cps)
                    if typing_cps_float <= 0:
                        typing_cps_float = 30.0
                except Exception:
                    typing_cps_float = 30.0

                try:
                    typing_max_delay_float = float(typing_max_delay)
                except Exception:
                    typing_max_delay_float = 2.5

                for part in _yield_message_chunks(content, PROFILE_MESSAGE_MAX_LENGTH - cursor_room):
                    sentences = [c for c in _split_into_sentences_with_abbreviations(part) if c.strip()]
                    displayed_text = ""
                    sent_message = None
                    for n, chunk in enumerate(sentences):
                        delay = max(0.5, min(len(chunk) / typing_cps_float, typing_max_delay_float))
                        await asyncio.sleep(delay)

                        separator = "\n" if typing_mode == "line" and displayed_text else (" " if displayed_text else "")
                        displayed_text += separator + chunk
                        wire_text = wire(displayed_text if n == len(sentences) - 1 else apply_typing_cursor(
                            displayed_text, cursor_mode, cursor_emoji))

                        kwargs = {"content": wire_text}
                        if sent_message is None:
                            if not sent_messages:
                                # Before the first post, or the next beat lands after it.
                                # Not the later ones: a loop up by then is the next turn's.
                                _cancel_typing(self.typing_tasks, task_key)
                                if file_to_send:
                                    kwargs["file"] = file_to_send
                                if reply_to_id:
                                    try:
                                        ref_msg = await channel.fetch_message(reply_to_id)
                                        sent_message = await ref_msg.reply(mention_author=ping, **kwargs)
                                    except Exception:
                                        sent_message = await channel.send(**kwargs)
                                else:
                                    sent_message = await channel.send(**kwargs)
                            else:
                                sent_message = await channel.send(**kwargs)
                            sent_messages.append(sent_message)
                            last_edit_time = asyncio.get_running_loop().time()
                        else:
                            now = asyncio.get_running_loop().time()
                            if now - last_edit_time < 1.5:
                                await asyncio.sleep(1.5 - (now - last_edit_time))
                            try:
                                await sent_message.edit(content=wire_text)
                            except Exception:
                                pass
                            last_edit_time = asyncio.get_running_loop().time()
            else:
                first_chunk = True
                # Short of 2000 on purpose, as DeliveryMixin: room for an edit's line.
                for chunk in _yield_message_chunks(content, PROFILE_MESSAGE_MAX_LENGTH):
                    kwargs = {"content": wire(chunk)}
                    if first_chunk:
                        if file_to_send:
                            kwargs["file"] = file_to_send
                        if reply_to_id:
                            try:
                                ref_msg = await channel.fetch_message(reply_to_id)
                                m = await ref_msg.reply(mention_author=ping, **kwargs)
                            except Exception:
                                m = await channel.send(**kwargs)
                        else:
                            m = await channel.send(**kwargs)
                        first_chunk = False
                    else:
                        m = await channel.send(**kwargs)
                    sent_messages.append(m)

            # Resolve pending confirmations so message IDs are registered in session history
            correlation_id = payload.get("correlation_id")
            if correlation_id:
                await self.handle_child_bot_confirmation({
                    "correlation_id": correlation_id,
                    "message_ids": [m.id for m in sent_messages]
                })

            return sent_messages
        except Exception as e:
            if isinstance(e, discord.Forbidden):
                self.cog.refused_sends[(str(bot_id), channel_id)] = time.monotonic()
            if file_to_send is not None and not sent_messages and upload_too_large(e):
                # The file was refused, not the message. It only rides the first send, so
                # nothing has posted: send the text on its own rather than lose both.
                print(f"[ChildBotManager] Bot {bot_id}: {file_to_send.filename} refused as too large; "
                      f"sending the text without it.")
                if content.strip():
                    return await self.execute_send(
                        bot_id, {k: v for k, v in payload.items() if k != "attachment"})
                return sent_messages
            print(f"[ChildBotManager] Delivery error for {bot_id}: {e}")
            return sent_messages
        finally:
            if not sent_messages:
                _cancel_typing(self.typing_tasks, task_key)  # a paced send that died before its post
            else:
                self.cog.refused_sends.pop((str(bot_id), channel_id), None)
            if file_to_send:
                file_to_send.close()

    async def execute_typing(self, bot_id: str, payload: Dict[str, Any]):
        bot = self.clients.get(str(bot_id))
        if not bot or not bot.is_ready():
            return

        channel_id = payload.get("channel_id")
        task_key = (str(bot_id), channel_id)
        if task_key in self.typing_tasks:
            return

        async def typing_loop():
            try:
                channel = bot.get_channel(channel_id) or await bot.fetch_channel(channel_id)
                if not channel:
                    return
                deadline = asyncio.get_running_loop().time() + TYPING_MAX_SECONDS
                while asyncio.get_running_loop().time() < deadline:
                    try:
                        await channel.typing()
                    except (discord.Forbidden, discord.NotFound):
                        raise  # will not come right on its own
                    except Exception as e:
                        # One failed beat is one missed beat, not the end of the indicator.
                        print(f"[ChildBotManager] Typing beat failed for {bot_id}: {e}")
                    await asyncio.sleep(TYPING_REFRESH_SECONDS)
            except asyncio.CancelledError:
                pass
            except Exception as e:
                print(f"[ChildBotManager] Typing loop error for {bot_id}: {e}")
            finally:
                if self.typing_tasks.get(task_key) == asyncio.current_task():
                    self.typing_tasks.pop(task_key, None)

        self.typing_tasks[task_key] = asyncio.create_task(typing_loop())

    async def execute_delete(self, bot_id: str, payload: Dict[str, Any]):
        bot = self.clients.get(str(bot_id))
        if not bot or not bot.is_ready():
            return
        channel_id = payload.get("channel_id")
        message_id = payload.get("message_id")
        try:
            channel = await bot.fetch_channel(channel_id)
            if channel:
                message = await channel.fetch_message(message_id)
                if message:
                    await message.delete()
        except discord.NotFound:
            pass
        except Exception as e:
            print(f"[ChildBotManager] Delete error for {bot_id}: {e}")

    def _queue_edit(self, bot_id: str, payload: Dict[str, Any]):
        """Edits to one message apply in the order queued, and only the newest waiting one.

        A task per edit raced: each fetches twice before editing, so a heartbeat tick queued
        a moment before a regeneration's text could land after it, and the reply flashed
        and went back to a frozen "Still generating... (0:20)".
        """
        key = (bot_id, payload.get("message_id"))
        running = key in self._pending_edits
        self._pending_edits[key] = payload
        if not running:
            asyncio.create_task(self._apply_edits(key))

    async def _apply_edits(self, key: Tuple[str, Any]):
        try:
            while (payload := self._pending_edits.get(key)) is not None:
                self._pending_edits[key] = None
                await self.execute_regenerate(key[0], payload)
        finally:
            self._pending_edits.pop(key, None)

    async def execute_regenerate(self, bot_id: str, payload: Dict[str, Any]):
        bot = self.clients.get(str(bot_id))
        if not bot or not bot.is_ready():
            return
        channel_id = payload.get("channel_id")
        message_id = payload.get("message_id")
        content = payload.get("content")
        try:
            channel = await bot.fetch_channel(channel_id)
            if not channel:
                return
            message = await channel.fetch_message(message_id)
            if not message:
                return
            content = self.cog.profile_manager.signed(channel, self._signer(bot_id, payload), content)
            if message.attachments:
                kept = [a for a in message.attachments if a.content_type and a.content_type.startswith("image/")]
                await message.edit(content=content, attachments=kept)
            else:
                await message.edit(content=content)
        except discord.NotFound:
            pass
        except Exception as e:
            print(f"[ChildBotManager] Regeneration edit error for {bot_id}: {e}")

    def _child_bot_participant(self, bot_id: str, bot_config: Dict, *,
                               owner_id: Any = None, profile_name: str = None,
                               ephemeral: bool = False) -> Dict:
        """One cast entry for a child bot, PID included.

        The three places that seat a child bot each wrote this dict by hand and all
        three omitted `pid` -- so every child bot that seated itself (which is every
        one of them outside `/session config`) landed in the cast identified only by
        its name, and the Current Cast list rendered it with no `[PID]` beside it while
        every webhook participant had one. `_repair_participant_identity` stamps it on
        the next load, so the gap closed itself at the following restart, which is why
        it read as intermittent.

        `owner_id`/`profile_name` override for a borrow: the bot is the author's, but
        the seat is the borrower's, and the PID has to be resolved in the index that
        spells that local name. Only when the seat is the author's own is the bot's
        record authoritative -- it carries the profile folder it was launched from,
        which *is* the PID, so that path costs no lookup at all.
        """
        seat_owner = bot_config["owner_id"] if owner_id is None else owner_id
        seat_name = bot_config["profile_name"] if profile_name is None else profile_name

        pid = None
        try:
            if int(seat_owner) == int(bot_config["owner_id"]):
                pid = bot_config.get("pid")
            if not pid:
                pid = self.cog.profile_manager._get_pid_from_name(int(seat_owner), seat_name)
        except (TypeError, ValueError):
            pid = bot_config.get("pid")

        return {"owner_id": seat_owner, "profile_name": seat_name, "pid": pid,
                "method": "child_bot", "bot_id": bot_id, "ephemeral": ephemeral}

    async def handle_child_bot_event(self, event_data: Dict):
        # generation_blocked, so both block scopes: everything downstream of here ends
        # in a model call. A quarantined guild
        # stops here too -- the child bots are the half of a server block that is easy
        # to forget, because each one is its own gateway connection.
        message = event_data.get("message", {})
        if message.get("author_id") in self.cog.generation_blocked:
            return
        if message.get("guild_id") in self.cog.quarantined_guilds:
            return

        event_type = event_data.get("event_type")
        bot_id = str(event_data.get("bot_id"))

        if event_type == "message_received":
            message_payload = event_data.get("message", {})
            channel_id = message_payload.get("channel_id")
            guild_id = message_payload.get("guild_id")
            message_id = message_payload.get("id")

            if message_id:
                self.cog.processed_child_messages[message_id] = True

            bot_config = self.cog.child_bots.get(bot_id)
            if not bot_config:
                return

            speaker = self._speaker_for(bot_config, guild_id, message_payload.get("author_id"))
            if speaker is None:
                # Someone else's borrow of it, seated here, answers for anyone.
                session = self.cog.multi_profile_channels.get(channel_id)
                for p in (session or {}).get("profiles", []):
                    p_index = self.cog.profile_manager._get_user_index(p['owner_id'])
                    if (p['profile_name'] in p_index.get("borrowed", [])
                            and self._is_borrow_of(p['owner_id'], p['profile_name'],
                                                   bot_config['owner_id'], bot_config.get('pid'))):
                        speaker = p['owner_id'], p['profile_name']
                        break
            if speaker is None:
                await self.execute_send(bot_id, {"channel_id": channel_id, "content": self._refusal(bot_config)})
                return
            effective_owner_id, effective_profile_name = speaker

            session = self.cog.multi_profile_channels.get(channel_id)
            ephemeral_participant = self._child_bot_participant(
                bot_id, bot_config, owner_id=effective_owner_id,
                profile_name=effective_profile_name, ephemeral=True)

            if not session:
                # Only a vehicle for this one answer: a draft, so the channel is not left
                # live with nobody seated, and nothing is saved (`is_started`).
                session = {
                    "type": "multi", "unified_log": [], "is_hydrated": False,
                    "last_bot_message_id": None, "owner_id": message_payload.get("author_id"), "is_running": False,
                    "task_queue": asyncio.Queue(), "worker_task": None,
                    "session_prompt": None, "session_mode": "sequential", "profiles": [],
                    "started": False,
                }
                self.cog.multi_profile_channels[channel_id] = session

            trigger = ('child_mention', message_payload, ephemeral_participant)
            await session['task_queue'].put(trigger)

            if not session.get('worker_task') or session['worker_task'].done():
                task = self.cog.bot.loop.create_task(self.cog.generation_service._multi_profile_worker(channel_id))
                session['worker_task'] = task
                self.cog.background_tasks.add(task)

    async def handle_child_bot_presence(self, event_data: Dict):
        bot_id = str(event_data.get("bot_id"))
        presence_update = event_data.get("presence")
        if not bot_id or not presence_update:
            return

        bot_config = self.cog.child_bots.get(bot_id)
        if bot_config:
            owner_id = bot_config['owner_id']
            profile_name = bot_config['profile_name']

            def _sync_update_presence():
                return self.cog.profile_manager._update_child_bot_presence(owner_id, profile_name, presence_update)

            bot_config["presence"] = await asyncio.to_thread(_sync_update_presence)

    async def handle_child_bot_image_request(self, event_data: Dict):
        message_payload = event_data.get("message", {})
        if message_payload.get("author_id") in self.cog.generation_blocked:
            return
        if message_payload.get("guild_id") in self.cog.quarantined_guilds:
            return

        bot_id = str(event_data.get("bot_id"))
        message_data = event_data.get("message", {})
        channel_id = message_data.get("channel_id")

        if channel_id in self.cog.multi_profile_channels:
            return

        async def send_notification_to_child(content: str):
            await self.execute_send(bot_id, {"channel_id": channel_id, "content": f"(Notice for {message_data['author_name']}): {content}"})

        try:
            if self.cog.image_request_queue.full():
                await send_notification_to_child("The image generation backlog is currently full. Please try again in a moment.")
                return

            if self.cog.image_gen_semaphore.locked():
                qsize = self.cog.image_request_queue.qsize() + self.cog.text_request_queue.qsize()
                await send_notification_to_child(f"Your image generation request has been queued. You are #{qsize + 1} in line.")
            else:
                await self.execute_typing(bot_id, {"channel_id": channel_id})

            bot_config = self.cog.child_bots.get(bot_id)
            if not bot_config:
                return

            speaker = self._speaker_for(bot_config, message_data.get("guild_id"), message_data.get("author_id"))
            if speaker is None:
                await send_notification_to_child(self._refusal(bot_config))
                return
            owner_id, profile_name = speaker

            index = self.cog.profile_manager._get_user_index(owner_id)
            is_borrowed = profile_name in index.get("borrowed", [])
            profile_data = self.cog.profile_manager._get_profile_config(owner_id, profile_name, is_borrowed) or {}

            placeholder_message_obj = None
            placeholder_emoji = profile_data.get("placeholder_emoji") or PLACEHOLDER_EMOJI
            msg_id = await self.cog.generation_service._send_child_bot_placeholder(bot_id, channel_id, placeholder_emoji)
            if msg_id:
                try:
                    ch = self.cog.bot.get_channel(channel_id)
                    placeholder_message_obj = await ch.fetch_message(msg_id)
                except Exception:
                    pass
            # After the post, which ended the typing started above.
            await self.execute_typing(bot_id, {"channel_id": channel_id})

            prompt_text = image_command_prompt(message_data.get("content", ""))
            if not prompt_text:
                return

            if not profile_data.get("image_generation_enabled", False):
                return

            dynamic_safety_settings = SAFETY_SETTINGS

            source_owner_id, source_profile_name = \
                self.cog.profile_manager._resolve_effective_profile(owner_id, profile_name)

            source_prompts = self.cog.profile_manager._get_profile_prompts(source_owner_id, source_profile_name) or {}
            persona = source_prompts.get("persona", {})
            appearance_lines_encrypted = persona.get("appearance", [])
            appearance_text = "\n".join([self.cog.storage_manager._decrypt_data(line) for line in appearance_lines_encrypted])

            bot_user = self.cog.bot.get_user(int(bot_id))
            bot_display_name = bot_user.name if bot_user else profile_name

            final_prompt_text = prompt_text
            if appearance_text.strip():
                prompt_lower = prompt_text.lower()
                second_person_pronouns = ["you", "your", "yourself", "u", "ur"]
                if any(pronoun in prompt_lower.split() for pronoun in second_person_pronouns) or \
                   bot_display_name.lower() in prompt_lower or \
                   profile_name.lower() in prompt_lower:
                    appearance_template = self.cog.global_prompts.get("IMAGE_APPEARANCE", DEFAULT_IMAGE_APPEARANCE)
                    final_prompt_text = appearance_template.format(appearance=appearance_text.strip(), prompt=prompt_text)

            system_instruction = self.cog.media_service._get_image_gen_system_instruction(owner_id, profile_name)

            reference_image_urls = []
            # The first picture the replied-to message carries, as the reference to draw from.
            replied_to_data = message_data.get("replied_to") or {}
            ref_image = next((a for a in replied_to_data.get("attachments") or ()
                              if attachment_mime(a).startswith("image/") and not over_attachment_limit(a)), None)
            if ref_image:
                reference_image_urls.append({"url": ref_image["url"], "mime_type": attachment_mime(ref_image),
                                             "reference": IMAGE_REF_REPLIED})

            attachments_data = message_data.get("attachments", [])
            if len(reference_image_urls) < 10 and attachments_data:
                for attachment in attachments_data:
                    if (attachment.get("url") and attachment_mime(attachment).startswith("image/")
                            and not over_attachment_limit(attachment)):
                        reference_image_urls.append({"url": attachment.get("url"), "mime_type": attachment_mime(attachment),
                                                     "reference": IMAGE_REF_ATTACHED})
                        if len(reference_image_urls) >= 10:
                            break

            grounding_sources = []

            # The image's own search setting, never the profile's chat grounding_mode.
            if image_rag_enabled(profile_data):
                img_session = self.cog.multi_profile_channels.get(channel_id) or {}
                g_bot_pid = self.cog.profile_manager._get_pid_from_name_any(owner_id, profile_name)
                history_for_grounding = self.cog.session_manager._build_history_for_participant(
                    img_session.get("unified_log", []), g_bot_pid, profile_data,
                    hide_folded=self.cog.session_manager.compaction_enabled(img_session),
                )

                ch_obj = self.cog.bot.get_channel(channel_id)
                grounding_call = self.cog.tools_service._get_hybrid_grounding_context(prompt_text, guild_id, history_for_grounding, profile_data, owner_id, is_for_image=True, warning_channel=ch_obj)
                if ch_obj:
                    grounding_result = await self.cog.generation_service._await_with_status(
                        grounding_call, STATUS_SEARCHING_WEB, ch_obj,
                        {"method": "child_bot", "bot_id": bot_id},
                        {"msg_a_id": placeholder_message_obj.id if placeholder_message_obj else None,
                         "custom_emoji": placeholder_emoji})
                else:
                    grounding_result = await grounding_call
                if grounding_result:
                    grounding_context, sources, *_ = grounding_result
                    if grounding_context:
                        grounding_template = self.cog.global_prompts.get("IMAGE_GROUNDING", DEFAULT_IMAGE_GROUNDING)
                        final_prompt_text = grounding_template.format(prompt=prompt_text, grounding=grounding_context)
                        grounding_sources = sources

            request_data = {
                "is_child_bot": True, "bot_id": bot_id, "author_id": message_data['author_id'],
                "channel_id": channel_id, "guild_id": guild_id, "original_message_id": message_data['id'],
                "original_content": message_data['content'], "prompt_text": final_prompt_text,
                # The prompt as asked, before appearance or grounding: what the file is named after.
                "image_prompt": prompt_text,
                "effective_profile_owner_id": owner_id, "effective_profile_name": profile_name,
                "bot_display_name": bot_display_name, "safety_settings": dynamic_safety_settings,
                "system_instruction": system_instruction, "reference_image_urls": reference_image_urls,
                "placeholder_message": placeholder_message_obj,
                # So a status written onto that placeholder later keeps its emoji.
                "placeholder_emoji": placeholder_emoji,
                "grounding_sources": grounding_sources,
                "image_generation_model": profile_data.get("image_generation_model", DEFAULT_IMAGE_MODEL),
                "image_generation_fallback_model": profile_data.get("image_generation_fallback_model"),
                "image_output": {k: profile_data.get(k)
                                 for k in IMAGE_OUTPUT_KEYS + IMAGE_SAMPLING_KEYS},
            }

            await self.cog.image_request_queue.put((IMAGE_QUEUE_PRIORITY, time.time(), request_data))
        except Exception as e:
            print(f"[ChildBotManager] Image dispatch error for {bot_id}: {e}")
            traceback.print_exc()

    async def handle_child_bot_toggle(self, event_data: Dict) -> str:
        bot_id = str(event_data.get("bot_id"))
        channel_id = event_data.get("channel_id")
        bot_config = self.cog.child_bots.get(bot_id)
        if not bot_config:
            return "Bot configuration not found."

        session = self.cog.multi_profile_channels.get(channel_id)
        result_msg = ""

        def seat():
            speaker = self._speaker_for(bot_config, event_data.get("guild_id"), event_data.get("user_id"))
            return speaker and self._child_bot_participant(
                bot_id, bot_config, owner_id=speaker[0], profile_name=speaker[1])

        if not session:
            participant = seat()
            if not participant:
                return self._refusal(bot_config)
            session = {
                "type": "multi", "profiles": [participant],
                "unified_log": [], "is_hydrated": False, "last_bot_message_id": None,
                "owner_id": event_data.get("user_id"), "is_running": False,
                "task_queue": asyncio.Queue(),
                "worker_task": None, "session_prompt": None,
                "session_mode": "sequential", "audio_mode": "off",
                "compaction": dict(NEW_SESSION_COMPACTION),
            }
            self.cog.multi_profile_channels[channel_id] = session
            result_msg = "Created a new Chat Session with this bot."
        else:
            participant_index = -1
            for i, p in enumerate(session['profiles']):
                if str(p.get('bot_id')) == bot_id:
                    participant_index = i
                    break

            if participant_index != -1:
                session['profiles'].pop(participant_index)
                result_msg = "Removed from the current Chat Session."

                if not session['profiles']:
                    self.cog.multi_profile_channels.pop(channel_id, None)
            else:
                if len(session['profiles']) >= 200:
                    return "The current Chat Session contains the maximum of 200 participating profiles. Please remove a profile and try again."

                participant = seat()
                if not participant:
                    return self._refusal(bot_config)
                # Seating the first profile in an empty channel starts it, as creating one
                # does: an empty draft is a standalone answer's vehicle or an unused editor.
                if not session['profiles']:
                    session['started'] = True
                session['profiles'].append(participant)
                result_msg = "Added to the current Chat Session."

        self.cog.session_manager._save_multi_profile_sessions()
        return result_msg

    async def handle_child_bot_refresh(self, command_data: Dict):
        bot_id = command_data.get("bot_id")
        channel_id = command_data.get("channel_id")
        if not bot_id or not channel_id:
            return

        bot_config = self.cog.child_bots.get(bot_id)
        if not bot_config:
            return

        owner_id = bot_config['owner_id']
        profile_name = bot_config['profile_name']

        worker_key = (channel_id, bot_id)
        if worker_key in self.cog.child_bot_single_sessions:
            worker_data = self.cog.child_bot_single_sessions.pop(worker_key)
            if worker_data and worker_data.get('task'):
                self.cog.session_manager._safe_cancel_task(worker_data['task'])

        session_key = (channel_id, owner_id, profile_name)
        self.cog.channel_models.pop(session_key, None)
        self.cog.channel_model_last_profile_key.pop(session_key, None)
        self.cog.session_last_accessed.pop(session_key, None)

    async def handle_child_bot_confirmation(self, event_data: Dict):
        correlation_id = event_data.get("correlation_id")
        if not correlation_id or correlation_id not in self.cog.pending_child_confirmations:
            return

        confirmation_data = self.cog.pending_child_confirmations.pop(correlation_id)
        message_ids = event_data.get("message_ids", [])
        if not message_ids:
            return

        try:
            if confirmation_data.get("type") == "heartbeat_placeholder":
                confirmation_data["message_ids"] = message_ids

            elif confirmation_data.get("type") == "multi_profile":
                channel_id = confirmation_data.get("channel_id")
                turn_id = confirmation_data.get("turn_id")

                if not all([channel_id, turn_id]):
                    return

                session = self.cog.multi_profile_channels.get(channel_id)
                if session:
                    session['last_bot_message_id'] = message_ids[-1]
                    # Track where the turn sat: a confirmation for a turn that has since
                    # been sealed into the cold segment cannot be persisted by a tail
                    # write, and message_ids is what regenerate, delete and the audit
                    # view key off.
                    unified_log = session.get("unified_log", [])
                    turn_index = -1
                    for i, turn in enumerate(unified_log):
                        if turn.get("turn_id") == turn_id:
                            turn.setdefault("message_ids", []).extend(message_ids)
                            turn_index = i
                            break

                    if turn_index >= 0:
                        session_type = session.get("type", "multi")
                        await self.cog.session_manager.flush_session(
                            (channel_id, None, None), session_type,
                            structural=turn_index < session.get("_log_cold_len", 0))

        except Exception as e:
            print(f"[ChildBotManager] Confirmation processing error ({correlation_id}): {e}")
            traceback.print_exc()

        finally:
            if "event" in confirmation_data and confirmation_data["event"]:
                confirmation_data["event"].set()