from .utils.constants import (
    ALLOWED_MODELS, CHANNEL_MODEL_CACHE_MAX_SIZE, COG_LOCK_FILE_PATH, DATA_DIR,
    DEFAULT_SYSTEM_INSTRUCTION,
    FALLBACK_MODEL_NAME, LOCK_REFRESH_INTERVAL_SECONDS, LOCK_STALE_THRESHOLD_SECONDS,
    MAX_MULTI_PROFILES, MOD_DATA_DIR, PLACEHOLDER_EMOJI, PRIMARY_MODEL_NAME, PUBLIC_PROFILES_DIR,
    GAME_CACHE_MAX_SIZE, MEDIA_DESCRIPTION_CACHE_MAX, PURGED_MESSAGE_ID_CACHE_MAX_SIZE,
    PURGE_BUSY_WAIT_TIMEOUT_SECONDS, SERVERS_DIR, COMPACT_KEEP_DEFAULT, COMPACT_KEEP_MAX,
    SESSIONS_GLOBAL_DIR, SESSION_BUSY_FLAGS, SKIP_PARTICIPANT_EMOJI, TRAIN_ARMED_CACHE_MAX_SIZE, TRAIN_INPUT_EMOJI,
    TRAIN_COMMAND_ENABLED, TRAIN_OUTPUT_EMOJI, USERS_DIR, defaultConfig, is_admin_or_owner_check, is_guild_admin,
    cooldown_unless_refused, is_owner_in_dm_check, VOICE_SAMPLE_NOT_AUDIO, VOICE_SAMPLE_NOT_OWN, VOICE_SAMPLE_TOO_LARGE,
    VOICE_SAMPLE_SLOTS, VOICE_SAMPLE_SLOTS_FULL,
    IMPORT_FILE_TOO_LARGE, IMPORT_LOW_MEMORY, CARD_TEXT_MAX_BYTES, LIMIT_FIXED_EXAMPLES, GEMINI_FREE_TIER_BLOCKED, NO_SERVER_KEY_GATE, UNASSIGNED_KEY_GATE, PROFILE_MESSAGE_MAX_LENGTH,
    PERSONA_TEXT_INPUT_MAX_LENGTH,
    BOT_PERMISSIONS, CHILD_BOT_PERMISSIONS, invite_url, KOFI_URL, OFFICIAL_BOT_ID, TOPGG_LINKS,
    TOPGG_METRICS_API,
    TOPGG_POST_MINUTES,
    TOPGG_VOTE_API,
)
from .services.profile_generation import (ProfileGenerationError, clean_display_name, compose_concept,
                                           draft_from_card, generate_draft, own_key_models)
from .utils.character_card import (CardError, card_portrait, prompt_text, profile_name_for, read_card,
                                   read_examples, read_lorebook)
from .utils.memory_tuning import low_memory
from .utils.signatures import unsign
from .listeners.event_listeners import EventListeners
from .gui.base_components import (INTO_V2, ActionTextInputModal, DropdownContentView, PanelView,
                                  build_confirm_view, add_topgg_links, cast_refusal, closed_embed, panel,
                                  _reply, refuse_uninformed,
                                  refuse_unregistered, text_embed,
                                  send_status, settle_status, update_status)
from .gui.gui_help import GUIDE_PROFILE, HelpView, guide_refusal
from .utils.http_client import get_shared_client
from .managers.ticket_store import TicketStore
from .managers.setup_counts import SetupCounts
from .managers.subscriptions import ACTIVE, SubscriptionStore
from .gui.gui_data import PrivacyDashboardView, ImportPassphraseModal, BulkExportView
from .gui.gui_generate import GeneratedProfileView
from .gui.gui_hub import HubPublicLibraryView
from .gui.gui_start import WelcomeButton, open_generate
from .gui.gui_sessions import (
    GlobalChatButton, GlobalChatCard, GlobalChatHistoryView, GLOBAL_CHAT_CANNOT_POST,
    WhisperHistoryView, SessionSwapListView, whisper_box, whisper_pairs,
    SessionView, SessionConfigView, SessionAuditView, GenerationTraceView, last_user_message_id
)
from .gui.gui_settings import (SettingsAPIView, SettingsHomeView, ParentPresenceView,
                                ShutdownConfirmView, SubscribeView, build_about_embed)
from .gui.gui_profiles import (ProfileManageView, BulkManageView, VoiceSampleConsentView, OpenDashboardView,
                               maybe_prompt_rating_after_edit)
from .gui.gui_resolve import (
    autocorrect_profile, gather_owned_candidates, gather_participant_candidates,
    suggest_profile,
)
from .gui.gui_mod import ModStatsView, trace_signature
from .services.generation.turn_deletion import is_visible_turn
from .managers.storage_manager import MasterCipher, StorageManager
from .managers.profile_manager import ProfileManager, attach_profile_managers
from .managers.user_settings import UserSettings
from .managers.borrow_index import BorrowIndex
from .managers import ignored_users
from .managers.sharing_manager import SharingManager
from .managers.library_manager import LibraryManager
from .managers.content_rating_manager import ContentRatingManager
from .managers.voice_sample_manager import VoiceSampleManager
from .managers.persona_content import PersonaContent
from .services.transfer_service import TransferService
from .gui.profile_dashboard import ProfileDashboard
from .managers.session_manager import (NEW_SESSION_COMPACTION, SessionManager, feature_allowed,
                                       feature_refusal)
from .managers.session_state import Session, session_from_blueprint
from .managers.memory_manager import MemoryManager
from .managers.server_manager import ServerManager
from .managers.child_bot_manager import ChildBotManager
from .services.media_service import MediaService
from .services.tools_service import ToolsService
from .services.generation_service import GenerationService
from .services.api_service import APIService
from .services.help_service import HelpService
from .services.game_service import GameService
from .services.games.eights import RuleSet as GameRuleSet
from .services.games.dice import RuleSet as DiceRuleSet

from discord.ext import commands, tasks
import discord
from discord import app_commands, ui

import asyncio
import dataclasses
import contextlib
import io
import os
import re
import httpx
import orjson as json
import datetime
import uuid
from typing import List, Dict, FrozenSet, Tuple, Set, Literal, Any, Optional, get_args
import traceback
import time
import math
import platform
from collections import OrderedDict
from .utils.constants import DEFAULT_CONTENT_POLICY, DEFAULT_HARD_LIMITS, GUIDE_KEYS, SAFETY_SETTINGS
from .utils.helpers import (_format_api_error, _scrub_response_text, resolve_thinking_params, system_settings,
                            suppress_link_previews, voice_sample_mime_type, check_portrait_upload)

#: A Discord message link: (server or @me, channel, message). `_ticket_trace`.
MESSAGE_LINK = re.compile(r"https://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/channels/(\d+|@me)/(\d+)/(\d+)")

class LRUCache(OrderedDict):
    def __init__(self, max_size, *args, **kwargs):
        self.max_size = max_size
        super().__init__(*args, **kwargs)

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        if len(self) > self.max_size:
            oldest = next(iter(self))
            del self[oldest]

# EventListeners first, and it has to stay first. discord.py marks Cog's own
# cog_app_command_error / interaction_check / cog_unload with __cog_special_method__,
# and _get_overridden_method returns None for whichever one the MRO resolves to -- so
# with commands.Cog ahead of the mixin, all three of ours were shadowed by the base
# no-ops and never ran. A CheckFailure from is_admin_or_owner_check then reached the
# tree's default on_error, which logs and never acknowledges the interaction, and
# Discord showed its three-second "did not respond" notice in place of the deny
# message. Listener registration is unaffected either way: it scans members for
# __cog_listener__ rather than resolving by name.
def _unregistered(cog, interaction: discord.Interaction) -> bool:
    return not cog.user_settings.is_registered(interaction.user.id)


def _no_session_key(cog, interaction: discord.Interaction) -> bool:
    return cog._session_key_block(interaction.guild, interaction.user.id) is not None


def _feature_closed(key: str):
    """A `cooldown_unless_refused` predicate: true while this session refuses the caller `key`."""
    def refused(cog, interaction: discord.Interaction) -> bool:
        return not feature_allowed(cog.multi_profile_channels.get(interaction.channel_id), key,
                                   is_guild_admin(interaction.user))
    return refused


def _global_chat_refused(cog, interaction: discord.Interaction) -> bool:
    """`/chat`'s refusals that cost nothing to ask: a profile the caller does
    not hold, and a host the card could not answer for. Its rating's is not asked here:
    settling a rating hashes the persona."""
    ns = interaction.namespace
    name = (ns.profile_name or "").lower().strip()
    if not name or ns.refresh or ns.suspend:
        return False
    index = cog.profile_manager._get_user_index(interaction.user.id)
    borrowed = name in index.get("borrowed", {})
    if not borrowed and name not in index.get("personal", {}):
        return True
    config = cog.profile_manager._get_profile_config(interaction.user.id, name, borrowed) or {}
    return cog.generation_service.global_chat_keys(interaction.user.id, interaction.guild_id, config)[2] is not None


def _no_table_here(cog, interaction: discord.Interaction) -> bool:
    return cog.game_service.lobby_refusal(interaction.channel_id) is not None


class MimicCog(EventListeners, commands.Cog):
    # Set by `attach_profile_managers`, the one place the profile managers are wired.
    profile_manager: ProfileManager
    user_settings: UserSettings
    borrows: BorrowIndex
    sharing: SharingManager
    library: LibraryManager
    content_rating: ContentRatingManager
    voice_samples: VoiceSampleManager
    persona_content: PersonaContent
    transfer: TransferService
    profile_dashboard: ProfileDashboard

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        if not TRAIN_COMMAND_ENABLED:
            # Dropped before add_cog hands the cog's commands to the tree, so /train is
            # never registered while the method stays in place. discord.py 2.x copies the
            # class's app commands onto each instance in Cog.__new__, which is the list
            # _inject reads -- see TRAIN_COMMAND_ENABLED for why it is off.
            self.__cog_app_commands__ = [
                c for c in self.__cog_app_commands__ if c.name != "train"]
        self.manager_queue = bot.manager_queue
        self.cog_id = str(uuid.uuid4()) 
        self.has_lock = False
        #: Set first thing in `cog_unload`, which closes the HTTP clients under any call
        #: still in flight. What fails after it is the shutdown, not something to report.
        self.shutting_down = False
        
        # Client placeholder for session-specific usage
        self.client = None
        # Documentation shards for Help Mode, embedded by HelpService, plus the
        # pre-normalised (N, dims) float32 matrix over them that the search uses.
        self.doc_vectors = []
        self.doc_matrix = None
        
        self._try_acquire_lock()

        if self.has_lock:
            print(f"MimicCog {self.cog_id} acquired lock and is ACTIVE.")
            self.refresh_lock_task.start()
        else:
            print(f"MimicCog {self.cog_id} DID NOT acquire lock. Will run in INACTIVE mode.")
            self.reacquire_lock_task.start()

        print(f"MimicCog Init. Models: Primary='{PRIMARY_MODEL_NAME}', Fallback='{FALLBACK_MODEL_NAME}'.")

        self.PUBLIC_PROFILES_DIR = PUBLIC_PROFILES_DIR
        self.USERS_DIR = USERS_DIR
        self.DATA_DIR = DATA_DIR
        self.MOD_DATA_DIR = MOD_DATA_DIR
        self.SESSIONS_GLOBAL_DIR = SESSIONS_GLOBAL_DIR
        self.SERVERS_DIR = SERVERS_DIR
        
        # Only create the active Phase 3 directories to prevent ghost folders on boot
        active_dirs =[self.USERS_DIR, self.DATA_DIR, self.PUBLIC_PROFILES_DIR, self.SERVERS_DIR, self.MOD_DATA_DIR]
        
        for d in active_dirs:
            os.makedirs(d, exist_ok=True)

        self.global_prompts: Dict[str, str] = {}
        self.system_models: Dict[str, str] = {}

        try:
            # A MasterCipher, not a Fernet: same ENCRYPTION_KEY, but it also carries the
            # AES-GCM key the on-disk blob format uses. It delegates .encrypt/.decrypt to
            # Fernet, so the text sites (bot tokens, export payloads) are unchanged.
            self.fernet = MasterCipher(defaultConfig.ENCRYPTION_KEY)
        except Exception as e:
            print(f"CRITICAL: Failed to initialize encryption. Ensure ENCRYPTION_KEY is set in defaultConfig.py. Error: {e}")
            self.fernet = None

        self.storage_manager = StorageManager(self)
        attach_profile_managers(self)
        self.session_manager = SessionManager(self)
        self.memory_manager = MemoryManager(self)
        self.server_manager = ServerManager(self)
        self.child_bot_manager = ChildBotManager(self)
        self.media_service = MediaService(self)
        self.tools_service = ToolsService(self)
        self.generation_service = GenerationService(self)
        self.api_service = APIService(self)
        self.help_service = HelpService(self)
        self.tickets = TicketStore(self)
        self.subscriptions = SubscriptionStore(self)
        self.setup_counts = SetupCounts()
        self.game_service = GameService(self)

        self.server_manager._load_global_prompts()
        self.server_manager._load_system_models()

        # Prompt order of the persona sections. `appearance` is edited in AppearanceModal,
        # the rest in EditUserProfilePersonaModal (5 fields, Discord's cap).
        self.persona_modal_sections_order = ['character', 'backstory', 'personality_traits', 'likes', 'dislikes', 'appearance']
        
        # Sized for the number of *distinct users and servers active at once*, not for
        # a single-server install. Every miss here is a synchronous read on the event
        # loop -- _validate_active_profile reaches _get_user_index on every human guild
        # message -- so at 20 entries a hundred concurrent users missed on essentially
        # every message. Both files are small plaintext orjson (a heavy user's
        # index.json measures ~2.7 KB), so 200 entries costs well under a megabyte.
        self.user_indices: LRUCache = LRUCache(max_size=200)
        self.server_indices: LRUCache = LRUCache(max_size=200)
        
        # Memory-bounded caches to prevent RAM growth on long uptime
        self.user_appearances: LRUCache = LRUCache(max_size=50)
        #: (owner id, profile name) of a speaker -> the mood avatar axis it shows, for
        #: `pick_mood_avatar`'s margin.
        self.mood_avatars_shown: LRUCache = LRUCache(max_size=500)
        #: (child bot id, or None for the webhook path; channel id) -> monotonic time of a
        #: send Discord refused (403). Cleared by the next send that lands; read by the
        #: round's delivery gate.
        self.refused_sends: LRUCache = LRUCache(max_size=500)
        # (channel id, owner id, profile, reason) -> when someone calling that character by
        # name was last told why it will not answer there (`_tell_blocked_caller`).
        self.placement_notices: LRUCache = LRUCache(max_size=500)
        #: Viewer ids who pressed Show More Models on a profile dashboard. In memory on
        #: purpose: Response alone is the default, so losing this on a restart is harmless.
        self.dashboard_all_models: LRUCache = LRUCache(max_size=200)
        
        self.server_manager._load_channel_webhooks()

        self.multi_profile_channels: Dict[int, Session] = {}
        self.sessions_loaded = False

        # Top-level command name -> application command id, for rendering a clickable
        # </name:id> mention. Filled once from the registered tree, so it is bounded by
        # the command count rather than by anything a user can grow.
        self.command_ids: Dict[str, int] = {}
        self.decrypted_key_cache: LRUCache = LRUCache(max_size=100)
        self.server_key_pointers: LRUCache = LRUCache(max_size=200)
        #: Replicated Gemini voices minted from voice samples, per sample, key and model --
        #: `MediaService.replicated_voice`. Lost on restart, which costs one mint each.
        self.voice_keys: LRUCache = LRUCache(max_size=64)
        self.profile_shares: Dict[str, List[Dict[str, Any]]] = {}
        self.sharing._load_profile_shares()
        self.public_profiles: Dict[str, Dict[str, Any]] = {}
        self.library._load_public_profiles()
        # Reverse index: "<owner_id>:<pid>" -> {borrower_id: [local names]}, with the
        # borrower-side inverse derived in memory. Bounded by the number of borrows
        # that exist, which LIMIT_BORROWED already caps per user. See the block above
        # BorrowIndex._borrow_pid_key for why it is not a scan.
        self.borrow_index: Dict[str, Dict[str, List[str]]] = {}
        self.borrow_index_inverse: Dict[str, Dict[str, str]] = {}
        self.borrows._load_borrow_index()
        # Before the gateway, so no turn reads an entry before its baseline is set.
        self.memory_manager.load_embedding_baseline()
        # Sweep tombstones once at boot. Deletion normally cascades, so a survivor
        # here came from a crash mid-delete or an older build; left alone it renders
        # in the hub as an unborrowable "Unknown" entry forever. A listing whose rating
        # no longer allows one goes too.
        _pruned = self.library._prune_public_index()
        if _pruned:
            print(f"Public hub: pruned {len(_pruned)} orphaned or unlistable entr"
                  f"{'y' if len(_pruned) == 1 else 'ies'} "
                  f"({', '.join(str(e['profile_name']) for e in _pruned[:10])}"
                  f"{', ...' if len(_pruned) > 10 else ''})")
        self.child_bots: Dict[str, Dict[str, Any]] = {}
        self.child_bots_by_owner_profile: Dict[Tuple[int, str], str] = {}
        self.child_bot_manager._load_child_bots()

        # Resolved channel access per (owner_id, profile_name), derived from the
        # profile's content rating. The gate runs on the turn path and the uncached
        # resolve reads up to two encrypted profile files; invalidated by
        # ContentRatingManager._invalidate_content_rating.
        self.content_rating_cache: LRUCache = LRUCache(max_size=512)
        # Profiles queued for content classification, so a burst of edits collapses
        # into one job each and a failed job can be retried with a bounded count.
        self.pending_classifications: Dict[Tuple[int, str], int] = {}
        # One Event per in-flight job, so a dashboard can wait for the verdict
        # instead of guessing at how long it will take. Created and torn down in
        # lockstep with pending_classifications above, so it is bounded by the same
        # thing: the number of jobs actually running.
        self.classification_events: Dict[Tuple[int, str], asyncio.Event] = {}
        # (owner_id, profile_name) -> the PostEditRatingView offering its owner the choice,
        # which resolve_stale_rating leaves alone until it is settled. Views remove
        # themselves; the LRU only bounds what a crash mid-view could strand.
        self.rating_prompts_open: LRUCache = LRUCache(max_size=256)

        # LRU rather than plain dicts: keyed by (channel_id, owner_id, profile_name), these
        # otherwise grow for the life of the process. The two are written together and read
        # together; if they fall out of step the worst case is a miss, which rebuilds.
        self.channel_models: LRUCache = LRUCache(max_size=CHANNEL_MODEL_CACHE_MAX_SIZE)
        self.channel_model_last_profile_key: LRUCache = LRUCache(max_size=CHANNEL_MODEL_CACHE_MAX_SIZE)

        # Simulated vision's descriptions, keyed by the attachments they describe -- so a
        # round's picture is read once however many blind characters are seated, and a
        # regeneration moments later does not buy a second look at it. See
        # services/generation/describe.py.
        self.media_descriptions: LRUCache = LRUCache(max_size=MEDIA_DESCRIPTION_CACHE_MAX)

        self.max_history_items = defaultConfig.CHATBOT_MEMORY_LENGTH
        
        self.model_override_warnings_sent: Set[Tuple[int, int, str]] = set()
        self.global_chat_sessions: LRUCache = LRUCache(max_size=10)
        self.purged_message_ids: LRUCache = LRUCache(PURGED_MESSAGE_ID_CACHE_MAX_SIZE)
        # /train arms a channel to capture a training example from 1️⃣/2️⃣ reactions.
        # Keyed by channel_id; see EventListeners._handle_train_reaction.
        self.armed_training_channels: LRUCache = LRUCache(TRAIN_ARMED_CACHE_MAX_SIZE)
        self.pending_child_confirmations: LRUCache = LRUCache(max_size=200)
        # Live table games, keyed by channel_id. Bounded like every other channel-keyed
        # cache, but /play refuses past GAME_MAX_CONCURRENT (which is lower), so the LRU
        # never actually evicts a running game out from under its task.
        self.active_games: LRUCache = LRUCache(max_size=GAME_CACHE_MAX_SIZE)
        # Tables that are forming but not dealt, keyed by channel_id. A lobby holds no
        # task and no rules state, so an evicted one is an abandoned guest list rather
        # than an orphan -- but it counts against GAME_MAX_CONCURRENT while it stands,
        # so it cannot be used to queue up more games than the instance will run.
        self.pending_lobbies: LRUCache = LRUCache(max_size=GAME_CACHE_MAX_SIZE)
        # The blacklist is two things. `blacklist_records` is the operator's copy --
        # scope, reason, actor, date, expiry -- and is read by the dashboard, the
        # expiry sweep and the user's standing page, never on a gateway path. The frozensets below
        # are what every enforcement site tests, so a check stays one `in` against a
        # set however much detail a record grows. `_rebuild_blacklist_sets` is the
        # only writer of all four; do not mutate them.
        self.blacklist_records: Dict[str, Dict[str, Any]] = {"users": {}, "guilds": {}, "strikes": {}}
        self.global_blacklist: FrozenSet[int] = frozenset()      # scope: full
        #: user id -> when Delete My Account ran, for `BlockedGuard`. In memory: a restart
        #: ends the screens it guards against.
        self.deleted_accounts: LRUCache = LRUCache(max_size=256)
        self.generation_blocked: FrozenSet[int] = frozenset()    # full + generation
        self.blocked_guilds_leave: FrozenSet[int] = frozenset()
        self.quarantined_guilds: FrozenSet[int] = frozenset()
        # The next moment a record changes state -- a timed block lifting, or a lifted
        # record's retention running out -- or inf. The heartbeat compares one float
        # against this before doing anything, so an instance with neither pays nothing
        # for having the sweep.
        self._next_blacklist_expiry: float = math.inf
        self.server_manager._load_blacklist()
        ignored_users.load()
        self.session_last_accessed = {}
        self.eviction_heap = []
        # session_key -> session_type for logs with unpersisted appends. Bounded by the
        # number of live sessions, and drained every SESSION_FLUSH_INTERVAL_SECONDS.
        self.dirty_sessions: Dict[Any, str] = {}
        # channel id -> the call_later handle of that session's next proactivity roll
        # (`SessionManager.arm_proactivity`). One per proactive session, so bounded by
        # `multi_profile_channels`; a roll that finds its session gone or switched off
        # removes its own entry.
        self.proactive_timers: Dict[int, asyncio.TimerHandle] = {}
        self.session_manager.evict_inactive_sessions_task.start()
        self.session_manager.flush_dirty_sessions_task.start()
        self.processed_child_messages: LRUCache = LRUCache(max_size=25)
        # thread id -> set once the branch opening there is open. An entry lives only
        # while one opens (`_branch_opening`), so a plain dict holds a handful at most.
        self.branches_opening: Dict[int, asyncio.Event] = {}
        # user id -> when an @ of the bot was last answered (`_answer_bot_mention`).
        self.mention_pointers_sent: LRUCache = LRUCache(max_size=256)
        # user id -> when their last profile draft started (`_generate_profile`).
        self.draft_times: LRUCache = LRUCache(max_size=256)
        # user id -> their latest draft's GeneratedProfileView, so Generate can offer it back
        # after its message was dismissed (`unsaved_draft`). A finished one is just ignored.
        self.open_drafts: LRUCache = LRUCache(max_size=64)
        # user id -> when they last opened a support ticket, and their Ask MimicGuide
        # cooldown (`/help`). In memory: a restart forgives both, which costs nothing.
        self.ticket_times: LRUCache = LRUCache(max_size=256)
        self.ask_cooldowns: LRUCache = LRUCache(max_size=256)
        # user id -> when their active Top.gg vote lapses (`_vote_status`).
        self.vote_expiry: LRUCache = LRUCache(max_size=256)
        self.all_bot_ids: Set[int] = set()
        # One permit per finisher task (there is one), held while it works a request:
        # `.locked()` is how intake tells a user they are queued. At 3 the lone finisher
        # could never exhaust it, so it never locked and nobody was ever told.
        self.image_gen_semaphore = asyncio.Semaphore(1)

        # Every request is queued at IMAGE_QUEUE_PRIORITY: first come, first served, no paid fast lane.
        self.image_request_queue = asyncio.PriorityQueue(maxsize=10)
        self.text_request_queue = asyncio.PriorityQueue()
        
        self.image_gen_workers = []
        self.image_finisher_worker_task = None
        self.active_session_config_views: Dict[int, ui.View] = {}
        self.background_tasks = set()
        self.child_bot_single_sessions = {}
        
        # (API key, model id) -> when that model's rate-limit rest ends. See
        # api_service._rest_model_on_rate_limit. An ended rest is dropped when that pair is
        # next asked about, and the LRU bound covers pairs that never are.
        self.api_key_cooldowns: LRUCache = LRUCache(max_size=256)
        
        # Model Stats Initialization
        self.MODELS_DATA_DIR = os.path.join(DATA_DIR, "models")
        os.makedirs(self.MODELS_DATA_DIR, exist_ok=True)
        
        self.trace_ctx_menu = app_commands.ContextMenu(
            name="View Generation Trace",
            callback=self.view_generation_trace
        )
        self.bot.tree.add_command(self.trace_ctx_menu)
        # Discord allows an app five message menus; this is the fourth.
        self.branch_ctx_menu = app_commands.ContextMenu(
            name="Branch from Here",
            callback=self.branch_from_here,
            allowed_contexts=app_commands.AppCommandContext(guild=True),
        )
        self.bot.tree.add_command(self.branch_ctx_menu)
        self.edit_ctx_menu = app_commands.ContextMenu(
            name="Edit Profile Message",
            callback=self.edit_profile_message
        )
        self.bot.tree.add_command(self.edit_ctx_menu)
        self.delete_ctx_menu = app_commands.ContextMenu(
            name="Delete Profile Message",
            callback=self.delete_profile_message,
            allowed_contexts=app_commands.AppCommandContext(guild=True, dm_channel=True),
        )
        self.bot.tree.add_command(self.delete_ctx_menu)
        # Global Chat's buttons are found by custom_id, so every card answers after a restart.
        self.bot.add_dynamic_items(GlobalChatButton, WelcomeButton)
        self.bot.tree.interaction_check = self.boot_gate

    profile_group = app_commands.Group(name="profile", description="Manage your personal bot profiles (persona, instructions).")

    @profile_group.command(name="create", description="Creates a new, blank profile.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    @app_commands.describe(
        profile_name="The name for your new profile. Must be unique.",
        system_profile="Create as a global System Profile (Bot Owner Only)."
    )
    async def create_profile_slash(self, interaction: discord.Interaction, profile_name: str, system_profile: bool = False):
        await interaction.response.defer(ephemeral=True)

        if system_profile and interaction.user.id != int(defaultConfig.DISCORD_OWNER_ID):
            await interaction.followup.send(embed=text_embed("❌ **Access Denied:** Creating System Profiles is restricted to the Bot Owner."), ephemeral=True)
            return
        # A System profile is the bot's, filed under its owner; a personal one is the
        # first thing some users keep, and keeping starts at /start.
        if not system_profile and await refuse_unregistered(self, interaction):
            return

        profile_name = profile_name.lower().strip()

        if system_profile:
            is_valid, err_msg = self.profile_manager._is_valid_profile_name(profile_name)
            if not is_valid:
                await interaction.followup.send(embed=text_embed(f"❌ **Invalid Name:** {err_msg}"), ephemeral=True)
                return
            owner_id = int(defaultConfig.DISCORD_OWNER_ID)
            owner_index = self.profile_manager._get_user_index(owner_id)
            if profile_name in owner_index.get("system", {}):
                await interaction.followup.send(embed=text_embed(f"A system profile with the name '{profile_name}' already exists."), ephemeral=True)
                return
            new_profile = self.profile_manager._get_or_create_system_profile(profile_name)
            await interaction.followup.send(ephemeral=True, view=OpenDashboardView(
                self, interaction, profile_name,
                text=f"Successfully created new System Profile '{profile_name}'.\nOpen its dashboard below, "
                     f"or later with `/profile manage profile_name:{profile_name}`."))
            return

        refusal = self._create_blank_profile(interaction.user.id, profile_name)
        if refusal:
            await interaction.followup.send(embed=text_embed(refusal), ephemeral=True)
            return
        await interaction.followup.send(ephemeral=True, view=OpenDashboardView(
            self, interaction, profile_name,
            text=f"Successfully created new profile '{profile_name}'.\nOpen its dashboard below, "
                 f"or later with `/profile manage profile_name:{profile_name}`."))

    def _blank_profile_refusal(self, user_id: int, profile_name: str) -> Optional[str]:
        """Why `user_id` may not create `profile_name` (already lowercased), or None."""
        is_valid, err_msg = self.profile_manager._is_valid_profile_name(profile_name)
        if not is_valid:
            return f"❌ **Invalid Name:** {err_msg}"
        index = self.profile_manager._get_user_index(user_id)
        if profile_name in index.get("personal", []) or profile_name in index.get("borrowed", []):
            return f"A profile with the name '{profile_name}' already exists."
        limit = defaultConfig.LIMIT_PROFILES
        if len(index.get("personal", [])) >= limit:
            return f"**Limit Reached.**\n\nYou have reached the maximum of **{limit}** profiles."
        return None

    def _create_blank_profile(self, user_id: int, profile_name: str) -> Optional[str]:
        """The body of /profile create, for a registered user: None once created, or the refusal."""
        refusal = self._blank_profile_refusal(user_id, profile_name)
        if refusal:
            return refusal
        new_profile = self.profile_manager._get_or_create_user_profile(user_id, profile_name)
        if new_profile:
            config = new_profile.get('config', {})
            config['created_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self.profile_manager._save_profile_config(user_id, profile_name, config)
        return None

    @profile_group.command(name="generate", description="Uses AI to draft a new profile from a concept or an image, for you to review before saving.")
    async def profile_generate_slash(self, interaction: discord.Interaction):
        # The same form as Generate in /start and the Public Library. No cooldown here:
        # opening a form costs nothing, and the draft is limited where it is made.
        if await refuse_unregistered(self, interaction):
            return
        await open_generate(self, interaction)

    async def _generate_profile(self, interaction: discord.Interaction, profile_name: str,
                                prompt: Optional[str] = None,
                                image: Optional[discord.Attachment] = None,
                                display_name: Optional[str] = None,
                                avatar_url: Optional[str] = None):
        """What `NewProfileModal` submits, however it was opened."""
        if await refuse_unregistered(self, interaction):
            return
        await send_status(interaction, "Drafting your character...")
        profile_name = profile_name.lower().strip()

        is_valid, err_msg = self.profile_manager._is_valid_profile_name(profile_name)
        if not is_valid:
            await settle_status(interaction, f"❌ **Invalid Internal Name:** {err_msg}")
            return

        # Held beside the draft rather than written into it: Regenerate replaces the draft.
        appearance = {}
        if (display_name or "").strip():
            appearance["display_name"] = clean_display_name(display_name)
            if not appearance["display_name"]:
                await settle_status(interaction,
                    "❌ **Invalid Display Name:** 20 characters at most, with no Discord, Clyde "
                    "or @mention in it.")
                return
        if (avatar_url or "").strip():
            appearance["avatar_url"] = avatar_url.strip()
            if not appearance["avatar_url"].startswith(("https://", "http://")):
                await settle_status(interaction,
                    "❌ **Invalid Avatar URL:** It must be a link starting with https://.")
                return
            
        if image is not None:
            mime_type, refusal = check_portrait_upload(image)
            if refusal:
                await settle_status(interaction, refusal)
                return

        index = self.profile_manager._get_user_index(interaction.user.id)
        if profile_name in index.get("personal", []) or profile_name in index.get("borrowed", []):
            await settle_status(interaction, f"A profile with the name '{profile_name}' already exists.")
            return

        limit = defaultConfig.LIMIT_PROFILES

        if len(index.get("personal", [])) >= limit:
            await settle_status(interaction, f"You have reached the maximum of {limit} personal profiles.")
            return

        # One draft a minute, from any of the three ways in. Spent only past the refusals
        # above, before the portrait DM, and given back if the draft fails.
        now = interaction.created_at.timestamp()
        wait = 60.0 - (now - self.draft_times.get(interaction.user.id, 0.0))
        if wait > 0:
            await settle_status(interaction, f"One draft a minute. Please try again in {int(wait) + 1} second(s).")
            return
        self.draft_times[interaction.user.id] = now

        image_part = kept = None
        if image is not None:
            # A link the user gave is the avatar; otherwise the image is, re-posted so it lasts.
            if not appearance.get("avatar_url"):
                kept = await self._keep_portrait(
                    interaction.user, await image.to_file(),
                    f"🖼️ The image for `{profile_name}`. If you save the profile, this is its "
                    "avatar: deleting this message removes it. If you discard the draft, delete it.")
                if kept:
                    appearance["avatar_url"] = kept
            # The command's own link when none was kept: it lasts the ten minutes a draft does.
            image_part = {"url": kept or image.url, "mime_type": mime_type}

        # A draft, not a profile: GeneratedProfileView shows it and writes it on Save.
        concept = compose_concept((prompt or "").strip(), appearance.get("display_name"),
                                  image is not None)
        try:
            draft, model_used = await generate_draft(self, interaction.user.id, concept, image=image_part)
        except ProfileGenerationError as e:
            self.draft_times.pop(interaction.user.id, None)
            await settle_status(interaction,
                f"❌ **Generation Failed:** {suppress_link_previews(str(e))}")
            return

        view = GeneratedProfileView(self, interaction, profile_name, concept, draft, model_used,
                                    appearance, image=image_part)
        await settle_status(interaction, embed=view.build_embed(), view=view)
        if image_part and not appearance.get("avatar_url"):
            await interaction.followup.send(
                embed=text_embed("-# Your DMs are closed, so the image could not be kept as the avatar. Set one "
                "under Appearance after saving."), ephemeral=True)

    async def _keep_portrait(self, user: discord.abc.User, file: discord.File, caption: str) -> Optional[str]:
        """The link of `file` re-posted in `user`'s DMs, or None when their DMs are closed.

        An image on a command is the interaction's, which Discord deletes after a while; one
        on a message lasts as long as the message, and `discord_cdn` keeps its link signed.
        """
        try:
            message = await user.send(caption, file=file)
            return message.attachments[0].url
        except (discord.HTTPException, IndexError):
            return None

    @profile_group.command(name="manage", description="Manage all settings for a specific profile from a unified dashboard.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    @app_commands.describe(profile_name="The name of the personal or borrowed profile to manage.")
    @app_commands.autocomplete(profile_name=EventListeners.master_autocomplete)
    async def manage_profile_slash(self, interaction: discord.Interaction, profile_name: str):
        # Acknowledged while the dashboard is built, not before it: the build no longer waits
        # out a round trip. Awaited on every exit, or an error would answer a live defer.
        deferral = asyncio.create_task(interaction.response.defer(ephemeral=True))
        try:
            await self._manage_profile(interaction, profile_name, deferral)
        finally:
            await deferral

    async def _manage_profile(self, interaction: discord.Interaction, profile_name: str,
                              deferral: asyncio.Task):
        if not self._owns_profile_name(interaction.user.id, profile_name):
            await deferral
            candidates = gather_owned_candidates(self, interaction.user.id)

            # Names are stored lowercase, so "Alice" is not a typo -- it is the same
            # profile typed with a capital. Resolve that silently rather than prompting.
            corrected = autocorrect_profile(profile_name, candidates)
            if corrected is not None:
                await self._open_profile_manage(interaction, corrected)
                return

            async def on_pick(pick_interaction: discord.Interaction, picked: str):
                await self._open_profile_manage(pick_interaction, picked, repaint=True)
                return True

            # Offered only where it would succeed, so the button never retires the
            # suggestions just to say no. Re-checked at the press, which may be minutes on.
            typed = profile_name.lower().strip()

            async def on_create(create_interaction: discord.Interaction, _typed: str):
                refusal = self._create_blank_profile(create_interaction.user.id, typed)
                if refusal:
                    await create_interaction.followup.send(embed=text_embed(refusal), ephemeral=True)
                    return False
                return await on_pick(create_interaction, typed)

            creatable = (self.user_settings.is_registered(interaction.user.id)
                         and not self._blank_profile_refusal(interaction.user.id, typed))
            await suggest_profile(self, interaction, profile_name, candidates, on_pick,
                                  on_create=on_create if creatable else None)
            return

        await self._open_profile_manage(interaction, profile_name, deferral=deferral)

    def command_mention(self, name: str) -> str:
        """`</name:id>` if the id is known, otherwise a plain `/name` code span.

        Discord only renders the clickable form for an id it recognises, and prints the
        raw text otherwise -- so the fallback is not cosmetic. `command_ids` is empty
        until the tree has been fetched, and stays empty if that call fails.
        """
        cid = self.command_ids.get(name.split()[0])  # a subcommand is mentioned by its group's id
        return f"</{name}:{cid}>" if cid else f"`/{name}`"

    def _owns_profile_name(self, user_id: int, profile_name: str) -> bool:
        """Whether `user_id` can address `profile_name` at all (personal, borrowed, or system)."""
        index = self.profile_manager._get_user_index(user_id)
        if profile_name in index.get("personal", []) or profile_name in index.get("borrowed", []):
            return True
        return profile_name in self.profile_manager._system_index()

    async def _open_profile_manage(self, interaction: discord.Interaction, profile_name: str,
                                   *, repaint: bool = False, deferral: Optional[asyncio.Task] = None):
        """Render the profile dashboard.

        `repaint` edits the interaction's existing message instead of sending a new one,
        which is how a "Did you mean?" prompt turns into the dashboard in place rather
        than leaving a spent suggestion card above it. `deferral` is an acknowledgement
        still in flight, awaited once the dashboard is built.
        """
        index = self.profile_manager._get_user_index(interaction.user.id)
        is_view_borrowed = profile_name in index.get("borrowed", [])

        view = await ProfileManageView(self, interaction, profile_name, is_view_borrowed).render()
        if deferral is not None:
            await deferral

        if repaint:
            # The message it replaces may hold an embed, which a V2 message may not keep.
            await interaction.edit_original_response(**INTO_V2, view=view)
        else:
            await interaction.followup.send(view=view, ephemeral=True)
        # On open rather than on every repaint: it hashes the whole persona, and the
        # repaint straight after an edit is the post-edit prompt's decision to make.
        # This catches imports, restores and prompts that were ignored. After the send,
        # so the hash does not compete with it for the CPU.
        asyncio.create_task(self.content_rating.resolve_stale_rating(interaction.user.id, profile_name))

    bulk_group = app_commands.Group(name="bulk", description="Perform actions on multiple profiles at once.", parent=profile_group)

    @bulk_group.command(name="manage", description="Open the dashboard to perform bulk actions.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def bulk_manage_slash(self, interaction: discord.Interaction):
        view = BulkManageView(self, interaction)
        await view.start(interaction)

    @profile_group.command(name="list", description="Lists all of your saved profile names.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def list_profiles_slash(self, interaction: discord.Interaction): 
        if not self.has_lock and interaction.guild: return
        await interaction.response.defer(ephemeral=True)
        
        index = self.profile_manager._get_user_index(interaction.user.id)
        
        personal_names = sorted(list(index.get("personal", {})))
        borrowed_names = sorted(list(index.get("borrowed", {})))
        
        # System profiles are addressable by everyone -- _resolve_effective_profile
        # has always granted access to them -- so everyone is shown them. This used
        # to read the CALLER's index behind an owner-only gate, and a member's index
        # has no "system" map, so the section was doubly dead for anyone but the bot
        # owner: they could use a System profile but never discover its name.
        # _is_system_name applies the same personal-and-borrowed-shadow-System
        # precedence as resolution, so a name listed here means what it will mean
        # when the user types it.
        system_names = sorted(
            n for n in self.profile_manager._system_index()
            if self.profile_manager._is_system_name(interaction.user.id, n))

        if not personal_names and not borrowed_names and not system_names:
            await interaction.followup.send(embed=text_embed("You have no saved profiles yet."), ephemeral=True)
            return
        
        embed = discord.Embed(title="Your Profiles", color=discord.Color.purple())

        def build_fields(title, name_list):
            fields = []
            current_val = ""
            chunk_num = 1
            for name in name_list:
                tag = f"`{name}`"
                    
                if len(current_val) + len(tag) + 2 > 1000:
                    fields.append((f"{title} (Cont.)" if chunk_num > 1 else title, current_val))
                    current_val = tag
                    chunk_num += 1
                else:
                    current_val += f", {tag}" if current_val else tag
            if current_val:
                fields.append((f"{title} (Cont.)" if chunk_num > 1 else title, current_val))
            return fields

        for t, v in build_fields("Personal Profiles", personal_names):
            embed.add_field(name=t, value=v, inline=False)

        for t, v in build_fields("Borrowed Profiles", borrowed_names):
            embed.add_field(name=t, value=v, inline=False)

        sys_title = ("System Profiles" if interaction.user.id == int(defaultConfig.DISCORD_OWNER_ID)
                     else "System Profiles (Read-Only)")
        for t, v in build_fields(sys_title, system_names):
            embed.add_field(name=t, value=v, inline=False)

        await interaction.followup.send(embed=embed, ephemeral=True)

    # Anywhere, not a DM only: every reply below is ephemeral, so the file reaches the
    # person who asked for it and nobody else in the channel.
    @app_commands.command(name="export", description="Export selected profiles and memories to an encrypted .mimic file.")
    @app_commands.checks.cooldown(1, 60.0, key=lambda i: i.user.id)
    async def export_command(self, interaction: discord.Interaction):
        view = BulkExportView(self, interaction.user.id)
        await interaction.response.send_message(view=view.framed(text_embed(
            "Select profiles and components to export.\n\n*The file will contain encrypted data. "
            "Tampered files cannot be imported.*", title="📤 Profile Export")), ephemeral=True)

    @app_commands.command(name="import", description="Import a MimicAI export, or a character card (PNG, CHARX or JSON).")
    @cooldown_unless_refused(1, 30.0, _unregistered)
    @app_commands.describe(file="A .mimic file, a character card (PNG, CHARX or JSON), or examples as TXT or JSON.",
                           profile_name="Optional: add from the file to this profile of yours (see add), not import a new one.",
                           add="With profile_name: what to add from the file. The lorebook unless chosen.")
    @app_commands.autocomplete(profile_name=EventListeners.master_autocomplete)
    async def import_command(self, interaction: discord.Interaction, file: discord.Attachment,
                             profile_name: Optional[str] = None,
                             add: Literal['lorebook', 'fixed_examples', 'training_examples'] = 'lorebook'):
        if await refuse_unregistered(self, interaction):
            return
        # Every kind of import below holds the whole file in memory.
        if low_memory():
            await interaction.response.send_message(embed=text_embed(IMPORT_LOW_MEMORY), ephemeral=True)
            return
        if profile_name:
            await self._import_into_profile(interaction, file, profile_name, add)
            return
        if add != 'lorebook':
            await interaction.response.send_message(
                embed=text_embed("❌ Examples are added to a profile of yours: choose it as `profile_name` too."), ephemeral=True)
            return
        if file.filename.lower().endswith(('.png', '.json', '.charx')):
            await self._import_card(interaction, file)
            return
        if not file.filename.endswith('.mimic'):
            await interaction.response.send_message(
                embed=text_embed("❌ Invalid file type. Upload a `.mimic` export, or a character card as a PNG, CHARX or JSON."),
                ephemeral=True)
            return
        # On the size Discord states, before read() holds the whole file in memory.
        if file.size > defaultConfig.LIMIT_ATTACHMENT_BYTES:
            await interaction.response.send_message(
                embed=text_embed(IMPORT_FILE_TOO_LARGE.format(limit=defaultConfig.LIMIT_ATTACHMENT_BYTES // (1024 * 1024))),
                ephemeral=True)
            return
        
        try:
            file_bytes = await file.read()
            # Off the loop: up to 25 MB of JSON, parsed only to see whether it wants a passphrase.
            container = await asyncio.to_thread(json.loads, file_bytes)
            auth_mode = container.get("auth_mode")

            if auth_mode == "passphrase":
                await interaction.response.send_modal(ImportPassphraseModal(self, file))
                return
        except Exception as e:
            await interaction.response.send_message(embed=text_embed(f"❌ Failed to read or parse file: {suppress_link_previews(str(e))}"), ephemeral=True)
            return
        
        await interaction.response.defer(ephemeral=True, thinking=True)
        await self.transfer._execute_import(interaction, file_bytes)

    async def _import_into_profile(self, interaction: discord.Interaction, file: discord.Attachment,
                                   profile_name: str, add: str):
        """`/import profile_name:`: a file's lorebook (SillyTavern World Info, or a card's book),
        fixed examples or training examples, added to a profile the user owns. Each `add_*`
        checks the ownership. Training examples are embedded one by one, so that can take a
        minute: the status ticks meanwhile."""
        lower = file.filename.lower()
        examples = add != 'lorebook'
        is_text = lower.endswith('.json') or (examples and lower.endswith('.txt'))
        limit = CARD_TEXT_MAX_BYTES if is_text else defaultConfig.LIMIT_ATTACHMENT_BYTES
        if not (is_text or lower.endswith(('.png', '.charx'))) or file.size > limit:
            what = "Examples come as a TXT or JSON file" if examples else "A lorebook is a JSON file"
            await interaction.response.send_message(
                embed=text_embed(f"❌ {what} of at most {CARD_TEXT_MAX_BYTES // (1024 * 1024)} MB, or a card (PNG or CHARX) "
                f"carrying {'them' if examples else 'one'} of at most "
                f"{defaultConfig.LIMIT_ATTACHMENT_BYTES // (1024 * 1024)} MB."), ephemeral=True)
            return
        training = add == 'training_examples'
        await send_status(interaction, "Embedding the examples..." if training else "Reading the file...")
        user_id = interaction.user.id
        name = self.profile_manager._get_user_appearance(user_id, profile_name).get("custom_display_name") or profile_name
        try:
            data = await file.read()
            if examples:
                cap = defaultConfig.LIMIT_TRAINING if training else LIMIT_FIXED_EXAMPLES
                found = await asyncio.to_thread(read_examples, data, file.filename, name, cap)
            else:
                found = await asyncio.to_thread(read_lorebook, data, file.filename, name)
        except CardError as e:
            await settle_status(interaction, f"❌ **Import Rejected:** {suppress_link_previews(str(e))}")
            return
        del data
        if training:
            message = await self.memory_manager.add_training_examples(user_id, profile_name, found,
                                                                      interaction.guild_id)
        else:
            add_to = self.persona_content.add_fixed_examples if examples else self.persona_content.add_lore_entries
            message = await asyncio.to_thread(add_to, user_id, profile_name, found)
        await settle_status(interaction, message)
        await maybe_prompt_rating_after_edit(self, interaction, user_id, profile_name)

    async def _import_card(self, interaction: discord.Interaction, file: discord.Attachment):
        """`/import` of a character card: read it, sort it into a draft, and show the draft
        (`GeneratedProfileView`) for Save. Nothing is written before Save.

        A card's portrait -- a PNG card itself, a CHARX's main icon -- is re-posted as a plain
        message in the user's DMs, wherever /import ran: the profile's avatar is that
        message's attachment. The one on the command is an interaction's, which Discord
        deletes after a while. Only a portrait within CONTENT_CLASSIFY_MAX_IMAGE_BYTES is,
        well inside what the bot may send, so the file is capped as any import is. A JSON
        card is all text, refused past CARD_TEXT_MAX_BYTES however it arrives, so that is its
        cap before the download."""
        is_json = file.filename.lower().endswith('.json')
        limit = CARD_TEXT_MAX_BYTES if is_json else defaultConfig.LIMIT_ATTACHMENT_BYTES
        if file.size > limit:
            await interaction.response.send_message(
                embed=text_embed(f"❌ That card is {file.size / (1024 * 1024):.1f} MB. A {'JSON ' if is_json else ''}card "
                f"can be at most {limit // (1024 * 1024)} MB."), ephemeral=True)
            return
        await send_status(interaction, "Reading the card into a draft...")
        user_id = interaction.user.id
        if len(self.profile_manager._get_user_index(user_id).get("personal", [])) >= defaultConfig.LIMIT_PROFILES:
            await settle_status(interaction,
                f"You have reached the maximum of {defaultConfig.LIMIT_PROFILES} personal profiles.")
            return

        data = await file.read()
        try:
            card = await asyncio.to_thread(read_card, data, file.filename)
        except CardError as e:
            await settle_status(interaction, f"❌ **Import Rejected:** {suppress_link_previews(str(e))}")
            return

        profile_name = self.transfer._generate_unique_local_name(
            user_id, profile_name_for(card["name"], self.profile_manager._is_valid_profile_name))
        # Laid over every draft, so Regenerate keeps them: the card's own name, its book, its
        # examples, its tag.
        appearance: Dict[str, Any] = {"lorebook": card["lore"], "fixed_examples": card["examples"],
                                      "adult": card["adult"]}
        display_name = clean_display_name(card["name"])
        if display_name:
            appearance["display_name"] = display_name
        # Over the rating's cap the portrait is left off, as `/profile generate` refuses one:
        # the rating would judge the profile by its text alone.
        cap = defaultConfig.CONTENT_CLASSIFY_MAX_IMAGE_BYTES
        try:
            portrait, suffix = await asyncio.to_thread(card_portrait, data, cap)
        except CardError:
            # The card read; a damaged icon costs the avatar, not the import.
            portrait, suffix = None, ""
        portrait_too_large = portrait is not None and len(portrait) > cap
        if portrait is not None and not portrait_too_large:
            # Saved without an avatar when DMs are closed; one can be set under Appearance.
            kept = await self._keep_portrait(
                interaction.user, discord.File(io.BytesIO(portrait), filename=f"avatar{suffix}"),
                f"🖼️ **{card['name']}**'s portrait, from the card. If you save the profile, "
                "this image is its avatar: deleting this message removes it.")
            if kept:
                appearance["avatar_url"] = kept
        del data, portrait

        draft, model_used, unsorted = await draft_from_card(self, user_id, card)
        view = GeneratedProfileView(self, interaction, profile_name, prompt_text(card), draft,
                                    model_used, appearance, card=card)
        await settle_status(interaction, embed=view.build_embed(), view=view)
        if unsorted:
            await interaction.followup.send(
                embed=text_embed(f"-# The card was filed as written, not sorted into sections, and each section keeps "
                f"its first {PERSONA_TEXT_INPUT_MAX_LENGTH:,} characters: {suppress_link_previews(unsorted)}"),
                ephemeral=True)
        if portrait_too_large:
            await interaction.followup.send(
                embed=text_embed(f"-# The card's image is over {defaultConfig.CONTENT_CLASSIFY_MAX_IMAGE_BYTES // (1024 * 1024)} MB, "
                "more than the content rating reads, so it is not the avatar. Set one under "
                "Appearance after saving."), ephemeral=True)

    @app_commands.command(name="data", description="Export or delete your data, have the bot ignore your messages, and see this server's data policy.")
    @app_commands.checks.cooldown(1, 10.0, key=lambda i: i.user.id)
    async def data_slash(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True)
        # `get_guild`, not `interaction.guild`: only a server the bot is in has a data
        # policy to show.
        guild = self.bot.get_guild(interaction.guild_id) if interaction.guild_id else None
        view = PrivacyDashboardView(self, interaction.user.id, guild, interaction)
        await interaction.followup.send(view=view.framed(view.embed()), ephemeral=True)

    @app_commands.command(name="whoami", description="Displays information about this bot's identity.")
    @app_commands.checks.cooldown(1, 10.0, key=lambda i: i.user.id)
    async def whoami_slash(self, interaction: discord.Interaction):
        is_owner = interaction.user.id == int(defaultConfig.DISCORD_OWNER_ID)
        embed = discord.Embed(
            title=f"Bot Identity: {self.bot.user.name}",
            description=(f"{PLACEHOLDER_EMOJI}\n\n"
                         "*Welcome back, my friends. The show never ends.*"),
            color=discord.Color.blue()
        )
        embed.set_thumbnail(url=self.bot.user.display_avatar.url)
        
        from .utils.news import current_version
        embed.add_field(name="Version", value=current_version() or "Beta", inline=True)
        embed.add_field(name="Global Scope", value=f"{len(self.bot.guilds)} Servers", inline=True)

        if is_owner:
            view = ParentPresenceView(self)
            await interaction.response.send_message(view=view.framed(embed), ephemeral=True)
        else:
            await interaction.response.send_message(embed=embed, ephemeral=True)

    @profile_group.command(name="voice_sample", description="Give a profile you own a cloned voice, from a short recording.")
    @app_commands.checks.cooldown(3, 60.0, key=lambda i: i.user.id)
    @app_commands.describe(profile_name="The profile to give the voice.",
                           sample="A clean 10-30 second recording of one speaker.",
                           transcript="Optional: exactly what is said in the recording. It improves the match.",
                           slot=f"Optional: which of the {VOICE_SAMPLE_SLOTS} slots to save it in. Defaults to an empty one.",
                           consent="For Gemini: the same speaker reading Google's consent sentence, shown on the next screen.")
    @app_commands.autocomplete(profile_name=EventListeners.master_autocomplete)
    async def voice_sample_slash(self, interaction: discord.Interaction, profile_name: str,
                                 sample: discord.Attachment,
                                 transcript: Optional[app_commands.Range[str, 1, 2000]] = None,
                                 slot: Optional[app_commands.Range[int, 1, VOICE_SAMPLE_SLOTS]] = None,
                                 consent: Optional[discord.Attachment] = None):
        # Checked before the consent screen, so nobody vouches for a file that would be refused.
        if not self.voice_samples.may_set_voice_sample(interaction.user.id, profile_name):
            await interaction.response.send_message(embed=text_embed(VOICE_SAMPLE_NOT_OWN), ephemeral=True)
            return
        mime_type = voice_sample_mime_type(sample.content_type, sample.filename)
        consent_mime_type = consent and voice_sample_mime_type(consent.content_type, consent.filename)
        if mime_type is None or (consent and consent_mime_type is None):
            await interaction.response.send_message(embed=text_embed(VOICE_SAMPLE_NOT_AUDIO), ephemeral=True)
            return
        limit = defaultConfig.LIMIT_VOICE_SAMPLE_BYTES
        if sample.size > limit or (consent and consent.size > limit):
            await interaction.response.send_message(
                embed=text_embed(VOICE_SAMPLE_TOO_LARGE.format(limit=limit // (1024 * 1024))), ephemeral=True)
            return
        records = await self.voice_samples.voice_sample_records(interaction.user.id, profile_name)
        if slot is None:
            # The selected slot while it is empty, so a first upload is heard straight away;
            # otherwise the first empty one, so leaving `slot` out never overwrites a voice.
            selected = self.voice_samples.voice_sample_slot(interaction.user.id, profile_name)
            empty = [n for n, record in enumerate(records, start=1) if not record]
            slot = selected if selected in empty else (empty[0] if empty else None)
        if slot is None:
            await interaction.response.send_message(
                embed=text_embed(VOICE_SAMPLE_SLOTS_FULL.format(slots=VOICE_SAMPLE_SLOTS, profile=profile_name)), ephemeral=True)
            return
        replaces = (records[slot - 1].get("filename") or "recording") if records[slot - 1] else None
        view = VoiceSampleConsentView(self, interaction.user.id, profile_name, sample, mime_type, transcript,
                                      slot=slot, replaces=replaces, consent=consent,
                                      consent_mime_type=consent_mime_type, guild_id=interaction.guild_id)
        await interaction.response.send_message(view=view.framed(view.embed()), ephemeral=True)

    @profile_group.command(name="hub", description="The Public Library, plus sharing, publishing and your stats.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def hub_slash(self, interaction: discord.Interaction):
        # [FIX] Defer immediately to prevent interaction timeout (Error 10062)
        await interaction.response.defer(ephemeral=True)
        
        # Lazy Deletion Check (Disk I/O) happens safely after defer. It notes what it reaps,
        # so the take after it names those too.
        def _reap_and_read():
            self.sharing._validate_and_clean_borrowed_profiles(interaction.user.id)
            return self.sharing.take_ended_borrows(interaction.user.id)
        ended = await asyncio.to_thread(_reap_and_read)

        view = HubPublicLibraryView(self, interaction)
        await view.update_display()

        # Here and nowhere else: nobody is messaged unasked, so an ended borrow waits for
        # the screen borrowing is done from.
        lines = []
        for note in ended:
            owner = self.bot.get_user(int(note.get("owner") or 0))
            act = "withdrew it from you" if note.get("why") == "withdrawn" else "deleted it"
            lines.append(f"• **{note.get('name')}**: {owner.name if owner else 'its owner'} {act}.")
        if lines:
            # Use followup because response was already deferred/used
            await interaction.followup.send(embed=text_embed(
                "ℹ️ **Borrowed profiles you no longer have**\n" + "\n".join(lines)
                + "\n-# Each copy went with the memories it made."), ephemeral=True)

    @app_commands.command(name="session", description="Configure the unified chat session in this channel.")
    @app_commands.guild_only()
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def session_config_slash(self, interaction: discord.Interaction):
        if not self.has_lock: return
        
        # Administrators always, plus every member when this channel's session is set
        # to Open Casting (`cast_refusal`).
        #
        # `/swap` is deliberately not widened by this, and neither is the
        # `session` cast source inside the editor -- Open Casting lets a member seat
        # their own characters, not reach into anybody else's.
        refusal = cast_refusal(self, interaction)
        if refusal:
            await interaction.response.send_message(embed=text_embed(refusal), ephemeral=True)
            return

        block = self._session_key_block(interaction.guild, interaction.user.id)
        if block:
            await interaction.response.send_message(embed=text_embed(block), ephemeral=True)
            return

        # Invalidate previous session configuration view for this user
        if interaction.user.id in self.active_session_config_views:
            try:
                self.active_session_config_views[interaction.user.id].stop()
            except Exception:
                pass

        await interaction.response.defer(ephemeral=True)
        await self._open_session_config(interaction)

    def _session_key_block(self, guild: Optional[discord.Guild], user_id: int) -> Optional[str]:
        """Why nobody can set up a session in this server, or None when they can.

        One answer for `/session`, `/swap`, `/start`'s cast step and `/help`: a
        cast seated on a server with no key could never say anything, and the round
        worker would only say so once. The bot owner is let through, because the
        Ollama profiles only they may run need no server key.
        """
        if guild is None or self.storage_manager.guild_has_text_key(guild.id):
            return None
        if self.user_settings.may_use_ollama(user_id):
            return None
        if self.storage_manager.admin_key_unassigned(guild, user_id):
            return UNASSIGNED_KEY_GATE.format(server=guild.name)
        if self.storage_manager.gemini_blocked_for_guild(guild.id):
            return GEMINI_FREE_TIER_BLOCKED
        return NO_SERVER_KEY_GATE.format(server=guild.name)

    def _ensure_session_shell(self, interaction: discord.Interaction) -> Session:
        """The channel's live session, waking a suspended one from its blueprint.

        Extracted from `session_config_slash` so `/start` can open the same editor
        without a second copy of the wake logic. A blueprint restored by one of them
        and not the other is a session that loses its cast, its master prompt and its
        proactivity settings depending on which button was pressed.
        """
        ch_id = interaction.channel_id
        session = self.multi_profile_channels.get(ch_id)
        if session:
            return session

        server_index = self.server_manager._get_server_index(str(interaction.guild.id))
        session_config = server_index.get("active_sessions", {}).get("regular", {}).get(str(ch_id))

        if session_config:
            # Wake it up as a dehydrated shell. Copies: see _load_multi_profile_sessions.
            session = session_from_blueprint({"owner_id": interaction.user.id, **session_config},
                                             [dict(p) for p in session_config.get("profiles", [])])
        else:
            # Blank session
            # Opening the editor seats nobody and starts nothing.
            session = Session.of(owner_id=interaction.user.id,
                                 compaction=dict(NEW_SESSION_COMPACTION), started=False)

        self.multi_profile_channels[ch_id] = session
        return session

    async def _open_session_config(self, interaction: discord.Interaction):
        """Renders the cast editor onto whatever message `interaction` has deferred.

        The caller owns the defer, which is what lets `/start` open this as a separate
        ephemeral message (defer with thinking=True) while the command itself keeps
        replacing its own (a plain defer on a component or command interaction).
        """
        session = self._ensure_session_shell(interaction)
        view = SessionConfigView(self, interaction, session)
        self.active_session_config_views[interaction.user.id] = view
        await view.update_display()

    @app_commands.command(name="swap", description="Swaps, adds, or removes a profile from the current session.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    @app_commands.guild_only()
    @is_admin_or_owner_check()
    @app_commands.autocomplete(profile_name=EventListeners.master_autocomplete)
    @app_commands.describe(
        profile_name="The profile to swap or add, or a seated one to remove. Blank + slot also removes.",
        use_child_bot="Whether to use the linked Child Bot (if available). Defaults to True.",
        slot="The participant number (1-200) to affect. See '/swap' with no options for a list."
    )
    async def swap_session_slash(self, interaction: discord.Interaction, profile_name: Optional[str] = None, use_child_bot: Optional[bool] = None, slot: Optional[app_commands.Range[int, 1, 200]] = None):
        await interaction.response.defer(ephemeral=True)
        await self._swap_session_impl(interaction, profile_name, use_child_bot, slot)

    def _seat_embed(self, seat: Dict[str, Any], text: str) -> discord.Embed:
        """A `/swap` reply headed by the seat it is about: the name and small avatar
        it speaks under, so a swap shows who came or went at a glance."""
        name, avatar = self.generation_service._resolve_appearance_data(seat["owner_id"], seat["profile_name"])
        return text_embed(text).set_author(name=name[:256], icon_url=avatar)

    async def _remove_session_participant(self, interaction: discord.Interaction,
                                          session: Session, index: int) -> None:
        """Drops one seated participant and tells its child bot to stand down.

        Both removal routes land here -- `/swap slot:<n>` with no profile, and
        `/swap profile_name:<name>` naming someone already seated -- so the
        last-seat guard and the child-bot teardown cannot drift apart between them.
        The stop_typing that follows session_update_remove is not optional: a child bot
        dropped mid-round otherwise keeps its typing indicator alive in a session it is
        no longer part of.

        Removing the last participant is allowed. An empty cast is a valid session --
        the channel keeps its transcript, master prompt and proactivity settings, and
        nobody speaks until someone is seated again. Refusing it here only meant the
        one way out was `/end`, which throws all of that away.
        """
        removed_participant = session.profiles.pop(index)

        if removed_participant.get('method') == 'child_bot':
            bot_id = removed_participant.get('bot_id')
            if bot_id:
                await self.manager_queue.put({
                    "action": "send_to_child", "bot_id": bot_id,
                    "payload": {"action": "session_update_remove", "channel_id": interaction.channel_id}
                })
                await self.manager_queue.put({
                    "action": "send_to_child", "bot_id": bot_id,
                    "payload": {"action": "stop_typing", "channel_id": interaction.channel_id}
                })

        self.session_manager._save_multi_profile_sessions()
        await interaction.followup.send(
            embed=self._seat_embed(removed_participant,
                                   f"Removed `{removed_participant['profile_name']}` from the session."),
            ephemeral=True)

    async def _swap_session_impl(self, interaction: discord.Interaction, profile_name: Optional[str],
                                 use_child_bot: Optional[bool], slot: Optional[int]):
        """The body of /swap, minus the opening defer.

        Split from the command so a "Did you mean?" correction can re-enter it: the
        component interaction that carries the correction has already been deferred, and
        deferring twice raises. Everything below responds through `followup`, which is
        valid for either interaction.
        """
        block = self._session_key_block(interaction.guild, interaction.user.id)
        if block:
            await interaction.followup.send(embed=text_embed(block), ephemeral=True)
            return

        session = self.multi_profile_channels.get(interaction.channel_id)

        if not profile_name and not slot:
            # The live session, not its saved blueprint: slot numbers index this cast, and
            # the turn order is only known here.
            if not session or not session.profiles:
                await interaction.followup.send(embed=text_embed("There is no active session in this channel."), ephemeral=True)
                return
            
            view = SessionSwapListView(self, interaction, session)
            await interaction.followup.send(view=view.framed(view.embed), ephemeral=True)
            return

        # If no session exists, we must have a profile name to start one
        if not session and not profile_name:
            await interaction.followup.send(embed=text_embed("There is no active session to modify. Provide a profile name to start one."), ephemeral=True)
            return

        # If session exists, check ownership
        if session and session.config.owner_id != interaction.user.id:
            await interaction.followup.send(embed=text_embed("You are not the owner of this session and cannot modify its participants."), ephemeral=True)
            return

        # Logic for removing a participant by seat number (Session must exist here)
        if not profile_name and slot:
            if slot > len(session.profiles):
                await interaction.followup.send(embed=text_embed(f"Invalid slot. There are only {len(session.profiles)} participants."), ephemeral=True)
                return
            await self._remove_session_participant(interaction, session, slot - 1)
            return

        if profile_name:
            index = self.profile_manager._get_user_index(interaction.user.id)
            is_personal = profile_name in index.get("personal", [])
            is_borrowed = profile_name in index.get("borrowed", [])
            
            owner_id = int(defaultConfig.DISCORD_OWNER_ID)
            # _is_system_name, not a bare System-index test: with the latter a user
            # who owned a profile sharing a System name got is_personal AND
            # is_system, and participant_owner below then joined the System profile
            # instead of theirs.
            is_system = self.profile_manager._is_system_name(interaction.user.id, profile_name)
            
            if not is_personal and not is_borrowed and not is_system:
                candidates = gather_owned_candidates(self, interaction.user.id)

                corrected = autocorrect_profile(profile_name, candidates)
                if corrected is not None:
                    await self._swap_session_impl(interaction, corrected, use_child_bot, slot)
                    return

                async def on_pick(pick_interaction: discord.Interaction, picked: str):
                    await self._swap_session_impl(pick_interaction, picked, use_child_bot, slot)

                await suggest_profile(self, interaction, profile_name, candidates, on_pick)
                return

            # Resolve Method (Child Bot vs Webhook)
            effective_owner_id, effective_profile_name = self.profile_manager._resolve_effective_profile(interaction.user.id, profile_name)

            linked_bot_id = self.child_bots_by_owner_profile.get((effective_owner_id, effective_profile_name))
            is_bot_in_guild = linked_bot_id and interaction.guild.get_member(int(linked_bot_id))

            method = "webhook"
            bot_id_to_use = None
            
            # Logic: Default to child bot if available, unless explicitly set to False
            should_use_bot = True if use_child_bot is None else use_child_bot
            
            if should_use_bot and is_bot_in_guild:
                method = "child_bot"
                bot_id_to_use = linked_bot_id
            
            participant_owner = owner_id if is_system else interaction.user.id

            # Create new participant object for comparison. The PID is stamped at
            # seat time here for the same reason the cast editor stamps it: it is what
            # the duplicate test below and the blueprint both key on, and resolving it
            # later from a name the owner may since have changed is what this replaces.
            new_participant = {
                "owner_id": participant_owner, "profile_name": profile_name,
                "pid": self.profile_manager._get_pid_from_name(participant_owner, profile_name),
                "method": method, "ephemeral": False
            }
            if bot_id_to_use:
                new_participant["bot_id"] = bot_id_to_use

            # Naming someone already seated removes them. This used to be a flat
            # refusal, which left `slot:` as the only way out of a session -- so
            # dropping a profile meant first running the command bare to find out what
            # number it had been given. Both arguments now address the same participant.
            #
            # Deliberately guarded on the *bare* form. `slot:` and `use_child_bot:` are
            # statements about where or how someone sits, not about whether they should
            # be there at all, and deleting a participant in response to one would be
            # the opposite of what was asked. Each keeps an explicit answer instead,
            # which is also the only thing either could sensibly mean for a seat that
            # is already taken.
            # Identity, not spelling. This used to compare owner_id + profile_name
            # inline -- a third copy of a rule the cast editor already owned -- so a
            # renamed profile read as unseated here while the editor still saw it in
            # the cast, and `/swap` would seat a second copy of it.
            new_identity = self.session_manager.participant_identity(new_participant)
            existing_index = next(
                (n for n, p in enumerate(session.profiles if session else [])
                 if self.session_manager.participant_identity(p) == new_identity),
                None)

            if existing_index is not None:
                if slot is not None:
                    await interaction.followup.send(
                        embed=text_embed(f"`{profile_name}` is already in slot {existing_index + 1}. Run "
                        f"`/swap profile_name:{profile_name}` on its own to remove it, "
                        f"or name a different profile to put in slot {slot}."), ephemeral=True)
                    return
                if use_child_bot is not None:
                    seated_as = ("its child bot"
                                 if session.profiles[existing_index].get("method") == "child_bot"
                                 else "a webhook")
                    await interaction.followup.send(
                        embed=text_embed(f"`{profile_name}` is already a participant, speaking through {seated_as}. "
                        f"Remove it with `/swap profile_name:{profile_name}` on its own, "
                        f"then add it back with the `use_child_bot` you want."), ephemeral=True)
                    return
                await self._remove_session_participant(interaction, session, existing_index)
                return

            # Refused here, as the cast editor refuses it, rather than seated to be skipped
            # every round. Removing one, above, is never refused.
            refusal = self.content_rating.seat_refusal(participant_owner, profile_name, interaction.channel)
            if refusal:
                await interaction.followup.send(embed=text_embed(f"**{profile_name}** {refusal}"), ephemeral=True)
                return

            # Create new session if none exists -- and start it.
            #
            # This used to seat a draft and tell the user to go and press Start /
            # Update Session, which was friction with nothing behind it: `/session
            # swap` is admin-or-owner gated, *stricter* than `/session`, so
            # everyone who can reach this line could already press that button. Naming
            # the first profile for an empty channel is an unambiguous "start talking
            # to this character", and the draft state exists for the cast editor,
            # where a half-built cast genuinely should not be live.
            #
            # Every field the full start path sets is set here, because this session
            # now goes live without ever passing through the config view -- the
            # members-informed question included.
            if not session:
                if await refuse_uninformed(
                        self, interaction,
                        lambda i: self._swap_session_impl(i, profile_name, use_child_bot, slot)):
                    return
                session = Session.of(profiles=[new_participant], owner_id=interaction.user.id,
                                     compaction=dict(NEW_SESSION_COMPACTION), started=True)
                self.multi_profile_channels[interaction.channel_id] = session
                session.is_hydrated = True
                
                if method == "child_bot":
                    await self.manager_queue.put({
                        "action": "send_to_child", "bot_id": bot_id_to_use,
                        "payload": {"action": "session_update_add", "channel_id": interaction.channel_id}
                    })

                self.session_manager._save_multi_profile_sessions()
                await interaction.followup.send(
                    embed=self._seat_embed(new_participant,
                    f"Session started with `{profile_name}`. Send a message in this channel to talk to it.\n"
                    f"Add more with `/swap`, or open `/session` to tune reactivity, "
                    f"mode and prompts."),
                    ephemeral=True)
                return

            # Existing Session Logic (Swap/Add)
            action_description = ""
            old_participant_to_remove = None

            if not slot:
                if len(session.profiles) == 1:
                    old_participant = session.profiles[0]
                    session.profiles[0] = new_participant
                    old_participant_to_remove = old_participant
                    action_description = f"Swapped session profile to `{profile_name}`."
                elif len(session.profiles) >= MAX_MULTI_PROFILES:
                    await interaction.followup.send(embed=text_embed(f"Session is full ({MAX_MULTI_PROFILES} participants). Please specify a slot to replace."), ephemeral=True)
                    return
                else:
                    session.profiles.append(new_participant)
                    action_description = f"Added `{profile_name}` to the session."
            else:
                target_index = min(slot - 1, len(session.profiles))
                is_insertion = (target_index == len(session.profiles))

                if is_insertion:
                    if len(session.profiles) >= MAX_MULTI_PROFILES:
                        await interaction.followup.send(embed=text_embed(f"Session is full ({MAX_MULTI_PROFILES} participants). Cannot add another."), ephemeral=True)
                        return
                    session.profiles.insert(target_index, new_participant)
                    action_description = f"Added `{profile_name}` to session slot {target_index + 1}."
                else:
                    old_participant = session.profiles[target_index]
                    session.profiles[target_index] = new_participant
                    old_participant_to_remove = old_participant
                    action_description = f"Replaced slot {target_index + 1} with `{profile_name}`."

            # Handle Child Bot Updates (Add New)
            if method == "child_bot":
                await self.manager_queue.put({
                    "action": "send_to_child", "bot_id": bot_id_to_use,
                    "payload": {"action": "session_update_add", "channel_id": interaction.channel_id}
                })

            # Handle Child Bot Updates (Remove Old)
            if old_participant_to_remove:
                if old_participant_to_remove.get('method') == 'child_bot':
                    old_bot_id = old_participant_to_remove.get('bot_id')
                    if old_bot_id:
                        await self.manager_queue.put({
                            "action": "send_to_child", "bot_id": old_bot_id,
                            "payload": {"action": "session_update_remove", "channel_id": interaction.channel_id}
                        })
                        await self.manager_queue.put({
                            "action": "send_to_child", "bot_id": old_bot_id,
                            "payload": {"action": "stop_typing", "channel_id": interaction.channel_id}
                        })

            self.session_manager._save_multi_profile_sessions()
            await interaction.followup.send(embed=self._seat_embed(new_participant, action_description), ephemeral=True)
            return

    @app_commands.command(name="audit", description="Run a diagnostic and token telemetry audit on the active session.")
    @app_commands.checks.cooldown(2, 60.0, key=lambda i: i.user.id)
    @app_commands.guild_only()
    async def session_audit_slash(self, interaction: discord.Interaction):
        if not self.has_lock: return
        
        session = self.multi_profile_channels.get(interaction.channel_id)
        if session and not session.is_hydrated:
            session = await self.session_manager._ensure_session_hydrated(interaction.channel_id, session.config.type)

        if not session:
            session = await self.session_manager._ensure_session_hydrated(interaction.channel_id, "multi")

        if not session:
            await interaction.response.send_message(embed=text_embed("There is no active session in this channel to audit."), ephemeral=True)
            return
            
        await interaction.response.defer(ephemeral=True)
        view = SessionAuditView(self, interaction, session, interaction.channel_id)
        await interaction.followup.send(view=view.framed(view._build_embed()), ephemeral=True)

    @app_commands.command(name="cast", description="View details of the current session and its participants.")
    @app_commands.guild_only()
    @app_commands.checks.cooldown(5, 10.0, key=lambda i: i.user.id)
    async def session_view_slash(self, interaction: discord.Interaction):
        if not self.has_lock: return
        
        # The live session, as /swap's list reads it; the blueprint only where an
        # empty cast has been dropped from memory.
        session = self.multi_profile_channels.get(interaction.channel_id)
        if not session:
            server_index = self.server_manager._get_server_index(
                str(interaction.guild_id) if interaction.guild_id else "dm")
            active_sessions = server_index.get("active_sessions", {})
            if isinstance(active_sessions, dict):
                blueprint = active_sessions.get("regular", {}).get(str(interaction.channel_id))
                if blueprint:
                    # SessionView reads a Session, not the blueprint dict.
                    session = session_from_blueprint(blueprint, [dict(p) for p in blueprint.get("profiles", [])])

        if not session:
            await interaction.response.send_message(embed=text_embed("No active session in this channel."), ephemeral=True)
            return

        view = SessionView(self, interaction, session)
        await interaction.response.send_message(view=view.framed(view.embed), ephemeral=True)

    play_group = app_commands.Group(name="play", description="Table games with this channel's cast.", guild_only=True)

    @play_group.command(name="eights", description="Open a table of Mimic Eights for this channel's session and cast.")
    @app_commands.checks.cooldown(3, 60.0, key=lambda i: i.channel_id)
    @app_commands.describe(
        seats="How many seats at the table (2-6). Defaults to as many as fit.",
        join="Take a seat yourself, or open a table of profiles and watch. Defaults to sitting down.",
        stacking="Answer a Draw Two with another Draw Two instead of picking up. Default on.",
        stack_draw_four="Also allow Draw Fours to be stacked. Default off.",
        draw_to_match="Keep drawing until you get a playable card. Default off — draw one.",
        strict_draw_four="Only allow a Draw Four when you hold none of the active colour. Default off.",
        turn_seconds="Seconds a person gets before the table plays for them (15-120). Default 45.")
    async def play_eights_slash(self, interaction: discord.Interaction,
                             seats: Optional[app_commands.Range[int, 2, 6]] = None,
                             join: bool = True,
                             stacking: bool = True,
                             stack_draw_four: bool = False,
                             draw_to_match: bool = False,
                             strict_draw_four: bool = False,
                             turn_seconds: Optional[app_commands.Range[int, 15, 120]] = None):
        if not self.has_lock: return
        await interaction.response.defer(ephemeral=True)

        # Snapshotted into the game at deal time, so changing the rules mid-hand is
        # impossible by construction rather than by a check.
        rules = GameRuleSet(
            stack_draw_two=stacking,
            stack_draw_four=stack_draw_four,
            draw_to_match=draw_to_match,
            strict_draw_four=strict_draw_four,
            turn_seconds=turn_seconds if turn_seconds is not None else GameRuleSet().turn_seconds,
        )

        await self._open_table(interaction, "eights", rules, seats, join)

    @play_group.command(name="dice", description="Open a table of Mimic Dice (Liar's Dice) for this channel's session and cast.")
    @cooldown_unless_refused(3, 60.0, _no_table_here)
    @app_commands.describe(
        seats="How many seats at the table (2-6). Defaults to as many as fit.",
        join="Take a seat yourself, or open a table of profiles and watch. Defaults to sitting down.",
        dice="Dice each player starts with (1-5). Default 5; fewer makes a shorter game.",
        ones_wild="Ones count as every face, and nobody bids on ones. Default on.",
        turn_seconds="Seconds a person gets before the table plays for them (15-120). Default 45.")
    async def play_dice_slash(self, interaction: discord.Interaction,
                              seats: Optional[app_commands.Range[int, 2, 6]] = None,
                              join: bool = True,
                              dice: Optional[app_commands.Range[int, 1, 5]] = None,
                              ones_wild: bool = True,
                              turn_seconds: Optional[app_commands.Range[int, 15, 120]] = None):
        if not self.has_lock: return
        await interaction.response.defer(ephemeral=True)
        default = DiceRuleSet()
        rules = DiceRuleSet(
            dice_per_seat=dice if dice is not None else default.dice_per_seat,
            ones_wild=ones_wild,
            turn_seconds=turn_seconds if turn_seconds is not None else default.turn_seconds,
        )
        await self._open_table(interaction, "dice", rules, seats, join)

    async def _open_table(self, interaction: discord.Interaction, kind: str, rules,
                          seats: Optional[int], join: bool) -> None:
        """The part of every `/play <game>` after its rules are read."""
        error = await self.game_service.open_lobby(
            interaction, seats_wanted=seats, join=join, rules=rules, kind=kind)
        if error:
            await interaction.followup.send(embed=text_embed(error), ephemeral=True)
            return

        await interaction.followup.send(
            embed=text_embed("Table posted. It is **locked** — press 🔓 on it to let other people sit "
            "down, then **Start** when everyone is seated. Nothing is on a clock."),
            ephemeral=True)

    @play_group.command(name="stop", description="End the game running in this channel (Admin Only).")
    @app_commands.checks.cooldown(5, 60.0, key=lambda i: i.channel_id)
    @is_admin_or_owner_check()
    async def play_stop_slash(self, interaction: discord.Interaction):
        if not self.has_lock: return

        game = self.active_games.get(interaction.channel_id)
        lobby = self.game_service.lobby_for(interaction.channel_id)
        if not game and not lobby:
            await interaction.response.send_message(
                embed=text_embed("There is no game running in this channel."), ephemeral=True)
            return

        await interaction.response.defer(ephemeral=True)
        if lobby:
            self.game_service.cancel_lobby(interaction.channel_id)
            if lobby.message is not None:
                try:
                    await lobby.message.delete()
                except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                    pass
        if game:
            await self.game_service.stop_game(interaction.channel_id, reason="stopped early")
        await interaction.followup.send(
            embed=text_embed("Game ended." if game else "Table cleared."), ephemeral=True)

    @staticmethod
    def _cast_seat(session: Session, value: str) -> Optional[Dict]:
        """The seat an autocomplete value (`owner_id:name`), or a bare typed name, names in this cast."""
        try:
            owner_str, name = value.split(":", 1)
            owner_id = int(owner_str)
        except ValueError:
            owner_id, name = None, value
        return next((p for p in session.profiles
                     if p.get("profile_name") == name and (owner_id is None or p.get("owner_id") == owner_id)),
                    None)

    # Top level rather than under /session: forcing a round is something a user does
    # mid-conversation, alongside /refresh and /cancel, not something they go into a
    # configuration group to find.
    @app_commands.command(name="continue", description="Manually triggers a new round of the session in this channel.")
    @cooldown_unless_refused(2, 10.0, lambda cog, i: _no_session_key(cog, i)
                             or _feature_closed("continue_round")(cog, i))
    @app_commands.guild_only()
    @app_commands.describe(profile="Optional: this cast member answers, and only them, whatever their chance.",
                           note="Optional (Admin Only): a note the cast reads this round only. Not kept in the history.")
    @app_commands.autocomplete(profile=EventListeners.master_autocomplete)
    async def trigger_session_slash(self, interaction: discord.Interaction, profile: Optional[str] = None,
                                    note: Optional[app_commands.Range[str, 1, 1000]] = None):
        if not self.has_lock: return
        await interaction.response.defer(ephemeral=True)

        session = self.multi_profile_channels.get(interaction.channel_id)
        if not session:
            await interaction.followup.send(embed=text_embed("No active session found in this channel."), ephemeral=True)
            return

        # 🍿's switch: the same round with nobody typing, so the two cannot disagree.
        if not feature_allowed(session, "continue_round", is_guild_admin(interaction.user)):
            await interaction.followup.send(embed=text_embed(feature_refusal(session, "continue_round")), ephemeral=True)
            return

        if not self.session_manager.is_started(session):
            await interaction.followup.send(
                embed=text_embed("This session has not been started. Run `/session` -> **Start / Update Session**."),
                ephemeral=True)
            return

        if not session.profiles:
            await interaction.followup.send(embed=text_embed("There is nobody in the cast to trigger."), ephemeral=True)
            return

        block = self._session_key_block(interaction.guild, interaction.user.id)
        if block:
            await interaction.followup.send(embed=text_embed(block), ephemeral=True)
            return

        # The note is the one gated part: the cast reads it as a system note, above anything
        # a member could say, and nothing in the channel shows who wrote it.
        if note and not interaction.permissions.administrator:
            await interaction.followup.send(
                embed=text_embed("Only server administrators can add a note."), ephemeral=True)
            return
        seat = None
        if profile:
            seat = self._cast_seat(session, profile)
            if not seat:
                await interaction.followup.send(
                    embed=text_embed("That character is not in this session's cast."), ephemeral=True)
                return
            # A skip is a member's call, made with a reaction; this does not overrule it.
            if seat.get("is_skipped"):
                await interaction.followup.send(embed=text_embed(
                    f"`{seat['profile_name']}` is skipped in this session. Remove the "
                    f"{SKIP_PARTICIPANT_EMOJI} reaction from their message to bring them back."), ephemeral=True)
                return
        # A round in progress takes whatever is queued mid-round as messages, and a cue is
        # not one: it would be spent with nobody answering it.
        if (seat or note) and session.runtime.is_running:
            await interaction.followup.send(
                embed=text_embed("A round is in progress. Try again once it finishes."), ephemeral=True)
            return

        # No arguments: a null trigger, the round continuing as if by itself.
        await session.runtime.task_queue.put(('cue', note, seat) if (seat or note) else None)
        if not session.runtime.worker_task or session.runtime.worker_task.done():
            task = self.bot.loop.create_task(self.generation_service._multi_profile_worker(interaction.channel_id))
            session.runtime.worker_task = task
            self.background_tasks.add(task)

        await interaction.followup.send(embed=text_embed("Round triggered."), ephemeral=True)

    @app_commands.command(name="refresh", description="Clears the bot's short-term memory for the current context (Admin Only).")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    @app_commands.guild_only()
    @is_admin_or_owner_check()
    async def refresh_slash(self, interaction: discord.Interaction):
        if not self.has_lock: return
        await self._confirm_teardown(
            interaction, self._refresh_now, "Refreshing...", "Clear Conversation", text_embed(
                "The cast forgets everything said in this channel so far, including the synopsis "
                "and whispers. The cast, session settings and long-term memories are kept, and "
                "no messages in the channel are deleted.\n\nThis cannot be undone.",
                title="Clear this channel's conversation?"))

    async def _confirm_teardown(self, interaction: discord.Interaction, run, status: str, label: str,
                                warning: discord.Embed, also: Optional[Tuple[str, Any]] = None):
        """`run(interaction)` behind a confirmation, for /refresh and /end: both delete the
        session from disk. One ephemeral message throughout -- the prompt, then `status`
        ticking, then the result `run` settles it to. No prompt when there is nothing to
        lose: no session, or an unstarted draft with nobody seated, which `/end` ends.
        `also` is a second button, `(label, run)`, for `/end`'s Keep Setup."""
        session = self.multi_profile_channels.get(interaction.channel_id)
        if not session:
            await interaction.response.send_message(embed=text_embed("There is no session in this channel."),
                                                    ephemeral=True)
            return

        async def confirm(i: discord.Interaction):
            await send_status(i, status)
            await run(i)

        async def confirm_also(i: discord.Interaction):
            await send_status(i, status)
            await also[1](i)

        if not (self.session_manager.is_started(session) or session.profiles):
            await send_status(interaction, status)
            await run(interaction)
            return
        button = also and (also[0], confirm_also)
        await interaction.response.send_message(
            view=build_confirm_view(label, confirm, interaction, also=button).framed(warning), ephemeral=True)

    async def _refresh_now(self, interaction: discord.Interaction):
        """The body of /refresh, under `send_status`: it answers by settling the status."""
        ch_id = interaction.channel_id
        held = await self._session_to_memorise(interaction)
        session = self.multi_profile_channels.get(ch_id)

        if not session:
            await settle_status(interaction, "There is no session in this channel.")
            return

        for participant in session.profiles:
            if participant.get("method") == "child_bot":
                bot_id = participant.get("bot_id")
                if bot_id:
                    await self.manager_queue.put({
                        "action": "send_to_child", "bot_id": bot_id,
                        "payload": {"action": "stop_typing", "channel_id": ch_id}
                    })

        session.is_hydrated = True
        session.unified_log = []
        # Derived from the log, and popped into the next reply: left, a whisper from
        # before /refresh reaches the first turn after it.
        session.pending_whispers = {}
        # The queue is emptied below without a round, so no reaction it held is waiting.
        self.session_manager.forget_queued_reactions(session)

        if session.runtime.worker_task:
            self.session_manager._safe_cancel_task(session.runtime.worker_task)
            session.runtime.worker_task = None
            
        while not session.runtime.task_queue.empty():
            try:
                session.runtime.task_queue.get_nowait()
                session.runtime.task_queue.task_done()
            except asyncio.QueueEmpty:
                break

        # Last, once nothing is left to write: the delete is the teardown's only await,
        # and a round that delivered during it would flush its log back over the delete.
        await self.session_manager._delete_session_from_disk((ch_id, None, None), session.config.type)

        note = await self._memorise_held(interaction, held, "Cleared")
        await settle_status(interaction, embed=text_embed(
            "The cast won't remember anything said in this channel before now, including the "
            "synopsis and whispers. The cast, session settings and long-term memories are kept, "
            "and no messages in the channel are deleted." + note, title="Conversation cleared"))

    async def _session_to_memorise(self, interaction: discord.Interaction) -> Optional[Session]:
        """This channel's session, hydrated, for `_memorise_held` once a teardown has
        emptied it: the turns since a seat's last memory are held nowhere else.

        None without a key -- `/end` and `/refresh` must work on a server with none,
        on a stuck session and with the API down; they just save nothing.
        """
        ch_id = interaction.channel_id
        if self._session_key_block(interaction.guild, interaction.user.id):
            return None
        session = self.multi_profile_channels.get(ch_id)
        if session and not session.is_hydrated:
            try:
                session = await self.session_manager._ensure_session_hydrated(ch_id, session.config.type)
            except Exception as e:
                print(f"Hydrating {ch_id} before tearing it down failed: {e}")
                return None
        # A copy: /refresh empties the live session's log. The seats are shared, so
        # their memory bookmarks still land on the session that keeps them.
        return dataclasses.replace(session) if session else None

    async def _memorise_held(self, interaction: discord.Interaction, held: Optional[Session], done: str) -> str:
        """Run after the teardown, never before: the flush is a model call per seat, and
        a session left live meanwhile took every message, command and cast change sent
        in that window -- and a cast configured then was suspended along with it.

        The line the result ends on: who got a memory, or why nobody did. `done` is what
        the status says has happened while the save runs."""
        if not held:
            if self._session_key_block(interaction.guild, interaction.user.id):
                return "\n-# No memories were saved: this server has no API key the cast can use."
            return ""
        await update_status(interaction, f"{done}. Saving the cast's memories...")
        try:
            saved, _, _ = await self.generation_service.memorise_seats(
                held, list(held.profiles), interaction.guild.id,
                interaction.user.display_name, interaction.user.id, interaction.channel)
        except Exception as e:
            print(f"Memory flush after tearing down {interaction.channel_id} failed: {e}")
            return "\n-# The cast's memories of this conversation could not be saved."
        return f"\n-# Saved a memory for {', '.join(saved)}." if saved else ""

    @app_commands.command(name="cancel", description="Stops the bot's current generation or typing in this channel (Admin Only).")
    @app_commands.checks.cooldown(2, 10.0, key=lambda i: i.user.id)
    @app_commands.guild_only()
    @is_admin_or_owner_check()
    async def cancel_slash(self, interaction: discord.Interaction):
        """Stops what this channel is generating, if it is still safe to stop it.

        Two things are cancellable and they mean different things. A round in progress
        is *aborted*: nothing has been written, so the placeholder goes and no turn is
        recorded -- there is no earlier version of a fresh reply to go back to. A
        regeneration is *undone*: it overwrote a message that already existed, so
        cancelling puts the original text back.

        Both are refused once the operation reaches its sending phase -- the point the
        placeholder starts reading "Sending...". By then the model has returned, the
        turn is being assembled, speech may be part-way through synthesis, and a
        regeneration has already replaced the message it was going to restore. That is
        the one window where stopping leaves the channel in a worse state than letting
        it finish.

        Whisper and global chat are deliberately not covered: they are their own
        interactions and get their own controls rather than being reachable from a
        channel-wide command.
        """
        if not self.has_lock: return
        session = self.multi_profile_channels.get(interaction.channel_id)

        live_regens = {
            message_id: task
            for message_id, task in (session.runtime.regen_tasks if session else {}).items()
            if task and not task.done()
        }
        busy = bool(session) and (session.runtime.is_running or session.runtime.is_regenerating
                                  or live_regens)

        if not busy:
            await interaction.response.send_message(embed=text_embed("Nothing is currently being generated in this channel."), ephemeral=True)
            return

        # Administrators only. A cancel is not private: it aborts the round everybody
        # in the channel is waiting on, and in a busy session anyone could hold it
        # permanently silent by cancelling each round as it started. The delivery guard
        # below is a separate question -- it is about the round's state, not the
        # caller's rank, and it refuses administrators too.
        # A reply that is all in and only being typed out has nothing to stop: show the rest
        # now. The round goes on, and a second `/cancel` stops whoever is still to answer.
        typing = [c["pacer"] for c in session.runtime.in_flight
                  if c.get("typing_task") and not c["typing_task"].done()
                  and c["pacer"].source.final is not None and not c["pacer"].hurried]
        if typing:
            for pacer in typing:
                pacer.hurry()
            await interaction.response.send_message(
                embed=text_embed("Showing the rest of the reply now."), ephemeral=True)
            return

        if self.session_manager.is_delivering(session):
            await interaction.response.send_message(
                embed=text_embed("That response has already been generated and is being sent — cancelling now "
                "would leave it half-delivered. Wait for it to finish."), ephemeral=True)
            return

        cancelled = []

        if session.runtime.worker_task and not session.runtime.worker_task.done():
            self.session_manager._safe_cancel_task(session.runtime.worker_task)
            session.runtime.worker_task = None
            cancelled.append("generation")
        session.runtime.is_running = False

        for task in live_regens.values():
            self.session_manager._safe_cancel_task(task)
        if live_regens:
            cancelled.append(f"{len(live_regens)} regeneration" + ("s" if len(live_regens) > 1 else ""))
        else:
            # Only safe to clear when nothing is actually running under it. Clearing it
            # unconditionally -- which this used to do -- released the gate every other
            # path waits on while a regeneration was still rewriting the log under it.
            session.runtime.is_regenerating = False

        # Drained, not just stopped. The worker batches the whole queue at the start of
        # a round, so triggers that arrived while the cancelled round was running would
        # otherwise be picked up by the next one -- people spam messages while waiting,
        # cancel, and watch the reply they cancelled arrive a message later. This is what
        # cancel_channel_operations has always done; /cancel used to stop half way.
        #
        # What was drained, and what the worker held when it was cancelled, are logged below
        # as messages nobody answers: dropping the *round* must not drop what people said. The
        # snapshot is taken before any await -- the worker's `finally` clears `in_hand`.
        drained = []
        q = session.runtime.task_queue
        if q:
            while not q.empty():
                try:
                    drained.append(q.get_nowait())
                    q.task_done()
                except (asyncio.QueueEmpty, ValueError):
                    break
        held = self.session_manager.withdraw_cancelled_triggers(session, [*session.runtime.in_hand, *drained])
        session.runtime.in_hand.clear()
        dropped = len(drained)
        self.session_manager.forget_queued_reactions(session)

        for p in session.profiles:
            if p.get('method') == 'child_bot' and p.get('bot_id'):
                await self.manager_queue.put({
                    "action": "send_to_child", "bot_id": p['bot_id'],
                    "payload": {"action": "stop_typing", "channel_id": interaction.channel_id}
                })

        summary = " and ".join(cancelled) if cancelled else "typing"
        # "are being": the regeneration tasks were cancelled, not awaited, and each one
        # restores its own message as it unwinds.
        note = " The original messages are being restored." if live_regens else ""
        if dropped:
            note += (f" {dropped} queued trigger{'s' if dropped != 1 else ''} cleared. "
                     "Any messages among them stay in the history, unanswered.")
        await interaction.response.send_message(
            embed=text_embed(f"Cancelled {summary} for this channel.{note}"), ephemeral=True)
        # After the reply: the intake can fetch a quoted message or an attachment, and Discord
        # wants an answer within three seconds.
        try:
            await self.generation_service.log_unanswered(
                session, session.config.type, interaction.channel_id, held)
        except Exception as e:
            print(f"Logging the messages left by /cancel in {interaction.channel_id} failed: {e}")

    @app_commands.command(name="shutdown", description="Gracefully shuts down this bot instance (Bot Owner Only).")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    @app_commands.dm_only()
    @is_owner_in_dm_check()
    async def shutdown_slash(self, interaction: discord.Interaction):
        if interaction.user.id != int(defaultConfig.DISCORD_OWNER_ID):
            await interaction.response.send_message(embed=text_embed("This command is restricted to the Bot Owner."), ephemeral=True)
            return

        view = ShutdownConfirmView(self)
        await interaction.response.send_message(
            view=view.framed(text_embed("Are you sure you want to shut down this bot instance?")), ephemeral=True)

    @app_commands.command(name="end", description="Ends the session in this channel and deletes its conversation (Admin Only).")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    @app_commands.guild_only()
    @is_admin_or_owner_check()
    async def suspend_slash(self, interaction: discord.Interaction):
        if not self.has_lock: return
        await self._confirm_teardown(
            interaction, self._suspend_now, "Ending...", "End Session", text_embed(
                "The conversation, its synopsis, the cast and every session setting in this channel "
                "are deleted, and characters stop replying here. Long-term memories are kept.\n\n"
                "**End and Keep Setup** also saves the cast and settings, without the conversation, "
                "for this server to start a session from later. It replaces any setup saved before.\n\n"
                "This cannot be undone.", title="End this channel's session?"),
            also=("End and Keep Setup", lambda i: self._suspend_now(i, keep_setup=True)))

    async def _suspend_now(self, interaction: discord.Interaction, keep_setup: bool = False):
        """The body of /end, under `send_status`: it answers by settling the status."""
        ch_id = interaction.channel_id

        held = await self._session_to_memorise(interaction)
        # Before the teardown, with no await between: it pops the session.
        session = self.multi_profile_channels.get(ch_id)
        if keep_setup and session:
            self.session_manager.keep_setup(interaction.guild_id, session)
        if not await self.session_manager.suspend_channel_session(ch_id):
            await settle_status(interaction, "There is no session in this channel.")
            return

        self.session_manager._save_multi_profile_sessions()
        note = await self._memorise_held(interaction, held, "Ended")
        kept = (f"\n\nThe cast and settings are saved for this server: open {self.command_mention('session')} "
                "and choose **Use Saved Setup**." if keep_setup and session else "")
        await settle_status(interaction, embed=text_embed(
            f"The conversation, synopsis, cast and session settings in {interaction.channel.mention} "
            f"are deleted. Characters won't reply here until a session is set up again with "
            f"{self.command_mention('swap')} or {self.command_mention('session')}. "
            "Long-term memories are kept." + kept + note, title="Session ended"))

    @app_commands.command(name="purge", description="Deletes a session's latest turns from channel and memory (Admin Only), or my latest DMs.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=False)
    # Anyone in their own DM with the bot: only the bot's messages go, and only theirs to see.
    @app_commands.check(lambda i: i.guild_id is None or i.permissions.administrator)
    @app_commands.describe(amount="Turns to delete, newest first (1-100). Messages, with whole_channel or in a DM.",
                           whole_channel="Count every message in the channel, not only the session's turns.",
                           profile="Optional: only this cast member's turns. Turns folded into the synopsis are kept.",
                           user="Optional: only this person's. With whole_channel, from before the session too.")
    @app_commands.autocomplete(profile=EventListeners.master_autocomplete)
    async def purge_slash(self, interaction: discord.Interaction, amount: app_commands.Range[int, 1, 100],
                          whole_channel: bool = False, profile: Optional[str] = None,
                          user: Optional[discord.User] = None):
        """Counts turns, as the channel shows them; `whole_channel` counts raw messages.

        A turn is one line of the conversation however many messages carried it -- the
        reply, its overflow, citations, warnings, files. Only turns the channel can see
        count: whispers, private responses and synopses are skipped and left in place.
        `whole_channel` reaches what no turn owns -- other bots, chat from before the
        session -- and a turn its window clips goes whole.

        `profile` or `user` counts only that speaker's turns, and never a folded one: a
        quiet speaker's last few can sit deep in the log, and deleting a folded turn drops
        the synopsis that covered it -- everyone's history, not just theirs.
        """
        if not self.has_lock: return
        await interaction.response.defer(ephemeral=True)

        refusal = None
        if isinstance(interaction.channel, discord.DMChannel):
            if not (profile or user):
                await self._purge_dm(interaction, amount)
                return
            refusal = "In a DM only my own messages go. Leave `profile` and `user` empty."
        elif profile and user:
            refusal = "Choose a `profile` or a `user`, not both."
        elif profile and whole_channel:
            # A webhook character's messages have no author to tell them apart by.
            refusal = "`whole_channel` counts raw messages, which a character's cannot be picked out of. Leave one empty."
        if refusal:
            await interaction.followup.send(embed=text_embed(refusal), ephemeral=True)
            return
        if not isinstance(interaction.channel, (discord.TextChannel, discord.Thread)):
            await interaction.followup.send(embed=text_embed("Purge is not supported in this channel type."), ephemeral=True)
            return
        app_perms = interaction.app_permissions
        if not app_perms or not app_perms.manage_messages:
            await interaction.followup.send(embed=text_embed("I lack 'Manage Messages' permission."), ephemeral=True)
            return

        session = self.multi_profile_channels.get(interaction.channel_id)
        if session and not session.is_hydrated:
            session = await self.session_manager._ensure_session_hydrated(
                interaction.channel_id, session.config.type)
        if not session and not whole_channel:
            await interaction.followup.send(
                embed=text_embed("There is no session in this channel. Set `whole_channel` to delete its messages anyway."),
                ephemeral=True)
            return
        # Whose turns count, by the id each turn was logged under: a character's PID, a person's user id.
        theirs = None
        if profile:
            seat = self._cast_seat(session, profile)
            if not seat:
                await interaction.followup.send(
                    embed=text_embed("That character is not in this session's cast."), ephemeral=True)
                return
            pid = self.profile_manager._get_pid_from_name_any(seat["owner_id"], seat["profile_name"])
            theirs = lambda t: not t.get("is_user") and t.get("speaker_pid") == pid
        elif user:
            theirs = lambda t: bool(t.get("is_user")) and t.get("speaker_pid") == str(user.id)
        # Two rewrites of one log must not overlap, and whichever finished first would
        # release the flag out from under the other.
        if session and session.runtime.is_purging:
            await interaction.followup.send(
                embed=text_embed("A purge is already running in this channel. Try again in a moment."), ephemeral=True)
            return

        if session:
            session.runtime.is_purging = True
        try:
            # Everything but is_purging, which this has just claimed for itself.
            if session and not await self.session_manager._wait_for_session_flags(
                    session, tuple(f for f in SESSION_BUSY_FLAGS if f != 'is_purging'),
                    PURGE_BUSY_WAIT_TIMEOUT_SECONDS):
                await interaction.followup.send(
                    embed=text_embed(f"The session is still generating after {int(PURGE_BUSY_WAIT_TIMEOUT_SECONDS)}s. "
                    "Nothing was deleted \u2014 try again in a moment."), ephemeral=True)
                return

            if not whole_channel:
                doomed = [turn for turn in session.unified_log if is_visible_turn(turn) and (
                    theirs is None or (theirs(turn) and not turn.get("compacted")))][-amount:]
                if not doomed:
                    await interaction.followup.send(embed=text_embed(
                        "There are no turns to delete in this channel." if theirs is None else
                        "There are no turns of theirs to delete here. Turns folded into the synopsis are kept."),
                        ephemeral=True)
                    return
                report = await self.generation_service.delete_turns(interaction.channel, session, doomed)
                summary = f"Deleted {report['turns']} turn(s) and {report['messages']} message(s)."
            else:
                # The window may take a game's table message, and the game cache is
                # independent of the session, so the game is torn down here.
                self.game_service.teardown_channel(interaction.channel_id)

                # `limit` is how many messages purge reads, not how many it deletes. With a
                # `user`, `amount` counts their messages, so it reads further and stops taking
                # once it has them.
                left = amount

                def track(m):
                    nonlocal left
                    if user:
                        if m.author.id != user.id or not left:
                            return False
                        left -= 1
                    self.purged_message_ids[m.id] = True
                    return True

                # ponytail: a `user` is looked for in the newest 1,000 messages, as in a DM;
                # someone quieter than that keeps what lies deeper.
                purged = await interaction.channel.purge(
                    limit=1000 if user else amount, check=track, before=interaction.created_at,
                    reason=f"Purge by {interaction.user}")
                report = {"turns": 0, "messages": 0, "synopses": 0}
                if session:
                    # A window rarely ends on a turn boundary. A turn it clipped goes
                    # whole, so nothing is left that no turn points at. See TurnDeletionMixin.
                    gone = {m.id for m in purged}
                    clipped = [turn for turn in session.unified_log
                               if any(mid in gone for mid in turn.get("message_ids", []))]
                    report = await self.generation_service.delete_turns(
                        interaction.channel, session, clipped, already_gone=gone)
                summary = f"Deleted {len(purged)} message(s) and cleaned {report['turns']} turn(s) from memory."
                if report["messages"]:
                    summary += f" {report['messages']} more message(s) belonging to those turns went with them."
            if report["synopses"]:
                summary += f" Dropped {report['synopses']} session synopsis(es) that still summarised them."
            await interaction.followup.send(embed=text_embed(summary), ephemeral=True)
        except Exception as e:
            await interaction.followup.send(embed=text_embed(f"An error occurred during purge: {suppress_link_previews(str(e))}"), ephemeral=True)
            traceback.print_exc()
        finally:
            if session:
                session.runtime.is_purging = False

    async def _purge_dm(self, interaction: discord.Interaction, amount: int):
        """The bot's own latest `amount` messages in this DM, newest first. A DM has no bulk
        delete, so one at a time; discord.py waits out the rate limit."""
        deleted = 0
        # ponytail: looks through the newest 1,000 messages; a DM that buries the bot's
        # deeper than that keeps them.
        async for message in interaction.channel.history(limit=1000, before=interaction.created_at):
            if deleted >= amount:
                break
            if message.author.id != self.bot.user.id:
                continue
            try:
                await message.delete()
                deleted += 1
            except discord.HTTPException:
                pass   # Gone already, or a system message nobody can delete.
        await interaction.followup.send(embed=text_embed(f"Deleted {deleted} of my messages from this DM."), ephemeral=True)

    @app_commands.command(name="memorise", description="Forces long-term memory summarisation for this session's cast, right now (Admin Only).")
    @cooldown_unless_refused(2, 60.0, _no_session_key)
    @app_commands.guild_only()
    @is_admin_or_owner_check()
    @app_commands.describe(profile="Optional: summarise only this participant. Leave blank for the whole cast.")
    @app_commands.autocomplete(profile=EventListeners.master_autocomplete)
    async def memorise_slash(self, interaction: discord.Interaction, profile: Optional[str] = None):
        if not self.has_lock: return
        await send_status(interaction, "Writing long-term memories...")

        session = self.multi_profile_channels.get(interaction.channel_id)
        if not session:
            await settle_status(interaction, "No active session found in this channel.")
            return

        block = self._session_key_block(interaction.guild, interaction.user.id)
        if block:
            await settle_status(interaction, block)
            return

        target_participant = None
        if profile:
            target_participant = self._cast_seat(session, profile)
            if not target_participant:
                await settle_status(interaction, "That character is not in this session's cast.")
                return

        session_type = session.config.type
        if not session.is_hydrated:
            session = await self.session_manager._ensure_session_hydrated(interaction.channel_id, session_type)
            if not session:
                await settle_status(interaction, "Could not hydrate the session.")
                return

        self.session_manager._mark_session_accessed(interaction.channel_id)

        if not await self.session_manager._wait_for_session_flags(session, SESSION_BUSY_FLAGS, PURGE_BUSY_WAIT_TIMEOUT_SECONDS):
            await settle_status(interaction,
                f"The session is still busy after {int(PURGE_BUSY_WAIT_TIMEOUT_SECONDS)}s. Try again in a moment.")
            return
        session.runtime.is_memorising = True

        try:
            guild_id = interaction.guild.id
            targets = [target_participant] if target_participant else list(session.profiles)

            summarised, skipped, failed = await self.generation_service.memorise_seats(
                session, targets, guild_id, interaction.user.display_name, interaction.user.id,
                interaction.channel, source="memorise",
                progress=lambda text: update_status(interaction, text))

            lines = []
            if summarised:
                lines.append(f"**Summarised:** {', '.join(summarised)}")
            if skipped:
                lines.append(f"**Skipped:** {', '.join(skipped)}")
            if failed:
                lines.append(f"**No new memory:** {', '.join(failed)}")
            if not lines:
                lines.append("Nothing to summarise.")

            await settle_status(interaction, "\n".join(lines))
        finally:
            if session:
                session.runtime.is_memorising = False

    @app_commands.command(name="compact", description="Folds this session's conversation into its synopsis, or unfolds it again (Admin Only).")
    @cooldown_unless_refused(2, 60.0, _no_session_key)
    @app_commands.guild_only()
    @is_admin_or_owner_check()
    @app_commands.describe(keep=f"Newest turns left as they are (0-{COMPACT_KEEP_MAX}). Default {COMPACT_KEEP_DEFAULT}.",
                           undo="Unfold every folded turn and remove the synopsis instead.")
    async def compact_slash(self, interaction: discord.Interaction,
                            keep: app_commands.Range[int, 0, COMPACT_KEEP_MAX] = COMPACT_KEEP_DEFAULT,
                            undo: bool = False):
        """The same operation as the session editor's Compact Now and Uncompact buttons."""
        if not self.has_lock: return
        await send_status(interaction, "Unfolding the synopsis..." if undo else "Folding the conversation into its synopsis...")
        # Unfolding is no model call, so it needs no key.
        block = None if undo else self._session_key_block(interaction.guild, interaction.user.id)
        if block:
            await settle_status(interaction, block)
            return
        self.session_manager._mark_session_accessed(interaction.channel_id)
        try:
            message = await self.generation_service.manual_compaction(
                interaction.channel_id, undo=undo, keep=keep,
                progress=lambda text: update_status(interaction, text))
        except Exception as e:
            # Settled whatever happened: left alone, the status reads "Folding..." for good.
            print(f"/compact failed in channel {interaction.channel_id}: {type(e).__name__}: {e}")
            message = "❌ Compaction failed partway. Anything already folded is kept."
        await settle_status(interaction, message)

    @app_commands.command(name="train", description="Arms this channel to capture a training example from reactions (1️⃣ input, 2️⃣ output).")
    @app_commands.checks.cooldown(5, 60.0, key=lambda i: i.user.id)
    @app_commands.guild_only()
    @app_commands.describe(profile="Your own profile to train (borrowed and system profiles are not eligible).")
    @app_commands.autocomplete(profile=EventListeners.master_autocomplete)
    async def train_slash(self, interaction: discord.Interaction, profile: str):
        if not self.has_lock: return
        # Re-entered by a "Did you mean?" pick, whose interaction is already deferred.
        if not interaction.response.is_done():
            await interaction.response.defer(ephemeral=True)

        candidates = gather_owned_candidates(self, interaction.user.id, only=lambda name, kind: kind == "personal")
        candidate_names = {c.value for c in candidates}

        if profile not in candidate_names:
            corrected = autocorrect_profile(profile, candidates)
            if corrected is not None:
                profile = corrected
            else:
                async def on_pick(pick_interaction: discord.Interaction, picked: str):
                    await self.train_slash.callback(self, pick_interaction, profile=picked)

                await suggest_profile(self, interaction, profile, candidates, on_pick)
                return

        # Keyed by (channel, armer) rather than by channel. One entry per channel meant
        # the second person to run /train in a busy channel silently evicted the first,
        # who then reacted into nothing -- the reaction handler still rejected them,
        # because it checked the entry's armer, so the capture just stopped working with
        # no message. The key now carries that identity, so the check is the lookup.
        self.armed_training_channels[(interaction.channel_id, interaction.user.id)] = {
            "owner_id": interaction.user.id,
            "profile_name": profile,
            "guild_id": interaction.guild.id,
            "last_activity": time.time(),
            "slot1": None,
            "slot2": None,
            "interaction": interaction,
        }
        await interaction.followup.send(
            embed=text_embed(f"Armed to train **{profile}**. React {TRAIN_INPUT_EMOJI} on the input message and {TRAIN_OUTPUT_EMOJI} on "
            "the output message (any two messages, from anyone, in any order). Stays armed for more pairs -- only your "
            "reactions count, and arming expires after 15 minutes of inactivity. Your arming is your own: someone else "
            "running `/train` in this channel does not disturb it."),
            ephemeral=True)

    @app_commands.checks.cooldown(2, 10.0, key=lambda i: i.user.id)
    async def _log_for_channel(self, channel_id: int):
        """The channel's session log: the live one when hydrated, else the one on disk."""
        session = self.multi_profile_channels.get(channel_id)
        if session and session.is_hydrated:
            return session.unified_log
        for s_type in ["multi", "freewill"]:
            disk_log = await self.session_manager._load_session_from_disk((channel_id, None, None), s_type)
            if disk_log:
                return disk_log
        return None

    async def _ticket_trace(self, user_id: int, link: str):
        """(what a ticket keeps of a message link, a note for its writer or None).

        The link always; the trace of the reply it points at too, while the session still
        has one, for the bot owner to open from the ticket as the trace menu would. Its
        recalled memories only when the reply is the writer's own profile's: they are that
        profile owner's, and a ticket is exported as its writer's data."""
        match = MESSAGE_LINK.search(link)
        if not match:
            return None, "That is not a link to a Discord message, so nothing was attached."
        trace = {"url": match.group(0)}
        channel_id, message_id = int(match.group(2)), int(match.group(3))
        log = await self._log_for_channel(channel_id)
        index = next((i for i, t in enumerate(log if isinstance(log, list) else [])
                      if message_id in t.get("message_ids", [])), None)
        turn = log[index] if index is not None else None
        if not turn or turn.get("is_user") is not False or not turn.get("meta"):
            return trace, "That message has no generation trace to attach, so only its link was kept."
        turn = {**turn, "meta": dict(turn["meta"])}
        if str(turn.get("owner_id")) != str(user_id):
            turn["meta"].pop("ltms_recalled", None)
        trace["turn"] = turn
        prompt_id = last_user_message_id(log, index)
        if prompt_id:
            trace["prompt_url"] = f"https://discord.com/channels/{match.group(1)}/{channel_id}/{prompt_id}"
        return trace, None

    async def view_generation_trace(self, interaction: discord.Interaction, message: discord.Message):
        if not self.has_lock or self._refused_by_blacklist(interaction): return
        await interaction.response.defer(ephemeral=True)
        # The bot owner also reads the message's signature, which outlives the session.
        signature = (await trace_signature(self, message)
                     if interaction.user.id == int(defaultConfig.DISCORD_OWNER_ID) else None)

        async def refuse(text: str):
            await interaction.followup.send(
                embed=text_embed(f"{signature}\n\n-# {text}" if signature else text), ephemeral=True)

        unified_log = await self._log_for_channel(message.channel.id)
        if not isinstance(unified_log, list) or not unified_log:
            await refuse("Could not find session data for this channel.")
            return

        idx = next((i for i, t in enumerate(unified_log) if message.id in t.get("message_ids", [])), None)
        target_turn = unified_log[idx] if idx is not None else None

        if not target_turn or target_turn.get("is_user") is not False:
            await refuse("This command can only be used on generated bot messages.")
            return

        if not target_turn.get("meta"):
            await refuse("No generation trace data is available for this older message.")
            return

        prompt_id = last_user_message_id(unified_log, idx)
        prompt_url = message.channel.get_partial_message(prompt_id).jump_url if prompt_id else None
        view = GenerationTraceView(self, interaction, target_turn, prompt_url, signature)
        await interaction.followup.send(view=view.framed(view.build_embed()), ephemeral=True)

    # Not `cooldown_unless_refused`: a context menu has no `binding` for it to hand the
    # refusal. A refused branch spends a use, as it does in the menus beside it.
    @app_commands.checks.cooldown(3, 60.0, key=lambda i: i.user.id)
    async def branch_from_here(self, interaction: discord.Interaction, message: discord.Message):
        """A public thread that carries this channel's session up to `message` and goes on
        from there, leaving the original as it is (`SessionManager.branch_of`). What forks
        is the conversation: the characters in it keep one memory, mood and bond each."""
        if not self.has_lock or self._refused_by_blacklist(interaction): return
        await interaction.response.defer(ephemeral=True)

        channel = message.channel
        parent = channel.parent if isinstance(channel, discord.Thread) else channel
        if not isinstance(parent, discord.TextChannel):
            await interaction.followup.send(embed=text_embed("A branch opens as a thread, and only a text channel holds those."), ephemeral=True)
            return
        # The user's own, or the bot opens threads for people Discord wouldn't let.
        if not interaction.permissions.create_public_threads:
            await interaction.followup.send(embed=text_embed("Branching opens a thread, and you can't create threads here."), ephemeral=True)
            return

        session = self.multi_profile_channels.get(channel.id)
        if session and not session.is_hydrated:
            session = await self.session_manager._ensure_session_hydrated(channel.id, session.config.type)
        log = session.unified_log if session else []
        through = next((i for i, t in enumerate(log) if message.id in (t.get("message_ids") or ())), None)
        if through is None:
            await interaction.followup.send(embed=text_embed("Only a message in this channel's session can be branched from."), ephemeral=True)
            return
        blueprint, branch = self.session_manager.branch_of(session, through)

        name = " ".join(unsign(message.clean_content).split())[:80]
        name = f"Branch: {name}" if name else "Branch"
        try:
            thread = None
            if channel is parent:
                try:
                    thread = await message.create_thread(name=name)
                except discord.HTTPException as e:
                    if e.code != 160004:  # the message already has a thread of its own
                        raise
            if thread is None:
                # Without `type`, discord.py opens a private thread.
                thread = await parent.create_thread(name=name, type=discord.ChannelType.public_thread)
        except discord.Forbidden:
            await interaction.followup.send(embed=text_embed("I need Create Public Threads in this channel to branch."), ephemeral=True)
            return
        except discord.HTTPException as e:
            await interaction.followup.send(embed=text_embed(f"Discord wouldn't open the thread: {suppress_link_previews(str(e))}"), ephemeral=True)
            return

        with self._branch_opening(thread.id):
            # The cache learns of a thread from the gateway, not from the request that made it.
            if self.bot.get_channel(thread.id) is None:
                try:
                    await self.bot.wait_for("thread_create", check=lambda t: t.id == thread.id, timeout=10)
                except asyncio.TimeoutError:
                    await interaction.followup.send(
                        embed=text_embed(f"Discord never confirmed {thread.mention}, so the session didn't start there. Try again."),
                        ephemeral=True)
                    return
            await self._open_branch(thread, blueprint, branch, message.jump_url, interaction.user.id)
        await interaction.followup.send(embed=text_embed(f"Branched into {thread.mention}."), ephemeral=True)

    @contextlib.contextmanager
    def _branch_opening(self, thread_id: int):
        """Holds messages in `thread_id` (`on_message`) until its branch is open, or turns
        out not to be one. The thread exists before its session does, and Discord's own
        Create Thread posts the first message straight after it."""
        opening = self.branches_opening[thread_id] = asyncio.Event()
        try:
            yield
        finally:
            del self.branches_opening[thread_id]
            opening.set()

    async def _open_branch(self, thread, blueprint: Dict[str, Any], log: List[Dict], jump_url: str,
                           user_id: int) -> None:
        """Opens `branch_of`'s session in `thread`, and says there where it came from. The
        menu's way in and Discord's own Create Thread (`on_thread_create`) both end here."""
        await self.session_manager.open_branch(thread.id, blueprint, log)
        try:
            await thread.send(f"-# Branched from {jump_url} by <@{user_id}>. It goes on from that "
                              "message; the original is unchanged.",
                              allowed_mentions=discord.AllowedMentions.none())
        except discord.HTTPException:
            pass  # A note, not the branch: the session is already open.

    @app_commands.checks.cooldown(2, 10.0, key=lambda i: i.user.id)
    async def edit_profile_message(self, interaction: discord.Interaction, message: discord.Message):
        """Rewrite one message of any profile's reply, in the channel and the session log. Server admins only."""
        if not self.has_lock or self._refused_by_blacklist(interaction): return
        # Asked here: a context menu is not bound to the cog, so a check decorator's
        # refusal would reach the tree's error handler, not this user.
        if not (isinstance(interaction.user, discord.Member) and interaction.user.guild_permissions.administrator):
            await interaction.response.send_message(embed=text_embed("Editing profile messages is for server admins."), ephemeral=True)
            return
        session = self.multi_profile_channels.get(message.channel.id)
        if session and not session.is_hydrated:
            session = await self.session_manager._ensure_session_hydrated(message.channel.id, session.config.type)
        target, refusal = self.generation_service._profile_edit_target(session, message)
        if target is None:
            await interaction.response.send_message(embed=text_embed(refusal), ephemeral=True)
            return

        async def on_submit(modal_interaction: discord.Interaction, new_text: str):
            await modal_interaction.response.defer(ephemeral=True)
            await self.generation_service._execute_profile_edit(
                modal_interaction, message.channel, message.id, new_text)

        modal = ActionTextInputModal(
            title=f"Edit {target['turn'].get('profile_name', 'profile')}'s message"[:45],
            label="Message", placeholder="What the character says instead...",
            on_submit_callback=on_submit, default=target["text"])
        modal.input.max_length = PROFILE_MESSAGE_MAX_LENGTH
        await interaction.response.send_modal(modal)

    @app_commands.checks.cooldown(5, 10.0, key=lambda i: i.user.id)
    async def delete_profile_message(self, interaction: discord.Interaction, message: discord.Message):
        """Delete a profile's reply, every message of it, from the channel and the session log.
        Server admins only. In a DM with the bot, anyone may delete one of the bot's messages:
        `/purge` there takes only the newest, and a kept portrait (`_keep_portrait`) is among them."""
        if not self.has_lock or self._refused_by_blacklist(interaction): return
        if interaction.guild_id is None:
            if message.author.id != self.bot.user.id:
                await interaction.response.send_message(embed=text_embed("Only my own messages can be deleted here."), ephemeral=True)
                return
            try:
                await message.delete()
            except discord.NotFound:
                pass
            await interaction.response.send_message(embed=text_embed("Message deleted."), ephemeral=True)
            return
        # Asked here, as Edit Profile Message does: a context menu is not bound to the cog.
        if not (isinstance(interaction.user, discord.Member) and interaction.user.guild_permissions.administrator):
            await interaction.response.send_message(embed=text_embed("Deleting profile messages is for server admins."), ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)
        session = self.multi_profile_channels.get(message.channel.id)
        if session and not session.is_hydrated:
            session = await self.session_manager._ensure_session_hydrated(message.channel.id, session.config.type)
        turn = next((t for t in (session.unified_log if session else ())
                     if message.id in (t.get("message_ids") or ())), None)
        if not turn or turn.get("is_user") is not False:
            await interaction.followup.send(embed=text_embed("Only a profile's reply in this channel's session can be deleted."), ephemeral=True)
            return
        # One message is enough: the delete listener takes the rest of the turn, from the
        # channel and the log, once any round still writing it is done (TurnDeletionMixin).
        if not await self.generation_service._delete_own_message(message.channel, message.id):
            await interaction.followup.send(embed=text_embed("Could not delete that message."), ephemeral=True)
            return
        await interaction.followup.send(embed=text_embed("Deleted, with the rest of that reply."), ephemeral=True)

    @app_commands.command(name="chat",
                          description="Talk with one profile. The conversation follows you between servers.")
    @cooldown_unless_refused(5, 60.0, _global_chat_refused)
    @app_commands.autocomplete(profile_name=EventListeners.master_autocomplete)
    @app_commands.describe(
        profile_name="The profile to talk with. Leave blank to browse your Global Chat histories.",
        clear="True to delete your Global Chat history with this profile. Asks first.",
        clear_all="True to delete your Global Chat history with every profile. Asks first."
    )
    async def global_chat_slash(self, interaction: discord.Interaction, profile_name: Optional[str] = None, clear: Optional[bool] = False, clear_all: Optional[bool] = False):
        user_id = interaction.user.id
        profile_name_lower = profile_name.lower().strip() if profile_name else None

        if clear_all or (clear and profile_name_lower):
            await self._confirm_global_chat_delete(interaction, None if clear_all else profile_name_lower)
            return

        if not profile_name_lower:
            await interaction.response.defer(ephemeral=True)
            view = GlobalChatHistoryView(self, interaction, user_id)
            await view.initialize()
            if not view.available_profiles:
                await interaction.followup.send(embed=text_embed("You have no active global chat histories."), ephemeral=True)
            else:
                await interaction.followup.send(view=view.framed(view.get_embed()), ephemeral=True)
            return

        index = self.profile_manager._get_user_index(user_id)
        is_personal = profile_name_lower in index.get("personal", [])
        is_borrowed = profile_name_lower in index.get("borrowed", [])
        if not is_personal and not is_borrowed:
            # Only profiles that may actually be used here are suggested -- proposing
            # one that would just hit the next rejection wastes the recovery. This is a
            # typo-recovery path, not a per-message one, so the per-candidate rating
            # lookup is affordable.
            candidates = gather_owned_candidates(
                self, user_id, include_system=False,
                only=lambda name, kind: self.content_rating.content_capability(
                    user_id, name, "global_chat")[0],
            )

            async def on_pick(pick_interaction: discord.Interaction, picked: str):
                await self.global_chat_slash.callback(
                    self, pick_interaction, profile_name=picked,
                    clear=clear, clear_all=clear_all)

            await suggest_profile(
                self, interaction, profile_name_lower, candidates, on_pick,
                # /chat answers publicly, so its continuation has to own the
                # first response and choose ephemeral=False for itself.
                defer_on_pick=False,
            )
            return

        # Rating, not publication. Requiring a profile to be listed in the Public
        # Library to talk to it privately was a proxy for "somebody has vetted this",
        # and a poor one -- it forced users to publish a profile they only wanted for
        # themselves. The rating is the vetting, so it is what gets checked -- settled
        # first, so an edit no prompt caught is not opened on the verdict before it. Not
        # waited on: this answers inside Discord's three seconds, so a profile whose re-check
        # has not landed is refused until it does.
        allowed, deny_reason = await self.content_rating.settled_capability(
            user_id, profile_name_lower, "global_chat")
        if not allowed:
            await interaction.response.send_message(
                embed=text_embed(f"**'{profile_name_lower}' cannot be used in Global Chat.**\n{deny_reason}\n\n"
                f"Open `/profile manage profile_name:{profile_name_lower}` and choose "
                f"**Content Safety** to rate it."),
                ephemeral=True)
            return

        _gemini, _openrouter, block = self.generation_service.global_chat_keys(
            user_id, interaction.guild_id,
            self.profile_manager._get_profile_config(user_id, profile_name_lower, is_borrowed) or {})
        if block:
            await interaction.response.send_message(embed=text_embed(block), ephemeral=True)
            return

        await interaction.response.defer(ephemeral=True)

        # Posted by the bot, not as this command's reply: an interaction's token lasts
        # fifteen minutes, and the card is redrawn for as long as anyone uses it.
        card = GlobalChatCard(self, user_id, self.profile_manager._get_pid_from_name(user_id, profile_name_lower))
        if not await card.post(interaction.channel):
            await interaction.followup.send(embed=text_embed(GLOBAL_CHAT_CANNOT_POST), ephemeral=True)
            return
        try:
            await interaction.delete_original_response()
        except discord.HTTPException:
            pass

    async def _confirm_global_chat_delete(self, interaction: discord.Interaction, profile_name: Optional[str]):
        """`clear` (one profile's history) and `clear_all` (every one) behind a confirmation:
        both delete for good. Through `_delete_session_from_disk`, which also drops a queued
        flush that would write the file back, and per profile the user holds, so no
        directory is walked on the event loop."""
        user_id = interaction.user.id
        if profile_name:
            names = [profile_name]
            warning = text_embed(f"Your conversation with **{profile_name}** is deleted for good. "
                                 f"The profile itself is kept.", title="Delete this Global Chat history?")
        else:
            index = self.profile_manager._get_user_index(user_id)
            names = [*index.get("personal", {}), *index.get("borrowed", {})]
            warning = text_embed("Your conversation with each of your profiles is deleted for good. "
                                 "The profiles themselves are kept.", title="Delete every Global Chat history?")

        async def confirm(i: discord.Interaction):
            await i.response.defer()
            for name in names:
                key = ('global', user_id, name)
                self.global_chat_sessions.pop(key, None)
                self.session_last_accessed.pop(key, None)
                await self.session_manager._delete_session_from_disk(key, 'global_chat')
            await i.edit_original_response(view=panel(closed_embed(
                "Deleted", f"Your Global Chat history with **{profile_name}** is gone." if profile_name
                else "Every Global Chat history of yours is gone.")))

        await interaction.response.send_message(
            view=build_confirm_view("Delete", confirm, interaction).framed(warning), ephemeral=True)

    @app_commands.command(name="viewavatar", description="Displays the avatar of a specified user.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    @app_commands.describe(user="The user whose avatar you want to view.")
    async def viewavatar_slash(self, interaction: discord.Interaction, user: discord.User):
        await interaction.response.defer(ephemeral=True)
        
        embed = discord.Embed(title=f"Avatar for {user.display_name}")
        if user.display_avatar:
            embed.set_image(url=user.display_avatar.url)
            embed.description = f"[Link to Avatar]({user.display_avatar.url})"
        else:
            embed.description = "This user does not have a displayable avatar."
            
        await interaction.followup.send(embed=embed, ephemeral=True)

    @app_commands.command(name="start", description="Guided setup: keys, characters, sessions, and how to talk to them.")
    @app_commands.checks.cooldown(5, 60.0, key=lambda i: i.user.id)
    async def start_slash(self, interaction: discord.Interaction):
        # Deliberately not named /setup: a new user typing "/s" is already choosing
        # between settings, session, speak and suspend, and this is the one command
        # they have been told to run.
        await interaction.response.defer(ephemeral=True)
        await self.open_start(interaction)

    async def open_start(self, interaction: discord.Interaction):
        """The wizard, in an answer already deferred: `/start`'s, or the greeting's button's."""
        from .gui.gui_start import StartWizardView, gather_state
        self.setup_counts.add("opened")
        state = await gather_state(self, interaction)
        view = StartWizardView(self, interaction, state)
        await view.update_display()
        view.watch()

    @app_commands.command(name="news", description="What changed in each release of MimicAI.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def news_slash(self, interaction: discord.Interaction):
        from .utils.news import releases
        notes = releases()
        if not notes:
            await interaction.response.send_message(embed=text_embed("No release notes shipped with this instance."), ephemeral=True)
            return
        view = DropdownContentView(notes, "MimicAI News", links=TOPGG_LINKS,
                                   footer="Enjoying MimicAI? A vote or a review helps others find it.")
        await interaction.response.send_message(view=view.render(), ephemeral=True)

    @app_commands.command(name="thanks", description="Support MimicAI: Ko-fi, vote or review on Top.gg.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def thanks_slash(self, interaction: discord.Interaction):
        # A thank-you and nothing more: a tip or a vote unlocks no feature or limit, and
        # nothing offers this unasked -- it is only pointed at where someone is already looking.
        await interaction.response.defer(ephemeral=True)  # the vote lookup is a network call
        vote = await self._vote_status(interaction.user.id)
        embed = discord.Embed(
            title="Support MimicAI",
            description=(
                "Every feature of MimicAI is free, for everyone, on every instance. If it has given "
                "you something, these help the project keep going:\n\n"
                "**Ko-fi** — a one-off tip.\n"
                "**Vote on Top.gg** — helps new people find MimicAI.\n"
                "**Review** — tell others what you make with it.\n\n"
                + (f"{vote}\n" if vote else "")
                + "-# Nothing here unlocks a feature or a limit. Thank you for being here."),
            color=discord.Color.blurple())
        view = PanelView(timeout=None)
        view.add_item(ui.Button(label="Ko-fi", url=KOFI_URL))
        add_topgg_links(view)
        await interaction.followup.send(view=view.framed(embed), ephemeral=True)

    async def _vote_status(self, user_id: int) -> Optional[str]:
        """Where this user's Top.gg vote stands, as a line for `/thanks`, or None.

        Asked only when they open `/thanks` -- never to remind anyone -- and only on the
        official instance, whose listing the links name and whose project token is
        `TOPGG_TOKEN`. An active vote is held in memory until it lapses, so asking again
        sends nothing; "none active" is not held, so a vote cast a minute ago shows at once.
        Anything but a clean answer shows no line. Privacy Policy 4.
        """
        if not defaultConfig.TOPGG_TOKEN or not self.bot.user or self.bot.user.id != OFFICIAL_BOT_ID:
            return None
        now = time.time()
        expires = self.vote_expiry.get(user_id)
        if not expires or expires <= now:
            try:
                response = await get_shared_client().get(
                    TOPGG_VOTE_API.format(user_id=user_id), params={"source": "discord"},
                    headers={"Authorization": f"Bearer {defaultConfig.TOPGG_TOKEN}"}, timeout=3.0)
            except httpx.HTTPError:
                return None
            if response.status_code == 404:
                return "-# Your vote is open: one click on **Vote on Top.gg**."
            if response.status_code != 200:
                return None
            try:
                expires = datetime.datetime.fromisoformat(response.json()["expires_at"]).timestamp()
            except (ValueError, KeyError, TypeError):
                return None
            self.vote_expiry[user_id] = expires
        if expires <= now:
            return "-# Your vote is open: one click on **Vote on Top.gg**."
        return f"-# You've voted. Thank you! You can vote again <t:{int(expires)}:R>."

    async def _post_topgg_count(self) -> bool:
        """Tells the Top.gg listing how many servers the bot is in. Official instance only.

        Just the count, no names. A refusal or a timeout is printed and left: the next run
        sends a fresh count, so nothing is retried.
        """
        if not defaultConfig.TOPGG_TOKEN or not self.bot.user or self.bot.user.id != OFFICIAL_BOT_ID:
            return False
        try:
            response = await get_shared_client().patch(
                TOPGG_METRICS_API, json={"server_count": len(self.bot.guilds)},
                headers={"Authorization": f"Bearer {defaultConfig.TOPGG_TOKEN}"}, timeout=10.0)
        except httpx.HTTPError as e:
            print(f"Top.gg server count not sent: {type(e).__name__}")
            return False
        if response.status_code != 204:
            print(f"Top.gg server count refused: HTTP {response.status_code}")
        return response.status_code == 204

    @tasks.loop(minutes=TOPGG_POST_MINUTES)
    async def topgg_count_task(self):
        if self.has_lock:
            await self._post_topgg_count()

    @app_commands.command(name="help", description="The manual, MimicGuide, and support tickets to the people who run this bot.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def help_slash(self, interaction: discord.Interaction):
        # The ticket index is read once per process, off the loop, before anything counts it.
        await asyncio.to_thread(self.tickets.load)
        view = HelpView(self, interaction)
        await interaction.response.send_message(**view.render(), ephemeral=True)

    async def _ask_guide(self, interaction: discord.Interaction, ask: str):
        """`/help` → Ask MimicGuide: one question answered from the docs, to the asker alone.

        Billed to the asker's own key, the query's embedding and the answer both, on the
        models the bot owner set for their provider (`/mod` -> System Models -> Ask
        MimicGuide). It ran on the server's key with the bot owner's models: a server keyed
        for the other provider, or for none, answered "(API Failure)", and a DM answered
        on the bot owner's own key with no documentation at all.
        """
        user_id = interaction.user.id
        if not self.doc_vectors:
            await interaction.response.send_message(embed=text_embed(
                "Documentation vectors are not loaded or missing. Ensure the Bot Owner has "
                "configured an API key."), ephemeral=True)
            return
        chain = own_key_models(self, user_id, GUIDE_KEYS, own_defaults=False)
        if chain is None:
            await interaction.response.send_message(embed=text_embed(
                "Ask MimicGuide answers on your own API key, and you have none set up yet. "
                "Run `/start` to add one."), ephemeral=True)
            return
        # Two a minute, what `/help ask:` had as a command: it is a model call. Counted
        # after the refusals above, which spend nothing.
        cooldown = self.ask_cooldowns.get(user_id)
        if cooldown is None:
            cooldown = self.ask_cooldowns[user_id] = app_commands.Cooldown(2, 60.0)
        retry = cooldown.update_rate_limit()
        if retry:
            await interaction.response.send_message(embed=text_embed(
                f"Two questions a minute. Ask again in {int(retry) + 1} second(s)."), ephemeral=True)
            return
        await send_status(interaction, "Looking that up in the guide...")

        owner_id = int(defaultConfig.DISCORD_OWNER_ID)
        self.profile_manager._get_or_create_system_profile(GUIDE_PROFILE)
        # Never None for the guide: with no shard close enough it still carries the map.
        protocol_block = await self.help_service._get_relevant_help_context(
            ask, None, guide=True, owner_id=user_id)

        # --- Fetch mimicguide configuration ---
        p_config = self.profile_manager._get_profile_config(owner_id, GUIDE_PROFILE, False) or {}
        prompts = self.profile_manager._get_profile_prompts(owner_id, GUIDE_PROFILE) or {}
        
        # --- Construct Base System Instruction (Bypassing Fluff) ---
        persona_data = prompts.get("persona", {})
        ai_instr_str = prompts.get("ai_instructions", "")
        
        final_instr_parts = []
        
        if persona_data and any(persona_data.values()):
            persona_blocks = []
            for key in self.persona_modal_sections_order: 
                if lines := persona_data.get(key,[]):
                    decrypted_lines = [self.storage_manager._decrypt_data(line).strip() for line in lines if line.strip()]
                    if any(l.strip() for l in decrypted_lines):
                        block_content = "\n".join(decrypted_lines)
                        persona_blocks.append(f"<{key}>\n{block_content}\n</{key}>")
            if persona_blocks:
                persona_str = "<persona_profile>\n" + "\n\n".join(persona_blocks) + "\n</persona_profile>"
                final_instr_parts.append(persona_str)
                
        decrypted_parts = []
        if isinstance(ai_instr_str, list):
            for part in ai_instr_str:
                dec = self.storage_manager._decrypt_data(part)
                if dec.strip():
                    cleaned_part = "\n".join([line.strip() for line in dec.split("\n")])
                    decrypted_parts.append(cleaned_part)
        elif isinstance(ai_instr_str, str):
            dec = self.storage_manager._decrypt_data(ai_instr_str)
            if dec.strip():
                cleaned_part = "\n".join([line.strip() for line in dec.split("\n")])
                decrypted_parts.append(cleaned_part)
        
        if decrypted_parts:
            final_instr_parts.append("<instructions>\n" + "\n\n".join(decrypted_parts).strip() + "\n</instructions>")
            
        final_instr_parts.append(protocol_block)
        # Last, as `_construct_system_instructions` puts them on every reply: on OpenRouter
        # the only content control the request carries.
        final_instr_parts.append(self.global_prompts.get("CONTENT_POLICY", "").strip() or DEFAULT_CONTENT_POLICY)
        final_instr_parts.append(self.global_prompts.get("HARD_LIMITS", "").strip() or DEFAULT_HARD_LIMITS)

        sys_prompt = "\n\n".join(final_instr_parts).strip() if final_instr_parts else DEFAULT_SYSTEM_INSTRUCTION
        
        # --- Assemble Payload & Parameters ---
        user_prompt = f"<user_query>\n{ask}\n</user_query>"
        contents_for_api_call = [{'role': 'user', 'parts': [user_prompt]}]
        
        temp = float(p_config.get("temperature", 0.2))
        top_p = float(p_config.get("top_p", 0.9))
        top_k = int(p_config.get("top_k", 40))
        
        adv_params = {
            "frequency_penalty": p_config.get("frequency_penalty"),
            "presence_penalty": p_config.get("presence_penalty"),
            "repetition_penalty": p_config.get("repetition_penalty"),
            "min_p": p_config.get("min_p"),
            "top_a": p_config.get("top_a")
        }
        adv_params = {k: v for k, v in adv_params.items() if v is not None}
        gen_config = {"temperature": temp, "top_p": top_p, "top_k": top_k, "_advanced_params": adv_params}
        
        # The tab's Thinking and Hosts, for the asker's side, as the generator reads its own.
        settings = system_settings(self, "guide", self.user_settings.effective_provider(user_id))

        custom_error = p_config.get("error_response", "An error has occurred.")

        async def _ask(model_name, is_fallback):
            # No tools: a lookup in the documents it is handed, never a search.
            model_instance = self.api_service._instantiate_model(
                model_name, None, user_id, sys_prompt, SAFETY_SETTINGS,
                resolve_thinking_params(settings, "guide", "fallback" if is_fallback else "primary"),
                None, settings, config_owner_id=user_id)
            resp = await model_instance.generate_content_async(contents_for_api_call, generation_config=gen_config)
            if not resp or not resp.candidates:
                raise ValueError("Empty or blocked response")
            return getattr(resp, 'text', "")

        try:
            response_text, _used, _was_fallback = await self.api_service.run_with_fallback(
                *chain, _ask, label="Ask MimicGuide")
        except Exception as e:
            print(f"Ask MimicGuide failed: {e}")
            # The asker's own key, so the reason is theirs to read: a spent quota, a bad key.
            response_text = f"{custom_error}\n\n-# {_format_api_error(e)}"

        response_text = _scrub_response_text(response_text).strip()
        if not response_text:
            response_text = custom_error

        await settle_status(interaction, response_text)

    async def _toggle_guide(self, interaction: discord.Interaction):
        """`/help` → MimicGuide here: the bot owner's guide into this channel's cast, or out.

        It changes the cast, so it asks what the cast editor asks: who may (`guide_refusal`),
        and, where it would start the server's first session, that members were told."""
        refusal = guide_refusal(self, interaction)
        if refusal:
            await _reply(interaction, embed=text_embed(refusal))
            return
        session = self.multi_profile_channels.get(interaction.channel_id)
        if not session and await refuse_uninformed(self, interaction, self._toggle_guide):
            return
        owner_id = int(defaultConfig.DISCORD_OWNER_ID)
        self.profile_manager._get_or_create_system_profile(GUIDE_PROFILE)
        result_msg = ""
        
        participant = {
            "owner_id": owner_id,
            "profile_name": "mimicguide",
            "pid": self.profile_manager._get_pid_from_name(owner_id, "mimicguide"),
            "method": "webhook",
            "ephemeral": False
        }
        
        if not session:
            session = Session.of(profiles=[participant], owner_id=interaction.user.id,
                                 compaction=dict(NEW_SESSION_COMPACTION))
            self.multi_profile_channels[interaction.channel_id] = session
            result_msg = "MimicGuide joined and created a new Chat Session."
        else:
            participant_index = -1
            for i, p in enumerate(session.profiles):
                if p.get('owner_id') == owner_id and p.get('profile_name') == "mimicguide":
                    participant_index = i
                    break
            
            if participant_index != -1:
                session.profiles.pop(participant_index)
                result_msg = "MimicGuide departed the Chat Session."
                if not session.profiles:
                    self.multi_profile_channels.pop(interaction.channel_id, None)
            else:
                if len(session.profiles) >= 200:
                    await _reply(interaction, embed=text_embed("The session is full (200 max)."))
                    return
                session.profiles.append(participant)
                result_msg = "MimicGuide joined the Chat Session."
        
        self.session_manager._save_multi_profile_sessions()
        await _reply(interaction, embed=text_embed(result_msg))

    @app_commands.command(name="terms", description="Read the MimicAI Terms of Service.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def terms_slash(self, interaction: discord.Interaction):
        await self.send_legal(interaction, ("Terms of Service",),
                              "MimicAI Terms of Service (Section 11 is in /billing)")

    @app_commands.command(name="billing", description="Read the MimicAI Subscription's terms: billing, cancelling and refunds.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def billing_slash(self, interaction: discord.Interaction):
        await self.send_legal(interaction, ("Terms of Service (Subscription)",), "MimicAI Subscription Terms")

    @app_commands.command(name="privacy", description="Read the MimicAI Privacy Policy.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def privacy_slash(self, interaction: discord.Interaction):
        await self.send_legal(interaction, ("Privacy Policy",), "MimicAI Privacy Policy")

    async def send_legal(self, interaction: discord.Interaction, documents, title: str):
        """`LEGAL_DOCUMENTS` categories, in full, to read in Discord.

        The full text, not a link to it. Someone asking what the bot does with their
        API key should be able to read the answer without leaving Discord, and a
        self-hosted instance has no business pointing its users at the official
        site's copy. The link stays as a button so the canonical version is one
        click away and any drift between the two is visible.
        """
        await interaction.response.defer(ephemeral=True)
        from .utils.content import LEGAL_DOCUMENTS, LEGAL_EFFECTIVE_DATE
        view = DropdownContentView(
            {name: LEGAL_DOCUMENTS[name] for name in documents},
            f"{title} · Effective {LEGAL_EFFECTIVE_DATE}",
            # Carrd scroll points above each document on the site.
            links=[("View on mimic-ai.org", "https://mimic-ai.org/#"
                    + ("privacy" if tuple(documents) == ("Privacy Policy",) else "terms"))])
        view.block_exempt = True
        await interaction.followup.send(view=view.render(), ephemeral=True)

    @app_commands.command(name="invite", description="Get the link that adds MimicAI to a server.")
    @app_commands.checks.cooldown(1, 10.0, key=lambda i: i.user.id)
    async def invite_slash(self, interaction: discord.Interaction):
        # Public, so whoever asked can show it to the person who will press it. What it is,
        # what it costs, what to do next: the feature list belongs to /help.
        # Not SERVER_KEY_PITCH: its "everyone here" means the server /invite was run in, not
        # the one the link is for.
        from .utils.content import PERMISSION_EFFECTS
        if self.subscriptions.sells:
            # Where it is sold the subscription leads, as /start's `provider_sold` does. Its
            # price is Stripe's, read live by SubscribeView, so none is named here; nor is
            # the allowance a balance or the key anything but the bot's (tests/MIMIC_SUBSCRIPTION.md).
            paying = (
                "**No API key needed.** The MimicAI Subscription pays for your server's replies: "
                "a monthly plan on curated models.\n"
                "**Or bring your own.** Your own OpenRouter or Google key works too, and you pay "
                "that provider for what you use.\n"
                "**One plan or key covers the whole server.** An admin sets it up; everyone else "
                "just talks.\n")
        else:
            paying = (
                "**Every feature is free.** Replies run on your own OpenRouter or Google key, and "
                "you pay the provider for what you use.\n"
                "**One key runs the whole server.** An admin adds theirs; everyone else just talks.\n")
        embed = discord.Embed(
            title=f"Add MimicAI to your server {PLACEHOLDER_EMOJI}",
            description=(
                "AI characters with their own persona, memory, name and face, talking with your "
                "members and with each other.\n\n"
                + paying +
                f"**Then run {self.command_mention('start')}.** It sets up the rest. Seating a "
                "character takes Administrator, so if you don't have it anywhere, make your own "
                "server."),
            color=discord.Color.blurple())
        # The Top.gg page's first screenshot: two characters, each citing its own web sources.
        embed.set_image(url="https://github.com/user-attachments/assets/e64ed8e0-d60b-4a06-9e3a-0a213687764d")
        flags = [PERMISSION_EFFECTS[flag][0] for flag, on in BOT_PERMISSIONS if on]
        embed.add_field(name=f"Asks for {len(flags)} permissions, never Administrator",
                        value="-# " + " · ".join(flags), inline=False)
        view = PanelView(timeout=None)
        view.add_item(ui.Button(label="Add to Server",
                                url=invite_url(self.bot.user.id, BOT_PERMISSIONS)))
        # Whoever runs /invite is about to recommend the bot: the listing is the other half.
        add_topgg_links(view)
        await interaction.response.send_message(view=view.framed(embed))

        # A child bot's link is otherwise shown once, when it is linked, and /start can only
        # say one is missing from a server. Its owner's alone, so never in the public reply.
        mine = [(bid, b) for bid, b in self.child_bots.items()
                if b.get('owner_id') == interaction.user.id][:25]
        if mine:
            kids = PanelView(timeout=None)
            for bid, b in mine:
                client = self.child_bot_manager.clients.get(bid)
                name = client.user.name if client and client.user else b.get('profile_name', bid)
                kids.add_item(ui.Button(label=f"Add {name}"[:80],
                                        url=invite_url(bid, CHILD_BOT_PERMISSIONS)))
            await interaction.followup.send(
                view=kids.framed(text_embed("Your child bots join a server on links of their own.")), ephemeral=True)

    # Not DM-only: every screen here answers ephemerally, and a key is typed into a
    # modal, which nobody but its submitter sees wherever it is opened.
    @app_commands.command(name="settings", description="Your API keys, defaults and About Me.")
    @app_commands.checks.cooldown(10, 60.0, key=lambda i: i.user.id)
    async def settings_slash(self, interaction: discord.Interaction):
        if not self.fernet:
            await interaction.response.send_message(embed=text_embed("Error: The bot's encryption service is not configured."), ephemeral=True)
            return
            
        await interaction.response.defer(ephemeral=True)
        if interaction.user.id in self.generation_blocked:
            await interaction.edit_original_response(
                embed=build_about_embed(self, interaction.user.id))
            return
        # Every tab here writes: keys, defaults, About Me, child bots.
        if await refuse_unregistered(self, interaction):
            return
        view = SettingsHomeView(self, interaction)
        await view.update_display()

    # Only where it is sold: BotManager's on_ready drops it from the tree elsewhere.
    @app_commands.command(name="subscribe", description="The MimicAI subscription: talk to characters with no API key of your own.")
    @cooldown_unless_refused(10, 60.0, _unregistered)
    async def subscribe_slash(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True)
        if interaction.user.id in self.generation_blocked:
            await interaction.edit_original_response(
                embed=build_about_embed(self, interaction.user.id))
            return
        if await refuse_unregistered(self, interaction):
            return
        # The subscription's own screen, never API Key Management: a buyer lands on it too.
        view = SettingsAPIView(self, interaction)
        view.show_subscription(dedicated=True)
        if (view._subscription_row() or {}).get("status") != ACTIVE:
            # Straight to the tiers, as /start does: the key screen is friction for a buyer.
            await SubscribeView(view).open(interaction)
            return
        await view.update_display()

    def _record_model_usage(self, model_name: str, provider: str):
        if not model_name or provider == "google": return
        if "OLLAMA/" in model_name.upper() or provider == "ollama": return
        # Held in memory and written now and then -- see APIService.record_openrouter_use.
        self.api_service.record_openrouter_use(model_name.replace("OPENROUTER/", ""))

    def _log_api_call(self, user_id: int, guild_id: Optional[int], context: str, model_used: Any, status: str):
        if status == "success":
            allowed_contexts = [
                'multi_profile', 'global_chat', 'freewill',
                'multi_profile_fallback', 'global_chat_fallback', 'freewill_fallback'
            ]
            if context not in allowed_contexts:
                return

            model_name_str = "unknown"
            is_ollama = False
            is_google = False

            if isinstance(model_used, str):
                model_name_str = model_used
                if "OLLAMA/" in model_name_str.upper():
                    is_ollama = True
            elif model_used is not None:
                class_name = model_used.__class__.__name__
                if class_name == "OllamaModel":
                    is_ollama = True
                    model_name_str = f"OLLAMA/{model_used.model_name}"
                elif class_name == "OpenRouterModel":
                    model_name_str = f"OPENROUTER/{model_used.model_name}"
                elif class_name == "GoogleRESTModel":
                    model_name_str = f"GOOGLE/{model_used.model_name}"
                    is_google = True
                elif hasattr(model_used, "model_name"):
                    model_name_str = model_used.model_name

            if not is_ollama and not is_google:
                # Robust provider detection for recording popularity
                if model_name_str in get_args(ALLOWED_MODELS):
                    is_google = True
                elif model_name_str.startswith("models/"):
                    is_google = True
                elif "gemini" in model_name_str.lower():
                    if "/" in model_name_str and not model_name_str.startswith("models/"):
                        is_google = False
                    else:
                        is_google = True
            
            if not is_google and not is_ollama:
                self._record_model_usage(model_name_str, "openrouter")

    @app_commands.command(name="speak", description="Anonymously speak as one of your profiles (Admin Only).")
    @app_commands.checks.cooldown(2, 10.0, key=lambda i: i.user.id)
    @app_commands.guild_only()
    @is_admin_or_owner_check()
    @app_commands.autocomplete(profile_name=EventListeners.master_autocomplete, method=EventListeners.master_autocomplete)
    @app_commands.describe(
        profile_name="Your active session profile to speak as.",
        message="The message to send. If omitted, a multi-line input box will appear.",
        method="The method to send the message with. Defaults to 'auto'.",
        style="'verbatim' posts your text as written. 'in_character' has them re-voice it, with a preview first.",
        fidelity="In-character only. 'strict' keeps your meaning and length; 'loose' plays it as a beat."
    )
    async def speak_slash(self, interaction: discord.Interaction, profile_name: str, method: Literal['auto', 'webhook', 'child_bot'] = 'auto', message: Optional[str] = None, style: Literal['verbatim', 'in_character'] = 'verbatim', fidelity: Literal['strict', 'loose'] = 'strict'):
        session = self.multi_profile_channels.get(interaction.channel_id)
        if not session:
            await interaction.response.send_message(embed=text_embed("There is no active session in this channel. The profile must be active in a session."), ephemeral=True)
            return

        try:
            p_owner_id_str, p_name = profile_name.split(":", 1)
            p_owner_id = int(p_owner_id_str)
        except ValueError:
            p_owner_id = interaction.user.id
            p_name = profile_name

        participant = next((p for p in session.profiles if p.get("profile_name") == p_name and p.get("owner_id") == p_owner_id), None)
        if not participant:
            # Mirrors the permission filter master_autocomplete applies, so the prompt
            # never offers a participant the invoker would then be refused.
            bot_owner_id = int(defaultConfig.DISCORD_OWNER_ID)

            def speakable(p: dict) -> bool:
                owner = p.get("owner_id")
                return (owner == interaction.user.id
                        or interaction.user.id == bot_owner_id
                        or owner == bot_owner_id)

            async def on_pick(pick_interaction: discord.Interaction, picked: str):
                await self.speak_slash.callback(
                    self, pick_interaction, profile_name=picked,
                    method=method, message=message, style=style, fidelity=fidelity)

            await suggest_profile(
                self, interaction, p_name,
                gather_participant_candidates(session, only=speakable),
                on_pick,
                noun="participant",
                # Without a message, the continuation opens a modal, and a modal can
                # only answer an interaction that has not been responded to.
                defer_on_pick=False,
            )
            return

        if p_owner_id != interaction.user.id and interaction.user.id != int(defaultConfig.DISCORD_OWNER_ID):
            await interaction.response.send_message(embed=text_embed("You can only speak as your own personal or borrowed profiles."), ephemeral=True)
            return

        # Verbatim posts the text as written; only in character calls a model.
        block = self._session_key_block(interaction.guild, interaction.user.id) if style == 'in_character' else None
        if block:
            await interaction.response.send_message(embed=text_embed(block), ephemeral=True)
            return

        if message:
            await interaction.response.defer(ephemeral=True)
            await self.generation_service._execute_speak_as(
                interaction_to_respond=interaction,
                channel=interaction.channel,
                author=interaction.user,
                profile_name=p_name,
                message=message,
                method=method,
                style=style,
                fidelity=fidelity
            )
        else:
            async def modal_callback(modal_interaction: discord.Interaction, message_text: str):
                # The modal submit, not the slash interaction that opened it. Replying on
                # the original left the submit deferred and never answered -- Discord sits
                # on "thinking" until it times out, which is what a working command looks
                # like when it has failed. /whisper's modal already does it this way.
                await modal_interaction.response.defer(ephemeral=True)
                await self.generation_service._execute_speak_as(
                    interaction_to_respond=modal_interaction,
                    channel=interaction.channel,
                    author=interaction.user,
                    profile_name=p_name,
                    message=message_text,
                    method=method,
                    style=style,
                    fidelity=fidelity
                )
            
            modal = ActionTextInputModal(
                title=f"Speak as '{p_name}'",
                label="Message Content",
                placeholder="Enter the message to send...",
                on_submit_callback=modal_callback
            )
            await interaction.response.send_modal(modal)

    @app_commands.command(name="whisper", description="Send a private message to a profile in an active multi-profile session.")
    @cooldown_unless_refused(3, 30.0, _feature_closed("whispers"))
    @app_commands.guild_only()
    @app_commands.autocomplete(profile=EventListeners.master_autocomplete)
    @app_commands.describe(
        profile="The participant to whisper to. Leave blank to view history.",
        message="The private message to send. Leave blank to view history."
    )
    async def whisper_slash(self, interaction: discord.Interaction, profile: Optional[str] = None, message: Optional[str] = None):
        session = self.multi_profile_channels.get(interaction.channel_id)
        if not session or session.config.type != "multi":
            await interaction.response.send_message(embed=text_embed("This command can only be used in an active multi-profile session."), ephemeral=True)
            return

        # Sending only: reading back your own whispers stays open whatever this says.
        refusal = self._whisper_refusal(session, interaction) if profile else None
        if refusal:
            await interaction.response.send_message(embed=text_embed(refusal), ephemeral=True)
            return

        target_participant = None
        if profile:
            try:
                p_owner_id_str, p_name = profile.split(":", 1)
                p_owner_id = int(p_owner_id_str)
            except ValueError:
                p_owner_id = None
                p_name = profile

            target_participant = next((p for p in session.profiles if p.get("profile_name") == p_name and (p_owner_id is None or p.get("owner_id") == p_owner_id)), None)

            if not target_participant:
                async def on_pick(pick_interaction: discord.Interaction, picked: str):
                    await self.whisper_slash.callback(
                        self, pick_interaction, profile=picked, message=message)

                await suggest_profile(
                    self, interaction, p_name,
                    gather_participant_candidates(session),
                    on_pick,
                    noun="participant",
                    # Without a message, the continuation opens a modal.
                    defer_on_pick=False,
                )
                return

        if profile and message:
            await interaction.response.defer(ephemeral=True, thinking=True)
            await self.generation_service._execute_whisper(interaction, target_participant, message)
        elif profile and not message:
            async def modal_callback(modal_interaction: discord.Interaction, message_text: str):
                await modal_interaction.response.defer(ephemeral=True, thinking=True)
                await self.generation_service._execute_whisper(modal_interaction, target_participant, message_text)

            await interaction.response.send_modal(whisper_box(target_participant['profile_name'], modal_callback))
        elif not profile and not message:
            await interaction.response.defer(ephemeral=True)
            await self._show_whisper_history(interaction)
        else:
            await interaction.response.send_message(embed=text_embed("To send a whisper, you must provide both a profile and a message. To view history, provide neither."), ephemeral=True)

    def _whisper_refusal(self, session, interaction: discord.Interaction) -> Optional[str]:
        """Why `interaction.user` may not whisper in `session`, or None: its Whispers access
        (Scene -> Whispers), then the key it would run on. `/whisper` and Whisper History's
        Whisper to... ask the same."""
        if not feature_allowed(session, "whispers", is_guild_admin(interaction.user)):
            return feature_refusal(session, "whispers")
        return self._session_key_block(interaction.guild, interaction.user.id)

    async def _show_whisper_history(self, interaction: discord.Interaction):
        session = self.multi_profile_channels.get(interaction.channel_id)
        if not session:
            await interaction.followup.send(embed=text_embed("Session not found."), ephemeral=True)
            return

        if not session.is_hydrated:
            session = await self.session_manager._ensure_session_hydrated(interaction.channel_id, session.config.type)

        view = WhisperHistoryView(self, interaction, whisper_pairs(session.unified_log, interaction.user.id))
        # Opened with nothing to read as well, as the place to whisper from, unless whispers
        # are closed to this member: then there is nothing here for them.
        if not view.all_whispers and not view.can_whisper:
            await interaction.followup.send(embed=text_embed("You have no whisper history in this session."), ephemeral=True)
            return
        await interaction.followup.send(view=view.framed(view._get_current_embed()), ephemeral=True)

    @app_commands.command(name="mod", description="Moderation Dashboard (Bot Owner Only).")
    @app_commands.dm_only()
    @is_owner_in_dm_check()
    async def mod_slash(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True)
        view = ModStatsView(self, interaction)
        await view.update_display()

    def _write_lock_file(self):
        """Stamps the lock with our own PID alongside the heartbeat time."""
        with open(COG_LOCK_FILE_PATH, "w") as f:
            f.write(f"{time.time()} {os.getpid()}")

    @staticmethod
    def _lock_holder_is_alive(pid):
        """True if the PID recorded in the lock file is still a running process.

        A crash (SEGV, OOM kill, SIGKILL) leaves the lock file on disk with a
        heartbeat only seconds old, so the staleness window alone cannot tell a
        crashed holder from a healthy one. Asking the OS can.

        Unknown PID, or Windows where a signal-0 probe is not meaningful, falls
        back to True so the caller uses the timestamp heuristic instead — that is
        the old behaviour, never worse than it.
        """
        if pid is None or pid <= 0:
            return True
        if platform.system() == "Windows":
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return True
        return True

    def _try_acquire_lock(self):
        try:
            if not os.path.exists(COG_LOCK_FILE_PATH):
                self._write_lock_file()
                self.has_lock = True
                return

            with open(COG_LOCK_FILE_PATH, "r") as f:
                lock_contents = f.read().strip()
            if not lock_contents:
                self._write_lock_file()
                self.has_lock = True
                return

            # Legacy lock files hold a bare timestamp; current ones append the PID.
            fields = lock_contents.split()
            lock_time = float(fields[0])
            lock_pid = int(fields[1]) if len(fields) > 1 else None

            is_own_pid = lock_pid is not None and lock_pid == os.getpid()
            holder_died = lock_pid is not None and not self._lock_holder_is_alive(lock_pid)
            is_stale = (time.time() - lock_time) > LOCK_STALE_THRESHOLD_SECONDS

            if is_own_pid or holder_died or is_stale:
                if holder_died and not is_stale:
                    # The common case after a crash: systemd restarts in 10 s but the
                    # heartbeat is under the 60 s threshold, so without this the new
                    # process would boot INACTIVE and stay that way.
                    print(f"Lock held by dead PID {lock_pid}. Reclaiming.")
                self._write_lock_file()
                self.has_lock = True
            else:
                self.has_lock = False
        except (IOError, ValueError, IndexError) as e:
            print(f"Error during lock acquisition: {e}. Assuming no lock.")
            self.has_lock = False
        except Exception as e:
            print(f"Unexpected error during lock acquisition: {e}. Assuming no lock.")
            self.has_lock = False

    @tasks.loop(seconds=LOCK_REFRESH_INTERVAL_SECONDS)
    async def refresh_lock_task(self):
        if self.has_lock:
            # Timed blocks expire here rather than on the daily cleanup: a block that
            # lifts up to 24 hours after the operator said it should is not a temporary
            # block. The float compare is the whole cost on an instance that has none.
            if time.time() >= self._next_blacklist_expiry:
                try:
                    await asyncio.to_thread(self.server_manager.expire_blacklist)
                except Exception as e:
                    print(f"Error expiring blacklist entries: {e}")

            try:
                await asyncio.to_thread(self._write_lock_file)
            except IOError as e:
                print(f"IOError refreshing lock file: {e}. Potential lock loss.")
                self.has_lock = False
            except Exception as e:
                print(f"Unexpected error refreshing lock file: {e}. Potential lock loss.")
                self.has_lock = False

    @tasks.loop(seconds=LOCK_REFRESH_INTERVAL_SECONDS)
    async def reacquire_lock_task(self):
        """Self-heals an INACTIVE cog.

        Nothing used to retry after the single attempt in __init__, so a cog that
        lost the race once stayed half-dead until someone restarted it by hand —
        listeners and lock-guarded commands silently returning early while the
        unguarded ones kept working. Retrying costs one stat() every 30 s.
        """
        if self.has_lock:
            return
        await asyncio.to_thread(self._try_acquire_lock)
        if self.has_lock:
            print(f"MimicCog {self.cog_id} acquired lock on retry and is now ACTIVE.")
            # A standby loaded the blacklist once, at boot, and has been watching the
            # active instance edit it ever since. Taking over on that copy enforces
            # whatever the file said hours ago -- and misses every block made since.
            await asyncio.to_thread(self.server_manager._load_blacklist)
            await self.server_manager.enforce_guild_blocks()
            if not self.refresh_lock_task.is_running():
                self.refresh_lock_task.start()
            self.reacquire_lock_task.cancel()

async def setup(bot: commands.Bot):
    await bot.add_cog(MimicCog(bot))
# --- End of MimicCog.py ---
