"""Models for a model pair that is no profile slot: the AI Director, the session
synopsis, the session's critic and training analysis -- and the session pairs' Thinking.

Its own module because it adopts `ModelPickerMixin` from `gui_profiles`, which imports
`gui_sessions` and `gui_data`: each opens its screen lazily, as `/settings` opens its
defaults screen.
"""
import discord
from discord import ui
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ..managers.session_manager import director_enabled, director_model_config
from ..services.generation.compaction import compaction_model_config
from ..utils.constants import NO_FALLBACK, THINKING_SLOT_KEYS
from ..utils.helpers import resolve_openrouter_endpoint, system_settings
from ..managers.session_state import Session
from .base_components import PanelView, add_button
from .gui_mod import ModHostView, ModThinkingView
from .gui_profiles import ModelPickerMixin, SingleProfileThinkingView, _keep_wizard_alive

if TYPE_CHECKING:
    from .gui_data import DataManageView
    from .gui_sessions import SessionConfigView


class _SlotPairView(ModelPickerMixin, PanelView):
    """A Primary and a Fallback, as Models presents a profile's, on the message of the
    screen that opened it. Back returns there.

    Sparse: the model a slot would run anyway is no choice, so the pair keeps following
    `_default` until somebody picks otherwise. A subclass says where a choice lives
    (`_chosen`, `_write`) and what the pair runs without one (`_chain`).
    """

    #: (key, wording) for the Primary, then the Fallback.
    _KEYS: Tuple[Tuple[str, str], Tuple[str, str]]
    _TITLE = ""
    _DESCRIPTION = ""
    _FOOTER = "✏️ chosen for this session · changes save as you make them"
    #: Who the pair belongs to, for the Ollama refusal: "The AI Director".
    _SUBJECT = ""

    def __init__(self, cog, parent, user_id: int):
        super().__init__(timeout=600)
        self.cog = cog
        self.parent = parent
        self.original_interaction = parent.original_interaction
        # Whose key the pair runs on, and so whose Ollama and training-model rules apply.
        self.user_id = user_id
        self.view_mode = self.preferred_api(cog, self.user_id)
        self.category = self._KEYS[0][0]
        self._build_view()

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        """Keeps the opener's timer alive while this occupies its message, so Back finds it
        listening. Not refreshed for an interaction that is about to be refused."""
        if not await super().interaction_check(interaction):
            return False
        _keep_wizard_alive(self.parent)
        return True

    # --- Where a slot's value lives ------------------------------------------

    def _chain(self) -> Tuple[str, Tuple[str, ...]]:
        """`model_chain`'s answer for the pair with no choice made."""
        raise NotImplementedError

    def _chosen(self, key: str) -> Optional[str]:
        raise NotImplementedError

    def _write(self, key: str, value: Optional[str]):
        """Stores `value` for `key`, or forgets the choice when it is None."""
        raise NotImplementedError

    def _default(self, key: str) -> str:
        primary, fallbacks = self._chain()
        return primary if key == self._KEYS[0][0] else (fallbacks[0] if fallbacks else NO_FALLBACK)

    def _value(self, key: str) -> str:
        return self._chosen(key) or self._default(key)

    def _save_changes(self, key: str, value: Any):
        self._write(key, None if value == self._default(key) else value)

    # --- Mixin contract ------------------------------------------------------

    def _ollama_host_url(self) -> str:
        return ""

    def _get_selection_feedback_message(self) -> str:
        """Unused -- this view renders an embed -- but named by the mixin."""
        return ""

    def _api_modes(self) -> List[str]:
        return [mode for mode in super()._api_modes() if mode != "ollama"]

    def _allows_no_fallback(self, target_config_key: str) -> bool:
        return target_config_key == self._KEYS[1][0]

    def _tier_applies(self) -> bool:
        """No Hosts unless the pair's caller sends its settings as the model's config:
        a session pair's does (`_SessionPairView`)."""
        return False

    def refuse_custom_model(self, key: str, value: str) -> Optional[str]:
        """What CustomModelModal asks before the profile rules. See `_api_modes`."""
        if value.startswith("OLLAMA/"):
            return f"{self._SUBJECT} runs on Google or OpenRouter models, not Ollama."
        return None

    # --- Rendering -----------------------------------------------------------

    def _status_fields(self, e: discord.Embed):
        """Fields ahead of the two models'."""

    def _add_buttons(self, row: int):
        """Buttons ahead of Reset and Back."""

    async def _back(self, i: discord.Interaction):
        raise NotImplementedError

    def embed(self) -> discord.Embed:
        e = discord.Embed(title=self._TITLE, colour=discord.Colour.gold(),
                          description=self._DESCRIPTION + self._api_note(
                              [(wording, self._value(key)) for key, wording in self._KEYS]))
        self._status_fields(e)
        for key, wording in self._KEYS:
            mark = " ✏️" if self._chosen(key) else ""
            e.add_field(name=f"{wording}{mark}", value=f"`{self.display_model(self._value(key))}`",
                        inline=True)
        self._add_openrouter_details(e, [(wording, self._value(key)) for key, wording in self._KEYS])
        e.set_footer(text=self._FOOTER)
        return e

    def _build_view(self):
        self.clear_items()
        self._settle_api()

        row = 0
        if self._shows_openrouter_browse():
            self._add_openrouter_browse_select(row)
            row += 1
        for key, wording in self._KEYS:
            self.add_item(self.GenericModelSelect(
                f"Select {wording} Model...", self._create_model_options(self._value(key), key), row, key))
            row += 1

        self._add_api_buttons(row=row)
        self._add_buttons(row)

        async def reset_cb(i: discord.Interaction):
            for key, _wording in self._KEYS:
                self._write(key, None)
            self._build_view()
            await i.response.edit_message(**self._picker_render())

        add_button(self, "Reset to Default", reset_cb, row=row,
                   disabled=not any(self._chosen(key) for key, _wording in self._KEYS))
        add_button(self, "◀ Back", self._back, row=row)


class _SessionPairView(_SlotPairView):
    """A pair kept in the channel's session, billed to its owner's key. Its thinking sits
    beside its models under the response slot's keys (SESSION_THINKING_SLOTS)."""

    #: Where in the session the pair is kept, its `resolve_thinking_params` slot, and how
    #: the Thinking screen names it.
    _SESSION_KEY = ""
    _THINKING_SLOT = ""
    _WORDING = ""

    def __init__(self, cog, parent: 'SessionConfigView'):
        super().__init__(cog, parent, parent.session.config.owner_id or parent.original_interaction.user.id)

    @property
    def session(self) -> Session:
        """The channel's live session, not the one this opened on -- see `update_display`."""
        return (self.cog.multi_profile_channels.get(self.original_interaction.channel_id)
                or self.parent.session)

    def _chain(self):
        """The pair's own shipped chain (SESSION_SLOT_PAIRS), under the owner's provider."""
        return self.cog.api_service.model_chain({}, self._KEYS[0][0], self.user_id)

    def _reachable_apis(self):
        """A session runs on the server's key, whoever is choosing."""
        return self.cog.storage_manager.server_apis(self._picker_guild_id())

    async def _back(self, i: discord.Interaction):
        await i.response.defer()
        await self.parent.update_display()

    # --- What ModThinkingView asks of its parent ------------------------------

    def _store(self) -> dict:
        """The session setting the pair's choices live in (`SessionConfig`), written in place."""
        return getattr(self.session.config, self._SESSION_KEY)

    def _settings(self) -> dict:
        return getattr(self.session.config, self._SESSION_KEY)

    def _put_settings(self, changes: Dict):
        """Sparse, as /mod's: None or an empty mapping is no key, and no change writes nothing."""
        store, before = self._store(), dict(self._store())
        for key, value in changes.items():
            if value is None or value == {}:
                store.pop(key, None)
            else:
                store[key] = value
        if store != before:
            self.cog.session_manager._save_multi_profile_sessions()

    def _auto_tier(self) -> None:
        return None

    def _bot_settings(self) -> dict:
        """What /mod's tab for this pair sets under the session's own Thinking and Hosts
        (`helpers.session_slot_settings`), which ModThinkingView shows as inherited."""
        return system_settings(self.cog, self._THINKING_SLOT, self.cog.user_settings.provider_preference(self.user_id))

    def _tab_wording(self) -> str:
        return self._WORDING

    def _tab_footer(self) -> str:
        return "This session \u00b7 changes save as you make them"

    # --- Hosts: each pair's caller hands `_settings()` to the model as its config ---

    def _tier_applies(self) -> bool:
        return True

    def _pinnable_slots(self) -> List[tuple]:
        return [(key, wording, self._value(key)) for key, wording in self._KEYS]

    def _current_google_tier(self):
        return self._settings().get("google_service_tier") or ""

    def _set_google_tier(self, value):
        self._put_settings({"google_service_tier": value or None})

    def _add_openrouter_buttons(self, *, row: int):
        lit = any(resolve_openrouter_endpoint(self._settings(), m) for m in self._pinnable_openrouter_models())
        self._add_hosts_button(row=row, view_cls=_SessionHostView, lit=lit)

    def _add_buttons(self, row: int):
        async def think_cb(i: discord.Interaction):
            view = _SessionThinkingView(self)
            await i.response.edit_message(**view._render())

        lit = any(self._settings().get(key) is not None
                  for pair in THINKING_SLOT_KEYS["response"].values() for key in pair)
        add_button(self, "Thinking\u2026", think_cb, row=row,
                   style=discord.ButtonStyle.blurple if lit else discord.ButtonStyle.secondary)


class _SessionThinkingView(ModThinkingView):
    """/mod's Thinking screen, on a session pair: the same two efforts and budgets, kept in
    the session and resolved as its own slot."""

    def __init__(self, parent: _SessionPairView):
        super().__init__(parent)
        self.slot = parent._THINKING_SLOT

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        """Keeps the pair's timer, and its opener's, alive while this occupies their message."""
        if not await super().interaction_check(interaction):
            return False
        _keep_wizard_alive(self.parent)
        _keep_wizard_alive(self.parent.parent)
        return True

    def _slot_model(self, _slot: str, role: str = "primary"):
        return self.parent._value(self.parent._KEYS[role == "fallback"][0])


class _SessionHostView(ModHostView):
    """/mod's Hosts screen, on a session pair: pins kept beside its models, which `openrouter_routing` reads when the pair's caller hands it that dict."""

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        """Keeps the pair's timer, and its opener's, alive while this occupies their message."""
        if not await super().interaction_check(interaction):
            return False
        _keep_wizard_alive(self.parent)
        _keep_wizard_alive(self.parent.parent)
        return True


class DirectorModelView(_SessionPairView):
    """`/session` -> Proactivity -> Director Model. Written to `session['proactivity']`
    as chosen; until then the Director runs its own shipped chain (`director_model_config`)."""

    _KEYS = (("director_model", "Primary"), ("director_fallback_model", "Fallback"))
    _TITLE = "AI Director Model"
    _DESCRIPTION = ("The model that writes the Director's note for each proactive round, and the "
                    "one tried when it fails. Until you choose, they are the Director's own defaults "
                    "for the session owner's provider. Its switch is on the Proactivity page.")
    _SUBJECT = "The AI Director"
    _SESSION_KEY = "proactivity"
    _THINKING_SLOT = "director"
    _WORDING = "AI Director"

    def _pro(self) -> dict:
        """The session's proactivity settings, with the switch written down first: a session
        from before this screen holds it in the model field, and a model chosen here must
        not turn a Director that was off on."""
        pro = self.session.config.proactivity
        pro.setdefault("director_enabled", director_enabled(pro))
        return pro

    _store = _pro

    def _chosen(self, key: str) -> Optional[str]:
        return director_model_config(self.session.config.proactivity)[key]

    def _write(self, key: str, value: Optional[str]):
        pro = self._pro()
        if value is None:
            pro.pop(key, None)
        else:
            pro[key] = value
        self.cog.session_manager._save_multi_profile_sessions()

    def _status_fields(self, e: discord.Embed):
        enabled = director_enabled(self.session.config.proactivity)
        e.add_field(name="Director", value="**`ON`**" if enabled else "`OFF`", inline=True)


class CriticModelView(_SessionPairView):
    """`/session` -> Scene -> Critic -> Critic Model. Kept in
    `session['critic']`; until chosen, the critic's own shipped chain for the owner's provider."""

    _KEYS = (("critic_model", "Primary"), ("critic_fallback_model", "Fallback"))
    _TITLE = "Critic Model"
    _DESCRIPTION = ("The model that reads each reply in Full mode, and the one tried when "
                    "it fails. Until you choose, they are the critic's own defaults for the session "
                    "owner's provider. Unused in Off and Lexical.")
    _SUBJECT = "The critic"
    _SESSION_KEY = "critic"
    _THINKING_SLOT = "critic"
    _WORDING = "Critic"

    def _chosen(self, key: str) -> Optional[str]:
        return self._settings().get(key)

    def _write(self, key: str, value: Optional[str]):
        self._put_settings({key: value})


class CompactionModelView(_SessionPairView):
    """`/session` -> Compaction -> Summariser Model. Written to `session['compaction']`
    as chosen; until then the synopsis runs its own shipped chain (`compaction_model_config`)."""

    _KEYS = (("compaction_model", "Primary"), ("compaction_fallback_model", "Fallback"))
    #: Where each key is kept in `session['compaction']`.
    _STORED = {"compaction_model": "model", "compaction_fallback_model": "fallback_model"}
    _TITLE = "Synopsis Summariser Model"
    _DESCRIPTION = ("The model that folds old turns into the session synopsis, and the one tried "
                    "when it fails. Until you choose, they are the synopsis's own defaults for "
                    "the session owner's provider.")
    _SUBJECT = "The session synopsis"
    _SESSION_KEY = "compaction"
    _THINKING_SLOT = "compaction"
    _WORDING = "Session Synopsis"

    def refuse_custom_model(self, key: str, value: str) -> Optional[str]:
        """Typing an Ollama model stays open, as the field this replaces was: CustomModelModal
        still refuses it to anyone but the bot owner."""
        return None

    def _chosen(self, key: str) -> Optional[str]:
        return compaction_model_config(self.session)[key]

    def _write(self, key: str, value: Optional[str]):
        cfg = self._store()
        if value is None:
            cfg.pop(self._STORED[key], None)
        else:
            cfg[self._STORED[key]] = value
        # A new model, so a summariser that failed before is tried at the next round end.
        self.session.runtime.compaction_retry_at = 0.0
        self.cog.session_manager._save_multi_profile_sessions()


class TrainingAnalysisView(_SlotPairView):
    """Training Examples -> Analyse: the profile's Training Analysis models, the same slots Set
    Models shows, then Analyse... for the run's size. Unchosen, the category's shipped chain
    under the owner's provider."""

    _KEYS = (("training_analysis_model", "Primary"), ("training_analysis_fallback_model", "Fallback"))
    _TITLE = "Analyse Training Examples"
    _DESCRIPTION = ("Writes a style guide from this profile's newest training examples, shown "
                    "under Training \u2192 Style Guide. The models are this profile's Training "
                    "Analysis models, also under Models.")
    _FOOTER = "✏️ chosen for this profile · changes save as you make them"
    _SUBJECT = "Training analysis"

    def __init__(self, cog, parent: 'DataManageView'):
        self.profile_name = parent.profile_name
        super().__init__(cog, parent, parent.user_id)

    def refuse_custom_model(self, key: str, value: str) -> Optional[str]:
        """As Models takes this slot: CustomModelModal keeps Ollama to the bot owner."""
        return None

    def _config(self) -> Dict[str, Any]:
        return self.cog.profile_manager._get_profile_config(self.user_id, self.profile_name, False) or {}

    def _chain(self):
        return self.cog.api_service.model_chain({}, "training_analysis_model", self.user_id)

    def _chosen(self, key: str) -> Optional[str]:
        """What the profile holds, unless it is the default: an OpenRouter profile is created
        holding its provider's pair, which is no choice of anyone's."""
        value = self._config().get(key)
        return value if value and value != self._default(key) else None

    def _write(self, key: str, value: Optional[str]):
        config = self._config()
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
        self.cog.profile_manager._save_profile_config(self.user_id, self.profile_name, config, False)

    def _add_buttons(self, row: int):
        from .gui_data import AnalyseExamplesModal

        async def analyse_cb(i: discord.Interaction):
            await i.response.send_modal(AnalyseExamplesModal(self))

        add_button(self, "Analyse…", analyse_cb, row=row, style=discord.ButtonStyle.blurple)

        async def think_cb(i: discord.Interaction):
            view = SingleProfileThinkingView(self.cog, self.original_interaction, self.profile_name,
                                             slot="training", user_id=self.user_id,
                                             parent_model_view=self)
            await i.response.edit_message(**view._render())

        add_button(self, "Thinking\u2026", think_cb, row=row)

    async def _back(self, i: discord.Interaction):
        await self.parent._show(i)
