from ..utils.constants import *

import discord
from discord import ui
import asyncio
import os
import re
import datetime
import traceback
import time
from typing import TYPE_CHECKING, List, Dict, Set, Any, Optional, Tuple
from ..utils.content import OLLAMA_GUIDE_TEXT
from ..utils.helpers import (
    _estimate_text_tokens, _pf, _pi, _ps, _pb, clean_model_name, is_real_model, is_shipped_ltm_prompt,
    image_model_caps,
    openrouter_image_ratios,
    google_thinking_caps, check_portrait_upload, grounding_mode_display, ltm_auto_recall_enabled, ltm_creation_mode,
    always_reads_synopsis,
    resolve_grounding_mode, resolve_media_resolution, resolve_thinking_params, resolve_url_mode,
    describe_voice_samples, prune_openrouter_endpoints, resolve_openrouter_endpoint,
    resolve_unreadable_media_mode, system_model, auto_tier, resolve_auto_model, auto_thinking,
    _format_api_error, speaks_verbatim, stored_google_voice, _get_user_hash, neuro_levels,
    subscription_curated, default_profile_avatar_url, is_guide,
)
from ..utils import accent, fixed_examples, lorebook
from ..utils.token_advice import FOOTER as TOKEN_ADVICE_FOOTER, LARGE, profile_advice, standing_text
from ..utils.bonds import describe as describe_bond
from ..utils.user_defaults import auto_wording, model_provider, setting_label, subscription_chain
from ..utils.birthdays import MONTH_NAMES, parse_birthday, valid_birthday

if TYPE_CHECKING:
    # This only runs during "hinting" and prevents the circular crash
    from ..MimicCog import MimicCog

from .base_components import (
    BlockedGuard,
    BaseBulkProfileView, ConfigModal, ActionTextInputModal,
    ReportErrorMixin, add_button, add_select, redraw_select, build_pagination_controls, report_form_error,
    build_confirm_view, invalidate_model_cache, PageJumpModal, paged_nav_options, PAGE_NAV_VALUES,
    refuse_unregistered, add_topgg_links, PanelView, closed_panel, fit_texts, INTO_V2, V2_TEXT_LIMIT,
    panel,
)
from ..services.api.openrouter_catalogue import (
    AUTHOR_PREFIX, BROWSE_CHEAPEST, BROWSE_POPULAR, BROWSE_TRENDING, Provider,
)
from ..services.api.openrouter_endpoints import (
    BEST_ENDPOINT, ENDPOINT_FILTERS, ENDPOINT_SORTS, filter_endpoints, host_details, host_line, host_prices,
    option_description, option_label, rank_endpoints, served_under_deny, sort_endpoints, why_best)
from ..services.api.google_rest import voice_id_of
from ..utils.discord_cdn import is_web_url
from .profile_dashboard import choice
from ..utils.data_policy import may_pick_training_models
from .gui_data import DataManageView, StyleGuideView
from .gui_hub import BorrowersView, HubCloneManagerView, HubShareManagerView
from .gui_sessions import CustomModelModal
from .gui_settings import OllamaHostModal

def _ranged(values, key, lo, hi, label, cast=_pf):
    """`{key: n}` for a numeric field inside its range, `{}` when the box was left blank.

    Sixteen parsers below wrote this out by hand -- cast, skip if blank, bounds-check,
    assign -- and drifted on the half that matters: some named the range in the error
    and some did not, so the same mistake got a message that says how to fix it in one
    modal and "out of range" in the next.
    """
    n = cast(values[key])
    if n is None:
        return {}
    if not (lo <= n <= hi):
        raise ValueError(f"{label} out of range ({lo}-{hi})")
    return {key: n}


def ProfileAdvancedParamsModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    def gv(k):
        v = current_params.get(k)
        return str(v) if v is not None else ""
    fields = [
        {"label": "Frequency Penalty (-2.0 to 2.0)", "custom_id": "frequency_penalty", "default": gv("frequency_penalty"), "required": False, "placeholder": "Default: 0.0 (Disabled)"},
        {"label": "Presence Penalty (-2.0 to 2.0)", "custom_id": "presence_penalty", "default": gv("presence_penalty"), "required": False, "placeholder": "Default: 0.0 (Disabled)"},
        {"label": "Repetition Penalty (0.0 to 2.0)", "custom_id": "repetition_penalty", "default": gv("repetition_penalty"), "required": False, "placeholder": "Default: 0.0 (Disabled)"},
        {"label": "Min P (0.0 to 1.0)", "custom_id": "min_p", "default": gv("min_p"), "required": False, "placeholder": "Default: 0.0 (Disabled)"},
        {"label": "Top A (0.0 to 1.0)", "custom_id": "top_a", "default": gv("top_a"), "required": False, "placeholder": "Default: 0.0 (Disabled)"}
    ]
    def parser(v):
        c = {}
        for k, (min_v, max_v) in [("frequency_penalty", (-2.0, 2.0)), ("presence_penalty", (-2.0, 2.0)), ("repetition_penalty", (0.0, 2.0)), ("min_p", (0.0, 1.0)), ("top_a", (0.0, 1.0))]:
            # A cleared box writes None, which is what disables the parameter -- so the
            # blank case is a value here rather than an omission.
            c[k] = _ranged(v, k, min_v, max_v, k.replace("_", " ").title()).get(k)
        return {"config": c}
    return ConfigModal(cog, profile_name, is_borrowed, "Advanced Parameters (OpenRouter)", fields, parser, callback, target_user_id)

def ProfileDirectorDeskModal(cog, profile_name: str, current_params: Dict[str, Any], values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    fields = [
        {"label": "Archetype (Who)", "custom_id": "speech_archetype", "default": str(current_params.get("speech_archetype", "")), "required": False, "max_length": 200, "placeholder": "e.g. A cynical noir detective, a bubbly influencer."},
        {"label": "Accent", "custom_id": "speech_accent", "default": str(current_params.get("speech_accent", "")), "required": False, "max_length": 200, "placeholder": "e.g. Australian (Melbourne), British (Brixton)."},
        {"label": "Dynamics (Where / Acoustics)", "custom_id": "speech_dynamics", "default": str(current_params.get("speech_dynamics", "")), "required": False, "max_length": 200, "placeholder": "e.g. Speaking in a whisper, cavernous echoing hall."},
        {"label": "Vocal Style (How)", "custom_id": "speech_style", "default": str(current_params.get("speech_style", "")), "required": False, "max_length": 200, "placeholder": "e.g. A vocal smile, breathy, gritty and gravelly."},
        {"label": "Pacing (Tempo)", "custom_id": "speech_pacing", "default": str(current_params.get("speech_pacing", "")), "required": False, "max_length": 200, "placeholder": "e.g. Rapid-fire delivery, slow deliberate drawl."}
    ]
    def parser(v):
        return {"config": {k: _ps(v[k]) or "" for k in ["speech_archetype", "speech_accent", "speech_dynamics", "speech_style", "speech_pacing"]}}
    return ConfigModal(cog, profile_name, False, "Director's Desk: TTS Instructions", fields, parser, callback, target_user_id)


def ProfileSpeechSettingsModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    # No voice field: it moved to the TTS Voice picker. A text box here accepted
    # any string, and an unknown voice name comes back as a 400 on every turn -- the
    # profile looked configured and never spoke.
    # values_only drops the fields the setting's own screen renders as controls. The
    # full form is what the bulk wizard still opens, so nothing is unreachable there.
    fields = [] if values_only else [
        {"label": "Enable TTS (on/off)", "custom_id": "speech_tts_enabled", "default": "on" if current_params.get("speech_tts_enabled", False) else "off", "required": True, "max_length": 10},
    ]
    speed = current_params.get("speech_speed")
    # Each label names the voices it reaches: temperature is sent to Gemini alone, and speed
    # to OpenRouter alone, where most hosts ignore it as well.
    fields += [
        {"label": "Temperature · Gemini voices (0.0 - 2.0)", "custom_id": "speech_temperature", "default": str(current_params.get("speech_temperature", 1.0)), "required": False, "max_length": 5},
        {"label": f"Speed · OpenRouter voices ({SPEECH_SPEED_MIN} - {SPEECH_SPEED_MAX})", "custom_id": "speech_speed", "default": "" if speed is None else str(speed), "required": False, "max_length": 5, "placeholder": "Blank: the model's own pace. Most hosts ignore it."},
    ]
    def parser(v):
        c = {}
        if "speech_tts_enabled" in v:
            c["speech_tts_enabled"] = _pb(v["speech_tts_enabled"])
        c.update(_ranged(v, "speech_temperature", 0.0, 2.0, "Temperature"))
        # A cleared box writes None, which sends no speed -- so blank is a value here.
        c["speech_speed"] = _ranged(v, "speech_speed", SPEECH_SPEED_MIN, SPEECH_SPEED_MAX, "Speed").get("speech_speed")
        return {"config": c}
    return ConfigModal(cog, profile_name, is_borrowed, "Speech Settings", fields, parser, callback, target_user_id)


def ProfileBirthdayModal(cog, profile_name: str, current: Optional[Dict[str, int]], callback=None, target_user_id: Optional[int] = None):
    """A character's birthday, written to its prompts so a borrow reads the original's.

    Day and month are separate boxes, so no date can be read the wrong way round.
    """
    current = valid_birthday(current) or {}
    fields = [
        {"label": "Day", "custom_id": "day", "default": str(current.get("day", "")),
         "required": False, "max_length": 2, "placeholder": "1-31"},
        {"label": "Month", "custom_id": "month",
         "default": MONTH_NAMES[current["month"] - 1] if current.get("month") else "",
         "required": False, "max_length": 9, "placeholder": "March, Mar or 3"},
        {"label": "Year (optional)", "custom_id": "year", "default": str(current.get("year", "")),
         "required": False, "max_length": 4, "placeholder": "Gives the character an age to turn"},
    ]

    def parser(v):
        # None clears it: every box left blank.
        return {"prompts": {"birthday": parse_birthday(v["day"], v["month"], v["year"], allow_year=True)}}
    return ConfigModal(cog, profile_name, False, "Character Birthday", fields, parser, callback, target_user_id)

#: Tab order for ProfileManageView's nav bar. "persona" is hidden for borrowed profiles,
#: and any tab whose every row is owner-only drops out on one the same way -- which is
#: what hides "training" there, rather than a second rule naming it.
#:
#: "images" and "audio" were one "media" tab. Nothing a character draws shares a setting
#: with how it sounds, and the combined tab ran to seven rows whose halves were reached
#: by scrolling past each other. "misc" is the catch-all Home was becoming: Home is the
#: operations on the profile itself, so the rows that are neither identity nor an
#: operation sit apart from Delete rather than above it.
PROFILE_TABS = ("home", "persona", "params", "tools", "images", "audio", "memory",
                "training", "sharing", "misc")

#: Each category's line in the dashboard's "What would you like to do?" dropdown (100 characters
#: at most). Home is not offered there: it is always on the panel.
TAB_ABOUT = {
    "persona": "Who the character is, how it looks, its birthday",
    "params": "Models, how random its replies are, how hard it thinks",
    "tools": "Web search, links, timezone, typing, neuro engine",
    "images": "Whether it draws pictures, and how",
    "audio": "Whether it speaks aloud, and in what voice",
    "memory": "What it remembers, and how it recalls it",
    "training": "Example replies, style guide and lorebook",
    "sharing": "The Public Library, shares, clones and borrowers",
    "misc": "Error message, typing placeholder, line spacing",
}

#: Tab buttons to an action row, for the bulk wizard's strips: Discord's own limit, and its
#: two strips share it so they cannot wrap differently.
_TAB_BUTTONS_PER_ROW = 5

class _Bulk:
    """How one PROFILE_ACTIONS row behaves in the bulk manager.

    BulkManageView used to carry its own hand-written list of ~20 SelectOptions and a
    parallel `elif` chain, which is exactly the shape `_Action` was introduced to kill
    for the single-profile dashboard. The two drifted: Speech & Voice, Custom Error
    Message, LTM Auto-Creation and the whole Persona tab were reachable for one profile
    and unreachable for forty. Declaring the bulk behaviour beside the single-profile
    behaviour means a new setting cannot be added to one and forgotten in the other.

    `scope` is "all" (personal + borrowed) or "personal"; prompts live only on profiles
    the user owns, so anything writing them must be personal-only or it silently no-ops
    on the borrowed half of the selection.

    `destructive` carries the row's warning into the review step, which turns red and
    names the profile count before anything is written. Reserved for the rows that
    overwrite authored content rather than flipping a setting -- restoring forty
    personas by hand is not an undo.

    `terminal` marks the two rows that are not settings at all: deleting profiles and
    wiping LTM or training data. Everything else reduces to merging into a config or
    prompts dict and can therefore be staged alongside anything else; these two remove
    files, so they run on their own and refuse to share a pass with staged edits.

    `keys` / `prompt_keys` name what the row writes, which is what makes it copyable
    from an anchor profile: the inherit step reads exactly these keys off the anchor
    rather than needing a second table of its own. They are checked against what the
    row's own handler actually stages, so a modal that grows a field and forgets to
    declare it fails the suite instead of silently dropping out of every copy. A row
    with neither is not offered for copying.
    """

    __slots__ = ("run", "scope", "destructive", "terminal", "warning", "description",
                 "label", "keys", "prompt_keys", "needs")

    def __init__(self, run, *, scope="all", destructive=False, terminal=False,
                 warning=None, description=None, label=None, keys=(), prompt_keys=(), needs=()):
        self.run = run
        self.scope = scope
        self.destructive = destructive
        self.terminal = terminal
        self.warning = warning
        self.description = description
        self.label = label
        self.keys = tuple(keys)
        self.prompt_keys = tuple(prompt_keys)
        #: Config keys that must already be staged before the row is offered: a value that
        #: only means something against another setting waits for that setting.
        self.needs = tuple(needs)

    @property
    def copyable(self) -> bool:
        return bool(self.keys or self.prompt_keys)

    @property
    def include_borrowed(self) -> bool:
        return self.scope == "all"


class _Toggle:
    """A boolean a function screen flips with one click.

    A two-option select would cost two interactions to say the same thing, so toggles
    stay buttons. `read` and `to_payload` exist for the settings whose stored shape is
    not a bare bool -- thinking_summary_visible is the string "on"/"off", and url_mode
    has to drag its legacy companion flag along with it.
    """

    __slots__ = ("key", "label", "read", "to_payload")

    def __init__(self, key, label, *, read=None, to_payload=None):
        self.key = key
        self.label = label
        self.read = read or (lambda config: bool(config.get(key, False)))
        self.to_payload = to_payload or (lambda on: {key: on})


class _Choice:
    """A fixed set of values a function screen picks with a select.

    Every one of these was a free-text field in a modal, validated only on submit:
    "lexical", "session", "strict", "native", "mention_reply" all had to be spelled
    correctly with nothing on screen saying what the alternatives were. A select cannot
    be misspelled and shows the options and the current value at once.

    `options` are (label, value) or (label, value, description).
    """

    __slots__ = ("key", "label", "options", "read", "to_payload", "placeholder")

    def __init__(self, key, label, options, *, read=None, to_payload=None, placeholder=None):
        self.key = key
        self.label = label
        self.options = tuple(options)
        self.read = read or (lambda config: config.get(key))
        self.to_payload = to_payload or (lambda value: {key: value})
        self.placeholder = placeholder or f"{label}..."


class _Screen:
    """One setting's own screen: its controls, and the modal holding its free values.

    Declared on the `_Action` beside the row that opens it, for the same reason `render`
    and `bulk` are. Discord has no numeric or paragraph control outside a modal, so a
    screen carries selects and buttons for everything enumerable and hands the rest to
    `modal` behind an Edit button -- the split is a platform constraint, not a
    preference. A row with no `_Screen` keeps whatever it did before: the model, voice,
    image-output and timezone pickers are already purpose-built screens, and the
    operations (rename, duplicate, delete, the data managers) are not settings at all.
    """

    __slots__ = ("controls", "modal", "modal_label", "note", "when", "always")

    def __init__(self, *controls, modal=None, modal_label="Edit values…",
                 note=None, when=None, always=1):
        self.controls = tuple(controls)
        self.modal = modal
        self.modal_label = modal_label
        #: Text, or `(cog, owner_id) -> text` for a note naming something the operator
        #: can change.
        self.note = note
        #: Config predicate for a screen behind an on switch. While it is false the
        #: screen offers only its first control -- that switch -- and Back: a speed or a
        #: scope for a feature that is off is a setting nothing reads.
        self.when = when
        #: How many leading controls stay while `when` is false: more than one where a
        #: second switch stands on its own (Bonds, beside the Neuro Engine).
        self.always = always

    @property
    def choices(self):
        return tuple(c for c in self.controls if isinstance(c, _Choice))

    @property
    def toggles(self):
        return tuple(c for c in self.controls if isinstance(c, _Toggle))


def _write_profile_config(cog, user_id: str, profile_name: str, is_borrowed: bool,
                          updates: Dict[str, Any]) -> bool:
    """Merge `updates` into a profile's config and drop any live model built from it.

    The invalidation is what makes a setting take effect mid-session: a cached model
    instance carries the system instruction and sampling parameters it was built with.
    """
    target = cog.profile_manager._get_profile_config(user_id, profile_name, is_borrowed)
    if target is None:
        return False
    target.update(updates)
    cog.profile_manager._save_profile_config(user_id, profile_name, target, is_borrowed)

    invalidate_model_cache(cog, user_id, profile_name)
    return True


class _Action:
    """One row of ProfileManageView's dropdown.

    Label, description, visibility and handler used to live ~200 lines apart: the
    SelectOption was built in a 135-line `_build_view`, and its behaviour sat in a
    51-branch `elif` chain in `dropdown_callback`. Adding an action meant editing both,
    and reordering one silently desynchronised them. Here a row is one declaration.

    `gate` is an optional predicate on the view; a row with no gate is always shown.
    `label` may be a callable for the rows whose wording depends on the profile.

    `menu_label` is the wording used by the documentation menu map, which is rendered
    from this table with no view to evaluate a callable `label` against. Required only
    for the rows whose `label` is callable; everywhere else the static label is used.

    `bulk` is an optional `_Bulk` describing the same setting applied to many profiles
    at once. Rows with no `bulk` are the ones that cannot mean anything in bulk -- a
    rename, a duplicate, or an item-by-item data editor.

    `render` is how this row shows up on the dashboard embed: a callable taking the
    render context and returning `(field_name, field_value, inline)`, or None to
    contribute no field. It lives here for the same reason `bulk` does -- a setting
    that gains an action and a bulk form but no dashboard line is exactly the drift
    this table exists to make impossible, and the embed used to be a 170-line wall
    maintained in a different file from the actions it described.
    """

    __slots__ = ("value", "tab", "label", "description", "gate", "run", "_menu_label",
                 "render", "screen", "bulk")

    def __init__(self, value, tab, label, description, run, gate=None, menu_label=None,
                 render=None, screen=None,
                 bulk=None):
        self.value = value
        self.tab = tab
        self.label = label
        self.description = description
        self.run = run
        self.gate = gate
        self._menu_label = menu_label
        self.render = render
        self.screen = screen
        self.bulk = bulk

    def bulk_label(self) -> str:
        """Wording for the bulk dropdown, which has no view to resolve a callable label."""
        if self.bulk is not None and self.bulk.label:
            return self.bulk.label
        return self.menu_label

    def bulk_description(self) -> str:
        if self.bulk is not None and self.bulk.description:
            return self.bulk.description
        return self.description

    @property
    def menu_label(self) -> str:
        """View-independent wording for the generated menu map."""
        if self._menu_label:
            return self._menu_label
        if callable(self.label):
            # A callable label with no menu_label is a bug in the table, but the map
            # is documentation -- degrade to the action key rather than raising.
            return self.value.replace("_", " ").title()
        return self.label

    def visible(self, view) -> bool:
        return self.gate is None or self.gate(view)

    def option(self, view) -> discord.SelectOption:
        label = self.label(view) if callable(self.label) else self.label
        return discord.SelectOption(label=label, value=self.value, description=self.description)


def _modal(factory_name: str, *, pass_borrowed: bool = True):
    """Handler for the dominant shape: open a settings modal, refresh the dashboard.

    The modal factories all take (cog, profile_name, current_params[, is_borrowed],
    callback, target_user_id); the two that predate `is_borrowed` opt out.

    Named rather than passed by reference because the table is defined above the
    factories it points at, so the lookup has to happen at click time.
    """
    async def run(view, interaction, profile):
        args = [view.cog, view.profile_name, profile]
        if pass_borrowed:
            args.append(view.is_borrowed)
        await interaction.response.send_modal(
            globals()[factory_name](*args, callback=view._refresh_dashboard,
                                    target_user_id=view.user_id))
    return run


def _open_screen(action_value: str):
    """Row handler that swaps the dashboard onto that setting's own screen.

    Named by value rather than closing over the `_Action` because the table is defined
    below the rows it points at -- the same reason `_modal` looks its factory up at
    click time.
    """
    async def run(view, interaction, profile):
        action = PROFILE_ACTIONS_BY_VALUE[action_value]
        screen = ProfileFunctionView(view, action)
        await interaction.response.edit_message(view=screen.framed(await screen.embed()))
    return run


# _toggle and _cycle lived here. Every row that used them now declares a `_Screen`
# instead: the toggles became buttons that say which way they will go, and the two
# cyclers became selects. A cycle was the worst of the three -- reaching RAG from Off
# took two clicks through a Native setting that silently does nothing on OpenRouter,
# with no screen anywhere saying so.


def _method(name: str, *args, wants_profile: bool = False, wants_borrowed: bool = False):
    """Handler that defers to one of the view's own `_handle_*` / `_act_*` methods.

    `wants_profile` / `wants_borrowed` append the view state those older handlers take
    positionally, ahead of any literal `args` declared in the table.
    """
    async def run(view, interaction, profile):
        extra = []
        if wants_profile:
            extra.append(profile)
        if wants_borrowed:
            extra.append(view.is_borrowed)
        await getattr(view, name)(interaction, *extra, *args)
    return run


# --- Bulk handlers -------------------------------------------------------------
#
# The bulk counterparts of _modal / _toggle / _cycle above. Each returns a coroutine
# taking (wizard, interaction), and its only job is to collect a value: which profiles
# receive it was settled two steps earlier, and whether the write needs confirming is
# settled two steps later. A handler ends by staging into the wizard's changeset, not
# by writing anything.

def _bulk_modal(factory_name: str, *, action_key: str = "update_config",
                pass_borrowed: bool = True, seed=None):
    """Open a settings modal in BULK_APPLY mode, then stage what it parsed.

    The modal factories short-circuit on the sentinel profile name "BULK_APPLY" and
    hand their parsed payload to `callback` instead of writing it, so the bulk flow
    reuses the exact fields and validation the single-profile flow uses -- the two
    cannot drift, because there is only one of them.

    `seed` supplies the third positional argument for the factories that read it as
    something other than a config dict; ProfileLTMSummarizationModal takes an
    instruction *string* there and feeds it straight to a TextInput default, so the
    empty dict every other factory tolerates is not valid for it. Callable so a
    default can be resolved against the live cog rather than at import time.
    """
    async def run(wizard, interaction):
        # Captured now rather than read back off the wizard on submit: the user can
        # page around the panel while the modal is open, and the payload belongs to
        # the row that opened it.
        action_value = wizard.current_action.value

        async def modal_callback(i: discord.Interaction, params: Dict):
            if action_key == "update_both":
                config = params.get("config") or {}
                prompts = params.get("prompts") or {}
            elif action_key == "update_prompts":
                config, prompts = {}, (params.get("prompts") or {})
            else:
                config, prompts = (params.get("config") or {}), {}
            await wizard._stage_from_modal(i, action_value, config, prompts)

        current = seed(wizard.cog) if callable(seed) else ({} if seed is None else seed)
        args = [wizard.cog, "BULK_APPLY", wizard.modal_seed(current)]
        if pass_borrowed:
            args.append(False)
        await interaction.response.send_modal(
            globals()[factory_name](*args, callback=modal_callback,
                                    target_user_id=interaction.user.id))
    return run


def _bulk_choice(placeholder: str, choices, *, to_payload):
    """A fixed set of options, chosen once and staged for every selected profile.

    `choices` is a sequence of (label, value[, description]); `to_payload` maps the
    chosen value to the config keys it writes. Rendered as a step of the wizard rather
    than as a dropdown bolted onto the profile picker, which is where it used to live
    -- and where every rebuild of that picker deleted it.
    """
    async def run(wizard, interaction):
        action = wizard.current_action
        opts = []
        for c in choices:
            label, value = str(c[0]), str(c[1])
            desc = str(c[2]) if len(c) > 2 else None
            opts.append(discord.SelectOption(label=label[:100], value=value,
                                             description=desc[:100] if desc else None))
        wizard._open_choice(
            action.value, placeholder, opts,
            lambda w, v: w._stage_change(action.value, config=to_payload(v)))
        await wizard.refresh(interaction)
    return run


def _bulk_grounding():
    """Grounding's bulk step: the mode, then -- for Web Search -- its Search Engine, staged
    together. The step shows one select, so the first pick opens the second; both hosts
    (the wizard and Override Defaults) rebuild the step after `on_pick`, which is the chain.
    """
    def options(rows):
        return [discord.SelectOption(label=label[:100], value=value, description=desc[:100])
                for label, value, desc in rows]

    async def run(host, interaction):
        action = host.current_action

        def pick_mode(h, mode):
            if mode not in ("tool", "rag"):
                h._stage_change(action.value, config={"grounding_mode": mode})
                return
            h._open_choice(action.value, "Select Search Engine...", options(_SEARCH_ENGINES),
                           lambda h2, engine: h2._stage_change(action.value, config={
                               "grounding_mode": mode, "grounding_search_engine": engine}))

        host._open_choice(action.value, "Select Grounding Mode...",
                          options(_GROUNDING_BULK_MODES), pick_mode)
        await host.refresh(interaction)
    return run


def _bulk_sub(view_factory: str):
    """Bulk rows that need a picker of their own, or that act rather than stage.

    Models and timezone have too many controls to sit inside the action step; delete
    and data-reset are not settings at all. Both kinds swap onto the wizard's own
    message and carry a Back button, so the flow never leaves the panel it began in --
    which is the difference between a step and a dead ephemeral message with a fresh
    one stacked under it.
    """
    async def run(wizard, interaction):
        sub = globals()[view_factory](wizard)
        await interaction.response.edit_message(view=sub.framed(sub.embed()))
    return run


def _bulk_method(name: str):
    """Bulk row that defers to one of BulkManageView's own methods."""
    async def run(wizard, interaction):
        await getattr(wizard, name)(interaction)
    return run


# Gates. Named rather than inlined as lambdas so the table below reads as data.
def _own(view):        return not view.is_borrowed
def _own_not_mod(view): return not view.is_borrowed and not view.is_mod_view
# A System profile is everyone's already: there is nobody to offer it to.
def _shareable(view):  return _own_not_mod(view) and not view.is_system
def _to_system(view):
    return (not view.is_borrowed and not view.is_mod_view
            and view.original_interaction.user.id == int(defaultConfig.DISCORD_OWNER_ID)
            and not view.is_system)
def _to_personal(view):
    return (not view.is_borrowed and not view.is_mod_view
            and view.original_interaction.user.id == int(defaultConfig.DISCORD_OWNER_ID)
            and view.is_system)


# Config gates. A row whose feature is off, or whose provider ignores it, is a setting
# nothing reads, so it waits for the feature. `view.config` is read once per
# `_build_view`; the two plain predicates also serve as screens' `when`.
def _images_on(config): return bool(config.get("image_generation_enabled"))
def _tts_on(config):    return bool(config.get("speech_tts_enabled"))
def _providers(view, key):
    """Every provider `key`'s chain can reach."""
    primary, rest = view.cog.api_service.model_chain(view.config, key, view.user_id)
    return {model_provider(m) for m in (primary, *rest)}
def _images(view): return _images_on(view.config)
def _voice(view):  return _tts_on(view.config)
# OpenRouter image models take no sampling; language and the Director's Desk reach
# Gemini voices only; Google ignores the advanced sampling keys.
def _gemini_images(view):
    return _images(view) and "gemini" in _providers(view, "image_generation_model")
def _gemini_tts(view): return _voice(view) and "gemini" in _providers(view, "speech_model")
def _own_gemini_tts(view): return _own(view) and _gemini_tts(view)
def _not_google(view): return bool(_providers(view, "primary_model") - {"gemini"})
def _own_ltm_creating(view): return _own(view) and bool(view.config.get("ltm_creation_enabled"))


# --- Dashboard field renderers ------------------------------------------------
#
# One per setting, declared beside the action that changes it and pulled into the
# embed by tab. The embed used to be a single 170-line block in ProfileManager that
# rendered every group on every repaint regardless of which tab the view was on, so
# the Tools tab showed you Top-K and the Params tab showed you hormone levels.
#
# Each takes the render context ProfileDashboard._build_profile_embed assembles and
# returns (name, value, inline) or None. Returning None omits the field entirely,
# which is how a row says "nothing to report here" -- see the persona sections.

_ON = "**`ON`**"
_OFF = "`OFF`"


def _flag(value) -> str:
    return _ON if value else _OFF


def _mode_display(mode: str) -> str:
    """Label for an already-resolved off/native/rag URL mode. The legacy encodings are
    folded in by helpers.resolve_url_mode, which every reader of that setting goes
    through.

    Grounding has four modes whose stored and shown names disagree, so it goes through
    `helpers.grounding_mode_display` instead and this is the URL setting's alone."""
    return {"off": _OFF, "native": "**`NATIVE`**", "rag": "**`RAG`**"}.get(mode, _OFF)


_grounding_mode = resolve_grounding_mode
_url_mode = resolve_url_mode








#: Stands in for "send no mediaResolution at all" wherever a Discord select needs a
#: non-empty option value. Never stored: `to_payload` maps it back to "".
_MEDIA_RES_DEFAULT = "__model_default__"


def _render_media_resolution(ctx):
    stored = str(ctx["config"].get("media_input_resolution") or "")
    label = next((l for v, l, _d in MEDIA_RESOLUTIONS if v == stored), "Model default")
    return "Media Input Resolution", f"Resolution: `{label}`", True


def _describer_chain(cog, owner_id) -> List[str]:
    """The models `simulated` hands this owner's attachments to, in order."""
    side = cog.user_settings.effective_provider(owner_id)
    return [m for m in (system_model(cog, k, side) for k in DESCRIBER_KEYS) if is_real_model(m)]


def _render_unreadable_media(ctx):
    mode = resolve_unreadable_media_mode(ctx["config"])
    label = next((l for v, l, _d in UNREADABLE_MEDIA_MODES if v == mode), "Off")
    return "Unreadable Attachments", f"Mode: `{label}`", True


#: Discord's cap on the options in one select.
_SELECT_MAX_OPTIONS = 25


def _select_chunks(options):
    """`options` in the runs Discord renders: 25 to a select, a longer list continuing in
    another select on the next row."""
    return [options[i:i + _SELECT_MAX_OPTIONS]
            for i in range(0, len(options), _SELECT_MAX_OPTIONS)] or [options]


#: The Language picker's "send nothing" row. Discord rejects an empty option value, so it
#: travels as a sentinel, as `_MEDIA_RES_DEFAULT` does.
_SPEECH_LANGUAGE_AUTO = "__auto__"
_SPEECH_LANGUAGE_CHOICES = (
    (("Auto-detect", _SPEECH_LANGUAGE_AUTO, "Send no language: the model detects it from the text."),)
    + tuple((name, code, code) for code, name in SPEECH_LANGUAGES))


def _speech_language_payload(value):
    return {"speech_language": "" if value == _SPEECH_LANGUAGE_AUTO else value}


def _speech_language_name(config) -> str:
    code = config.get("speech_language") or ""
    return SPEECH_LANGUAGE_NAMES.get(code, code) if code else "Auto-detect"


def _render_speech(ctx):
    config = ctx["config"]
    speed = config.get("speech_speed")
    described = describe_voice_samples(ctx.get("voice_sample"))
    if described:
        sample = f"`{described}`"
    elif ctx.get("is_borrowed"):
        sample = "`None`"
    else:
        sample = "`None` · give it one with `/profile voice_sample`"
    return "Speech TTS", (
        f"Enabled: {_flag(config.get('speech_tts_enabled', False))}\n"
        f"Temperature (Gemini): `{config.get('speech_temperature', 1.0)}`\n"
        f"Speed (OpenRouter): `{speed if speed is not None else 'Model default'}`\n"
        f"Language (Gemini): `{_speech_language_name(config)}`\n"
        f"Voice sample: {sample}"
    ), True


def _render_speech_language(ctx):
    return "TTS Language", f"Language: `{_speech_language_name(ctx['config'])}`", True




def _render_image_toggle(ctx):
    config = ctx["config"]
    return "Image Generation", (
        f"Enabled: {_flag(config.get('image_generation_enabled', False))}\n"
        f"Model: `{config.get('image_generation_model') or NO_FALLBACK}`"
    ), True




def _render_grounding(ctx):
    config = ctx["config"]
    shown = grounding_mode_display(config)
    if _grounding_mode(config) in ("tool", "rag"):
        engine = RESEARCH_SEARCH_ENGINES.get(config.get("grounding_search_engine"),
                                             RESEARCH_SEARCH_ENGINES["exa"])
        shown += f"\nSearch Engine: `{engine[1]}`"
    return "Grounding (Web Search)", shown, True


def _render_url(ctx):
    return "URL Context", _mode_display(_url_mode(ctx["config"])), True


def _render_help_mode(ctx):
    return "Help Mode (Guide RAG)", _flag(ctx["config"].get("help_mode_enabled", False)), True


def _render_response_mode(ctx):
    raw = str(ctx["config"].get("response_mode", "regular"))
    return "Response Mode", f"`{raw.replace('_', ' ').title()}`", True


def _typing_mode(config) -> str:
    """Chunking as the pacer reads it: a stored `line`, retired, is Sentence."""
    return "word" if config.get("typing_mode") == "word" else "sentence"


def _render_typing(ctx):
    config = ctx["config"]
    if not config.get("realistic_typing_enabled", False):
        return "Realistic Typing", _OFF, True
    cursor = str(config.get("typing_cursor") or DEFAULT_TYPING_CURSOR).lower()
    if cursor not in TYPING_CURSOR_MODES:
        cursor = DEFAULT_TYPING_CURSOR
    return "Realistic Typing", (
        f"{_ON}\n"
        f"Mode: `{_typing_mode(config)}`\n"
        f"Rate: `{config.get('typing_cps', DEFAULT_TYPING_CPS)}` cps\n"
        f"Max Delay: `{config.get('typing_max_delay', DEFAULT_TYPING_MAX_DELAY)}`s\n"
        f"Cursor: `{cursor}`"
    ), True


def _render_neuro(ctx):
    config = ctx["config"]
    text = _OFF
    if config.get("neuro_engine_enabled", False):
        state = neuro_levels(config)
        text = (f"{_ON}\n"
                f"Dopamine: `{state['dopamine']}`\n"
                f"Cortisol: `{state['cortisol']}`\n"
                f"Oxytocin: `{state['oxytocin']}`\n"
                f"Adrenaline: `{state['adrenaline']}`")
    if config.get("bond_engine_enabled", False):
        held = ctx.get("bonds")
        text += "\nBonds: On" + (f", `{len(held)}` people known\nWith you: "
                                 f"{describe_bond(held.get(_get_user_hash(ctx['owner_id'])), numbers=True)}"
                                 if held is not None else "")
    return "Neuro Engine", text, True












def _render_memory(ctx):
    """The three memory switches and the numbers that govern them, in one field.

    They were two fields and three screens, which is how a profile came to be able to
    write memories with recall depth set to zero and nothing anywhere saying that the
    archive it was filling could never be read back.
    """
    config = ctx["config"]
    every = f"every `{config.get('ltm_creation_interval', 10)}` replies"
    # Resolved, not read: absent means on, so a profile written before the toggle
    # existed reads as what it actually does.
    return "Memory", (
        f"Auto-Creation: {_flag(config.get('ltm_creation_enabled', False))} "
        f"· {'when flagged, or ' if ltm_creation_mode(config) == 'flag' else ''}{every}\n"
        f"Auto-Recall: {_flag(ltm_auto_recall_enabled(config))} "
        f"· `{config.get('ltm_context_size', 3)}` @ `{config.get('ltm_relevance_threshold', 0.75)}`\n"
        f"Memory Search: {_flag(config.get('ltm_recall_tool_enabled', False))}"
    ), True


def _render_stm(ctx):
    config = ctx["config"]
    return "Short-Term Memory", (
        f"Length: `{config.get('stm_length', defaultConfig.CHATBOT_MEMORY_LENGTH)}` turns\n"
        f"Always Read Synopsis: {_flag(always_reads_synopsis(config))}"
    ), True


def _ltm_creation_payload(on: bool) -> Dict[str, Any]:
    """Auto-Creation, and Auto-Recall along with it when it goes on.

    A profile that writes memories nothing will ever read back is not a mode anyone
    chooses deliberately -- it is what you get by finding one of the two switches. The
    reverse is not true: turning creation off leaves recall alone, because the archive
    it has been reading is still there and still worth reading.
    """
    return ({"ltm_creation_enabled": True, "ltm_recall_enabled": True} if on
            else {"ltm_creation_enabled": False})


#: The consolidated memory row in bulk. Eight options rather than four rows of two,
#: because one `_Action` carries one select -- and the alternative, three rows on the
#: dashboard and three in the wizard, is what this row was built to stop.
#:
#: "creation_on" carries recall with it, exactly as the toggle does. A bulk apply that
#: disagreed with the single-profile screen about what a switch means is the drift the
#: whole table exists to prevent.
_MEMORY_BULK_PAYLOADS = {
    "creation_on": {"ltm_creation_enabled": True, "ltm_recall_enabled": True},
    "creation_off": {"ltm_creation_enabled": False},
    "recall_on": {"ltm_recall_enabled": True},
    "recall_off": {"ltm_recall_enabled": False},
    "search_on": {"ltm_recall_tool_enabled": True},
    "search_off": {"ltm_recall_tool_enabled": False},
    "mode_interval": {"ltm_creation_mode": "interval"},
    "mode_flag": {"ltm_creation_mode": "flag"},
}












def _render_generation_visual(ctx):
    config = ctx["config"]
    return "Generation Visual", f"Placeholder: {config.get('placeholder_emoji') or '`Default`'}", True


def _gap_choice(key, label, where):
    """One end of a reply on the Line Spacing screen. A stored value the remover does not
    know behaves as `merge`, so the select shows it as that."""
    return _Choice(key, label,
                   (("Merge", "merge", f"No gap {where}."),
                    ("Keep if written", "keep", f"Leave a gap the model wrote {where}; add none."),
                    ("Always apart", "always", f"Always one blank line {where}.")),
                   read=lambda c: c.get(key) if c.get(key) in LINE_SPACING_GAP_MODES else "merge",
                   placeholder=f"{label}...")




def _subscription_note(note: str, line: str):
    """A screen's `note`, with `line` added where the MimicAI subscription runs: a self-host
    never mentions it."""
    return lambda cog, _owner_id: note + ("\n" + line if cog.subscriptions.enabled else "")


#: Each mode's options, shared by the setting's own screen and its bulk step so the two
#: cannot describe them differently. The bulk copies were bare (label, value) pairs.
#:
#: Web Search is two stored values ("tool", "rag"), so its screen picks the mode and then
#: the timing, and the bulk step -- one select at a time -- offers each timing as a row of
#: its own, then the engine (`_bulk_grounding`).
_GROUNDING_MODES = (
    ("Off", "off", "No web search."),
    ("Native", "native", "The model's own built-in search. Google or OpenRouter."),
    ("Web Search", "tool", "A background model searches and reports back. Generally cheaper than Native."))
_GROUNDING_TIMINGS = (
    (GROUNDING_TIMING_LABELS["tool"], "tool", "Only when a reply turns on a fact. Most turns cost nothing."),
    (GROUNDING_TIMING_LABELS["rag"], "rag", "A model reads the chat each round and decides. A call every round."))
_GROUNDING_BULK_MODES = _GROUNDING_MODES[:2] + tuple(
    (f"Web Search: {label}", value, desc) for label, value, desc in _GROUNDING_TIMINGS)
_SEARCH_ENGINES = tuple((label, key, desc) for key, (_p, label, desc) in RESEARCH_SEARCH_ENGINES.items())
_URL_MODES = (
    ("Off", "off", "Links posted in chat are ignored."),
    ("Native", "native", "The model's own provider opens links. Google or OpenRouter."),
    ("RAG", "rag", "The bot downloads the page itself. Works on any provider."))
_RESPONSE_MODES = (
    ("Regular", "regular", "Post as a normal message."),
    ("Mention", "mention", "Mention the user who triggered the reply."),
    ("Reply", "reply", "Reply to the triggering message."),
    ("Mention + Reply", "mention_reply", "Reply to the message and mention its author."))

#: The dropdown, in render order, grouped by tab. Order within a tab is the order the
#: user sees, so rows must not be resorted.
PROFILE_ACTIONS = (
    # --- Home ---
    _Action("rename", "home", "Rename Profile", "Change the local name of this profile.",
            _method("_handle_rename")),
    _Action("duplicate", "home", "Duplicate Profile", "Create a new profile from a copy of this one.",
            _method("_handle_duplicate"), _own),
    # Copy-to-System acts on behalf of the profile's owner -- _handle_convert_copy reads
    # i.user.id -- so it stays owner-only rather than being silently wrong under /mod.
    _Action("convert_to_system", "home", "Copy to System Profile", "Create a global System Profile copy from this profile.",
            _method("_handle_convert_copy", True), _to_system),
    _Action("convert_to_personal", "home", "Copy to Personal Profile", "Create a Personal Profile copy from this System Profile.",
            _method("_handle_convert_copy", False), _to_personal),
    # One row where there were several: clearing a verdict and the like answer "why can
    # this profile not do X", and as bare dropdown rows none of them said what X was. They
    # live inside the Content Safety dashboard, next to the rating that explains them. No
    # bulk row: nothing about a rating is the owner's to set.
    _Action("content_safety", "home", "Content Safety",
            "View this profile's content rating and what it allows.",
            _method("_handle_content_safety")),
    _Action("delete", "home",
            lambda v: "Remove Borrowed Profile" if v.is_borrowed else "Delete Profile",
            "Permanently remove this profile and its data.",
            _method("_handle_delete"),
            menu_label="Delete Profile / Remove Borrowed Profile",
            bulk=_Bulk(_bulk_sub("BulkDeleteView"), scope="all", terminal=True,
                       label="Delete Profiles",
                       description="Permanently delete the selected profiles.")),

    # --- Persona (tab hidden entirely for borrowed profiles) ---
    _Action("edit_persona", "persona", "Persona", "The character, backstory, traits, likes and dislikes it is written from.",
            _method("_act_edit_persona", wants_profile=True),
            bulk=_Bulk(_bulk_method("_bulk_edit_persona"), scope="personal", destructive=True,
                       prompt_keys=("persona",),
                       description="Overwrite character, backstory, traits, likes and dislikes.",
                       warning="Replaces every selected profile's **character, backstory, traits, likes "
                               "and dislikes** with what you typed; blank sections are cleared. Each "
                               "keeps its own appearance. Not recoverable.")),
    _Action("edit_instructions", "persona", "Instructions", "Your own instructions for the character, sent with every reply, plus MimicAI's own guidance.",
            _method("_act_edit_instructions", wants_profile=True),
            bulk=_Bulk(_bulk_method("_bulk_edit_instructions"), scope="personal", destructive=True,
                       prompt_keys=("ai_instructions", *(key for key, *_ in INSTRUCTION_TICKS)),
                       description="Overwrite all four AI instruction parts and the guidance boxes.",
                       warning="Replaces every selected profile's **AI instructions** (all four parts) "
                               "and sets each guidance box as you left it. All four left blank only turns "
                               "the ticked boxes on. Not recoverable.")),
    _Action("view_guidance", "persona", "MimicAI's Guidance",
            "What each of MimicAI's guidance boxes in Instructions adds, and which are on.",
            _method("_act_view_guidance")),
    _Action("edit_appearance", "persona", "Appearance", "The display name and avatar it posts with, and what it looks like.",
            _method("_handle_appearance"), _own),
    # Identity, so it is stored with the persona and a borrow reads the original's. No
    # bulk form: one birthday stamped onto forty characters means nothing.
    _Action("birthday", "persona", "Birthday", "The character's birthday, and the year if it has one.",
            _method("_act_birthday"), _own),

    # --- Params ---
    _Action("models", "params", "Models", "Primary and fallback models for replies, images, speech, memory and its other jobs.",
            _method("_act_models", wants_profile=True),
            bulk=_Bulk(_bulk_sub("ModelApplyView"), scope="all",
                       keys=("primary_model", "fallback_model", "show_fallback_indicator",
                             "image_generation_model", "image_generation_fallback_model",
                             "speech_model", "speech_fallback_model",
                             "grounding_rag_model", "grounding_rag_fallback_model",
                             "ltm_model", "ltm_fallback_model",
                             "ollama_host_url",
                             "openrouter_endpoints", "google_service_tier"))),
    _Action("gen_params", "params", "Generation Parameters", "How random or predictable its replies are: Temperature, Top P and Top K.",
            _modal("ProfileParamsModal"),
            bulk=_Bulk(_bulk_modal("ProfileParamsModal"), scope="all",
                       keys=("temperature", "top_p", "top_k"))),
    _Action("adv_params", "params", "Advanced Parameters", "Repetition penalties, and Min P/Top A to cut unlikely words.",
            _modal("ProfileAdvancedParamsModal"), _not_google,
            bulk=_Bulk(_bulk_modal("ProfileAdvancedParamsModal"), scope="all",
                       keys=("frequency_penalty", "presence_penalty", "repetition_penalty",
                             "min_p", "top_a"))),
    # A purpose-built picker rather than a `_Screen`, for the reason the model, voice
    # and image-output rows already are: the controls change with the slot, and a
    # screen's controls are declared once. The screen it replaces could only ever edit
    # the response slot, which was the whole problem.
    _Action("thinking_params", "params", "Thinking Parameters",
            "How much each model reasons before answering, set per model slot.",
            _method("_act_thinking", wants_profile=True),
            bulk=_Bulk(_bulk_sub("ThinkingApplyView"), scope="all",
                       keys=THINKING_ALL_KEYS)),
    _Action("media_resolution", "params", "Media Input Resolution",
            "How many tokens an image or PDF you send is worth.",
            _open_screen("media_resolution"), render=_render_media_resolution,
            screen=_Screen(
                # Discord rejects an empty option value, so "send nothing" travels as a
                # sentinel and `to_payload` maps it back to the empty string the
                # resolver reads. Same shape as MediaOptionsMixin.AUTO, for the same
                # platform reason.
                _Choice("media_input_resolution", "Input Resolution",
                        tuple((label, value or _MEDIA_RES_DEFAULT, desc)
                              for value, label, desc in MEDIA_RESOLUTIONS),
                        read=lambda c: (str(c.get("media_input_resolution") or "")
                                        or _MEDIA_RES_DEFAULT),
                        to_payload=lambda v: {
                            "media_input_resolution": "" if v == _MEDIA_RES_DEFAULT else v},
                        placeholder="Input media resolution..."),
                note="-# What reading media **you send** costs; the Images tab sets what it "
                     "draws. Google uses it exactly; OpenRouter rounds to `low` or `high`."),
            bulk=_Bulk(_bulk_choice(
                           "Select input media resolution...",
                           [(label, value or _MEDIA_RES_DEFAULT, desc)
                            for value, label, desc in MEDIA_RESOLUTIONS],
                           to_payload=lambda v: {
                               "media_input_resolution": "" if v == _MEDIA_RES_DEFAULT else v}),
                       scope="all",
                       keys=("media_input_resolution",))),
    _Action("unreadable_media", "tools", "Unreadable Attachments",
            "Whether a cheap model describes an image, audio or video file for it, and when.",
            _open_screen("unreadable_media"), render=_render_unreadable_media,
            screen=_Screen(
                _Choice("unreadable_media_mode", "Unreadable Attachments",
                        tuple((label, value, desc) for value, label, desc in UNREADABLE_MEDIA_MODES),
                        read=lambda c: resolve_unreadable_media_mode(c),
                        placeholder="What to do with an unreadable attachment..."),
                note=lambda cog, owner_id: (
                    "**Off** and **On** reach a file only once **both** this profile's models "
                    "refuse it, so a profile whose fallback can see images never gets there. "
                    "Either way the character is told the filename and that it cannot read "
                    "the file, instead of falling silent for the round.\n\n"
                    "**On** has " + " \u2192 ".join(
                        f"`{clean_model_name(model)}`" for model in _describer_chain(cog, owner_id))
                    + " read it first, each only if the one before cannot, and writes the "
                    "description into this profile's prompt only -- nobody else at the "
                    "table sees it. One call per round however many characters need it. "
                    "With no key for any of them, the profile behaves as `Off`.\n\n"
                    "**Always On** does that for every image, audio and video file, before "
                    "the first request, and sends the description in the file's place, "
                    "whether or not the model could have read it. Replying to a picture "
                    "reads it again by the question. It costs a call whenever a file is "
                    "posted, and the file goes to the models above, not only this "
                    "profile's. If they cannot read it, the profile is sent the file as "
                    "it came.")),
            bulk=_Bulk(_bulk_choice(
                           "Select unreadable-attachment handling...",
                           [(label, value, desc) for value, label, desc in UNREADABLE_MEDIA_MODES],
                           to_payload=lambda v: {"unreadable_media_mode": v}),
                       scope="all",
                       keys=("unreadable_media_mode",))),
    # --- Tools ---
    _Action("grounding", "tools", "Grounding (Web Search)",
            "Whether and how it searches the web: Off, Native or Web Search.",
            _open_screen("grounding"), render=_render_grounding,
            # Web Search is stored as "tool" (the character calls `search_web`) or "rag" (a
            # gate model before every round) -- see GROUNDING_MODE_LABELS. The mode select
            # reads both as "tool", and picking what a select already reads writes nothing
            # (`_choice_callback`), so choosing Web Search again keeps the timing.
            screen=_Screen(
                _Choice("grounding_mode", "Grounding", _GROUNDING_MODES,
                        read=lambda c: "tool" if _grounding_mode(c) == "rag" else _grounding_mode(c),
                        placeholder="Grounding mode..."),
                _Choice("grounding_mode", "When to search", _GROUNDING_TIMINGS,
                        read=_grounding_mode, placeholder="When to search..."),
                _Choice("grounding_search_engine", "Search Engine", _SEARCH_ENGINES,
                        read=lambda c: (c.get("grounding_search_engine")
                                        if c.get("grounding_search_engine") in RESEARCH_SEARCH_ENGINES
                                        else "exa"),
                        placeholder="Search engine..."),
                when=lambda c: _grounding_mode(c) in ("tool", "rag"),
                note=_subscription_note(
                    "-# **Web Search** has a background model search and report back. **When the "
                    "character asks** costs nothing on turns nobody searches; **Before every round** "
                    "pays a call each round to decide, and is the only timing an Ollama model can use.\n"
                    "-# **Search Engine** is OpenRouter's: a Google Grounding Summariser searches with "
                    "Google. **Native** uses the model's own built-in search (on OpenRouter, Exa for a "
                    "model with none). Images have their own setting in **Image Output**.",
                    "-# Web searches cost a lot of a MimicAI subscription's allowance, Native's "
                    "the most, and **Before every round** a call every round.")),
            bulk=_Bulk(_bulk_grounding(), scope="all", label="Grounding Mode",
                       keys=("grounding_mode", "grounding_search_engine"))),
    _Action("url_toggle", "tools", "URL Context Fetching", "Whether it reads links posted in chat: Off, Native or RAG.",
            _open_screen("url_toggle"), render=_render_url,
            # url_fetching_enabled is the legacy flag `resolve_url_mode` falls back to
            # where url_mode is absent. It moves with url_mode -- on the screen as well as
            # in bulk -- so the two never disagree on disk.
            screen=_Screen(_Choice(
                "url_mode", "URL Context", _URL_MODES, read=_url_mode,
                to_payload=lambda v: {"url_mode": v, "url_fetching_enabled": v == "rag"},
                placeholder="URL context mode..."),
                note="-# **RAG** reads up to two links typed in each message, up to about 4,000 "
                     "tokens of page each, re-sent with every reply while that message is in "
                     "Short-Term Memory. No model call.\n"
                     "-# **Native** lets the provider open links itself: Google's URL context or "
                     "OpenRouter's web fetch. Some Google models drop it while Web Search grounding or "
                     "Memory Search is on."),
            bulk=_Bulk(_bulk_choice("Select URL Mode...", _URL_MODES,
                                    to_payload=lambda v: {"url_mode": v,
                                                          "url_fetching_enabled": v == "rag"}),
                       scope="all", label="URL Context Mode",
                       keys=("url_mode", "url_fetching_enabled"))),
    _Action("cycle_response", "tools", "Response Mode", "How a reply attaches to your message: plain, mention, reply or both.",
            _open_screen("cycle_response"), render=_render_response_mode,
            screen=_Screen(_Choice(
                "response_mode", "Response Mode", _RESPONSE_MODES,
                read=lambda c: c.get("response_mode", "regular"),
                placeholder="Response mode..."),
                note="-# Changes only how a reply is posted, not whether one comes. How often a "
                     "character answers is its Chance, in `/session` → Reactivity."),
            bulk=_Bulk(_bulk_choice("Select Response Mode...", _RESPONSE_MODES,
                                    to_payload=lambda v: {"response_mode": v}),
                       scope="all", keys=("response_mode",))),
    # Time awareness is always on, so the zone is the whole setting and the row opens its
    # picker directly. The on/off toggle that used to sit on a screen here is retired with
    # `time_tracking_enabled`, which nothing reads any more.
    _Action("time", "tools", "Timezone", "The timezone the character's clock runs on.",
            _method("_handle_timezone", wants_profile=True, wants_borrowed=True),
            bulk=_Bulk(_bulk_sub("BulkTimezoneView"), scope="all", keys=("timezone",))),
    _Action("typing", "tools", "Realistic Typing", "Types a reply out at a set speed instead of posting it at once.",
            _open_screen("typing"), render=_render_typing,
            screen=_Screen(
                _Toggle("realistic_typing_enabled", "Realistic Typing"),
                _Choice("typing_mode", "Chunking",
                        (("Sentence", "sentence", "A sentence or a line at a time, as written."),
                         ("Word", "word", "A few words at a time, as the speed allows.")),
                        read=_typing_mode,
                        placeholder="Chunking mode..."),
                _Choice("typing_cursor", "Cursor",
                        (("Below the text", "below", TYPING_CURSOR_NOTES["below"]),
                         ("After the last word", "after", TYPING_CURSOR_NOTES["after"]),
                         ("In front of the text", "prefix", TYPING_CURSOR_NOTES["prefix"]),
                         ("Off", "off", TYPING_CURSOR_NOTES["off"])),
                        read=lambda c: (str(c.get("typing_cursor") or DEFAULT_TYPING_CURSOR).lower()
                                        if str(c.get("typing_cursor") or DEFAULT_TYPING_CURSOR).lower()
                                        in TYPING_CURSOR_MODES else DEFAULT_TYPING_CURSOR),
                        placeholder="Typing cursor..."),
                modal="ProfileTypingSettingsModal", modal_label="Edit speed…",
                when=lambda c: bool(c.get("realistic_typing_enabled")),
                note="-# A sentence takes its length ÷ **characters per second**, from 0.5 s "
                     "up to the **max delay**. The message is edited once a second at most, so at a "
                     "fast speed a few sentences appear at once. On a model that streams, typing "
                     "starts while the reply is still being written. The cursor is this profile's "
                     "placeholder emoji, and the last edit removes it."),
            bulk=_Bulk(_bulk_modal("ProfileTypingSettingsModal"), scope="all",
                       keys=("realistic_typing_enabled", "typing_mode", "typing_cps",
                             "typing_max_delay", "typing_cursor"))),
    _Action("neuro", "tools", "Neuro-Endocrine Engine", "Simulated hormonal states for changing emotions, and feelings about each person.",
            _open_screen("neuro"), render=_render_neuro,
            screen=_Screen(_Toggle("neuro_engine_enabled", "Neuro Engine"),
                           _Toggle("bond_engine_enabled", "Bonds"),
                           modal="ProfileNeuroModal", modal_label="Edit hormones…",
                           when=lambda c: bool(c.get("neuro_engine_enabled")), always=2,
                           note="-# **Neuro Engine**: four levels from 0 to 100 (dopamine, cortisol, "
                                "oxytocin, adrenaline) that each reply updates and the next reads, "
                                "so moods carry over, easing halfway back to its resting levels "
                                f"every {NEURO_HALF_LIFE_HOURS} hours. **Edit hormones…** sets the "
                                "resting levels and puts the mood back on them.\n"
                                f"-# **Bonds**: affection and resentment toward each person it talks "
                                f"to, moving at most {BOND_STEP_MAX} a reply after a first meeting. "
                                f"Works with or without the Neuro Engine."),
            bulk=_Bulk(_bulk_modal("ProfileNeuroModal"), scope="all",
                       keys=("neuro_engine_enabled", "neuro_state", "neuro_rest"))),
    _Action("help_mode", "tools", "Help Mode (Guide RAG)", "Lets it answer questions about MimicAI in character, using the bot's docs.",
            _open_screen("help_mode"), render=_render_help_mode,
            # MimicGuide always reads the docs: a switch for it would change nothing.
            gate=lambda view: not is_guide(view.user_id, view.profile_name),
            screen=_Screen(_Toggle("help_mode_enabled", "Help Mode"),
                           note="-# Each message is matched against MimicAI's documentation, and only "
                                "close matches are added, to that reply alone. Other messages are "
                                "answered as normal."),
            bulk=_Bulk(_bulk_choice("Select action...",
                                    [("Enable Help Mode", "true"), ("Disable Help Mode", "false")],
                                    to_payload=lambda v: {"help_mode_enabled": v == "true"}),
                       scope="all", label="Help Mode", keys=("help_mode_enabled",))),

    # --- Images (what a profile draws; the image models stay in Models) ---
    _Action("image_toggle", "images", "Image Generation", "Whether it can generate images with !image or !imagine.",
            _open_screen("image_toggle"), render=_render_image_toggle,
            screen=_Screen(_Toggle("image_generation_enabled", "Image Generation"),
                           modal="ProfileImageGenSettingsModal", modal_label="Edit prompt…",
                           when=_images_on,
                           note=_subscription_note(
                               "-# Type `!image` or `!imagine` and a prompt. Reply to an image, or "
                               "attach one, to work from it.\n"
                               "-# **Edit prompt…** is its standing instruction to the image model, "
                               "sent with every image.",
                               "-# Not included in the MimicAI subscription.")),
            bulk=_Bulk(_bulk_modal("ProfileImageGenSettingsModal", action_key="update_both"),
                       scope="all",
                       keys=("image_generation_enabled",),
                       prompt_keys=("image_generation_prompt",))),
    _Action("image_output", "images", "Image Output",
            "Aspect ratio, resolution, quality, background, thinking and search for its images.",
            _method("_act_image_output", wants_profile=True), _images,
            bulk=_Bulk(_bulk_sub("ImageOutputApplyView"), scope="all",
                       keys=IMAGE_OUTPUT_KEYS)),
    _Action("image_sampling", "images", "Image Sampling",
            "How random its images are: Temperature, Top P and Top K. Gemini image models only.",
            _modal("ProfileImageSamplingModal"), _gemini_images,
            bulk=_Bulk(_bulk_modal("ProfileImageSamplingModal"), scope="all",
                       keys=IMAGE_SAMPLING_KEYS)),

    # --- Audio (how a profile sounds; the speech models stay in Models) ---
    _Action("speech_settings", "audio", "Speech Settings",
            "Whether it speaks aloud, and its temperature and speed.",
            _open_screen("speech_settings"), render=_render_speech,
            screen=_Screen(_Toggle("speech_tts_enabled", "TTS"),
                           modal="ProfileSpeechSettingsModal", modal_label="Edit temperature & speed…",
                           when=_tts_on,
                           note=_subscription_note(
                               "-# **Temperature** reaches Gemini voices only, **speed** OpenRouter "
                               "voices only, and most hosts ignore speed. In a session, nothing is "
                               "voiced unless its Text-to-Speech is on.",
                               "-# Not included in the MimicAI subscription.")),
            bulk=_Bulk(_bulk_modal("ProfileSpeechSettingsModal"), scope="all",
                       keys=("speech_tts_enabled", "speech_temperature", "speech_speed"))),
    _Action("voice", "audio", "TTS Voice", "The voice it speaks in, from those its speech model offers.",
            _method("_act_voice", wants_profile=True), _voice,
            bulk=_Bulk(_bulk_sub("VoiceApplyView"), scope="all",
                       description="Stage a voice for the TTS model staged in Models.",
                       keys=("speech_voice",), needs=("speech_model",))),
    _Action("speech_language", "audio", "TTS Language",
            "The language a Gemini voice speaks, pinned or detected.",
            _open_screen("speech_language"), _gemini_tts, render=_render_speech_language,
            screen=_Screen(
                _Choice("speech_language", "Language", _SPEECH_LANGUAGE_CHOICES,
                        read=lambda c: c.get("speech_language") or _SPEECH_LANGUAGE_AUTO,
                        to_payload=_speech_language_payload, placeholder="Speech language..."),
                note="-# Gemini voices only: OpenRouter's speech endpoint takes no language."),
            bulk=_Bulk(_bulk_choice("Select speech language...", _SPEECH_LANGUAGE_CHOICES,
                                    to_payload=_speech_language_payload),
                       scope="all", keys=("speech_language",))),
    # Owner-only, as it was: the Persona tab it moved from is hidden on a borrow, and that
    # was the only thing keeping a borrower out of it.
    _Action("tts_instructions", "audio", "TTS Instructions", "How its voice is directed: archetype, accent, acoustics, style, pacing. Gemini voices only.",
            _modal("ProfileDirectorDeskModal", pass_borrowed=False), _own_gemini_tts,
            bulk=_Bulk(_bulk_modal("ProfileDirectorDeskModal", pass_borrowed=False),
                       scope="personal",
                       keys=("speech_archetype", "speech_accent", "speech_pacing",
                             "speech_dynamics", "speech_style"))),

    # --- Behaviour (how the profile conducts itself) ---

    # --- Memory ---
    _Action("stm_params", "memory", "STM Parameters",
            "How many recent turns it reads, and whether it always reads the session synopsis.",
            _modal("ProfileSTMParamsModal"), render=_render_stm,
            bulk=_Bulk(_bulk_modal("ProfileSTMParamsModal"), scope="all",
                       keys=("stm_length", "always_read_synopsis"))),
    _Action("manage_ltm", "memory", "Long-Term Memories", "Its long-term memories: browse, search, add, edit or delete them.",
            _method("_act_manage_ltm", wants_profile=True),
            # Editing memories one at a time has no bulk form; wiping them does.
            bulk=_Bulk(_bulk_sub("BulkResetView"), scope="all", terminal=True,
                       label="Reset Profile Data",
                       description="Wipe long-term memories or training examples.")),
    # Writing memories, reading them back unasked, and looking one up on purpose: three
    # halves of one feature that were three separate rows, so a profile could have any
    # combination of them without ever seeing the other two. Five buttons -- three
    # toggles, the numbers, and Back -- which is exactly Discord's row limit.
    _Action("ltm_settings", "memory", "Memory Settings",
            "Auto-creation, automatic recall, and the character's own memory search.",
            _open_screen("ltm_settings"), render=_render_memory,
            screen=_Screen(
                _Toggle("ltm_creation_enabled", "Auto-Creation",
                        to_payload=_ltm_creation_payload),
                _Toggle("ltm_recall_enabled", "Auto-Recall", read=ltm_auto_recall_enabled),
                _Toggle("ltm_recall_tool_enabled", "Memory Search"),
                _Choice("ltm_creation_mode", "Creation Mode",
                        (("Every N replies", "interval", "A memory once the character has replied N times."),
                         ("When flagged", "flag", "Sooner, when the character marks a reply. N is the most it waits.")),
                        read=ltm_creation_mode,
                        placeholder="Creation mode..."),
                modal="ProfileLTMParamsModal", modal_label="Parameters…",
                note="-# **Auto-Creation** writes a memory every N replies, or with **When "
                     "flagged** as soon as the character marks a reply, waiting N at most. "
                     "Turning it on turns Auto-Recall on too.\n"
                     "-# **Auto-Recall** adds matching memories to each turn, for one embedding.\n"
                     "-# **Memory Search** lets the character search its memories itself: one "
                     "extra request, only on turns it searches. While on, Auto-Recall keeps "
                     "only its surest matches."),
            bulk=_Bulk(_bulk_choice("Select action...",
                                    [("Enable LTM Auto-Creation", "creation_on"),
                                     ("Disable LTM Auto-Creation", "creation_off"),
                                     ("Enable Auto-Recall", "recall_on"),
                                     ("Disable Auto-Recall", "recall_off"),
                                     ("Enable Memory Search", "search_on"),
                                     ("Disable Memory Search", "search_off"),
                                     ("Creation: Every N Replies", "mode_interval"),
                                     ("Creation: When Flagged", "mode_flag")],
                                    to_payload=lambda v: dict(_MEMORY_BULK_PAYLOADS[v])),
                       scope="all", label="Memory Switches",
                       keys=("ltm_creation_enabled", "ltm_recall_enabled",
                             "ltm_recall_tool_enabled", "ltm_creation_mode"))),
    _Action("ltm_params", "memory", "LTM Parameters", "How often memories are written, how many are recalled, and how close a match must be.",
            _modal("ProfileLTMParamsModal", pass_borrowed=False),
            bulk=_Bulk(_bulk_modal("ProfileLTMParamsModal", pass_borrowed=False), scope="all",
                       keys=("ltm_creation_interval", "ltm_context_size",
                             "ltm_relevance_threshold"))),
    _Action("ltm_summarization", "memory", "LTM Summarization Prompt", "The instructions the AI follows when it writes a memory.",
            _method("_act_ltm_summarization", wants_profile=True), _own_ltm_creating,
            bulk=_Bulk(_bulk_modal("ProfileLTMSummarizationModal",
                                   action_key="update_prompts", pass_borrowed=False,
                                   seed=lambda c: c.profile_manager._default_ltm_summarization_instructions()),
                       scope="personal", destructive=True,
                       prompt_keys=("ltm_summarization_instructions",),
                       warning="Every selected profile's **LTM summarisation prompt** is replaced. "
                               "Profiles using a customised prompt lose it.")),

    # --- Training (tab hidden entirely for borrowed profiles: every row is owner-only) ---
    _Action("manage_training", "training", "Training Examples", "Example exchanges that teach its voice. Those matching a message are sent with that reply.",
            _method("_act_manage_training", wants_profile=True), _own),
    _Action("manage_fixed_examples", "training", "Fixed Examples",
            "Examples of how the character speaks, sent with every reply.",
            _method("_act_manage_fixed_examples", wants_profile=True), _own),
    _Action("style_guide", "training", "Style Guide", "The style guide written from training examples: view, turn on or off, or regenerate it.",
            _method("_act_style_guide", wants_profile=True), _own),
    _Action("manage_lore", "training", "Lorebook", "What the character knows, handed to it when a keyword comes up.",
            _method("_act_manage_lore", wants_profile=True), _own),
    _Action("train_params", "training", "Training Parameters", "How many matching training examples are sent per reply, and how close a match must be.",
            _modal("ProfileTrainingParamsModal", pass_borrowed=False), _own,
            bulk=_Bulk(_bulk_modal("ProfileTrainingParamsModal", pass_borrowed=False),
                       scope="personal",
                       keys=("training_context_size", "training_relevance_threshold"))),

    # --- Sharing (everything that lets a profile out to other people) ---
    #
    # Publish, Share and Clone act on behalf of the profile's owner -- each opens or
    # writes the invoker's own -- so they stay owner-only rather than being silently
    # wrong under /mod. Each rates a profile with no verdict as part of the press.
    _Action("publish", "sharing",
            lambda v: "Unpublish from Library" if v.cog.library._is_profile_public(
                v.user_id, v.profile_name) else "Publish to Library",
            "Whether it is listed in the Public Library, rated first if it needs a rating.",
            _method("_handle_publish"), _shareable, menu_label="Publish / Unpublish"),
    _Action("share", "sharing", "Share Profile",
            "A borrow offered to people you choose; it follows your edits.",
            _method("_handle_share"), _shareable),
    _Action("clone", "sharing", "Send as Clone",
            "An independent copy, without memories, that never follows your edits.",
            _method("_handle_share", True), _shareable),
    _Action("borrowers", "sharing", "Borrowers",
            "Who borrows it, and withdrawing it from them.",
            _method("_handle_borrowers"), _shareable),
    # No bulk form, which is also what keeps it out of /settings -> Defaults: one intro
    # stamped across forty characters describes none of them.
    _Action("library_intro", "sharing", "Library Intro",
            "The introduction shown on this profile's Public Library listing.",
            _method("_act_library_intro"), _own),

    # --- Misc (neither identity nor an operation on the profile) ---
    #
    # Home is what you do *to* a profile -- rename, duplicate, copy, rate, delete. These
    # are settings that belong to no other tab, and sitting among those operations they
    # would read as part of them.
    # These two were `_own` on the row and scope="all" in bulk, so a borrower could
    # set their placeholder emoji on forty profiles at once and on none individually
    # -- the same drift, running backwards, that co-declaring bulk beside single was
    # introduced to stop. Both write local config (a borrow owns its config outright;
    # only `prompts` resolve to the source), and both handlers already carried
    # is_borrowed through to _get_profile_config and _write_profile_config. The gate
    # was the only thing refusing, and it was refusing writes that work.
    #
    # Neither is identity. Appearance -- the webhook name and avatar everyone in the
    # channel sees -- stays `_own` and stays inside the hidden persona tab: presenting
    # someone else's character under a different face is a different act from picking
    # the emoji that sits on your own screen while it types.
    _Action("error_response", "misc", "Custom Error Message", "The message shown when generation fails.",
            _method("_act_error_response", wants_profile=True),
            bulk=_Bulk(_bulk_method("_bulk_error_response"), scope="all",
                       keys=("error_response",))),
    _Action("generation_visual", "misc", "Generation Visual", "The emoji posted as a placeholder while a reply is generated.",
            _open_screen("generation_visual"),
            render=_render_generation_visual,
            screen=_Screen(modal="ProfileGenerationVisualModal", modal_label="Edit emoji…",
                           note="-# Also the Realistic Typing cursor."),
            bulk=_Bulk(_bulk_modal("ProfileGenerationVisualModal"), scope="all",
                       keys=("placeholder_emoji",))),
    # `_own` and scope="personal" because a borrow follows its author's spacing
    # (`author_config`): the setting shapes the format the prompt asks for, and a borrower
    # cannot change the prompt. No `render`: it has no line on the dashboard.
    _Action("line_spacing", "misc", "Line Spacing",
            "Removes the blank lines a model pads replies with.",
            _open_screen("line_spacing"), _own,
            screen=_Screen(
                _Toggle("line_spacing_enabled", "Remove Blank Lines"),
                _gap_choice("line_spacing_opening", "Opening line", "after the first line"),
                _gap_choice("line_spacing_closing", "Closing line", "before the last line"),
                _Choice("line_spacing_markdown", "Markdown blocks",
                        (("Protect", "protect",
                          "Leave gaps the model wrote around headings, quotes, lists and code."),
                         ("Merge", "merge", "Remove those too. Code is never touched inside.")),
                        read=lambda c: "merge" if c.get("line_spacing_markdown") == "merge" else "protect",
                        placeholder="Markdown blocks..."),
                when=lambda c: bool(c.get("line_spacing_enabled")),
                note="-# Removes every blank line, then each option decides one gap: after the "
                     "first line, before the last, and around Markdown. A kept gap is one "
                     "blank line. Borrowed copies follow it."),
            bulk=_Bulk(_bulk_modal("ProfileLineSpacingModal"), scope="personal",
                       keys=("line_spacing_enabled", "line_spacing_opening",
                             "line_spacing_closing", "line_spacing_markdown"))),
)

PROFILE_ACTIONS_BY_VALUE = {a.value: a for a in PROFILE_ACTIONS}


def _own_line(line: str) -> bool:
    """A subtext line, or a model chain's (`*Response* → …`): kept on a line of its own. A bold
    value (`**`NOT PUBLISHED`**`) opens with a `*` too."""
    return line.startswith("-#") or (line.startswith("*") and not line.startswith("**"))


#: Words a section's heading already says, dropped on the dashboard alone: the card shows
#: these fields with no heading over them, so it keeps them. An unlisted label shows as is.
_SHORT_LABELS = {"Short-Term Memory": "Short-Term", "Long-Term Memories": "Long-Term",
                 "Generation Parameters": "Generation", "Training Examples": "",
                 "Count": "Examples", "Relevance Threshold": "Threshold",
                 "Memory Search": "Search", "Image Gen": "Generation", "Speech TTS": "Speech"}

#: A setting, `Label: value`: a label of plain words. A pill holding ": " is a value alone.
_SETTING = re.compile(r"[\w()/ -]+: .+")


def _glued(line: str) -> str:
    """A setting, label shortened and every space no-break: a line of several wraps between
    settings, never inside one -- `Timezone:` was left at a line's end, its value under it."""
    label, sep, rest = line.partition(": ")
    if sep:
        line = f"{_SHORT_LABELS.get(label, label)}{sep}{rest}"
    return line.replace(" ", "\u00a0")


class ProfileManageView(BlockedGuard, ui.LayoutView):
    """The profile dashboard, in Components V2: Home under the name, with the avatar beside it, then the one
    category open -- each setting with its value and a line on what it does, its own dropdown,
    and under that the "What would you like to do?" dropdown that changes category. Home's
    own dropdown (rename, delete...) is always under it.

    One category at a time keeps the panel well inside Discord's 40 components, but a
    component more than `LayoutView` takes is refused inside `_build_view`, and the
    dashboard does not open.

    The V2 flag never comes off a message, so every screen this one swaps itself for is V2
    as well (`PanelView`): Token Advice, a setting's own screen, Content Safety, and what the
    message is left showing once the profile is renamed, duplicated or deleted. Anything
    deeper -- the models, memories, training and lore -- opens a message of its own.
    """

    def __init__(self, cog: 'MimicCog', original_interaction: discord.Interaction, profile_name: str, is_borrowed: bool, target_user_id: Optional[int] = None, is_mod_view: bool = False):
        super().__init__(timeout=600)
        self.cog = cog
        self.original_interaction = original_interaction
        
        owner_id = int(defaultConfig.DISCORD_OWNER_ID)
        # _is_system_name, not a bare System-index test. The bare test ran before any
        # personal lookup, so a user who owned a profile sharing a System name had
        # this view rewrite user_id to the bot owner and open the System profile
        # read-only -- their own profile was unreachable from the dashboard.
        viewer_id = target_user_id or original_interaction.user.id
        if self.cog.profile_manager._is_system_name(viewer_id, profile_name):
            self.target_user_id = owner_id
            self.user_id = owner_id
            self.is_system = True
        else:
            self.target_user_id = viewer_id
            self.user_id = self.target_user_id
            self.is_system = False

        self.profile_name = profile_name
        self.is_borrowed = is_borrowed
        self.is_mod_view = is_mod_view
        # Whose profile this is in /mod, handed on to Content Safety. Kept separate from
        # self.user_id because a system profile rewrites that to the bot owner's id.
        self.mod_return_user_id = target_user_id
        #: The open category (never "home", which is always shown); `_build_view` settles it.
        self.current_tab = "persona"
        self.is_read_only = self.is_system and original_interaction.user.id != owner_id
        #: The dashboard's words as `dashboard_parts` last read them: the embed (title, notes,
        #: avatar) and each tab's fields. Empty until `render`, which every paint goes through.
        self._embed: Optional[discord.Embed] = None
        self._sections: Dict[str, List[Tuple[str, str]]] = {}

        self._build_view()

    async def render(self) -> 'ProfileManageView':
        """Read the dashboard's words again and lay it out, returning the view to paint: a V2
        message is nothing but its components, so no repaint can skip this."""
        self._embed, self._sections = await self.cog.profile_dashboard.dashboard_parts(
            self.original_interaction, self.profile_name, target_user_id=self.user_id)
        self._build_view()
        return self

    def _header(self) -> str:
        title = self._embed.title if self._embed else f"Profile Dashboard: '{self.profile_name}'"
        notes = self._embed.description if self._embed else None
        return "\n".join(filter(None, (f"## {title}", notes)))

    def _avatar(self) -> str:
        """The avatar it posts with: its own, else the default face it speaks with."""
        own = self._embed.thumbnail.url if self._embed else None
        return own or default_profile_avatar_url(self.profile_name)

    def _section_text(self, tab: str, actions: List['_Action']) -> str:
        """A category's `###` heading, then each of its settings in the dropdown's order: its
        value (`dashboard_parts`' "settings"; the label in bold where it has none, as Share
        does), a `-#` line on what it does, and a blank line before the next.

        Home's is its fields as `dashboard_parts` gave them, beside the avatar: a field's
        settings share one line, ` · ` between them, its subtext and model chains under it; an
        unnamed field, or one named as its tab, shows bare; a group of settings under its bold
        name on a line of its own; a field holding a value alone as `Name: value`.
        """
        if tab != "home":
            values = dict(self._sections.get("settings", ()))
            blocks = []
            for option in (a.option(self) for a in actions if a.tab == tab):
                blocks.append(values.get(option.value) or f"**{option.label}**")
                if option.description:
                    blocks[-1] += f"\n-# {option.description}"
            return f"### {tab.title()}\n" + "\n\n".join(blocks)
        fields = []
        for name, value in self._sections.get(tab, ()):
            lines = value.splitlines()
            own = [line for line in lines if _own_line(line)]
            rest = [_glued(line) for line in lines if not _own_line(line)]
            rows = ([" · ".join(rest)] if rest else []) + own
            name = _SHORT_LABELS.get(name, name)
            if not rows:
                continue
            if name.lower() in ("", tab):
                fields.append("\n".join(rows))
            elif own or any(_SETTING.fullmatch(line) for line in lines):
                fields.append(f"**{name}**\n" + "\n".join(rows))
            else:
                fields.append(f"{name}: {rows[0]}")
        return f"### {tab.title()}\n" + "\n".join(fields)

    def _home_control(self, visible: List['_Action']) -> ui.ActionRow:
        row = ui.ActionRow()
        add_select(row, [a.option(self) for a in visible if a.tab == "home"],
                   self.dropdown_callback, placeholder="Home: choose a setting…")
        return row

    def _build_view(self):
        self.clear_items()

        # Re-read on every build: the config gates hide rows for features that are off,
        # and every path that can turn one on comes back through here.
        self.config = self.cog.profile_manager._get_profile_config(
            self.user_id, self.profile_name, self.is_borrowed) or {}
        visible = [a for a in PROFILE_ACTIONS if a.visible(self)]

        # A category with nothing on it is not offered: every row can be gated, so one can
        # empty out entirely on a borrowed profile, and offering it opened an empty section.
        valid_tabs = [t for t in PROFILE_TABS
                      if (t != "persona" or not self.is_borrowed)
                      and any(a.tab == t for a in visible)]
        categories = [t for t in valid_tabs if t != "home"]
        if self.current_tab not in categories:
            self.current_tab = categories[0] if categories else None
        shown = [t for t in ("home", self.current_tab) if t in valid_tabs]

        head, *texts = fit_texts([self._header(), *(self._section_text(t, visible) for t in shown)])
        tabs = dict(zip(shown, texts))
        panel = ui.Container(accent_colour=self._embed.colour if self._embed else discord.Colour.blue())
        home = tabs.pop("home", None)
        if home is None:   # no Home on it: the avatar stays with the name
            panel.add_item(ui.Section(ui.TextDisplay(head), accessory=ui.Thumbnail(self._avatar())))
        else:
            panel.add_item(ui.TextDisplay(head))
            panel.add_item(ui.Separator())
            panel.add_item(ui.Section(ui.TextDisplay(home), accessory=ui.Thumbnail(self._avatar())))
            if not self.is_read_only:
                panel.add_item(self._home_control(visible))
        panel.add_item(ui.Separator())
        if tabs:
            panel.add_item(ui.TextDisplay(tabs[self.current_tab]))
            if not self.is_read_only:
                row = ui.ActionRow()
                add_select(row, [a.option(self) for a in visible if a.tab == self.current_tab],
                           self.dropdown_callback,
                           placeholder=f"{self.current_tab.title()}: choose a setting…")
                panel.add_item(row)
                # Two selects back to back would read as one.
                panel.add_item(ui.Separator())
            # Offered read-only too: someone looking at a System profile can still browse it.
            row = ui.ActionRow()
            add_select(row, [discord.SelectOption(label=t.title(), value=t, description=TAB_ABOUT[t])
                             for t in categories], self._pick_category,
                       placeholder="What would you like to do?")
            panel.add_item(row)
        self.add_item(panel)
        if self.is_read_only:
            return

        controls = ui.ActionRow()
        large = sum(item.size == LARGE for item in self._token_advice())
        add_button(controls, f"Token Advice · {large}" if large else "Token Advice",
                   self._show_token_advice, emoji="💡")
        add_button(controls, "Refresh", self._repaint, emoji="🔄")
        if self.current_tab == "params":   # the Models setting is the one it changes
            more = self.original_interaction.user.id in self.cog.dashboard_all_models
            add_button(controls, "Show Fewer Models" if more else "Show More Models", self._toggle_models)
        self.add_item(controls)

    def _token_advice(self):
        """What this profile's settings cost (`token_advice.profile_advice`). A borrow's lore
        and fixed examples are its source's, and not its to change, so they are left out."""
        prompts = ({} if self.is_borrowed
                   else self.cog.profile_manager.effective_prompts(self.user_id, self.profile_name))
        return profile_advice(self.config, lorebook.constant(lorebook.entries(prompts.get("lorebook"))),
                              fixed_examples.entries(prompts.get("fixed_examples")), cog=self.cog)

    async def _toggle_models(self, interaction: discord.Interaction):
        """The dashboard's Models field: Response alone, or every category."""
        shown = self.cog.dashboard_all_models
        if shown.pop(interaction.user.id, None) is None:
            shown[interaction.user.id] = True
        await self._repaint(interaction)

    async def _repaint(self, interaction: discord.Interaction):
        """Rebuild the dashboard from what is stored now."""
        await interaction.response.defer()
        await self._refresh_dashboard(interaction)

    async def _show_token_advice(self, interaction: discord.Interaction):
        view = TokenAdviceView(self)
        await interaction.response.edit_message(view=view.framed(view.embed()))

    async def _pick_category(self, interaction: discord.Interaction):
        self.current_tab = interaction.data["values"][0]
        self._build_view()
        await interaction.response.edit_message(view=self)

    async def _refresh_dashboard(self, interaction: Optional[discord.Interaction] = None):
        """Repaint the dashboard on the message the view owns, from what is stored now.

        Every settings modal hands this back as its completion callback, and every screen
        returning here calls it. Clears what a message turned V2 may not keep, for the
        screens that open in a message of their own and come back.
        """
        await self.render()
        await self.original_interaction.edit_original_response(**INTO_V2, view=self)

    async def reopen(self, interaction: discord.Interaction):
        """Back to the dashboard from a screen it swapped itself for, through that press."""
        await self.render()
        await interaction.response.edit_message(view=self)

    async def close_child(self, interaction: discord.Interaction):
        """Done on a screen with a message of its own (memories, training, lore, the style
        guide): it closes, and the dashboard above shows what was changed there."""
        await interaction.response.edit_message(view=closed_panel("Back on the dashboard above."))
        try:
            await self._refresh_dashboard()
        except discord.HTTPException:
            pass   # past the dashboard token's fifteen minutes: its own Refresh still works

    async def dropdown_callback(self, interaction: discord.Interaction, owner: Optional[ui.View] = None):
        """`owner` is the view the select sits on, when it is not the dashboard (Token Advice)."""
        choice = interaction.data['values'][0]
        profile = self.cog.profile_manager._get_profile_config(
            self.user_id, self.profile_name, self.is_borrowed)

        if not profile:
            await interaction.response.send_message(embed=text_embed("Profile data not found."), ephemeral=True); return

        action = PROFILE_ACTIONS_BY_VALUE.get(choice)
        if action is None:
            return
        await action.run(self, interaction, profile)
        await redraw_select(interaction, self.original_interaction, owner or self)

    # --- Bespoke dropdown handlers ---
    #
    # Everything the action table cannot express as "open this modal", "flip this flag"
    # or "advance this cycle" lives here as a named method, so the table stays a table.

    async def _act_error_response(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        is_b = getattr(self, "is_borrowed", False)
        target_profile = self.cog.profile_manager._get_profile_config(self.user_id, self.profile_name, is_b)

        if not target_profile:
            await interaction.response.send_message(embed=text_embed("❌ Error: Profile not found."), ephemeral=True)
            return

        async def modal_callback(modal_interaction: discord.Interaction, new_val: str):
            await modal_interaction.response.defer(ephemeral=True)
            val_to_save = new_val.strip() or "An error has occurred."

            target = self.cog.profile_manager._get_profile_config(self.user_id, self.profile_name, is_b)

            if target:
                target["error_response"] = val_to_save
                self.cog.profile_manager._save_profile_config(self.user_id, self.profile_name, target, is_b)
                await modal_interaction.followup.send(embed=text_embed(f"✅ Custom error message updated for '{self.profile_name}'."), ephemeral=True)
            else:
                await modal_interaction.followup.send(embed=text_embed("❌ Error: Profile not found."), ephemeral=True)

        modal = ActionTextInputModal(
            title="Set Custom Error Message",
            label="Error Message",
            placeholder="Enter the message to show on API/Safety errors...",
            default=target_profile.get("error_response", "An error has occurred."),
            required=False,
            on_submit_callback=modal_callback
        )
        await interaction.response.send_modal(modal)

    async def _act_edit_persona(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        prompts = self.cog.profile_manager._get_profile_prompts(self.user_id, self.profile_name) or {}
        modal = EditUserProfilePersonaModal(self.cog, self.profile_name, prompts.get("persona", {}), self.user_id)
        await interaction.response.send_modal(modal)

    async def _act_birthday(self, interaction: discord.Interaction):
        prompts = self.cog.profile_manager._get_profile_prompts(self.user_id, self.profile_name) or {}
        await interaction.response.send_modal(ProfileBirthdayModal(
            self.cog, self.profile_name, prompts.get("birthday"),
            callback=self._refresh_dashboard, target_user_id=self.user_id))

    async def _act_edit_instructions(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        prompts = self.cog.profile_manager._get_profile_prompts(self.user_id, self.profile_name) or {}
        modal = EditUserProfileAIInstructionsModal(self.cog, self.profile_name, prompts.get("ai_instructions", ""), self.user_id,
                                                   ticked=prompts)
        await interaction.response.send_modal(modal)

    async def _act_view_guidance(self, interaction: discord.Interaction):
        view = GuidanceView(self.cog, interaction,
                            self.cog.profile_manager._get_profile_prompts(self.user_id, self.profile_name) or {})
        await interaction.response.send_message(view=view.framed(view.embed()), ephemeral=True)

    async def _act_models(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        view = SingleProfileModelView(self.cog, self.original_interaction, self.profile_name,
                                      is_borrowed=self.is_borrowed, user_id=self.user_id)
        await interaction.response.send_message(view=view.framed(view.embed()), ephemeral=True)

    async def _act_thinking(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        view = SingleProfileThinkingView(self.cog, self.original_interaction, self.profile_name,
                                         is_borrowed=self.is_borrowed, user_id=self.user_id)
        await interaction.response.send_message(view=view.framed(view.embed()), ephemeral=True)

    async def _act_image_output(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        await self._open_media_options(interaction, "image")

    async def _act_voice(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        await self._open_media_options(interaction, "voice")

    async def _open_media_options(self, interaction: discord.Interaction, mode: str):
        # Read before the view is built: which slots hold a sample decides its rows, and the
        # records are file reads that belong off the event loop.
        samples = (await self.cog.voice_samples.voice_sample_records(self.user_id, self.profile_name)
                   if mode == "voice" else None)
        view = SingleProfileMediaOptionsView(self.cog, self.original_interaction, self.profile_name,
                                             mode, is_borrowed=self.is_borrowed, user_id=self.user_id,
                                             voice_samples=samples)
        await interaction.response.send_message(view=view.framed(view.embed()), ephemeral=True)

    async def _act_manage_ltm(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        view = DataManageView(self.cog, interaction, self.profile_name, self.is_borrowed,
                              mode='ltm', parent_manage_view=self, target_user_id=self.user_id)
        await view.start()

    async def _act_manage_training(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        view = DataManageView(self.cog, interaction, self.profile_name, self.is_borrowed,
                              mode='training', parent_manage_view=self, target_user_id=self.user_id)
        await view.start()

    async def _act_manage_fixed_examples(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        view = DataManageView(self.cog, interaction, self.profile_name, self.is_borrowed,
                              mode='examples', parent_manage_view=self, target_user_id=self.user_id)
        await view.start()

    async def _act_style_guide(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        await StyleGuideView(self.cog, interaction, self.profile_name, self).start()

    async def _act_manage_lore(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        view = DataManageView(self.cog, interaction, self.profile_name, self.is_borrowed,
                              mode='lore', parent_manage_view=self, target_user_id=self.user_id)
        await view.start()

    async def _act_ltm_summarization(self, interaction: discord.Interaction, profile: Dict[str, Any]):
        # Resolved, not read raw: the text shown has to
        # be what this profile actually summarises with today. Reading the stored value
        # would show a seeded copy of a retired default to anyone who never edited it.
        instr = self.cog.profile_manager.resolve_ltm_summarization_instructions(
            self.user_id, self.profile_name)
        modal = ProfileLTMSummarizationModal(self.cog, self.profile_name, instr, target_user_id=self.user_id)
        await interaction.response.send_modal(modal)

    # --- Internal Helpers for UI Flow ---

    async def _handle_content_safety(self, interaction):
        view = ContentSafetyView(self.cog, self.original_interaction, self.profile_name,
                                 self.is_borrowed, self.mod_return_user_id, self.is_mod_view)
        await interaction.response.defer()
        await view.refresh_state()
        view._build_view()
        await self.original_interaction.edit_original_response(view=view.framed(view.get_embed()))

    async def _act_library_intro(self, interaction):
        await interaction.response.send_modal(
            LibraryIntroModal(self.cog, self.user_id, self.profile_name))

    async def _handle_appearance(self, interaction):
        prompts = self.cog.profile_manager._get_profile_prompts(self.user_id, self.profile_name) or {}
        modal = AppearanceModal(self.cog, self.original_interaction, self.profile_name, target_user_id=self.user_id,
                                on_saved=self._refresh_dashboard,
                                looks=(prompts.get("persona") or {}).get("appearance") or [])
        await interaction.response.send_modal(modal)

    async def _handle_rename(self, interaction):
        modal = ui.Modal(title=f"Rename '{self.profile_name}'")
        new_name_input = ui.TextInput(label="Enter new unique name", required=True)
        modal.add_item(new_name_input)
        async def rename_submit(i: discord.Interaction):
            await i.response.defer()
            new_name = new_name_input.value.lower().strip()
            old_name = self.profile_name
            
            is_valid, err_msg = self.cog.profile_manager._is_valid_profile_name(new_name)
            if not is_valid:
                await self._close(f"Rename failed: {err_msg}"); return
                
            if not new_name or new_name.lower() == 'clyde':
                await self._close("Rename failed: Invalid name."); return
            user_index = self.cog.profile_manager._get_user_index(self.user_id)
            if new_name in user_index.get("personal", []) or new_name in user_index.get("borrowed", []):
                await self._close("Rename failed: Name already exists."); return
            
            if self.cog.profile_manager._rename_profile(self.user_id, old_name, new_name, self.is_borrowed):
                invalidate_model_cache(self.cog, self.user_id, old_name)
                
                await self._close(f"Profile '{old_name}' renamed to '{new_name}'.")
                await maybe_prompt_rating_after_edit(self.cog, i, self.user_id, new_name)
        modal.on_submit = rename_submit
        await interaction.response.send_modal(modal)

    async def _handle_duplicate(self, interaction):
        # A new profile, as /profile create makes one.
        if await refuse_unregistered(self.cog, interaction):
            return
        modal = ui.Modal(title=f"Duplicate '{self.profile_name}'")
        new_name_input = ui.TextInput(label="Enter name for copy", required=True)
        modal.add_item(new_name_input)
        async def duplicate_submit(i: discord.Interaction):
            await i.response.defer()
            new_name = new_name_input.value.lower().strip()
            
            is_valid, err_msg = self.cog.profile_manager._is_valid_profile_name(new_name)
            if not is_valid:
                await self._close(f"Duplicate failed: {err_msg}"); return
                
            user_index = self.cog.profile_manager._get_user_index(self.user_id)
            if new_name in user_index.get("personal", []) or new_name in user_index.get("borrowed", []):
                await self._close("Duplicate failed: Name already exists."); return
            
            limit = defaultConfig.LIMIT_PROFILES
            if len(user_index.get("personal", {})) >= limit:
                await self._close("Limit reached."); return
            
            success, msg = await asyncio.to_thread(
                self.cog.profile_manager._duplicate_profile, self.user_id, self.profile_name, new_name)
            if success:
                # Stopped first: this dashboard's timeout would otherwise overwrite the
                # message, and with it the copy's dashboard if that was opened here.
                self.stop()
                await self.original_interaction.edit_original_response(view=OpenDashboardView(
                    self.cog, self.original_interaction, new_name, f"Duplicated to '{new_name}'."))
            else:
                await self._close(f"Duplicate failed: {msg}")
        modal.on_submit = duplicate_submit
        await interaction.response.send_modal(modal)

    async def _handle_convert_copy(self, interaction: discord.Interaction, to_system: bool):
        target_type = "System Profile" if to_system else "Personal Profile"
        modal = ui.Modal(title=f"Copy to {target_type}")
        new_name_input = ui.TextInput(
            label="Destination Profile Name",
            default=self.profile_name,
            required=True,
            max_length=30
        )
        modal.add_item(new_name_input)

        async def convert_submit(i: discord.Interaction):
            await i.response.defer(ephemeral=True, thinking=True)
            target_name = new_name_input.value.lower().strip()
            
            success, msg = await self.cog.sharing._convert_copy_profile(
                user_id=i.user.id,
                source_name=self.profile_name,
                target_name=target_name,
                to_system=to_system
            )
            
            if success:
                await i.followup.send(ephemeral=True, view=OpenDashboardView(
                    self.cog, i, target_name).framed(text_embed(f"✅ {msg}")))
            else:
                await i.followup.send(embed=text_embed(f"❌ **Conversion Failed:** {msg}"), ephemeral=True)

        modal.on_submit = convert_submit
        await interaction.response.send_modal(modal)

    async def _handle_share(self, interaction, clone: bool = False):
        await interaction.response.defer(ephemeral=True, thinking=True)
        view = (HubCloneManagerView if clone else HubShareManagerView)(self.cog, interaction)
        await view.load_profiles()
        if self.profile_name in view.personal_profiles:
            view.selected_profiles = [self.profile_name]
            view.setup_items()
        embed = view.build_embed()
        if self.profile_name not in view.personal_profiles:
            # Not offered, so not preselected; say why rather than open on nothing.
            _allowed, reason = self.cog.content_rating.content_capability(
                self.user_id, self.profile_name, "share")
            embed.add_field(name=f"'{self.profile_name}' cannot be shared"[:256],
                            value=reason or "Not available.", inline=False)
        # Onto the deferred reply, which becomes the hub's message: its tabs repaint it.
        await view._paint(embed)

    async def _handle_publish(self, interaction):
        """Publish or unpublish this one profile, rating it first if it has no verdict."""
        await interaction.response.defer(ephemeral=True, thinking=True)
        extra = {}
        if self.cog.library._is_profile_public(self.user_id, self.profile_name):
            self.cog.library.unpublish_profile(self.user_id, self.profile_name)
            message = (f"**{self.profile_name}** is out of the Public Library. Anyone already "
                       "borrowing it keeps it.")
        else:
            listed, reason = await self.cog.library.publish_profile(self.user_id, self.profile_name)
            message = (f"🌐 **{self.profile_name}** is in the Public Library. Give it an intro "
                       f"from **Library Intro** on this tab.\n{PUBLISHED_REVIEW_LINE}" if listed
                       else f"**{self.profile_name}** was not published. {reason or ''}".strip())
            if listed:
                extra["view"] = add_topgg_links(PanelView(timeout=None)).framed(text_embed(message))
        await interaction.followup.send(**(extra or {"embed": text_embed(message)}), ephemeral=True)
        self._build_view()
        await self._refresh_dashboard(interaction)

    async def _handle_borrowers(self, interaction):
        view = BorrowersView(self.cog, interaction, self.user_id, self.profile_name)
        await interaction.response.send_message(view=view.framed(view.build_embed()), ephemeral=True)

    async def _handle_delete(self, interaction):
        async def confirm_delete(i: discord.Interaction):
            await i.response.defer()
            if await self.cog.profile_manager.delete_profiles(self.user_id, [self.profile_name]):
                await self._close(f"Profile '{self.profile_name}' deleted.")
        confirm_view = build_confirm_view("Confirm Deletion", confirm_delete, interaction)
        await interaction.response.send_message(
            view=confirm_view.framed(text_embed(f"Delete profile '{self.profile_name}'?")), ephemeral=True)

    async def _handle_timezone(self, interaction, profile, is_borrowed):
        view = SingleProfileTimezoneView(self.cog, self, profile, is_borrowed)
        await interaction.response.send_message(view=view.framed(text_embed(view._get_header_content())),
                                                ephemeral=True)

    async def _close(self, text: str):
        """The dashboard closed for good, saying why: a V2 message takes no embed again."""
        self.stop()
        await self.original_interaction.edit_original_response(view=closed_panel(text))

    async def on_timeout(self):
        try: await self.original_interaction.edit_original_response(view=closed_panel("Manager timed out."))
        except: pass


class OpenDashboardView(PanelView):
    """Open Dashboard under a newly created profile's confirmation, opening it in that message's place.

    `original_interaction` is whichever one owns the confirmation, so the expiry takes
    the button off the right message. `text` is the confirmation, where the caller has it.
    """
    strip_on_timeout = True

    def __init__(self, cog: 'MimicCog', original_interaction: discord.Interaction, profile_name: str,
                 text: Optional[str] = None):
        super().__init__(timeout=600)
        self.cog = cog
        self.original_interaction = original_interaction
        self.profile_name = profile_name
        add_button(self, "Open Dashboard", self.open_dashboard, style=discord.ButtonStyle.blurple)
        if text is not None:
            self.framed(text_embed(text))

    async def open_dashboard(self, interaction: discord.Interaction):
        self.stop()
        await interaction.response.defer()
        await self.cog._open_profile_manage(interaction, self.profile_name, repaint=True)


class GuidanceView(PanelView):
    """MimicAI's Guidance: one page per Instructions box. The text is resolved as the prompt
    builder resolves it, so a /mod override is what shows."""
    strip_on_timeout = True

    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, ticked: Dict[str, Any]):
        super().__init__(timeout=300)
        self.cog = cog
        self.original_interaction = interaction
        get = cog.global_prompts.get
        self.pages = [(f"{label} · {'on' if ticked.get(key) else 'off'}", does, get(mod_key, text))
                      for key, label, mod_key, text, does in INSTRUCTION_TICKS]
        self.current_page = 0
        self._build()

    def _build(self):
        self.clear_items()
        build_pagination_controls(self, self.current_page, len(self.pages), 0, self._turn)

    async def _turn(self, interaction: discord.Interaction, delta: int):
        self.current_page += delta
        self._build()
        await interaction.response.edit_message(view=self.framed(self.embed()))

    def embed(self) -> discord.Embed:
        title, does, text = self.pages[self.current_page]
        room = V2_TEXT_LIMIT - 20 - len(title) - len(does)  # the page, as a V2 message holds it
        if len(text) > room:  # only a long /mod override
            text = text[:room - 1] + "…"
        # ??? has neither, and its page says no more than its name.
        return text_embed(f"{does}\n```\n{text}\n```" if does else "???", title=title)


class TokenAdviceView(PanelView):
    """Token Advice: what this profile's settings and the text it always sends cost, on
    the dashboard's own message, with a way to each setting and Back to the tab.

    Its dropdown is the dashboard's own (`dropdown_callback`), so a setting opened from
    here runs exactly as it does from its tab, and returns to the dashboard as it would.
    """
    strip_on_timeout = True

    def __init__(self, parent: 'ProfileManageView'):
        super().__init__(timeout=300)
        self.parent = parent
        self.cog = parent.cog
        self.original_interaction = parent.original_interaction
        self.items = parent._token_advice()
        prompts = self.cog.profile_manager.effective_prompts(parent.user_id, parent.profile_name)
        self.standing = standing_text(prompts, self.cog.storage_manager._decrypt_data,
                                      self.cog.persona_modal_sections_order)
        self._build_view()

    def _action(self, value: str) -> Optional['_Action']:
        action = PROFILE_ACTIONS_BY_VALUE.get(value)
        return action if action and action.visible(self.parent) else None

    def _where(self, value: str) -> str:
        action = self._action(value)
        if action is None:
            return "Set by the profile it was borrowed from."
        return f"{action.tab.title()} → {action.option(self.parent).label}"

    def embed(self) -> discord.Embed:
        e = discord.Embed(title=f"Token Advice · {self.parent.profile_name}"[:256],
                          description="What this character's settings cost, largest first.",
                          colour=discord.Colour.blurple())
        for item in self.items:
            e.add_field(name=f"{item.size} {item.heading}"[:256],
                        value=f"{item.text}\n-# {self._where(item.target)}"[:1024], inline=False)
        if not self.items:
            e.add_field(name="Its settings", value="Nothing it has on costs more than the shipped "
                        "defaults.", inline=False)
        if self.standing:
            total = sum(tokens for _label, tokens, _target in self.standing)
            parts = " · ".join(f"{label} {tokens:,}" for label, tokens, _target in self.standing)
            e.add_field(name=f"Always sent: ~{total:,} tokens",
                        value=f"{parts}\n-# Cached while unedited, so cheaper after the first reply."
                        + (" A borrow sends its source's." if self.parent.is_borrowed else ""),
                        inline=False)
        e.add_field(name="In a session", value="How many characters answer, and how often, multiplies all "
                    "of this. `/session` → Token Advice shows what that session's settings cost.",
                    inline=False)
        e.set_footer(text=TOKEN_ADVICE_FOOTER)
        return e

    def _build_view(self):
        self.clear_items()
        targets = list(dict.fromkeys([item.target for item in self.items]
                                     + [target for _label, _tokens, target in self.standing]))
        options = [self._action(v).option(self.parent) for v in targets if self._action(v)]
        if options:
            add_select(self, options, lambda i: self.parent.dropdown_callback(i, owner=self),
                       placeholder="Go to a setting…", row=0)
        add_button(self, "Back", self._back_callback, emoji="⬅️", row=1)

    async def _back_callback(self, interaction: discord.Interaction):
        self.stop()
        await self.parent.reopen(interaction)


class ProfileFunctionView(PanelView):
    """One setting's screen, rendered from its `_Screen` declaration.

    Swaps onto the dashboard's own message rather than stacking a fresh ephemeral under
    it, so Back returns to the tab it came from instead of leaving a dead panel behind
    -- the same rule _BulkSubView follows.

    Layout is forced by Discord's five-components-per-row: a select occupies a whole
    row, so the choices take rows 0..n and everything that is a button -- the toggles,
    the Edit button, Back -- shares the row after them. No declared screen has more than
    three choices, and the widest button row is five -- Memory Settings (three toggles,
    the parameters modal, Back) and the Neuro Engine (two, hormones, mood avatars, Back,
    with Reset bonds on the next row) -- which is the cap, not a margin. A fourth toggle on
    one screen, or a toggle added beside three choices, needs this to wrap first.
    """
    strip_on_timeout = True

    def __init__(self, parent: 'ProfileManageView', action: '_Action'):
        super().__init__(timeout=300)
        self.parent = parent
        self.cog = parent.cog
        self.action = action
        self.screen = action.screen
        self.original_interaction = parent.original_interaction
        self._build_view()

    @property
    def _config(self) -> Dict[str, Any]:
        return self.cog.profile_manager._get_profile_config(
            self.parent.user_id, self.parent.profile_name, self.parent.is_borrowed) or {}

    async def embed(self) -> discord.Embed:
        """What the setting is, and where it stands."""
        e = discord.Embed(title=self.action.menu_label, description=self.action.description,
                          colour=discord.Colour.blurple())
        field = self.action.render and self.action.render({
            "config": self._config, "is_borrowed": self.parent.is_borrowed,
            "owner_id": self.parent.user_id,
            "voice_sample": await self.cog.voice_samples.voice_sample_summary(
                self.parent.user_id, self.parent.profile_name),
            "bonds": await asyncio.to_thread(
                self.cog.persona_content.bonds, self.parent.user_id, self.parent.profile_name,
                (self.parent.user_id,))
                if self.action.value == "neuro" else None})
        if field:
            e.add_field(name=field[0], value=str(field[1])[:1024], inline=False)
        note = self.screen.note
        if callable(note):
            note = note(self.cog, self.parent.user_id)
        if note:
            e.description = f"{e.description}\n\n{note}" if e.description else note
        return e

    async def _apply(self, interaction: discord.Interaction, updates: Dict[str, Any]):
        _write_profile_config(self.cog, self.parent.user_id, self.parent.profile_name,
                              self.parent.is_borrowed, updates)
        self._build_view()
        await interaction.response.edit_message(view=self.framed(await self.embed()))

    def _build_view(self):
        self.clear_items()
        config = self._config
        live = self.screen.when is None or self.screen.when(config)
        controls = self.screen.controls if live else self.screen.controls[:self.screen.always]

        row = 0
        for choice in (c for c in controls if isinstance(c, _Choice)):
            current = choice.read(config)
            options = []
            for option in choice.options:
                label, value = option[0], option[1]
                description = option[2] if len(option) > 2 else None
                options.append(discord.SelectOption(
                    label=label[:100], value=value,
                    description=description[:100] if description else None,
                    default=(value == current)))
            # A list longer than a select holds -- the speech languages -- continues in a
            # second select on the next row, each naming its part.
            chunks = _select_chunks(options)
            for part, chunk in enumerate(chunks):
                placeholder = (choice.placeholder if len(chunks) == 1
                               else f"{choice.placeholder} ({part + 1}/{len(chunks)})")
                add_select(self, chunk, self._choice_callback(choice),
                           placeholder=placeholder, row=row)
                row += 1

        for toggle in (c for c in controls if isinstance(c, _Toggle)):
            on = toggle.read(config)
            add_button(self, f"{toggle.label}: {'On' if on else 'Off'}",
                       self._toggle_callback(toggle, on),
                       style=discord.ButtonStyle.success if on else discord.ButtonStyle.secondary,
                       row=row)

        if self.screen.modal and live:
            add_button(self, self.screen.modal_label, self._modal_callback,
                       style=discord.ButtonStyle.primary, row=row)
        # Appearance, so a borrow shows its source's -- on its own levels, see `pick_mood_avatar`.
        if self.action.value == "neuro" and live and not self.parent.is_borrowed:
            add_button(self, "Mood avatars…", self._mood_avatars_callback,
                       style=discord.ButtonStyle.primary, row=row)
        # A row of its own: the one above is full with both switches on. A borrow's are its own.
        if self.action.value == "neuro" and config.get("bond_engine_enabled"):
            add_button(self, "Reset bonds", self._reset_bonds_callback,
                       style=discord.ButtonStyle.danger, row=row + 1)

        add_button(self, "◀ Back", self._back_callback, style=discord.ButtonStyle.secondary,
                   row=row)

    def _choice_callback(self, choice: '_Choice'):
        async def callback(interaction: discord.Interaction):
            value = interaction.data['values'][0]
            if value == choice.read(self._config):
                # What it already reads as: nothing to write. Load-bearing where one select
                # reads two stored values as one -- Web Search over "rag" stays "rag".
                await interaction.response.edit_message(view=self.framed(await self.embed()))
                return
            await self._apply(interaction, choice.to_payload(value))
        return callback

    def _toggle_callback(self, toggle: '_Toggle', currently_on: bool):
        # The current value is captured when the button is built rather than re-read on
        # click: the button's own label already told the user which way it will go, and
        # re-reading would let a double click land on a stale read and flip twice.
        async def callback(interaction: discord.Interaction):
            await self._apply(interaction, toggle.to_payload(not currently_on))
        return callback

    async def _modal_callback(self, interaction: discord.Interaction):
        factory = globals()[self.screen.modal]
        config = dict(self._config)

        # The image prompt lives in `prompts`, encrypted, and its modal reads it off the
        # config dict it is handed. Seeded here for the same reason _act_image_toggle
        # seeded it: the factory signature takes one dict.
        if self.screen.modal == "ProfileImageGenSettingsModal" and not self.parent.is_borrowed:
            prompts = self.cog.profile_manager._get_profile_prompts(
                self.parent.user_id, self.parent.profile_name) or {}
            config["image_generation_prompt"] = prompts.get("image_generation_prompt")

        args = [self.cog, self.parent.profile_name, config]
        if _MODAL_TAKES_BORROWED.get(self.screen.modal, True):
            args.append(self.parent.is_borrowed)
        await interaction.response.send_modal(factory(
            *args, values_only=True, callback=self._after_modal,
            target_user_id=self.parent.user_id))

    async def _reset_bonds_callback(self, interaction: discord.Interaction):
        await asyncio.to_thread(self.cog.persona_content.reset_bonds,
                                self.parent.user_id, self.parent.profile_name)
        await interaction.response.edit_message(view=self.framed(await self.embed()))

    async def _mood_avatars_callback(self, interaction: discord.Interaction):
        await interaction.response.send_modal(MoodAvatarModal(
            self.cog, self.parent.user_id, self.parent.profile_name, on_saved=self._after_modal))

    async def _after_modal(self, interaction: discord.Interaction):
        self._build_view()
        await self.original_interaction.edit_original_response(view=self.framed(await self.embed()))

    async def _back_callback(self, interaction: discord.Interaction):
        self.stop()
        await self.parent.reopen(interaction)

    async def on_error(self, interaction: discord.Interaction, error: Exception, item: ui.Item):
        print(f"ProfileFunctionView({self.action.value}) error: {error}")
        traceback.print_exc()
        try:
            await interaction.followup.send(embed=text_embed("Something went wrong applying that."), ephemeral=True)
        except Exception:
            pass


#: Factories that predate the `is_borrowed` positional and do not take it.
_MODAL_TAKES_BORROWED = {
    "ProfileDirectorDeskModal": False,
    "ProfileTrainingParamsModal": False,
    "ProfileLTMParamsModal": False,
    "ProfileLTMSummarizationModal": False,
}




#: The line under each Persona field's name (100 characters at most).
_PERSONA_HINTS = {
    "character": "Name, age, what they are and what they do.",
    "backstory": "Where they come from and what has happened to them.",
    "personality_traits": "Their temperament and habits.",
    "likes": "What they enjoy.",
    "dislikes": "What they avoid or can't stand.",
}


class EditUserProfilePersonaModal(ui.Modal):
    def __init__(self, cog_instance, profile_name: str, current_persona_data: Dict[str, List[str]], user_id: int, callback=None):
        self.cog_instance: MimicCog = cog_instance
        self.profile_name = profile_name
        self.user_id = user_id
        self.callback = callback
        # Appearance has its own modal (AppearanceModal); a modal holds five fields at most.
        self.persona_sections_order = [k for k in cog_instance.persona_modal_sections_order if k != "appearance"]

        # Same sentinel ConfigModal uses: in bulk the fields are collected here and
        # handed to `callback`, so the bulk flow can never present a different set of
        # persona sections from the single-profile flow.
        title = ("Set Persona for Multiple Profiles" if profile_name == "BULK_APPLY"
                 else f"Edit Persona for Profile: '{profile_name}'")[:45]
        super().__init__(title=title)

        self.inputs: List[ui.TextInput] = []
        for key in self.persona_sections_order:
            decrypted_content = "\n".join(self.cog_instance.storage_manager._decrypt_data(line) for line in current_persona_data.get(key, []))
            trunc_content = decrypted_content[:PERSONA_TEXT_INPUT_MAX_LENGTH]
            if len(decrypted_content) > PERSONA_TEXT_INPUT_MAX_LENGTH:
                print(f"Warn: Section '{key}' truncated for modal (profile: {profile_name}, user: {user_id}).")
            
            lbl=key.replace('_',' ').title(); lbl=lbl[:42]+"..." if len(lbl)>45 else lbl
            text_input = ui.TextInput(custom_id=f"persona_{key}", style=discord.TextStyle.paragraph, default=trunc_content,
                                      required=False, max_length=PERSONA_TEXT_INPUT_MAX_LENGTH)
            self.inputs.append(text_input)
            self.add_item(ui.Label(text=lbl, component=text_input, description=_PERSONA_HINTS.get(key)))
            
    async def on_submit(self, i: discord.Interaction):
        if i.response.is_done():
            return
        await i.response.defer(ephemeral=True,thinking=True)
        updated_persona_data:Dict[str,List[str]]={c.custom_id.replace("persona_",""): c.value.splitlines() for c in self.inputs}

        if self.profile_name == "BULK_APPLY":
            if self.callback:
                await self.callback(i, updated_persona_data)
            return

        success = await self.cog_instance.profile_manager.update_user_profile_persona(
            self.user_id, self.profile_name, updated_persona_data, i.channel_id
        )
        scope = f"your profile '{self.profile_name}'"
        message = f"Persona sections for {scope} {'updated' if success else 'update failed -- that profile could not be written'}."

        await i.followup.send(embed=text_embed(message), ephemeral=True)
        if success:
            await maybe_prompt_rating_after_edit(
                self.cog_instance, i, self.user_id, self.profile_name)
    async def on_error(self, i: discord.Interaction, e: Exception):
        await report_form_error(i, 'EditUserProfilePersonaModal', e, 'Form error.')

class EditUserProfileAIInstructionsModal(ui.Modal):
    def __init__(self, cog_instance, profile_name: str, current_instr:str, user_id: int, callback=None,
                 ticked: Optional[Dict[str, Any]] = None):
        self.cog:MimicCog=cog_instance
        self.profile_name = profile_name
        self.user_id = user_id
        self.callback = callback

        title = ("Set AI Instructions for Multiple Profiles" if profile_name == "BULK_APPLY"
                 else f"Edit AI Instructions for Profile: '{profile_name}'")[:45]
        super().__init__(title=title)

        current = current_instr if isinstance(current_instr, list) else []
        # Discord's five components: one group of boxes, then four parts. The style guide has
        # its own screen under Training, so Part 4 is a part like the others.
        # Each box's cost, from the text as resolved (a /mod override counts as itself), and an
        # estimate, as every model's tokeniser counts differently. Enhance Awareness's group
        # half is left to the Instructions help page: there is no room for both under 100.
        ticked = ticked or {}
        self.ticks = ui.CheckboxGroup(required=False, min_values=0, max_values=len(INSTRUCTION_TICKS), options=[
            discord.CheckboxGroupOption(
                label=label, value=key, default=bool(ticked.get(key)),
                description=f"{does} ~{_estimate_text_tokens(self.cog.global_prompts.get(mod_key, text)):,} tokens."[:100]
                if does else None)
            for key, label, mod_key, text, does in INSTRUCTION_TICKS])
        self.add_item(ui.Label(text="MimicAI's own guidance", component=self.ticks,
                               description="Kept up to date for you, never copied into the profile."))
        self.parts = [ui.TextInput(label=f"Part {n}", style=discord.TextStyle.paragraph,
                                   default=self.cog.storage_manager._decrypt_data(current[n - 1]) if len(current) >= n else "",
                                   required=False, max_length=AI_INSTRUCTIONS_PART_MAX_LENGTH)
                      for n in range(1, 5)]
        for part in self.parts:
            self.add_item(part)

    async def on_submit(self, i:discord.Interaction):
        await i.response.defer(ephemeral=True,thinking=True)
        instr_list = [part.value for part in self.parts]
        ticks = {key: key in self.ticks.values for key, *_ in INSTRUCTION_TICKS}

        if self.profile_name == "BULK_APPLY":
            if self.callback:
                await self.callback(i, instr_list, ticks)
            return

        success = await self.cog.profile_manager.update_user_profile_ai_instructions(
            self.user_id, self.profile_name, instr_list, i.channel_id, ticks=ticks
        )
        scope=f"your profile '{self.profile_name}'"
        message = f"AI Instructions for {scope} {'updated' if success else 'update failed -- that profile could not be written'}."

        await i.followup.send(embed=text_embed(message),ephemeral=True)
        # The ticks are not moderated text, so a change to them alone leaves the rating current.
        if success:
            await maybe_prompt_rating_after_edit(
                self.cog, i, self.user_id, self.profile_name)
    async def on_error(self, i: discord.Interaction, e: Exception):
        await report_form_error(i, 'EditUserProfileAIInstrModal', e, 'Form error.')

def ProfileParamsModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    fields = [
        {"label": "Temperature (0.0-2.0)", "custom_id": "temperature", "default": str(current_params.get("temperature", defaultConfig.GEMINI_TEMPERATURE)), "required": False},
        {"label": "Top P (0.0-1.0)", "custom_id": "top_p", "default": str(current_params.get("top_p", defaultConfig.GEMINI_TOP_P)), "required": False},
        {"label": "Top K (integer 0-100)", "custom_id": "top_k", "default": str(current_params.get("top_k", defaultConfig.GEMINI_TOP_K)), "required": False},
    ]
    def parser(v):
        c = {}
        c.update(_ranged(v, "temperature", 0.0, 2.0, "Temperature"))
        c.update(_ranged(v, "top_p", 0.0, 1.0, "Top P"))
        c.update(_ranged(v, "top_k", 0, 100, "Top K", _pi))
        return {"config": c}
    return ConfigModal(cog, profile_name, is_borrowed, "Set Profile Generation Parameters", fields, parser, callback, target_user_id)

def ProfileSTMParamsModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id=None):
    # Override Defaults opens a form on "" for a key it does not hold (`_SparseSeed`).
    opened_unset = current_params.get("always_read_synopsis") == ""
    always = ui.Checkbox(custom_id="always_read_synopsis", default=always_reads_synopsis(current_params))
    fields = [
        {"label": f"STM Length (0-{STM_LIMIT_MAX})", "custom_id": "stm_length", "default": str(current_params.get("stm_length", defaultConfig.CHATBOT_MEMORY_LENGTH)), "required": False},
        ui.Label(text="Always Read Synopsis", component=always, description=(
            "⚠️ Off: read only while inside STM. No effect unless STM is below the "
            "session's Compaction trigger.")),
    ]
    def parser(v):
        c = _ranged(v, "stm_length", 0, STM_LIMIT_MAX, "STM Length", _pi)
        # Left ticked on a form that opened unset stays unset, as a blank box does:
        # storing the tick would pin today's default.
        if not (v["always_read_synopsis"] and opened_unset):
            c["always_read_synopsis"] = v["always_read_synopsis"]
        return {"config": c}
    return ConfigModal(cog, profile_name, is_borrowed, "STM Parameters", fields, parser, callback, target_user_id)

def ProfileTrainingParamsModal(cog, profile_name: str, current_params: Dict[str, Any], values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    fields = [
        {"label": "Context Size (0-10)", "custom_id": "training_context_size", "default": str(current_params.get("training_context_size", defaultConfig.TRAINING_CONTEXT_SIZE)), "required": False},
        {"label": "Relevance Threshold (0.0-1.0)", "custom_id": "training_relevance_threshold", "default": str(current_params.get("training_relevance_threshold", defaultConfig.TRAINING_RELEVANCE_THRESHOLD)), "required": False}
    ]
    def parser(v):
        c = {}
        c.update(_ranged(v, "training_context_size", 0, 10, "Context Size", _pi))
        c.update(_ranged(v, "training_relevance_threshold", 0.0, 1.0, "Relevance Threshold"))
        return {"config": c}
    return ConfigModal(cog, profile_name, False, "Set Profile Training Parameters", fields, parser, callback, target_user_id)

def ProfileLTMParamsModal(cog, profile_name: str, current_params: Dict[str, Any], values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    fields = [
        {"label": "Creation Interval (5-100 replies)", "custom_id": "ltm_creation_interval", "default": str(current_params.get("ltm_creation_interval", 10)), "required": False, "placeholder": "Default: 10"},
        {"label": "Recall Context Size (0-10)", "custom_id": "ltm_context_size", "default": str(current_params.get("ltm_context_size", 3)), "required": False, "placeholder": "Default: 3"},
        {"label": "Relevance Threshold (0.0-1.0)", "custom_id": "ltm_relevance_threshold", "default": str(current_params.get("ltm_relevance_threshold", 0.75)), "required": False, "placeholder": "Default: 0.75"}
    ]
    def parser(v):
        c = {}
        c.update(_ranged(v, "ltm_creation_interval", 5, 100, "Interval", _pi))
        c.update(_ranged(v, "ltm_context_size", 0, 10, "Context Size", _pi))
        c.update(_ranged(v, "ltm_relevance_threshold", 0.0, 1.0, "Relevance Threshold"))
        return {"config": c}
    return ConfigModal(cog, profile_name, False, "LTM Parameters", fields, parser, callback, target_user_id)

def ProfileLTMSummarizationModal(cog, profile_name: str, current_instructions: str, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    decrypted = cog.storage_manager._decrypt_data(current_instructions)
    fields = [{
        "label": "AI Instructions for Summarization",
        "custom_id": "ltm_summarization_instructions",
        "style": discord.TextStyle.paragraph,
        "default": decrypted,
        "required": False,
        "max_length": 2000,
        "placeholder": "Leave blank for the default. The conversation excerpt is appended automatically."
    }]
    def parser(v):
        default = cog.profile_manager._default_ltm_summarization_instructions()
        ins = _ps(v["ltm_summarization_instructions"]) or ""
        # Stored as absence when it is the default, rather than as a copy of it. Saving
        # the text would pin this profile to today's wording, which is the thing
        # resolve_ltm_summarization_instructions exists to undo -- and a box submitted
        # unedited is by far the commonest way this screen is used. A blank box is the
        # same absence, and resolves to the default.
        if is_shipped_ltm_prompt(ins, default):
            ins = ""
        return {"prompts": {"ltm_summarization_instructions": cog.storage_manager._encrypt_data(ins)}}
    return ConfigModal(cog, profile_name, False, "Set LTM Summarization Instructions", fields, parser, callback, target_user_id)

def _span(bounds) -> str:
    return f"{bounds[0]:g} to {bounds[1]:g}"


def ProfileTypingSettingsModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    fields = [] if values_only else [
        {"label": "Enable Realistic Typing (on/off)", "custom_id": "realistic_typing_enabled", "default": "on" if current_params.get("realistic_typing_enabled") else "off", "required": True},
        {"label": "Mode (sentence/word)", "custom_id": "typing_mode", "default": _typing_mode(current_params), "required": False, "placeholder": "Default: sentence"},
        {"label": "Cursor (after/below/prefix/off)", "custom_id": "typing_cursor", "default": str(current_params.get("typing_cursor") or DEFAULT_TYPING_CURSOR), "required": False, "placeholder": f"Default: {DEFAULT_TYPING_CURSOR}"},
    ]
    fields.extend([
        {"label": f"Characters per Second ({_span(LIMIT_TYPING_CPS)})", "custom_id": "typing_cps", "default": str(current_params.get("typing_cps", DEFAULT_TYPING_CPS)), "required": False, "placeholder": f"Default: {DEFAULT_TYPING_CPS:g}"},
        {"label": f"Max Delay per Sentence ({_span(LIMIT_TYPING_MAX_DELAY)} s)", "custom_id": "typing_max_delay", "default": str(current_params.get("typing_max_delay", DEFAULT_TYPING_MAX_DELAY)), "required": False, "placeholder": f"Default: {DEFAULT_TYPING_MAX_DELAY:g}"},
    ])
    def parser(v):
        c = {}
        if "realistic_typing_enabled" in v:
            c["realistic_typing_enabled"] = _pb(v["realistic_typing_enabled"])
        if "typing_mode" in v:
            m = _ps(v["typing_mode"])
            if m: c["typing_mode"] = "word" if m.lower() == "word" else "sentence"
        for key, name, bounds in (("typing_cps", "Characters per second", LIMIT_TYPING_CPS),
                                  ("typing_max_delay", "Max delay", LIMIT_TYPING_MAX_DELAY)):
            number = _pf(v[key])
            if number is None:
                continue
            if not bounds[0] <= number <= bounds[1]:
                raise ValueError(f"{name} must be from {_span(bounds)}.")
            c[key] = number
        cur = _ps(v.get("typing_cursor"))
        if cur:
            cur = cur.lower()
            if cur not in TYPING_CURSOR_MODES:
                raise ValueError(f"Cursor must be one of: {', '.join(TYPING_CURSOR_MODES)}")
            c["typing_cursor"] = cur
        return {"config": c}
    return ConfigModal(cog, profile_name, is_borrowed, "Realistic Typing Settings", fields, parser, callback, target_user_id)

def ProfileLineSpacingModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, callback=None, target_user_id: Optional[int] = None):
    """Line Spacing as text, for the bulk wizard and Override Defaults alone: one profile
    is set on the row's own screen, whose switch and selects hold every value."""
    def mode(key, default):
        return str(current_params.get(key) or default)

    fields = [
        {"label": "Remove Blank Lines (on/off)", "custom_id": "line_spacing_enabled", "default": "on" if current_params.get("line_spacing_enabled") else "off", "required": True},
        {"label": "Opening Line (merge/keep/always)", "custom_id": "line_spacing_opening", "default": mode("line_spacing_opening", "merge"), "required": False, "placeholder": "Default: merge"},
        {"label": "Closing Line (merge/keep/always)", "custom_id": "line_spacing_closing", "default": mode("line_spacing_closing", "merge"), "required": False, "placeholder": "Default: merge"},
        {"label": "Markdown Blocks (protect/merge)", "custom_id": "line_spacing_markdown", "default": mode("line_spacing_markdown", "protect"), "required": False, "placeholder": "Default: protect"},
    ]

    def parser(v):
        c = {}
        if "line_spacing_enabled" in v:
            c["line_spacing_enabled"] = _pb(v["line_spacing_enabled"])
        for key, name, modes in (("line_spacing_opening", "Opening Line", LINE_SPACING_GAP_MODES),
                                 ("line_spacing_closing", "Closing Line", LINE_SPACING_GAP_MODES),
                                 ("line_spacing_markdown", "Markdown Blocks", LINE_SPACING_MARKDOWN_MODES)):
            value = (_ps(v.get(key)) or "").lower()
            if not value:
                continue
            if value not in modes:
                raise ValueError(f"{name} must be one of: {', '.join(modes)}")
            c[key] = value
        return {"config": c}
    return ConfigModal(cog, profile_name, is_borrowed, "Line Spacing", fields, parser, callback, target_user_id)

def ProfileImageSamplingModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    """Temperature / Top P / Top K for the *image* slot only.

    Separate keys from the text profile's `temperature`/`top_p`/`top_k` because the
    image request goes to a different model: one number cannot serve both, and the
    image paths build no generation_config at all, so before these existed an image
    request carried no sampling fields whatsoever.

    Blank leaves a value alone; a single "-" clears it back to the model's own
    default. That distinction has to be typed, because a modal cannot tell an
    untouched field from a deliberately emptied one.
    """
    def gv(k):
        v = current_params.get(k)
        return "" if v in (None, "") else str(v)

    fields = [
        {"label": "Image Temperature (0.0-2.0)", "custom_id": "image_temperature", "default": gv("image_temperature"), "required": False, "placeholder": "Blank = model default. '-' clears."},
        {"label": "Image Top P (0.0-1.0)", "custom_id": "image_top_p", "default": gv("image_top_p"), "required": False, "placeholder": "Blank = model default. '-' clears."},
        {"label": "Image Top K (integer 0-100)", "custom_id": "image_top_k", "default": gv("image_top_k"), "required": False, "placeholder": "Blank = model default. '-' clears."},
    ]

    def parser(v):
        c = {}
        for key, cast, lo, hi in (("image_temperature", float, 0.0, 2.0),
                                  ("image_top_p", float, 0.0, 1.0),
                                  ("image_top_k", int, 0, 100)):
            raw = (v.get(key) or "").strip()
            if not raw:
                continue
            if raw == "-":
                c[key] = ""
                continue
            try:
                parsed = cast(raw)
            except ValueError:
                raise ValueError(f"{key.replace('_', ' ').title()} must be a number")
            if not (lo <= parsed <= hi):
                raise ValueError(f"{key.replace('_', ' ').title()} out of range ({lo}-{hi})")
            c[key] = parsed
        return {"config": c}

    return ConfigModal(cog, profile_name, is_borrowed, "Image Sampling Parameters", fields, parser, callback, target_user_id)


def ProfileImageGenSettingsModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    fields = [] if values_only else [
        {"label": "Enable Image Gen (on/off)", "custom_id": "image_generation_enabled", "default": "on" if current_params.get("image_generation_enabled") else "off", "required": True}
    ]
    if not is_borrowed:
        enc = current_params.get("image_generation_prompt")
        dec = cog.storage_manager._decrypt_data(enc) if enc else ""
        fields.append({"label": "Image Generation Prompt", "custom_id": "image_generation_prompt", "style": discord.TextStyle.paragraph, "default": dec, "required": False, "max_length": 2000})
        
    def parser(v):
        c = {}
        if "image_generation_enabled" in v:
            c["image_generation_enabled"] = _pb(v["image_generation_enabled"])
        p = {}
        if not is_borrowed and "image_generation_prompt" in v:
            pr = _ps(v["image_generation_prompt"])
            p["image_generation_prompt"] = cog.storage_manager._encrypt_data(pr) if pr else None
        return {"config": c, "prompts": p}
    return ConfigModal(cog, profile_name, is_borrowed, "Image Generation Settings", fields, parser, callback, target_user_id)

#: What the Voices API takes: a BCP-47 tag, and the three genders it files voices under.
_LANGUAGE_TAG = re.compile(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*")
GOOGLE_VOICE_GENDERS = ("female", "male", "neutral")
#: A voice id as Google spells them (`voice_...`, a library name); anything else is refused
#: before it reaches a URL path.
_VOICE_ID = re.compile(r"[\w.-]{1,100}")


class _VoiceFormModal(ui.Modal):
    """A few text fields, handed to `on_submit` as {custom_id: value, stripped}."""

    def __init__(self, title: str, fields: List[Dict[str, Any]], on_submit):
        super().__init__(title=title[:45])
        self._on_submit = on_submit
        for field in fields:
            self.add_item(ui.TextInput(**field))

    async def on_submit(self, interaction: discord.Interaction):
        await self._on_submit(interaction, {c.custom_id: (c.value or "").strip() for c in self.children})


class MediaOptionsMixin:
    """What the image-output and voice pickers share: the "let the model decide" row and
    the voice dropdowns.

    Both settings are fixed enumerations the API validates strictly, and neither
    survives a text box: "16;9" and "Kore " are accepted by a modal and answered by a
    400 -- a missing image, or a failed voice line, on every request. A dropdown of the
    values the model actually carries is the only version of this that cannot be typed
    wrong.

    Adopters provide `_current_value(key)`, `_apply(key, value)`, `_render()` and
    `_build_view()`. The single-profile pickers write straight through to the profile;
    the bulk ones stage into the wizard's changeset, which is the only difference
    between them.
    """

    #: The "let the model decide" row. Applied as "" rather than as a sentinel, because
    #: an absent value is already what MediaService.resolve_image_output_params reads as
    #: "send no such field" -- storing a marker would only mean stripping it back out.
    AUTO = "__auto__"

    #: Voices per page for an OpenRouter model, leaving room for the two page controls.
    _VOICES_PER_PAGE = 23

    def _voice_model(self) -> Optional[str]:
        """The speech model whose voices the select offers. None offers the Gemini voices,
        which is what the bulk picker does: its profiles may be on different models."""
        return None

    def _offered_voices(self) -> Optional[tuple]:
        """The voices of an OpenRouter speech model, or None for a Google one.

        An OpenRouter model the speech catalogue does not list offers nothing to choose.
        """
        model = self._voice_model()
        if not (isinstance(model, str) and model.startswith("OPENROUTER/")):
            return None
        return self.cog.api_service.speech_catalogue.voices(model[len("OPENROUTER/"):]) or ()

    def _add_voice_select(self, key: str, row: int):
        """The voices of the model this voice is for, a page at a time.

        Paged through an option rather than a pair of buttons because the select has an
        option cap but the view has rows to spare, and it keeps the whole control in one
        component -- the timezone picker settled the same question the same way.

        A Gemini model's thirty voices page by gender: Google's own attribute for the voice,
        published on the Cloud Text-to-Speech side rather than in the Gemini API docs, and
        the filter someone casting a character reaches for first; the one-word character
        narrows it from there. An OpenRouter model's voices are whatever it lists, with
        nothing to group them by, so they page by count -- some models list ninety.
        """
        offered = self._offered_voices()
        if offered is None:
            options, placeholder = self._gemini_voice_options(key)
        elif offered:
            options, placeholder = self._listed_voice_options(key, offered)
        else:
            return  # Nothing to choose from; the screen says so.

        select = ui.Select(placeholder=placeholder, options=options, row=row)

        async def callback(interaction: discord.Interaction):
            chosen = select.values[0]
            if chosen.startswith("__page_"):
                self.voice_page = int(chosen.rsplit("_", 1)[1])
            else:
                self._apply(key, chosen)
            self._build_view()
            await interaction.response.edit_message(**self._render())

        select.callback = callback
        self.add_item(select)

    def _gemini_voice_options(self, key: str):
        """(options, placeholder) for one gender's page of the thirty Gemini voices."""
        current = self._current_value(key) or DEFAULT_SPEECH_VOICE
        page = min(self.voice_page, len(TTS_VOICE_GROUPS) - 1)
        gender, chunk = TTS_VOICE_GROUPS[page]

        options = []
        for page_idx, (other_gender, other) in enumerate(TTS_VOICE_GROUPS):
            if page_idx == page:
                continue
            options.append(discord.SelectOption(
                label=f"Switch to {other_gender.lower()} voices",
                value=f"__page_{page_idx}", emoji="📑",
                description=f"{len(other)} voices"))

        for name, character, _gender in chunk:
            options.append(discord.SelectOption(
                label=name, value=name, description=character,
                default=(name == current)))
        return options, f"Choose a voice ({gender.lower()}, {len(chunk)})..."

    def _listed_voice_options(self, key: str, offered: tuple):
        """(options, placeholder) for one page of the voices an OpenRouter model lists."""
        per_page = self._VOICES_PER_PAGE
        pages = (len(offered) - 1) // per_page + 1
        page = min(self.voice_page, pages - 1)
        current = self._current_value(key)

        options = []
        if page > 0:
            options.append(discord.SelectOption(
                label="Previous voices", value=f"__page_{page - 1}", emoji="◀️",
                description=f"Page {page} of {pages}"))
        if page < pages - 1:
            options.append(discord.SelectOption(
                label="More voices", value=f"__page_{page + 1}", emoji="▶️",
                description=f"Page {page + 2} of {pages}"))
        for voice in offered[page * per_page:(page + 1) * per_page]:
            options.append(discord.SelectOption(label=voice[:100], value=voice[:100],
                                                default=(voice == current)))
        return options, f"Choose a voice ({len(offered)} on this model)..."


class ImageOutputRows:
    """Image Output as one setting to a row with its Change button beside it, for one profile
    and for the bulk step alike. Change opens that setting's dropdown, paged past 25.

    Adopters provide `_current_value`, `_apply`, `_image_rows`, `_image_head`, `_image_foot`
    and `_image_buttons`, and draw with `_build_image`."""

    #: Whether an unset value is "unchanged" (a changeset) rather than the model's default.
    STAGES = False
    #: Options to a page once paged, leaving room for Previous, the jump and Next.
    PER_PAGE = 22
    #: (key, label, values) of the setting whose dropdown is open.
    picking: Optional[tuple] = None
    picker_page = 0
    _row_buttons: list = []

    @property
    def controls(self) -> list:
        return self._row_buttons + super().controls

    def clear_items(self):
        # The old panel goes too: it holds its buttons, and counts against the message's 40.
        self._row_buttons, self._panel = [], None
        return super().clear_items()

    def _words(self, key: str) -> str:
        value = self._current_value(key)
        if value is None and self.STAGES:
            return "unchanged"
        if key == "image_grounding_mode":
            return IMAGE_GROUNDING_LABELS.get(value) or "off"
        return value or "model default"

    async def _redraw_image(self, interaction: discord.Interaction):
        self._build_image()
        await interaction.response.edit_message(view=self)

    def _build_image(self):
        self.clear_items()
        panel = ui.Container(accent_colour=discord.Colour.blurple())
        panel.add_item(ui.TextDisplay(f"## Image Output\n{self._image_head()}"))
        group = None
        # A divider between groups only: each row already costs three of the message's 40.
        for heading, key, label, values, hint in self._image_rows():
            if heading != group:
                group = heading
                panel.add_item(ui.Separator())
                panel.add_item(ui.TextDisplay(f"### {heading}"))
            value = "fixed by the model" if values is None else choice(self._words(key))
            words = f"{label}: {value}" + (f"\n-# {hint}" if hint else "")
            if values is None:
                panel.add_item(ui.TextDisplay(words))
                continue
            button = ui.Button(label="Change", style=discord.ButtonStyle.secondary)

            async def open_picker(i: discord.Interaction, row=(key, label, values)):
                self.picking, self.picker_page = row, 0
                await self._redraw_image(i)
            button.callback = open_picker
            self._row_buttons.append(button)
            panel.add_item(ui.Section(ui.TextDisplay(words), accessory=button))
        if foot := self._image_foot():
            panel.add_item(ui.Separator())
            panel.add_item(ui.TextDisplay(foot))
        self._panel = panel
        if self.picking:
            self._add_image_picker()
        else:
            self._image_buttons()
        self._lay_out()

    def _add_image_picker(self):
        key, label, values = self.picking
        current = self._current_value(key)
        searching = key == "image_grounding_mode"
        notes = {"image_aspect_ratio": IMAGE_ASPECT_RATIO_NOTES, "image_size": IMAGE_SIZE_NOTES,
                 "image_quality": IMAGE_QUALITY_NOTES, "image_background": IMAGE_BACKGROUND_NOTES,
                 "image_thinking_level": IMAGE_THINKING_NOTES,
                 "image_grounding_mode": IMAGE_GROUNDING_NOTES}[key]
        # A changeset with nothing staged preselects nothing: Discord sends no event for
        # the option already picked, so "model default" could never be staged.
        options = [discord.SelectOption(
            label="Off" if searching else "Model default", value=self.AUTO,
            description=("No search before the image is drawn." if searching
                         else "Send no preference; the model picks."),
            default=current == "" or (current is None and not self.STAGES))]
        options += [discord.SelectOption(
            label=IMAGE_GROUNDING_LABELS.get(v, v) if searching else v, value=v,
            description=notes.get(v), default=current == v) for v in values]

        per_page = 25 if len(options) <= 25 else self.PER_PAGE
        pages = (len(options) - 1) // per_page + 1
        page = max(0, min(self.picker_page, pages - 1))
        shown = options[page * per_page:(page + 1) * per_page]
        if pages > 1:
            shown = paged_nav_options(page, pages) + shown

        async def turn(i: discord.Interaction, to: int):
            self.picker_page = to
            await self._redraw_image(i)

        async def pick(i: discord.Interaction):
            chosen = i.data["values"][0]
            prev_value, jump_value, next_value = PAGE_NAV_VALUES
            if chosen == jump_value:
                await i.response.send_modal(PageJumpModal(pages, turn, zero_indexed=True))
            elif chosen in (prev_value, next_value):
                await turn(i, page + (1 if chosen == next_value else -1))
            else:
                self._apply(key, "" if chosen == self.AUTO else chosen)
                self.picking = None
                await self._redraw_image(i)
        add_select(self, shown, pick, row=0, placeholder=f"{label}...")

        async def cancel(i: discord.Interaction):
            self.picking = None
            await self._redraw_image(i)
        add_button(self, "Cancel", cancel, row=1)


class SingleProfileMediaOptionsView(ImageOutputRows, MediaOptionsMixin, PanelView):
    """Image output settings and TTS voice for one profile, written as they are chosen.

    One view over both subjects rather than two near-identical ones: they differ only
    in which selects get built, which is `mode`.
    """

    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, profile_name: str,
                 mode: str, is_borrowed: bool = False, user_id: Optional[int] = None,
                 voice_samples: Optional[List[Optional[Dict[str, Any]]]] = None):
        super().__init__(timeout=300)
        self.cog = cog
        self.original_interaction = interaction
        self.user_id = user_id or interaction.user.id
        self.profile_name = profile_name
        self.is_borrowed = is_borrowed
        self.mode = mode
        self.voice_page = 0
        #: Each slot's voice sample record, None for an empty slot, read by whoever opened
        #: the screen.
        self.voice_samples = list(voice_samples or [None] * VOICE_SAMPLE_SLOTS)
        #: The last Search Voice Library answer, offered as a select until the next search.
        self.library_results: List[Dict[str, Any]] = []
        self._build_view()

    def _profile(self) -> Dict[str, Any]:
        return self.cog.profile_manager._get_profile_config(
            self.user_id, self.profile_name, self.is_borrowed) or {}

    def _current_value(self, key: str):
        return self._profile().get(key)

    def _voice_model(self) -> Optional[str]:
        return self._profile().get("speech_model") or NO_FALLBACK

    def _apply(self, key: str, value: Any):
        data = self._profile()
        data[key] = value
        self.cog.profile_manager._save_profile_config(
            self.user_id, self.profile_name, data, self.is_borrowed)

    def _render(self) -> Dict[str, Any]:
        return {"view": self.framed(self.embed())}

    def framed(self, embed: discord.Embed, **kwargs):
        if self.mode != "image":
            return super().framed(embed, **kwargs)
        self._build_image()  # rows with buttons, which an embed cannot hold
        return self

    def _image_model(self) -> str:
        return self._profile().get("image_generation_model") or NO_FALLBACK

    def _image_head(self) -> str:
        head = (f"-# {self.profile_name}. Changes save as you make them.\n"
                f"Image model: `{self._image_model()}`")
        if image_model_caps(self._image_model()) is OPENROUTER_IMAGE_CAPS_UNKNOWN:
            head += "\n-# This model is not in the OpenRouter image list, so no options are sent with it."
        return head

    def _image_rows(self) -> list:
        caps = image_model_caps(self._image_model())
        if caps is OPENROUTER_IMAGE_CAPS_UNKNOWN:
            return []
        rows = [("Shape", "image_aspect_ratio", "Aspect ratio", caps["ratios"] or None, ""),
                ("Shape", "image_size", "Resolution", caps["sizes"] or None, "")]
        if caps["quality"]:
            rows.append(("Look", "image_quality", "Quality", caps["quality"], ""))
        if caps.get("background"):
            rows.append(("Look", "image_background", "Background", caps["background"], ""))
        if caps["thinking"]:
            rows.append(("Look", "image_thinking_level", "Thinking",
                         caps.get("thinking_levels", IMAGE_THINKING_LEVELS), ""))
        # Web Search runs before the request, so every model has it; Native needs the model's own.
        native = (IMAGE_GROUNDING_TOOL_MODES if caps["image_search"]
                  else IMAGE_GROUNDING_TOOL_MODES[:1] if caps["grounding"] else ())
        hint = ""
        if self._current_value("image_grounding_mode") in IMAGE_GROUNDING_TOOL_MODES and not native:
            hint = ("Native is saved, but this model has no search of its own, so nothing is "
                    "sent. Web Search works with any image model.")
        rows.append(("Research", "image_grounding_mode", "Search grounding", ("rag",) + native, hint))
        return rows

    def _image_foot(self) -> str:
        data = self._profile()
        caps = image_model_caps(self._image_model())
        lines = []
        if caps["max_refs"]:
            lines.append(f"Reference images: up to {caps['max_refs']} per request")
        if caps["sampling"]:
            set_ = [f"{label} `{data.get(key)}`"
                    for key, label in (("image_temperature", "temperature"),
                                       ("image_top_p", "Top P"), ("image_top_k", "Top K"))
                    if data.get(key) not in (None, "")]
            lines.append(f"Sampling: {', '.join(set_) or 'model default'}")
        else:
            lines.append("This model takes no temperature, Top P or Top K.")
        lines.append("-# A setting this model does not take stays on the profile and is left "
                     "out of the request.")
        if not data.get("image_generation_enabled"):
            lines.append("⚠️ Image generation is currently **off** for this profile.")
        return "\n".join(lines)

    def _image_buttons(self):
        pass  # written as chosen, so there is nothing to confirm

    def embed(self) -> discord.Embed:
        """The same copy `_feedback` built, in the frame every other screen uses.

        This view, the model picker and the thinking picker were the three settings
        screens still rendering as a wall of bold plain text while the function screens
        and every bulk step rendered embeds -- an accident of age, not a decision: each
        was purpose-built before `ProfileFunctionView` existed and nothing went back.
        The body is unchanged; only the frame is.
        """
        e = discord.Embed(
            title="Image Output" if self.mode == "image" else "TTS Voice",
            description=None if self.mode == "image" else self._feedback(),
            colour=discord.Colour.blurple())
        e.set_footer(text=f"{self.profile_name} \u00b7 changes save as you make them")
        return e

    def _feedback(self) -> str:
        data = self._profile()
        lines = []

        model = data.get("speech_model") or NO_FALLBACK
        stored = data.get("speech_voice")
        offered = self._offered_voices()
        if offered is None:
            voice = stored or DEFAULT_SPEECH_VOICE
            verbatim = speaks_verbatim(model)
            if voice.startswith(GOOGLE_VOICE_PREFIX):
                lines.append(f"**Voice:** `{voice[len(GOOGLE_VOICE_PREFIX):]}` (Google voice id)")
                lines.append(f"-# Gemini 3.8 and later only, so `{DEFAULT_SPEECH_VOICE}` speaks on this "
                             "model instead." if not verbatim else
                             "-# A designed or replicated voice speaks only with a key from the Google "
                             f"project that made it; with any other, `{DEFAULT_SPEECH_VOICE}` speaks.")
            else:
                described = " · ".join(d for d in (TTS_VOICE_GENDER.get(voice),
                                                   TTS_VOICE_CHARACTER.get(voice)) if d)
                lines.append(f"**Voice:** `{voice}`" + (f" ({described})" if described else ""))
                if voice.lower() not in TTS_VOICE_LOOKUP:
                    lines.append(f"-# Not a Gemini voice, so `{DEFAULT_SPEECH_VOICE}` speaks instead.")
            lines.append(f"**Speech model:** `{model}`")
            lines.append("\nVoices are grouped by gender, then described by Google's own "
                         "one-word character. Everything beyond that — accent, mood, pacing — is "
                         "the Director's Desk, not the voice.")
            if verbatim:
                lines.append("Search Voice Library reaches Google's hundreds more; Use Voice ID takes "
                             "one made in Google AI Studio; Design a Voice makes one from a description.")
        else:
            lines.append(f"**Voice:** `{stored or 'model default'}`")
            if offered and (stored or "").lower() not in {v.lower() for v in offered}:
                lines.append(f"-# Not one this model lists, so `{offered[0]}` speaks instead.")
            lines.append(f"**Speech model:** `{model}`")
            note = ("These are the voices this model lists on OpenRouter." if offered else
                    "This model lists no voices to choose from, so it speaks in its own.")
            lines.append(f"\n{note} The Director's Desk reaches Google speech models only: "
                         "an OpenRouter model is sent the reply alone.")
        slot = self._voice_slot()
        selected = self.voice_samples[slot - 1]
        if selected:
            if model.startswith("OPENROUTER/"):
                clones = self.cog.api_service.speech_catalogue.clones(model[len("OPENROUTER/"):])
            else:
                clones = speaks_verbatim(model) and bool(selected.get("consent_mime_type"))
            lines.append(f"**Voice sample:** slot {slot} \u00b7 `{selected.get('filename') or 'recording'}`"
                         + (" with a transcript" if selected.get("transcript") else "")
                         + (" and a consent recording" if selected.get("consent_mime_type") else ""))
            if clones:
                lines.append("-# This model clones it, so the profile speaks in that voice.")
            elif not model.startswith("OPENROUTER/") and speaks_verbatim(model):
                lines.append("-# Gemini clones a voice only with the speaker's consent recording, so the "
                             "voice above is used. Add one with `/profile voice_sample consent:`.")
            else:
                lines.append("-# This model cannot clone a voice, so the voice above is used. Choose "
                             "a model marked 'clones voices' to hear the sample.")
        elif any(self.voice_samples):
            lines.append(f"**Voice sample:** slot {slot} \u00b7 empty, so the voice above is used.")
        elif self.cog.voice_samples.may_set_voice_sample(self.user_id, self.profile_name):
            lines.append("-# Give this profile a cloned voice with `/profile voice_sample`.")
        if not data.get("speech_tts_enabled"):
            lines.append("\n⚠️ TTS is currently **off** for this profile.")

        return "\n".join(lines)

    def _build_view(self):
        if self.mode == "image":
            return self._build_image()
        self.clear_items()
        self._add_voice_select("speech_voice", 0)
        if self.library_results:
            self._add_library_select(1)
        if any(self.voice_samples):
            self._add_voice_slot_select(2)
        if self._offered_voices() is None and speaks_verbatim(self._voice_model()):
            add_button(self, "Search Voice Library", self._search_library, emoji="🔎", row=3)
            add_button(self, "Use Voice ID", self._use_voice_id, emoji="🆔", row=3)
            add_button(self, "Design a Voice", self._design_voice, emoji="🎨", row=3)
        slot = self._voice_slot()
        if self.voice_samples[slot - 1] and self.cog.voice_samples.may_set_voice_sample(
                self.user_id, self.profile_name):
            add_button(self, f"Remove Slot {slot}", self._remove_voice_sample,
                       style=discord.ButtonStyle.danger, row=4)

    def _voice_slot(self) -> int:
        return self.cog.voice_samples.voice_sample_slot(self.user_id, self.profile_name)

    def _add_voice_slot_select(self, row: int):
        """The three slots, one always selected: only that one is sent, and an empty one
        speaks with the preset voice. Shown once any slot is filled -- until then there is
        nothing to choose between, and the screen says how to fill one."""
        current = self._voice_slot()
        own = self.cog.voice_samples.may_set_voice_sample(self.user_id, self.profile_name)
        options = []
        for slot, record in enumerate(self.voice_samples, start=1):
            if record:
                label = f"Slot {slot} \u00b7 {record.get('filename') or 'recording'}"
                description = "With a transcript" if record.get("transcript") else "No transcript"
            else:
                label = f"Slot {slot} \u00b7 Empty"
                description = (f"Fill it with /profile voice_sample slot:{slot}" if own
                               else "Speaks with the preset voice")
            options.append(discord.SelectOption(label=label[:100], value=str(slot),
                                                description=description, default=(slot == current)))

        select = ui.Select(placeholder="Voice sample slot...", options=options, row=row)

        async def callback(interaction: discord.Interaction):
            self._apply(VOICE_SAMPLE_SLOT_KEY, int(select.values[0]))
            self._build_view()
            await interaction.response.edit_message(**self._render())

        select.callback = callback
        self.add_item(select)

    def _add_library_select(self, row: int):
        """The last library search's voices; choosing one stores it as its Google id."""
        current = self._current_value("speech_voice")
        options = []
        for idx, voice in enumerate(self.library_results[:25]):
            voice_id = voice_id_of(voice)
            about = " · ".join(", ".join(map(str, v)) if isinstance(v, list) else str(v)
                               for v in (voice.get(k) for k in ("accent", "gender", "pitch", "persona")) if v)
            options.append(discord.SelectOption(
                label=str(voice.get("display_name") or voice_id)[:100], value=str(idx),
                description=about[:100] or None, default=(stored_google_voice(voice_id) == current)))
        select = ui.Select(placeholder=f"Library results ({len(options)})...", options=options, row=row)

        async def callback(interaction: discord.Interaction):
            self._apply("speech_voice", stored_google_voice(voice_id_of(self.library_results[int(select.values[0])])))
            self._build_view()
            await interaction.response.edit_message(**self._render())

        select.callback = callback
        self.add_item(select)

    def _google_speech_model(self, interaction: discord.Interaction):
        """The profile's speech model on the key this server's lines are spoken with -- through
        the factory, so the data policy and the cooldown judge a Voices API call as a line."""
        return self.cog.api_service._instantiate_model(
            self._voice_model(), interaction.guild_id, interaction.user.id, config_owner_id=self.user_id,
            speech=True, google_key_error="No Google key is set up here.")

    async def _voice_form(self, interaction: discord.Interaction, title: str, fields: List[Dict[str, Any]],
                          run, pending: str = "⏳ Asking Google…") -> None:
        """Opens a form, then runs `run(model, values)` against Google and redraws the screen.

        A language and gender, where the form asks, are checked here: Google answers an
        unknown one with an empty list or a 400, which reads as nothing matching. While
        Google works the screen says so, with its buttons off: a second press of Design a
        Voice would make a second voice in the project.
        """
        async def submit(modal_interaction: discord.Interaction, values: Dict[str, str]):
            values["gender"] = values.get("gender", "").lower()
            if values["gender"] and values["gender"] not in GOOGLE_VOICE_GENDERS:
                await modal_interaction.response.send_message(
                    embed=text_embed(f"❌ Gender is one of {', '.join(GOOGLE_VOICE_GENDERS)}, or blank."), ephemeral=True)
                return
            if values.get("language") and not _LANGUAGE_TAG.fullmatch(values["language"]):
                await modal_interaction.response.send_message(
                    embed=text_embed("❌ Language is a code like `en-GB` or `ja-JP`, or blank."), ephemeral=True)
                return
            await modal_interaction.response.edit_message(view=panel(text_embed(pending)))
            try:
                note = await run(self._google_speech_model(modal_interaction), values)
            except Exception as e:
                note = {"embed": text_embed(f"❌ {_format_api_error(e)}")}
            self._build_view()
            await modal_interaction.edit_original_response(**self._render())
            if note:
                await modal_interaction.followup.send(**note, ephemeral=True)

        await interaction.response.send_modal(_VoiceFormModal(title, fields, submit))

    async def _search_library(self, interaction: discord.Interaction):
        async def run(model, values):
            self.library_results = await model.list_voices(values["search"], values["language"], values["gender"])
            return None if self.library_results else {"embed": text_embed("No voices matched that search.")}

        await self._voice_form(interaction, "Search Voice Library", [
            {"label": "Search", "custom_id": "search", "required": False, "max_length": 100,
             "placeholder": "e.g. warm, narrator, gravelly"},
            {"label": "Language", "custom_id": "language", "required": False, "max_length": 20,
             "placeholder": "e.g. en-GB"},
            {"label": "Gender", "custom_id": "gender", "required": False, "max_length": 10,
             "placeholder": "female, male or neutral"},
        ], run)

    async def _use_voice_id(self, interaction: discord.Interaction):
        async def run(model, values):
            voice_id = values["voice_id"]
            if not _VOICE_ID.fullmatch(voice_id):
                return {"embed": text_embed("❌ That is not a voice id: letters, digits, `_`, `-` and `.` only.")}
            if voice_id.lower() not in TTS_VOICE_LOOKUP and await model.get_voice(voice_id) is None:
                return {"embed": text_embed("❌ " + GOOGLE_VOICE_NOT_FOUND.format(voice=voice_id))}
            self._apply("speech_voice", stored_google_voice(voice_id))
            return None

        await self._voice_form(interaction, "Use Voice ID", [
            {"label": "Voice ID", "custom_id": "voice_id", "required": True, "max_length": 100,
             "placeholder": "e.g. voice_abc123, from Google AI Studio"},
        ], run)

    async def _design_voice(self, interaction: discord.Interaction):
        data = self._profile()

        async def run(model, values):
            voice_id, preview = await model.design_voice(values["description"], self.profile_name[:100],
                                                         values["gender"], values["language"])
            self._apply("speech_voice", GOOGLE_VOICE_PREFIX + voice_id)
            if not preview:
                return None
            # discord.File opens the file now, and an open handle still reads once the path
            # is unlinked: nothing is left in the temp directory whether or not it is sent.
            try:
                file = discord.File(preview, filename="voice_preview.wav")
            finally:
                os.remove(preview)
            return {"embed": text_embed(f"A preview of **{self.profile_name}**'s new voice, now selected."),
                    "file": file}

        await self._voice_form(interaction, "Design a Voice", [
            {"label": "Describe the voice", "custom_id": "description", "required": True, "max_length": 500,
             "style": discord.TextStyle.paragraph,
             "default": "; ".join(v for v in (data.get("speech_archetype"), data.get("speech_accent")) if v) or None,
             "placeholder": "Age, timbre, accent and manner, in a sentence or two."},
            {"label": "Language", "custom_id": "language", "required": False, "max_length": 20,
             "placeholder": "e.g. en-AU"},
            {"label": "Gender", "custom_id": "gender", "required": False, "max_length": 10,
             "placeholder": "female, male or neutral"},
        ], run, f"🎨 Designing **{self.profile_name}**'s voice with Google. This can take a little "
                "while; the preview arrives here when it is ready.")

    async def _remove_voice_sample(self, interaction: discord.Interaction):
        slot = self._voice_slot()
        await self.cog.voice_samples.delete_voice_sample(self.user_id, self.profile_name, slot)
        self.voice_samples[slot - 1] = None
        self._build_view()
        await interaction.response.edit_message(**self._render())


class ModelPickerMixin(ReportErrorMixin):
    """The model-selection machinery shared by the single-profile and bulk pickers.

    SingleProfileModelView and ModelApplyView present the same picker over different
    targets -- one profile versus a selected set -- and had drifted into two copies of
    the option builder, the Ollama probe, the select class and the 48-line API/category
    button row. The copies differed only in where they read the Ollama host from, and in
    one missing truncation (see `_create_model_options`).

    Adopters must provide `view_mode`, `category`, `ollama_working`, `_build_view`,
    `_get_selection_feedback_message`, and `_ollama_host_url`.
    """

    #: (the button a picker may set, its words, the embed field saying where it stands).
    _BESIDE = (("_hosts_button", "Hosts", "Pinned Hosts"), ("_tier_button", "Google Tier", None),
               ("_think_button", "Thinking", "Thinking"),
               ("_fallback_button", "Fallback Indicator", "Fallback Indicator"))

    def _clear_panel(self):
        """Ahead of a rebuild: no rows and no buttons held for the panel."""
        self._panel_parts = None
        for name, _label, _field in self._BESIDE:
            setattr(self, name, None)

    def _settle_panel(self, lead: list, model_rows: Dict[str, ui.ActionRow]):
        """Puts the pickers inside the panel: `lead` rows under the heading, each slot's
        dropdown under its field, and the buttons beside their own lines."""
        buttons = [(label, self.lift(getattr(self, name)), field)
                   for name, label, field in self._BESIDE if getattr(self, name) is not None]
        self._panel_parts = (lead, model_rows, buttons)
        self.framed(self.embed())

    def framed(self, embed: discord.Embed, *, note: Optional[str] = None, **kwargs):
        if getattr(self, "_panel_parts", None) is None:
            return super().framed(embed, note=note, **kwargs)
        lead, model_rows, buttons = self._panel_parts
        fields = {f.name: f.value for f in embed.fields}
        beside, skip = [], []
        for label, button, field in buttons:
            value = fields.get(field)
            skip.append(field)
            if label == "Thinking" and beside:
                beside.append(None)
            beside.append((f"**{label}**" + ("" if value is None else
                           f"\n{value}" if "\n" in value else f": {value}"), button))
        return self.compose_fields(embed, lead=lead, under=model_rows, beside=beside,
                                   skip=skip, note=note)

    def _get_top_models(self, provider: str, target_config_key: str) -> List[str]:
        host = self._ollama_host_url() if provider == 'ollama' else None
        return self.cog.api_service.get_top_models(provider, target_config_key, ollama_host=host)

    @staticmethod
    def preferred_api(cog, user_id) -> str:
        """The API tab Models opens on: the user's provider, Google until they choose."""
        return "openrouter" if cog.user_settings.provider_preference(user_id) == "openrouter" else "google"

    def _may_use_ollama(self) -> bool:
        """Ollama is offered only on the bot owner's own configs -- see OLLAMA_OWNER_ONLY.

        Asked of `user_id`, the owner of whatever this picker writes to, because that is
        who the model factory checks at call time.
        """
        return self.cog.user_settings.may_use_ollama(getattr(self, "user_id", None))

    def _shows_training_models(self) -> bool:
        """Whether this picker offers OpenRouter models that may train on prompts.

        Asked of `user_id` for the same reason `_may_use_ollama` is -- see
        `may_pick_training_models`. Every catalogue read below passes it on.
        """
        return may_pick_training_models(getattr(self, "user_id", None))

    def _ollama_host_url(self) -> str:
        """Where this view reads the configured Ollama host from."""
        raise NotImplementedError

    #: category -> the (config key, wording, default) triples it presents, in row order.
    #: Shared so the two pickers cannot disagree about which models a category holds --
    #: they already had, with the single-profile summary defaulting the image model to an
    #: unprefixed id that its own builder prefixed.
    #: One category per function, each holding that function's primary and its retry.
    #: Media and Tools used to pair two unrelated functions in one category, which left
    #: nowhere to put a fallback for either of them -- two slots, both already spoken
    #: for. Splitting them gives every model in the bot the same primary/fallback shape
    #: the response model has always had.
    _CATEGORY_KEYS = {
        'response':  (("primary_model", "Primary", PRIMARY_MODEL_NAME),
                      ("fallback_model", "Fallback", FALLBACK_MODEL_NAME)),
        'image':     (("image_generation_model", "Image Generation", NO_FALLBACK),
                      ("image_generation_fallback_model", "Image Fallback", NO_FALLBACK)),
        'tts':       (("speech_model", "Text-to-Speech", NO_FALLBACK),
                      ("speech_fallback_model", "TTS Fallback", NO_FALLBACK)),
        'grounding': (("grounding_rag_model", "Grounding Summariser", GROUNDING_RESEARCHER_MODEL),
                      ("grounding_rag_fallback_model", "Grounding Fallback", GROUNDING_RESEARCHER_FALLBACK)),
        'ltm':       (("ltm_model", "LTM Summariser", UTILITY_MODEL),
                      ("ltm_fallback_model", "LTM Fallback", UTILITY_FALLBACK_MODEL)),
        'training':  (("training_analysis_model", "Training Analysis", PRIMARY_MODEL_NAME),
                      ("training_analysis_fallback_model", "Training Fallback", FALLBACK_MODEL_NAME)),
    }

    _CATEGORY_LABELS = (
        ("response", "Response", "The models behind the profile's own replies."),
        ("image", "Image Generation", "The model behind !image and !imagine."),
        ("tts", "TTS Generation", "The speech model used for voice rounds."),
        ("grounding", "Grounding Summariser", "Runs Web Search's searches, and summarises them."),
        ("ltm", "LTM Summariser", "Turns conversations into long-term memories."),
        ("training", "Training Analysis", "Writes a style guide from training examples."),
    )

    #: Categories Ollama cannot serve, so the API switch skips it: grounding must run a web
    #: search, and image and speech have no Ollama path. Offered anyway, the tab lists the
    #: Google models (`get_top_models`) and stores them as `OLLAMA/...`, which always fail.
    _NO_OLLAMA_CATEGORIES = ("grounding", "image", "tts")

    @classmethod
    def display_model(cls, value) -> str:
        """How a stored model value reads in a summary."""
        if not is_real_model(value):
            return NO_FALLBACK
        if auto_tier(value):
            return auto_wording(value)
        return cls.strip_prefix(value)

    def _auto_label(self, value, key: str) -> str:
        """`display_model`, and for MimicAI Auto the model its tier runs this slot on today.
        Not on the tier choices themselves, which read as the tier alone."""
        shown = self.display_model(value)
        if not auto_tier(value):
            return shown
        slot = next((s for s, fallback in AUTO_SLOT_PAIRS.items() if key in (s, fallback)), key)
        model = resolve_auto_model(self.cog, value, "primary" if key == slot else "fallback", slot)
        return f"{shown} ({self.display_model(model)})"

    #: Category -> the AUTO_SLOT_PAIRS Primary key its MimicAI Auto tiers fill. Read off this
    #: mixin's table, so /mod's System Models tabs -- whose own table it is not -- offer none.
    _AUTO_SLOTS = {category: slots[0][0] for category, slots in _CATEGORY_KEYS.items()
                   if slots[0][0] in AUTO_SLOT_PAIRS}

    @staticmethod
    def strip_prefix(value) -> str:
        """Drops the internal routing prefix so the user sees the model they picked."""
        text = str(value)
        for prefix in ("GOOGLE/", "OPENROUTER/", "OLLAMA/"):
            if text.startswith(prefix):
                return text[len(prefix):]
        return text

    def _add_category_select(self, row: int = 0):
        """The category picker, as a dropdown rather than a button that cycles.

        It was one button labelled with the *current* category, advancing a step per
        click: reaching LTM from Response took three clicks, and the other three
        categories were named nowhere in the interface. The single-profile view then
        carried a second, redundant row of category buttons besides. One dropdown, four
        named options, one click to any of them.
        """
        options = [discord.SelectOption(label=f"Category: {label}", value=value,
                                        description=desc, default=(self.category == value))
                   for value, label, desc in self._CATEGORY_LABELS]
        select = ui.Select(placeholder="Choose a model category...", options=options, row=row)

        async def callback(interaction: discord.Interaction):
            chosen = select.values[0]
            # Image and speech models browse catalogues of their own, so a browse key and
            # pages from one catalogue mean nothing on the other side of the switch.
            if self._OWN_CATALOGUES.get(chosen) != self._OWN_CATALOGUES.get(self.category):
                self.or_browse = BROWSE_POPULAR
                self.or_browse_page = 0
                self.or_model_page = 0
            self.category = chosen
            self._build_view()
            await interaction.response.edit_message(**self._picker_render())

        select.callback = callback
        self.add_item(select)
        return select

    def _picker_render(self) -> Dict[str, Any]:
        """Edit kwargs for this picker's own message.

        Still a hook though both adopters now render embeds: the bulk picker is a step
        of the wizard and has its own footer and staging field, and CustomModelModal and
        OllamaHostModal reach back into whichever view opened them. Routing every
        rebuild through here is what stops one overwriting the other's message body
        with the wrong shape.
        """
        return {"view": self.framed(self.embed())}

    class GenericModelSelect(ui.Select):
        def __init__(self, placeholder: str, options: list, row: int, target_config_key: str):
            super().__init__(placeholder=placeholder, options=options, row=row)
            self.target_config_key = target_config_key

        async def callback(self, interaction: discord.Interaction):
            view = self.view
            if self.values[0] in ModelPickerMixin._MODEL_NAV_VALUES:
                await view._turn_openrouter_page(interaction, "or_model_page", self.values[0])
                return
            if self.values[0] == "ollama_offline":
                checking = getattr(view, 'ollama_working', None) == "processing"
                await interaction.response.send_message(
                    embed=text_embed("Still checking the Ollama host -- try again in a moment." if checking
                    else "Ollama is offline or has no models downloaded."), ephemeral=True)
                return
            if self.values[0] == "custom_option":
                await interaction.response.send_modal(CustomModelModal(view, self.target_config_key))
            else: 
                view._save_changes(self.target_config_key, self.values[0])
                if self.target_config_key in AUTO_SLOT_PAIRS and auto_tier(self.values[0]):
                    # A tier is a Primary and a Fallback: choosing it for one takes both.
                    view._save_changes(AUTO_SLOT_PAIRS[self.target_config_key], self.values[0])
                view._build_view()
                await interaction.response.edit_message(**view._picker_render())

    # --- OpenRouter browsing -------------------------------------------------------
    #
    # A select holds 25 options and OpenRouter lists hundreds of text models, so the list
    # is paged the way the session audit pages turns: page controls first, then this
    # screen's fixed rows (Custom, None, Current), then one page of models. A second
    # dropdown above picks what the pages list -- see _add_openrouter_browse_select.

    _MODEL_NAV_VALUES = ("or_models_prev", "or_models_jump", "or_models_next")
    _BROWSE_NAV_VALUES = ("or_browse_prev", "or_browse_jump", "or_browse_next")
    #: 3 controls + Custom + None + Current + 19 models = Discord's 25.
    _OPENROUTER_MODELS_PER_PAGE = 19
    _OPENROUTER_AUTHORS_PER_PAGE = 19
    _BROWSE_GENERAL = (
        (BROWSE_POPULAR, "Most Popular", "The models used most on this bot."),
        (BROWSE_TRENDING, "Trending", "Biggest climbers in OpenRouter's rankings this week."),
        (BROWSE_CHEAPEST, "Cheapest", "Lowest input plus output price first."),
    )
    #: The image category's general row. Trending is not tracked for image models, and
    #: Cheapest cannot rank a per-image price against a per-megapixel one.
    _IMAGE_BROWSE_GENERAL = (
        (BROWSE_POPULAR, "Most Popular", "OpenRouter's own ranking of image models."),
    )
    #: The TTS category's, for the same reasons: speech calls are not counted either, and a
    #: per-character price does not rank against a per-token one.
    _SPEECH_BROWSE_GENERAL = (
        (BROWSE_POPULAR, "Most Popular", "OpenRouter's own ranking of speech models."),
    )
    #: Categories whose OpenRouter tab browses a catalogue other than the text one, by the
    #: APIService attribute holding it.
    _OWN_CATALOGUES = {"image": "image_catalogue", "tts": "speech_catalogue"}

    def _openrouter_catalogue(self):
        """What this picker's OpenRouter tab browses: the image or speech catalogue for those
        categories, the text one for every other. All three answer the same browsing calls."""
        return getattr(self.cog.api_service, self._OWN_CATALOGUES.get(self.category, "catalogue"))

    def _browse_general(self):
        return {"image": self._IMAGE_BROWSE_GENERAL,
                "tts": self._SPEECH_BROWSE_GENERAL}.get(self.category, self._BROWSE_GENERAL)

    def _openrouter_browse(self) -> str:
        return getattr(self, "or_browse", BROWSE_POPULAR)

    def _shows_openrouter_browse(self) -> bool:
        """Whether this screen gives the Browse dropdown a row of its own."""
        return self.view_mode == 'openrouter' and getattr(self, "_BROWSE_ROW_AVAILABLE", True)

    def _allows_no_fallback(self, target_config_key: str) -> bool:
        """Whether this slot offers NONE: every Fallback, the response one included."""
        return target_config_key == "fallback_model" or target_config_key in UTILITY_FALLBACK_KEYS.values()

    def _openrouter_model_options(self, current_val, target_config_key: str) -> List[discord.SelectOption]:
        catalogue = self._openrouter_catalogue()
        browse = self._openrouter_browse()
        ids, _note = catalogue.browse(browse, show_training=self._shows_training_models())
        per_page = self._models_per_page()
        num_pages = max(1, (len(ids) - 1) // per_page + 1)
        page = max(0, min(getattr(self, "or_model_page", 0), num_pages - 1))
        self.or_model_page = page

        opts = paged_nav_options(page, num_pages, values=self._MODEL_NAV_VALUES, nav_suffix=" of models")
        if not self._shows_openrouter_browse():
            opts += self._auto_tier_options(skip=current_val)
        opts.append(discord.SelectOption(label="Custom Model...", value="custom_option",
                                         description="Enter manually via modal"))
        if self._allows_no_fallback(target_config_key):
            opts.append(discord.SelectOption(
                label=NO_FALLBACK, value=NO_FALLBACK,
                description="Do not try a second model when this one fails.",
                default=not is_real_model(current_val)))
            if not is_real_model(current_val):
                current_val = None
        if current_val and auto_tier(current_val):
            opts.append(discord.SelectOption(label=f"Current: {self._auto_label(current_val, target_config_key)}"[:100],
                                             value=current_val, default=True))
        elif current_val:
            current_id = self.strip_prefix(current_val)
            opts.append(discord.SelectOption(
                label=f"Current: {catalogue.label(current_id)}"[:100], value=current_val,
                description=catalogue.describe(current_id), default=True))

        drop_author = browse.startswith(AUTHOR_PREFIX)
        start = page * per_page
        for model_id in ids[start:start + per_page]:
            value = f"OPENROUTER/{model_id}"
            if value == current_val:
                continue
            opts.append(discord.SelectOption(
                label=catalogue.label(model_id, drop_author=drop_author), value=value,
                description=catalogue.describe(model_id)))
        return opts[:25]

    def _add_openrouter_browse_select(self, row: int):
        """Most Popular, Trending and Cheapest first on every page, then authors A-Z."""
        catalogue = self._openrouter_catalogue()
        authors = catalogue.authors(show_training=self._shows_training_models())
        browse = self._openrouter_browse()
        per_page = self._authors_per_page()
        num_pages = max(1, (len(authors) - 1) // per_page + 1)
        page = max(0, min(getattr(self, "or_browse_page", 0), num_pages - 1))
        self.or_browse_page = page

        opts = paged_nav_options(page, num_pages, values=self._BROWSE_NAV_VALUES, nav_suffix=" of authors")
        opts += self._auto_tier_options()
        for value, label, description in self._browse_general():
            opts.append(discord.SelectOption(label=label, value=value, description=description,
                                             default=(browse == value)))
        start = page * per_page
        for author in authors[start:start + per_page]:
            value = AUTHOR_PREFIX + author.slug
            opts.append(discord.SelectOption(label=author.name[:100], value=value,
                                             description=catalogue.describe_author(author),
                                             default=(browse == value)))
        select = ui.Select(placeholder="Browse OpenRouter models...", options=opts[:25], row=row)

        async def callback(interaction: discord.Interaction):
            value = select.values[0]
            if value in self._BROWSE_NAV_VALUES:
                await self._turn_openrouter_page(interaction, "or_browse_page", value)
                return
            if auto_tier(value):
                # A tier is a Primary and a Fallback, so choosing one takes both slots.
                slot = self._AUTO_SLOTS[self.category]
                self._save_changes(slot, value)
                self._save_changes(AUTO_SLOT_PAIRS[slot], value)
                self._build_view()
                await interaction.response.edit_message(**self._picker_render())
                return
            self.or_browse = value
            self.or_model_page = 0
            self._build_view()
            await interaction.response.edit_message(**self._picker_render())

        select.callback = callback
        self.add_item(select)
        return select

    async def _turn_openrouter_page(self, interaction: discord.Interaction, attr: str, value: str):
        """Previous, next or jump, for either paged dropdown; `attr` names whose page it is."""
        if value.endswith("_jump"):
            if attr == "or_model_page":
                ids, _note = self._openrouter_catalogue().browse(
                    self._openrouter_browse(), show_training=self._shows_training_models())
                total, per_page = len(ids), self._models_per_page()
            else:
                total = len(self._openrouter_catalogue().authors(show_training=self._shows_training_models()))
                per_page = self._authors_per_page()

            async def jump(i: discord.Interaction, page: int):
                setattr(self, attr, page)
                self._build_view()
                await i.response.edit_message(**self._picker_render())

            await interaction.response.send_modal(PageJumpModal(
                max(1, (total - 1) // per_page + 1), jump, zero_indexed=True))
            return
        setattr(self, attr, getattr(self, attr, 0) + (-1 if value.endswith("_prev") else 1))
        self._build_view()
        await interaction.response.edit_message(**self._picker_render())

    def _add_openrouter_details(self, embed: discord.Embed, slots) -> None:
        """What the embed says about browsing and about each chosen OpenRouter model.

        `slots` is (wording, stored value) per model slot on screen.
        """
        if self.view_mode != 'openrouter':
            return
        catalogue = self._openrouter_catalogue()
        browse = self._openrouter_browse()
        show_training = self._shows_training_models()
        _ids, note = catalogue.browse(browse, show_training=show_training)
        if self._shows_openrouter_browse():
            label = next((lbl for value, lbl, _d in self._browse_general() if value == browse), None)
            if label is None:
                slug = browse[len(AUTHOR_PREFIX):]
                label = next((a.name for a in catalogue.authors(show_training=show_training)
                              if a.slug == slug), slug)
            line = f"-# Browsing **{label}**" + (f" — {note}" if note else "")
        else:
            line = f"-# {note}" if note else ""
        if line:
            embed.description = f"{embed.description or ''}\n{line}".strip()
        for wording, value in slots:
            if not (isinstance(value, str) and value.startswith("OPENROUTER/")):
                continue
            model_id = self.strip_prefix(value)
            details = catalogue.detail_lines(model_id)
            if details:
                embed.add_field(name=f"{wording} · {catalogue.label(model_id)}"[:256],
                                value=details[:1024], inline=False)

    def _create_model_options(self, current_val: str, target_config_key: str) -> List[discord.SelectOption]:
        if self.view_mode == 'subscription':
            catalogue = self.cog.api_service.catalogue
            opts = [discord.SelectOption(label=catalogue.label(self.strip_prefix(m))[:100], value=m,
                                         default=(m == current_val))
                    for m in self._subscription_curated()]
            if self._allows_no_fallback(target_config_key):
                opts.append(discord.SelectOption(
                    label=NO_FALLBACK, value=NO_FALLBACK, default=current_val is None,
                    description="Do not try a second model when this one fails."))
            return opts
        if self.view_mode == 'ollama' and not self._may_use_ollama():
            self.view_mode = 'google'
        if self.view_mode == 'openrouter':
            return self._openrouter_model_options(current_val, target_config_key)
        top_models = self._get_top_models(self.view_mode, target_config_key)
        opts = [discord.SelectOption(label="Custom Model...", value="custom_option", description="Enter manually via modal")]

        if self._allows_no_fallback(target_config_key):
            opts.append(discord.SelectOption(
                label=NO_FALLBACK, value=NO_FALLBACK,
                description="Do not try a second model when this one fails.",
                default=not is_real_model(current_val)))
            if not is_real_model(current_val):
                current_val = None

        if current_val:
            # The [:100] truncation was present only in the single-profile copy. Discord
            # rejects an option label over 100 characters, so the bulk picker would raise
            # on a long custom model id; sharing this version fixes that.
            opts.append(discord.SelectOption(label=f"Current: {self.display_model(current_val) if auto_tier(current_val) else current_val}"[:100],
                                             value=current_val, default=True))
        
        prefix = "GOOGLE/"
        if self.view_mode == 'openrouter': prefix = "OPENROUTER/"
        elif self.view_mode == 'ollama': prefix = "OLLAMA/"

        added = len(opts)
        for m in top_models:
            if added >= 25: break
            val = f"{prefix}{m}"
            if current_val != val:
                opts.append(discord.SelectOption(label=m[:100], value=val))
                added += 1
                
        if self.view_mode == 'ollama' and not top_models:
            host = self._ollama_host_url() or OLLAMA_LOCAL_URL
            if getattr(self, 'ollama_working', None) == "processing":
                opts.append(discord.SelectOption(label="Checking Ollama…", value="ollama_offline", description=host[:100]))
            else:
                opts.append(discord.SelectOption(label="⚠️ Ollama Offline / No Models", value="ollama_offline", description=f"Check {host}"[:100]))
            
        return opts

    def _auto_tier_options(self, skip=None) -> List[discord.SelectOption]:
        """MimicAI Auto's tiers the bot owner has given this category a Primary on, by tier
        alone: the model behind one is the owner's to change. The Browse dropdown lists them
        first, or the model rows on a screen with no Browse row."""
        slot = self._AUTO_SLOTS.get(self.category)
        if slot is None:
            return []
        opts = []
        for tier, _wording, description in AUTO_TIERS:
            value = AUTO_MODEL_PREFIX + tier
            if value != skip and is_real_model(resolve_auto_model(self.cog, value, slot=slot)):
                opts.append(discord.SelectOption(label=self.display_model(value),
                                                 value=value, description=description))
        return opts

    def _authors_per_page(self) -> int:
        return self._OPENROUTER_AUTHORS_PER_PAGE - (len(AUTO_TIERS) if self.category in self._AUTO_SLOTS else 0)

    def _models_per_page(self) -> int:
        tiers = self.category in self._AUTO_SLOTS and not self._shows_openrouter_browse()
        return self._OPENROUTER_MODELS_PER_PAGE - (len(AUTO_TIERS) if tiers else 0)

    async def _update_ollama_status(self):
        """Probes this view's Ollama host; the models it lists are read back off the service.

        The probe's model list used to be kept on the view, where nothing read it: the
        dropdown asked the service, so the tab said "Offline / No Models" beside a green
        host button. A host replaced while the probe was out keeps the status its own
        probe sets -- Set Host URL runs one.
        """
        host = self._ollama_host_url()
        answered, _models = await self.cog.api_service.probe_ollama(host)
        if self._ollama_host_url() == host:
            self.ollama_working = answered

    #: Whether this picker has a Subscription tab of its own. One without lists OpenRouter's
    #: models for a subscriber, which is what a subscription runs on.
    _PICKS_SUBSCRIPTION = False

    def _picker_guild_id(self) -> Optional[int]:
        opened = getattr(self, "original_interaction", None) or self.wizard.original_interaction
        return opened.guild_id

    def _reachable_apis(self) -> Set[str]:
        """The APIs a model picked here could run on: those this user can pay for, else those
        the server's keys do."""
        st = self.cog.storage_manager
        return st.own_apis(self.user_id) or st.server_apis(self._picker_guild_id())

    def _api_modes(self) -> List[str]:
        """The API tabs this category's button cycles through. With no key anywhere, the one the
        user prefers, so the models can still be read (`_api_note` points at `/start`)."""
        apis = set(self._reachable_apis())
        if 'subscription' in apis and not self._PICKS_SUBSCRIPTION:
            apis.add('openrouter')
        modes = [m for m in ('google', 'openrouter', 'subscription')
                 if m in apis and (m != 'subscription' or self._PICKS_SUBSCRIPTION)]
        return (modes or [self.preferred_api(self.cog, self.user_id)]) + (
            ['ollama'] if self._may_use_ollama() and self.category not in self._NO_OLLAMA_CATEGORIES
            else [])

    def _settle_api(self):
        """Moves off an API this tab does not offer. Before anything is drawn, or the models
        listed are one API's and the button another's."""
        modes = self._api_modes()
        if self.view_mode not in modes:
            self.view_mode = modes[0]

    def _api_note(self, slots) -> str:
        """The line under a picker's heading when a model there can't run, from the
        (wording, model) pairs it shows, or ''."""
        if not self._reachable_apis():
            return "\n-# There's no API key to run these on yet. `/start` adds one."
        covered = set(self._reachable_apis()) | set(
            self.cog.storage_manager.server_apis(self._picker_guild_id()))
        if 'subscription' in covered:
            return ""  # it runs its own models in place of these
        lines = []
        for wording, value in slots:
            api = {"gemini": "google"}.get(model_provider(value), model_provider(value))
            if is_real_model(value) and api not in covered and api != "ollama":
                lines.append(f"\n-# **{wording}** can't run: no key here covers "
                             f"{'Google' if api == 'google' else 'OpenRouter'}.")
        return "".join(lines)

    def _add_api_buttons(self, *, row: int = 3, guide: bool = True):
        """The API-mode and Ollama-host buttons, identical in both pickers.

        The category button that used to live here is now `_add_category_select`, which
        leaves room on this row for the fallback-indicator toggle that had a row of its
        own. `guide=False` leaves the Ollama Guide off a row with no room for it.
        """
        api_modes = self._api_modes()
        api_labels = {'google': 'API: Google', 'openrouter': 'API: OpenRouter', 'ollama': 'API: Ollama (Local)',
                      'subscription': 'API: Subscription'}

        async def api_cb(i: discord.Interaction):
            next_idx = (api_modes.index(self.view_mode) + 1) % len(api_modes)
            self.view_mode = api_modes[next_idx]
            if self.view_mode != 'ollama':
                self._build_view()
                await i.response.edit_message(**self._picker_render())
                return
            # The tab opens on the host's last answer and asks again behind it. It used to
            # defer, wait on the probe -- most of its two-second timeout through a tunnel --
            # then edit: two round trips to Discord plus the wait, where a tab takes one.
            host = self._ollama_host_url()
            shown = self.cog.api_service.last_ollama_probe(host)
            self.ollama_working = shown[0] if shown else "processing"
            self._build_view()
            await i.response.edit_message(**self._picker_render())
            await self._update_ollama_status()
            if self.view_mode == 'ollama' and self.cog.api_service.last_ollama_probe(host) != shown:
                self._build_view()
                await i.edit_original_response(**self._picker_render())
        if len(api_modes) > 1:
            add_button(self, api_labels[self.view_mode], api_cb, style=discord.ButtonStyle.primary,
                       row=row)

        if self.view_mode == 'ollama':
            host_style = discord.ButtonStyle.secondary
            if getattr(self, 'ollama_working', None) == "processing":
                host_style = discord.ButtonStyle.blurple
            elif getattr(self, 'ollama_working', None) is True:
                host_style = discord.ButtonStyle.success
            elif getattr(self, 'ollama_working', None) is False:
                host_style = discord.ButtonStyle.danger
                
            async def host_cb(i: discord.Interaction):
                await i.response.send_modal(OllamaHostModal(self))
            add_button(self, "Set Host URL", host_cb, style=host_style, row=row)
            
            async def guide_cb(i: discord.Interaction):
                await i.response.send_message(embed=text_embed(OLLAMA_GUIDE_TEXT), ephemeral=True)
            if guide:
                add_button(self, "Guide", guide_cb, style=discord.ButtonStyle.secondary, row=row)

        if self.view_mode == 'openrouter' and self._tier_applies():
            self._add_openrouter_buttons(row=row)
        elif self.view_mode == 'google' and self._tier_applies():
            self._add_google_tier_button(row=row)

    #: Slots whose models go through an adapter other than chat: OpenRouter's image and
    #: speech endpoints are adapters of their own and take neither a tier nor a pin. Only
    #: the chat adapter sends either -- grounding's included, which is built through it.
    _NON_CHAT_MODEL_KEYS = IMAGE_MODEL_KEYS | AUDIO_MODEL_KEYS

    def _tier_applies(self) -> bool:
        """Whether this tab holds a model the tier or a pin can reach.

        On the Image and TTS tabs the tier button used to change a setting nothing on
        those tabs ever sent.
        """
        return any(key not in self._NON_CHAT_MODEL_KEYS
                   for key, _wording, _default in self._CATEGORY_KEYS[self.category])

    def _add_openrouter_buttons(self, *, row: int):
        """The OpenRouter tab's own buttons: Hosts, on every adopter.

        Declared here and implemented nowhere, because the three screens differ in both
        halves -- which Hosts view they open, and what counts as a pin being set on a
        screen that stores, stages or defaults one. A fourth adopter that forgets it
        raises on its first OpenRouter tab rather than quietly shipping no tier control.
        """
        raise NotImplementedError

    def _pinnable_openrouter_models(self) -> List[str]:
        """The OpenRouter model ids on this tab's pinnable slots, once each."""
        return list(dict.fromkeys(self.strip_prefix(value)
                                  for _key, _wording, value in self._pinnable_slots()
                                  if str(value).startswith("OPENROUTER/")))

    def _add_hosts_button(self, *, row: int, view_cls, lit: bool):
        """Opens `view_cls` (a Hosts screen) onto this message, as Thinking opens its
        picker. Lit when a pin is set, so it is never invisible from here."""
        models = self._pinnable_openrouter_models()

        async def hosts_cb(i: discord.Interaction):
            api = self.cog.api_service
            listings = {m: api.cached_openrouter_endpoints(m) for m in models}
            if all(v is not None for v in listings.values()):
                view = view_cls(self, listings)
                await i.response.edit_message(**view._render())
                return
            # A listing is one request per model, but a slow one would outrun the three
            # seconds an interaction gets to answer.
            await i.response.defer()
            fetched = await asyncio.gather(*(api.openrouter_endpoints(m) for m in models))
            view = view_cls(self, dict(zip(models, fetched)))
            await i.edit_original_response(**view._render())

        self._hosts_button = add_button(self, "Hosts…", hosts_cb, row=row,
                   style=discord.ButtonStyle.blurple if lit else discord.ButtonStyle.secondary)

    #: Button colour per Google tier. `None` is not in it: it means "this screen is not
    #: writing the key at all", which the adopters word differently.
    _TIER_BUTTON_STYLES = {
        "": discord.ButtonStyle.secondary,
        "flex": discord.ButtonStyle.success,
        "priority": discord.ButtonStyle.blurple,
    }

    #: How `None` reads on a screen whose cycle includes it.
    _TIER_UNSET_WORDING = "Unchanged"

    def _next_service_tier(self, current):
        """The value one press of the Google tier button moves to from `current`."""
        cycle = self._tier_cycle()
        return cycle[(cycle.index(current) + 1) % len(cycle)] if current in cycle else cycle[0]

    _GOOGLE_TIER_WORDING = {value: label for value, label, _desc in GOOGLE_SERVICE_TIERS}

    def _add_google_tier_button(self, *, row: int):
        """The Google tab's tier: one cycling button, as Google has no hosts to pin. Each
        screen's own "not set" (Unchanged, Platform default) comes with `_tier_cycle`."""
        current = self._current_google_tier()
        style, wording = self.tier_wording(current)

        async def tier_cb(i: discord.Interaction):
            self._set_google_tier(self._next_service_tier(current))
            self._build_view()
            await i.response.edit_message(**self._picker_render())
        self._tier_button = add_button(self, f"Tier: {wording}", tier_cb, style=style, row=row)

    def _current_google_tier(self):
        """Overridden, with `_set_google_tier`, by each screen with no profile to read."""
        return self._get_current_profile_data().get("google_service_tier") or ""

    def _set_google_tier(self, value):
        self._save_changes("google_service_tier", value)

    @classmethod
    def tier_wording(cls, value):
        """(button style, wording) for a stored Google tier.

        Falls through to Standard rather than raising: an imported profile or a shard
        written by a later build can carry a tier this one has never heard of, and the
        picker has to render it. `resolve_google_service_tier` refuses the same
        value at the wire, so nothing unknown is ever actually sent.
        """
        wordings = cls._GOOGLE_TIER_WORDING
        if value is None:
            return discord.ButtonStyle.secondary, cls._TIER_UNSET_WORDING
        if value not in wordings:
            value = ""
        return cls._TIER_BUTTON_STYLES[value], wordings[value]

    def _tier_cycle(self) -> tuple:
        """The states the Google tier button steps through.

        Three here, because the single-profile picker writes on every press and so has
        nothing to represent with a fourth. The two screens that do not write straight
        through -- the bulk staging picker and My Defaults -- prepend `None` for their
        own kind of "not set".
        """
        return ("", "flex", "priority")



class SingleProfileModelView(ModelPickerMixin, PanelView):
    # The curated models a subscription pays for, picked apart from the profile's own
    # (`subscription_models`), on this picker alone: the bulk wizard and Override Defaults
    # set own models only.
    _PICKS_SUBSCRIPTION = True

    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, profile_name: str, is_borrowed: Optional[bool] = None, user_id: Optional[int] = None):
        super().__init__(timeout=300)
        self.cog = cog
        self.original_interaction = interaction
        self.user_id = user_id or interaction.user.id
        self.profile_name = profile_name
        self.view_mode = self.preferred_api(cog, self.user_id)
        # Opens on what runs where it was opened: the subscription's stop where that pays --
        # the server's key in a server, the user's Personal one in a DM.
        if cog.subscriptions.enabled and cog.storage_manager.subscription_payer(
                interaction.guild_id, self.user_id):
            self.view_mode = 'subscription'
        self.category = 'response' # 'response', 'media', 'tools', 'ltm'

        if is_borrowed is not None:
            self.is_borrowed = is_borrowed
        else:
            index = self.cog.profile_manager._get_user_index(self.user_id)
            self.is_borrowed = profile_name in index.get("borrowed", [])
        
        self._build_view()

    def _get_current_profile_data(self) -> Dict[str, Any]:
        return self.cog.profile_manager._get_profile_config(self.user_id, self.profile_name, self.is_borrowed) or {}

    def _ollama_host_url(self) -> str:
        return self._get_current_profile_data().get("ollama_host_url")

    def _subscription_curated(self) -> tuple:
        return subscription_curated(self.cog, self._CATEGORY_KEYS[self.category][0][0])

    def _subscription_slots(self, data: Dict[str, Any]) -> List[tuple]:
        """(config key, wording, the model it runs on a subscription) for this tab."""
        keys = self._CATEGORY_KEYS[self.category]
        chain = subscription_chain(self.cog, data, keys[0][0])
        runs = (chain[0], *chain[1]) if chain else ()
        return [(key, wording, runs[i] if i < len(runs) else None)
                for i, (key, wording, _default) in enumerate(keys)]

    def _save_changes(self, key: str, value: Any):
        target_dict = self._get_current_profile_data()
        if target_dict is not None:
            if self.view_mode == 'subscription' and any(
                    key == k for k, _w, _d in self._CATEGORY_KEYS[self.category]):
                key, value = "subscription_models", {
                    **(target_dict.get("subscription_models") or {}), key: value}
            target_dict[key] = value
            # A pin goes when its model leaves the profile, and the key when no pin is
            # left, so a model picked again months later does not quietly bring one back.
            if "openrouter_endpoints" in target_dict:
                prune_openrouter_endpoints(target_dict)
            self.cog.profile_manager._save_profile_config(self.user_id, self.profile_name, target_dict, self.is_borrowed)
            
            # Clear model cache for this user
            invalidate_model_cache(self.cog, self.user_id)

    def _get_selection_feedback_message(self) -> str:
        """Kept as the embed's description, and as the fallback for any caller that
        still wants a plain string."""
        return ""

    def embed(self) -> discord.Embed:
        """The single-profile picker's own embed, shaped like the bulk one.

        It rendered as bold plain text purely because it predates
        `ProfileFunctionView`; its bulk twin three hundred lines down has always drawn
        an embed from the same table. Same fields, same order, so the two screens are
        recognisably the same screen.
        """
        data = self._get_current_profile_data()
        e = discord.Embed(title=f"Models \u00b7 {self.profile_name}", colour=discord.Colour.blurple())
        e.description = self._get_selection_feedback_message()

        if self.view_mode == 'subscription':
            if self._subscription_curated():
                e.description += "\n-# Used where a MimicAI subscription pays; your own models elsewhere."
                for key, wording_slot, runs in self._subscription_slots(data):
                    if runs or self._allows_no_fallback(key):
                        e.add_field(name=wording_slot, inline=True,
                                    value=f"`{self.strip_prefix(runs) if runs else NO_FALLBACK}`")
            else:
                e.description += "\n-# Not included in the MimicAI subscription."
        else:
            for key, wording_slot, default in self._CATEGORY_KEYS[self.category]:
                e.add_field(name=wording_slot,
                            value=f"`{self._auto_label(data.get(key, default), key)}`", inline=True)
            e.description += self._api_note([(wording_slot, data.get(key, default)) for key, wording_slot, default
                                             in self._CATEGORY_KEYS[self.category]])
        if self.category == 'response':
            state = data.get("show_fallback_indicator", True)
            e.add_field(name="Fallback Indicator",
                        value="**`ON`**" if state else "`OFF`", inline=True)
        if self.view_mode == 'openrouter' and self._tier_applies():
            pins = []
            for _key, slot_wording, value in self._pinnable_slots():
                tag = (resolve_openrouter_endpoint(data, self.strip_prefix(value))
                       if str(value).startswith("OPENROUTER/") else None)
                if tag:
                    pins.append(f"{slot_wording}: `{'Best' if tag == BEST_ENDPOINT else tag}`")
            if pins:
                e.add_field(name="Pinned Hosts", value="\n".join(pins), inline=True)

        if self.category in THINKING_SLOT_KEYS:
            parts = []
            for role, role_label in (("primary", "Primary"), ("fallback", "Fallback")):
                r = resolve_thinking_params(data, self.category, role, cog=self.cog)
                budget = r["thinking_budget"]
                parts.append(f"{role_label} `{r['thinking_level'].title()}`"
                             f"/`{'Dyn' if budget == -1 else budget}`")
            e.add_field(name="Thinking", value=" \u2192 ".join(parts), inline=False)

        self._add_openrouter_details(e, [(wording_slot, data.get(key, default))
                                         for key, wording_slot, default in self._CATEGORY_KEYS[self.category]])
        e.set_footer(text="Saves as you choose")
        return e

    def _build_view(self):
        self.clear_items()
        self._clear_panel()
        #: slot wording -> the row its dropdown sits in, under its line.
        model_rows: Dict[str, ui.ActionRow] = {}
        data = self._get_current_profile_data()
        self._settle_api()

        lead = [self.lift(self._add_category_select(0))]
        if self._shows_openrouter_browse():
            lead.append(self.lift(self._add_openrouter_browse_select(1)))

        if self.view_mode == 'subscription':
            # Only what the subscription runs; a category it doesn't has no dropdowns. A
            # Fallback set to None runs nothing and keeps its dropdown, to be set again.
            curated = bool(self._subscription_curated())
            for key, wording, runs in self._subscription_slots(data):
                if runs or (curated and self._allows_no_fallback(key)):
                    model_rows[wording] = ui.ActionRow(self.GenericModelSelect(
                        f"Select {wording} Model...",
                        self._create_model_options(runs, key), 0, key))
        else:
            for key, wording, default in self._CATEGORY_KEYS[self.category]:
                model_rows[wording] = ui.ActionRow(self.GenericModelSelect(
                    f"Select {wording} Model...",
                    self._create_model_options(data.get(key, default), key), 0, key))

        self._add_api_buttons(row=0)

        if self.category == 'response':
            show_fb = data.get("show_fallback_indicator", True)
            async def fallback_cb(i: discord.Interaction):
                self._save_changes("show_fallback_indicator", not show_fb)
                self._build_view()
                await i.response.edit_message(**self._picker_render())
            self._fallback_button = add_button(
                self, f"Fallback Indicator: {'ON' if show_fb else 'OFF'}", fallback_cb,
                style=discord.ButtonStyle.success if show_fb else discord.ButtonStyle.secondary,
                row=1)

        # Choosing a model and choosing how hard it thinks are one decision, and the
        # thinking picker is keyed on the same four slots this dropdown names -- so it
        # opens from here, onto this message, with a Back that returns to it. Image
        # thinking lives with the other image *output* controls in Media Options, and a
        # speech model accepts none, so neither category offers the button.
        if self.category in THINKING_SLOT_KEYS:
            async def think_cb(i: discord.Interaction):
                view = SingleProfileThinkingView(
                    self.cog, self.original_interaction, self.profile_name,
                    slot=self.category, is_borrowed=self.is_borrowed,
                    user_id=self.user_id, parent_model_view=self)
                await i.response.edit_message(**view._render())
            self._think_button = add_button(self, "Thinking\u2026", think_cb, row=2)
        self._settle_panel(lead, model_rows)

    def _pinnable_slots(self) -> List[tuple]:
        """(config key, wording, stored value) for each slot on this tab a pin could reach."""
        data = self._get_current_profile_data()
        return [(key, wording, data.get(key, default))
                for key, wording, default in self._CATEGORY_KEYS[self.category]
                if key not in self._NON_CHAT_MODEL_KEYS]

    def _add_openrouter_buttons(self, *, row: int):
        """Hosts, onto OpenRouterHostView."""
        data = self._get_current_profile_data()
        lit = any(resolve_openrouter_endpoint(data, m) for m in self._pinnable_openrouter_models())
        self._add_hosts_button(row=row, view_cls=OpenRouterHostView, lit=lit)


class OpenRouterHostView(PanelView):
    """Which OpenRouter endpoint each model on one Models tab is sent to.

    An endpoint is a host at a tier -- Gemini 3.8 Flash lists AI Studio and Vertex at
    flex, standard and priority -- so a model's dropdown offers every one of them, plus
    Auto. One screen: a line a slot saying where its model goes, then the model chosen
    in the first dropdown, its hosts sorted by the second and picked from the third, with
    two filters and Find Best Hosts beneath. Opened from Models onto the same message, with
    a Back that returns to it, as Thinking is. A slot holding a Google or Ollama model says
    why it has no host to choose.

    Find Best Hosts pins every model here to the first endpoint `rank_endpoints` returns,
    Flex hosts included: a pinned Flex host that reports no capacity routes on at standard
    rates. There is no profile-wide tier: a pin names its own, so a tier would only be a
    second way to say the same thing.

    The bulk picker opens BulkOpenRouterHostView, which stages rather than writes, and
    My Defaults opens DefaultsOpenRouterHostView, where a slot left on the platform
    default names no model to list the hosts of.
    """

    _AUTO = "__auto__"
    #: Offered by the bulk screen only: "leave each profile's pin for this model alone".
    _UNCHANGED = "__unchanged__"
    #: Whether a pin may be Best, resolved at each request. Off where the pin is read as a
    #: host tag (/mod).
    _OFFERS_BEST = True

    _TIMEOUT = 300
    #: Hosts per page of the dropdown: 25 options less three of navigation, Auto, Best and the
    #: one that shows a pin the filters hide. The bulk screen adds Unchanged, so takes one fewer.
    _HOSTS_PER_PAGE = 19

    def __init__(self, parent: 'SingleProfileModelView', listings: Dict[str, Any]):
        super().__init__(timeout=self._TIMEOUT)
        self.parent = parent
        self.cog = parent.cog
        self.user_id = parent.user_id
        #: model id -> its endpoints, or None where OpenRouter could not be asked.
        self.listings = listings
        #: model id -> the page of hosts turned to, where it has more than one.
        self._pages: Dict[str, int] = {}
        #: How the focused model's hosts are ordered and which are hidden; the model itself.
        self._sort = "best"
        self._filters: set = set()
        self._focus: Optional[str] = None
        self._build_view()

    def _render(self) -> Dict[str, Any]:
        return {"view": self.framed(self.embed())}

    # --- where the single-profile screen and the bulk one differ ---------------------

    def _chosen(self, model_id: str) -> str:
        """The dropdown value shown chosen for `model_id`: its pinned tag, or Auto."""
        return (resolve_openrouter_endpoint(self.parent._get_current_profile_data(), model_id)
                or self._AUTO)

    def _choose(self, model_id: str, chosen: str):
        """Records one dropdown choice: here, by writing the profile's pin."""
        data = self.parent._get_current_profile_data()
        pins = data.get("openrouter_endpoints")
        pins = dict(pins) if isinstance(pins, dict) else {}
        if chosen == self._AUTO:
            pins.pop(model_id, None)
        else:
            pins[model_id] = chosen
        # Through the picker's own save, which prunes and drops the cached model --
        # a cached OpenRouterModel carries the endpoint it was built with.
        self.parent._save_changes("openrouter_endpoints", pins)

    def _head_options(self, chosen: str) -> List[discord.SelectOption]:
        """The options above the hosts."""
        options = [discord.SelectOption(label="Auto", value=self._AUTO, default=chosen == self._AUTO,
                                        description="Let OpenRouter choose.")]
        if self._OFFERS_BEST:
            options.append(discord.SelectOption(
                label="Best", value=BEST_ENDPOINT, default=chosen == BEST_ENDPOINT,
                description="Picked at each reply from price, speed and uptime, 8-bit first."))
        return options

    def _no_host(self, value) -> tuple:
        """(embed text, dropdown reason) for a slot holding no OpenRouter model."""
        if not is_real_model(value):
            return "No model set.", "not an OpenRouter model"
        if auto_tier(value):
            return (f"`{self.parent.display_model(value)}` is sent where the bot owner routes it.",
                    "routed by the bot owner")
        return (f"`{self.parent.display_model(value)}` is not an OpenRouter model, "
                "so there is no host to choose.", "not an OpenRouter model")

    def _intro(self) -> str:
        return ("Pin a model to one host. If it fails, OpenRouter tries others.\n"
                + ("-# **Best** picks again at each reply on price, speed and uptime, within the data "
                   "policy; 4-bit only if nothing finer passes. **Find Best Hosts** sets every model "
                   "here to Best." if self._OFFERS_BEST else
                   "-# **Find Best Hosts** picks on price, speed and uptime, within the data policy."))

    def _footer(self) -> str:
        return f"{self.parent.profile_name} · saves as you choose"

    @staticmethod
    def _model_id(value) -> Optional[str]:
        text = str(value or "")
        return text[len("OPENROUTER/"):] if text.startswith("OPENROUTER/") else None

    def _endpoint(self, model_id: str, tag: Optional[str]):
        return next((e for e in self.listings.get(model_id) or () if e.tag == tag), None)

    def _tag(self, chosen: str) -> Optional[str]:
        """The pinned tag a dropdown value names, or None for Auto and Unchanged."""
        return None if chosen in (self._AUTO, self._UNCHANGED, BEST_ENDPOINT) else chosen

    def _pin_text(self, model_id: str) -> str:
        """Where `model_id` is pinned, in the words of its line."""
        listing = self.listings.get(model_id)
        chosen = self._chosen(model_id)
        tag = self._tag(chosen)
        if listing is None:
            return ((f"`{tag}` is pinned. " if tag else "")
                    + "Could not get this model's hosts from OpenRouter.")
        if chosen == self._UNCHANGED:
            return "Unchanged. Each profile keeps its own host for this model."
        if chosen == BEST_ENDPOINT:
            ranked = rank_endpoints(listing, only=self._accepted(model_id))
            # Not "now": Best holds a host until clearly beaten, and a server that has
            # opted in to training is not held to the accepted hosts.
            return ("Best. " + (f"Top ranked: {option_label(ranked[0])}, {host_prices(ranked[0])}." if ranked
                                else "No host is known to pass the data policy; servers that "
                                     "enforce it get Auto."))
        if not tag:
            return (f"Auto, {len(listing)} host{'s' if len(listing) != 1 else ''}."
                    if listing else "Auto. No hosts listed.")
        endpoint = self._endpoint(model_id, tag)
        if endpoint is None:
            return f"`{tag}` is no longer listed, so it routes as Auto."
        return (f"{option_label(endpoint)}, {host_prices(endpoint)}"
                + (", zero-retention" if tag in self._zdr(model_id) else "")
                + ("" if endpoint.takes_temperature else ", ignores temperature"))

    def embed(self) -> discord.Embed:
        catalogue = self.parent._openrouter_catalogue()
        lines = [self._intro(), ""]
        for _key, slot, value in self.parent._pinnable_slots():
            model_id = self._model_id(value)
            lines.append(f"**{slot}**: {self._no_host(value)[0]}" if model_id is None else
                         f"**{slot}**, {catalogue.label(model_id)}: {self._pin_text(model_id)}")
        focus = self._focused()
        if focus and self.listings.get(focus):
            lines += ["", self._focus_text(focus)]
        e = discord.Embed(title="OpenRouter Hosts", colour=discord.Colour.blurple())
        e.description = "\n".join(lines)
        e.set_footer(text=self._footer())
        return e

    # --- one model's hosts -------------------------------------------------------------

    def _models(self) -> List[str]:
        return self.parent._pinnable_openrouter_models()

    def _focused(self) -> Optional[str]:
        """The model whose hosts are listed: the one chosen, else the first OpenRouter has hosts for."""
        models = self._models()
        if self._focus not in models:
            self._focus = next((m for m in models if self.listings.get(m)), models[0] if models else None)
        return self._focus

    def _focus_text(self, model_id: str) -> str:
        """The focused model's pinned host, who runs it, and how the dropdown below is cut."""
        listing = self.listings[model_id]
        visible = self._visible(model_id)
        tag = self._tag(self._chosen(model_id))
        endpoint = self._endpoint(model_id, tag) if tag else None
        lines = []
        if endpoint:
            lines.append("Pinned: " + host_line(endpoint, zdr=tag in self._zdr(model_id)))
            lines += [self._pinned_details(model_id)] if self._pinned_details(model_id) else []
        lines.append(f"-# {len(visible)} of {len(listing)} hosts shown, prices per 1M tokens.")
        if not visible:
            lines.append("No host passes these filters.")
        return "\n".join(lines)

    def _zdr(self, model_id: str) -> frozenset:
        return self.parent._openrouter_catalogue().zdr_endpoints(model_id)

    def _accepted(self, model_id: str) -> frozenset:
        """The tags a server's data policy is known to accept: zero-retention ones, and hosts that
        have answered this model under `deny` since the bot started (`served_under_deny`)."""
        return self._zdr(model_id) | served_under_deny(model_id, self.listings.get(model_id))

    def _visible(self, model_id: str) -> list:
        """`model_id`'s endpoints as the filters and the sort leave them."""
        return sort_endpoints(
            filter_endpoints(self.listings.get(model_id) or (), self._filters, self._zdr(model_id)),
            self._sort, only=self._accepted(model_id))

    def _page_of(self, model_id: str, visible: list) -> tuple:
        """(page shown, pages) for `model_id`'s hosts: the one turned to, else the pin's."""
        per = self._HOSTS_PER_PAGE
        pages = max(1, -(-len(visible) // per))
        tag = self._tag(self._chosen(model_id))
        pinned_at = next((n for n, e in enumerate(visible) if e.tag == tag), 0)
        return min(self._pages.get(model_id, pinned_at // per), pages - 1), pages

    def _pinned_details(self, model_id: str) -> str:
        """The pinned host's provider, where it is based and its policy links; "" when on Auto."""
        tag = self._tag(self._chosen(model_id))
        endpoint = self._endpoint(model_id, tag) if tag else None
        if endpoint is None:
            return ""
        provider = self.parent._openrouter_catalogue().provider(tag)
        return host_details(endpoint, provider if isinstance(provider, Provider) else None)[:900]

    def _pin_summary(self, model_id: str) -> str:
        """Where `model_id` is pinned, in a dropdown option's 100 characters."""
        chosen = self._chosen(model_id)
        tag = self._tag(chosen)
        if tag is None:
            return {self._UNCHANGED: "Unchanged", BEST_ENDPOINT: "Best"}.get(chosen, "Auto")
        endpoint = self._endpoint(model_id, tag)
        return f"Pinned: {option_label(endpoint) if endpoint else tag}"[:100]

    def _add_host_select(self, model_id: str, row: ui.ActionRow):
        """The dropdown of one model's hosts: Auto, then a page of the visible ones, nav first."""
        chosen = self._chosen(model_id)
        tag = self._tag(chosen)
        visible = self._visible(model_id)
        zdr = self._zdr(model_id)
        opts = self._head_options(chosen)
        if tag and not any(e.tag == tag for e in visible):
            held = self._endpoint(model_id, tag)
            opts.append(discord.SelectOption(
                label=f"Current: {option_label(held) if held else tag}"[:100], value=tag, default=True,
                description="Hidden by the filters." if held else "No longer listed by OpenRouter."))
        page, pages = self._page_of(model_id, visible)
        nav_values = ("hosts_prev", "hosts_jump", "hosts_next") if pages > 1 else ()
        if nav_values:
            opts = paged_nav_options(page, pages, values=nav_values) + opts
        per = self._HOSTS_PER_PAGE
        for endpoint in visible[page * per:(page + 1) * per]:
            opts.append(discord.SelectOption(
                label=option_label(endpoint), value=endpoint.tag,
                description=option_description(endpoint, zdr=endpoint.tag in zdr),
                default=endpoint.tag == tag))

        async def callback(interaction: discord.Interaction):
            value = interaction.data["values"][0]
            if value in nav_values:
                prev, jump, _next = nav_values

                async def to_page(i: discord.Interaction, n: int):
                    self._pages[model_id] = n
                    await self._redraw(i)

                if value == jump:
                    await interaction.response.send_modal(PageJumpModal(pages, to_page, zero_indexed=True))
                else:
                    await to_page(interaction, page + (-1 if value == prev else 1))
                return
            self._pages[model_id] = page  # a choice keeps the page it was made on
            self._choose(model_id, value)
            await self._redraw(interaction)

        label = self.parent._openrouter_catalogue().label(model_id)
        add_select(row, opts, callback, placeholder=f"{label} host..."[:150])

    @staticmethod
    async def _noop(interaction: discord.Interaction):
        await interaction.response.defer()

    async def _redraw(self, interaction: discord.Interaction):
        self._build_view()
        await interaction.response.edit_message(**self._render())

    def _add_sort_select(self, row: ui.ActionRow):
        async def sort_cb(i: discord.Interaction):
            self._sort = i.data["values"][0]
            self._pages.clear()
            await self._redraw(i)
        add_select(row, [discord.SelectOption(label=label, value=value, description=desc[:100],
                                              default=value == self._sort)
                         for value, label, desc in ENDPOINT_SORTS], sort_cb,
                   placeholder="Sort hosts by...")

    def _add_filter_select(self, row: ui.ActionRow):
        async def filter_cb(i: discord.Interaction):
            self._filters = set(i.data["values"])
            self._pages.clear()
            await self._redraw(i)
        add_select(row, [discord.SelectOption(label=label, value=value, description=desc[:100],
                                              default=value in self._filters)
                         for value, label, desc, _test in ENDPOINT_FILTERS], filter_cb,
                   min_values=0, max_values=len(ENDPOINT_FILTERS), placeholder="Filter this list...")

    def _add_scan_button(self, models: List[str], row: int):
        catalogue = self.parent._openrouter_catalogue()

        async def scan_cb(i: discord.Interaction):
            picked, left = [], []
            for model_id in models:
                listing = self.listings.get(model_id)
                ranked = rank_endpoints(listing, only=self._accepted(model_id))
                if ranked:
                    self._choose(model_id, BEST_ENDPOINT if self._OFFERS_BEST else ranked[0].tag)
                    picked.append((model_id, ranked))
                elif listing:
                    left.append(model_id)
            self._pages.clear()  # the dropdown opens on the page holding its new pin
            await self._redraw(i)
            lines = ["Only hosts the data policy accepts were considered. Filters don't apply."]
            now = "set to Best. Top ranked: " if self._OFFERS_BEST else ""
            lines += [f"**{catalogue.label(m)}**: {now}{option_label(r[0])}, {host_prices(r[0])}. "
                      f"{why_best(r[0], r)}" for m, r in picked]
            lines += [f"**{catalogue.label(m)}**: no host passes the policy, so it was left as it was."
                      for m in left]
            if left:
                lines.append("OpenRouter drops a pinned host the policy refuses.")
            await i.followup.send(embed=text_embed("\n".join(lines)), ephemeral=True)
        add_button(self, "Find Best Hosts", scan_cb, style=discord.ButtonStyle.blurple, row=row,
                   disabled=not any(self.listings.values()))

    def _build_view(self):
        """Each slot's line, the focused model's hosts open under it and the others behind an
        Edit button; then sort and filter, with the buttons under the panel."""
        self.clear_items()
        models = self._models()
        focus = self._focused()
        catalogue = self.parent._openrouter_catalogue()
        #: The panel between the intro and the footer, in `compose`'s blocks.
        self._body: list = []
        drawn: set = set()
        for _key, slot, value in self.parent._pinnable_slots():
            if self._body:
                self._body.append(None)
            model_id = self._model_id(value)
            if model_id is None:
                self._body.append(f"**{slot}**: {self._no_host(value)[0]}")
                continue
            line = f"**{slot}**, {catalogue.label(model_id)}: {self._pin_text(model_id)}"
            if not self.listings.get(model_id) or model_id in drawn:
                self._body.append(line)
            elif model_id == focus:
                row = ui.ActionRow()
                self._add_host_select(model_id, row)
                self._body += [f"{line}\n{self._focus_text(model_id)}", row]
            else:
                async def edit_cb(i: discord.Interaction, model_id=model_id):
                    self._focus = model_id
                    await self._redraw(i)
                button = ui.Button(label="Edit", style=discord.ButtonStyle.secondary)
                button.callback = edit_cb
                self._body.append((line, button))
            drawn.add(model_id)

        if focus and self.listings.get(focus):
            sort_row, filter_row = ui.ActionRow(), ui.ActionRow()
            self._add_sort_select(sort_row)
            self._add_filter_select(filter_row)
            self._body += [None, sort_row, filter_row]
        else:
            first = next(iter(self.parent._pinnable_slots()), None)
            reason = (self._no_host(first[2] if first else None)[1] if not models
                      else "OpenRouter listed no hosts" if all(self.listings.get(m) == () for m in models)
                      else "hosts unavailable")
            row = ui.ActionRow()
            add_select(row, [discord.SelectOption(label="Auto", value=self._AUTO)],
                       self._noop, disabled=True, placeholder=f"Hosts: {reason}"[:150])
            self._body.append(row)
        self._add_scan_button(models, 0)

        async def back_cb(i: discord.Interaction):
            self.parent._build_view()
            await i.response.edit_message(**self.parent._picker_render())
        add_button(self, "\u2190 Back to Models", back_cb, row=0)

        missing = [m for m, listing in self.listings.items() if listing is None]
        if missing:
            async def retry_cb(i: discord.Interaction):
                await i.response.defer()
                fetched = await asyncio.gather(
                    *(self.cog.api_service.openrouter_endpoints(m) for m in missing))
                self.listings.update(zip(missing, fetched))
                self._build_view()
                await i.edit_original_response(**self._render())
            add_button(self, "Retry", retry_cb, row=0)
        self.framed(self.embed())

    def framed(self, embed: discord.Embed, *, note: Optional[str] = None, **_kwargs):
        return self.compose([f"## {embed.title}\n{self._intro()}", None, *self._body,
                             f"-# {embed.footer.text}"], embed, note=note)


class ThinkingPickerMixin:
    """Reasoning effort and budget, per model slot and per role, shared by both pickers.

    Thinking used to be one profile-wide triple that only the response model read. The
    other slots each answered the question somewhere else and differently: image has its
    own `image_thinking_level` beside aspect ratio and size, the critic and the
    grounding summariser hardcoded the same literal at two call sites, and the LTM
    summariser, the session compactor, the Director's Note and the profile generator
    all passed an empty dict -- which the adapters read as "high", so every one of them
    paid for a full reasoning pass to do a mechanical job.

    Three dropdowns, because a slot holds two models: the slot, the primary's effort,
    and the fallback's. The fallback is usually the cheap standby, so tying it to the
    primary's effort made it waste the money it was chosen to save.

    The slot vocabulary is deliberately the model picker's: a user who has learned what
    "Grounding Summariser" means in Models does not have to learn it twice.

    Adopters provide `_current(key)`, `_write(key, value)`, `_render()` and
    `_slot_model(slot, role)`.
    """

    #: (slot, role) -> the config key naming the model it runs on. Used only to report
    #: what that model honours; nothing here writes it.
    _SLOT_MODEL_KEYS = {
        ('response', 'primary'): 'primary_model',
        ('response', 'fallback'): 'fallback_model',
        ('grounding', 'primary'): 'grounding_rag_model',
        ('grounding', 'fallback'): 'grounding_rag_fallback_model',
        ('ltm', 'primary'): 'ltm_model',
        ('ltm', 'fallback'): 'ltm_fallback_model',
        ('training', 'primary'): 'training_analysis_model',
        ('training', 'fallback'): 'training_analysis_fallback_model',
    }

    _LEVEL_LABELS = (
        ('max', 'Max'), ('xhigh', 'Extra High'), ('high', 'High'), ('medium', 'Medium'),
        ('low', 'Low'), ('minimal', 'Minimal'), ('none', 'None'),
    )

    _ROLE_LABELS = (('primary', 'Primary'), ('fallback', 'Fallback'))

    def _slot_keys(self, role: str = "primary"):
        return THINKING_SLOT_KEYS[self.slot][role]

    def _caps_note(self, role: str) -> str:
        """What one model of the current slot does with these two controls.

        A note rather than a disabled control: a stored preference has to survive its
        owner switching models for an afternoon, the same reason
        `resolve_image_output_params` filters at request time instead of rewriting the
        profile. Non-Google providers are named separately because their mapping is
        real but different.
        """
        raw = str(self._slot_model(self.slot, role) or "")
        upper = raw.upper()
        if upper.startswith("OPENROUTER/") or ("/" in raw and not upper.startswith(("GOOGLE/", "OLLAMA/"))):
            return "takes effort or a budget; the budget wins if both are set"
        if upper.startswith("OLLAMA/"):
            return ("takes effort only: low, medium or high, off at Minimal or None. A model "
                    "that can't think is retried without")
        caps = google_thinking_caps(raw)
        if caps["mode"] == "level":
            if caps["levels"] == "binary":
                return "takes **effort** only: Low and under run as Low, the rest as High"
            if caps["levels"] == "no_minimal":
                return "takes **effort** only, Minimal/None read as Low; the budget is stored, not sent"
            return "takes **effort** only; the budget is stored, not sent"
        if caps["mode"] == "budget":
            floor = caps["budget_floor"]
            return ("takes **budget** only; the effort is stored, not sent"
                    + (f", and a budget under {floor} is raised to it" if floor else ""))
        return "accepts no thinking configuration; both values are stored, not sent"

    def _add_slot_select(self, row: int = 0):
        options = [discord.SelectOption(label=f"Slot: {label}", value=value, description=desc,
                                        default=(self.slot == value))
                   for value, label, desc in THINKING_SLOT_LABELS]
        select = ui.Select(placeholder="Choose a model slot...", options=options, row=row)

        async def callback(interaction: discord.Interaction):
            self.slot = select.values[0]
            self._build_view()
            await interaction.response.edit_message(**self._render())

        select.callback = callback
        self.add_item(select)
        return select

    def _add_level_select(self, role: str, row: int):
        level_key, _budget_key = self._slot_keys(role)
        current = self._current(level_key)
        wording = dict(self._ROLE_LABELS)[role]
        options = []
        if self._OFFERS_UNCHANGED:
            options.append(discord.SelectOption(
                label="Unchanged", value="__unchanged__",
                description="Leave this as each selected profile has it.",
                default=current is None))
        elif role == "fallback":
            # The single-profile picker's "unset" is not "unchanged" but "follow the
            # primary", which is what the resolver actually does -- and the only way to
            # say it, since a select always has a value.
            options.append(discord.SelectOption(
                label="Same as Primary", value="__inherit__",
                description="Follow whatever the primary is set to.",
                default=current is None))
        for value, label in self._LEVEL_LABELS:
            options.append(discord.SelectOption(
                label=label, value=value,
                default=(str(current or "").lower() == value)))
        select = ui.Select(placeholder=f"{wording} effort...", options=options, row=row)

        async def callback(interaction: discord.Interaction):
            chosen = select.values[0]
            self._write(level_key,
                        None if chosen in ("__unchanged__", "__inherit__") else chosen)
            self._build_view()
            await interaction.response.edit_message(**self._render())

        select.callback = callback
        self.add_item(select)
        return select

    def _add_budget_button(self, row: int = 3):
        async def callback(interaction: discord.Interaction):
            await interaction.response.send_modal(_SlotThinkingBudgetModal(self))
        return add_button(self, "Token budgets\u2026", callback,
                          style=discord.ButtonStyle.secondary, row=row)

    def _compose_thinking(self, embed: discord.Embed, lead: list, levels: list,
                          budget: ui.Button, toggles: Dict[str, ui.Button], note: Optional[str]):
        """The embed's first two fields are the roles, each over its effort dropdown; the
        budgets button and each toggle sit beside their lines."""
        fields = {f.name: f.value for f in embed.fields}
        beside = [("**Token budgets**", budget)]
        beside += [(f"**{name}**: {fields[name]}", button) for name, button in toggles.items()]
        return self.compose_fields(
            embed, lead=lead, under={f.name: row for f, row in zip(embed.fields, levels)},
            beside=beside, skip=list(toggles), note=note)

    def _slot_rows(self, config_reader) -> List[str]:
        """One line per slot, resolved rather than read raw.

        Resolved so the screen reports what a round will actually run at: an unset
        slot is its own default (low/dynamic, Training Analysis medium), and an unset
        fallback is whatever the primary came out as.
        """
        rows = []
        for value, label, _desc in THINKING_SLOT_LABELS:
            parts = []
            for role, role_label in self._ROLE_LABELS:
                r = resolve_thinking_params(config_reader, value, role, cog=self.cog)
                budget = r["thinking_budget"]
                parts.append(f"{role_label} `{r['thinking_level'].title()}`"
                             f"/`{'Dyn' if budget == -1 else budget}`")
            marker = "**" if value == self.slot else ""
            rows.append(f"{marker}{label}{marker}: " + " \u2192 ".join(parts))
        return rows


class _SlotThinkingBudgetModal(ui.Modal):
    """Both token budgets for whichever slot the picker is showing.

    A modal because Discord has no numeric control outside one -- the same platform
    constraint that put every other free value behind an Edit button. Two fields rather
    than two visits, since the pair is one decision.
    """

    def __init__(self, picker):
        super().__init__(title="Reasoning Token Budgets")
        self.picker = picker
        self.inputs = {}
        for role, label in picker._ROLE_LABELS:
            _level_key, budget_key = picker._slot_keys(role)
            current = picker._current(budget_key)
            placeholder = (f"-1 dynamic \u00b7 0 disables \u00b7 128-{THINKING_BUDGET_MAX} a token limit"
                           if role == "primary"
                           else "blank follows the primary \u00b7 -1 dynamic \u00b7 0 disables")
            field = ui.TextInput(
                label=f"{label} budget",
                default="" if current is None else str(current),
                placeholder=placeholder, required=False, max_length=6)
            self.inputs[budget_key] = field
            self.add_item(field)

    async def on_submit(self, interaction: discord.Interaction):
        pending = {}
        for budget_key, field in self.inputs.items():
            raw = (field.value or "").strip()
            if not raw:
                # Cleared, not zeroed: an empty field puts the role back on what it
                # inherits, which is the only way to un-set a value from a modal.
                pending[budget_key] = None
                continue
            value = _pi(raw)
            if value is None or value < -1:
                await interaction.response.send_message(
                    embed=text_embed("Enter -1 for dynamic, 0 to disable thinking, or a token count. "
                    "Leave a field blank to inherit."), ephemeral=True)
                return
            pending[budget_key] = min(value, THINKING_BUDGET_MAX)

        for key, value in pending.items():
            self.picker._write(key, value)
        self.picker._build_view()
        await interaction.response.edit_message(**self.picker._render())


class SingleProfileThinkingView(ThinkingPickerMixin, PanelView):
    """Per-slot, per-role thinking for one profile, written as it is chosen.

    Reachable from two places on purpose: `Thinking Parameters` on the Params tab,
    where it has always lived, and a button inside Models, which is where the slot
    vocabulary comes from. One implementation, two entrances -- the second exists
    because choosing a model and choosing how hard it thinks are the same decision.
    """

    _OFFERS_UNCHANGED = False

    def __init__(self, cog: 'MimicCog', interaction: discord.Interaction, profile_name: str,
                 slot: str = "response", is_borrowed: bool = False,
                 user_id: Optional[int] = None, parent_model_view=None):
        super().__init__(timeout=300)
        self.cog = cog
        self.original_interaction = interaction
        self.user_id = user_id or interaction.user.id
        self.profile_name = profile_name
        self.is_borrowed = is_borrowed
        self.slot = slot if slot in THINKING_SLOT_KEYS else "response"
        #: Set when opened from Models, so Back returns to the picker that opened
        #: this rather than dead-ending on an ephemeral message.
        self.parent_model_view = parent_model_view
        self._build_view()

    def _profile(self) -> Dict[str, Any]:
        return self.cog.profile_manager._get_profile_config(
            self.user_id, self.profile_name, self.is_borrowed) or {}

    def _slot_model(self, slot: str, role: str = "primary"):
        return self._profile().get(self._SLOT_MODEL_KEYS[(slot, role)])

    def _current(self, key: str):
        return self._profile().get(key)

    def _write(self, key: str, value: Any):
        data = self._profile()
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
        self.cog.profile_manager._save_profile_config(
            self.user_id, self.profile_name, data, self.is_borrowed)
        # Same invalidation every other in-place profile write does: a cached model
        # carries the thinking params it was built with.
        invalidate_model_cache(self.cog, self.user_id)

    def _render(self) -> Dict[str, Any]:
        return {"view": self.framed(self.embed())}

    def display_slot_model(self, role: str) -> str:
        raw = self._slot_model(self.slot, role)
        if not is_real_model(raw):
            return "none set"
        text = str(raw)
        for prefix in ("GOOGLE/", "OPENROUTER/", "OLLAMA/"):
            if text.startswith(prefix):
                return text[len(prefix):]
        return text

    def embed(self) -> discord.Embed:
        data = self._profile()
        wording = next((lbl for value, lbl, _ in THINKING_SLOT_LABELS if value == self.slot),
                       self.slot.title())
        e = discord.Embed(title=f"Thinking \u00b7 {self.profile_name}",
                          colour=discord.Colour.blurple())
        e.description = "-# Set per slot. The fallback follows the primary until you set it."

        owner_set = auto_thinking(self.cog, data, self.slot)
        for role, role_label in self._ROLE_LABELS:
            resolved = resolve_thinking_params(data, self.slot, role, cog=self.cog)
            level_key, budget_key = self._slot_keys(role)
            budget = resolved["thinking_budget"]
            # "inherited" wherever the value came from somewhere other than this role's
            # own keys -- the whole point of the sparse storage is that the screen can
            # say so rather than showing a number nobody typed. A MimicAI Auto tier's
            # value runs over the profile's, so the screen says whose it is.
            auto = " *(MimicAI Auto's)*"
            unset = " *(default)*" if role == "primary" else " *(inherited)*"
            level_src = (auto if level_key in owner_set
                         else "" if data.get(level_key) else unset)
            budget_src = (auto if budget_key in owner_set
                          else "" if data.get(budget_key) is not None else unset)
            e.add_field(
                name=f"{role_label} \u2014 {self.display_slot_model(role)}",
                value=(f"Effort: `{resolved['thinking_level'].title()}`{level_src}\n"
                       f"Budget: `{'Dynamic' if budget == -1 else budget}`{budget_src}\n"
                       f"-# This model {self._caps_note(role)}."),
                inline=False)

        if self.slot == "response":
            on = str(data.get("thinking_summary_visible") or "off").lower() == "on"
            e.add_field(name="Thought Summary", value="**`ON`**" if on else "`OFF`", inline=True)
            on = data.get("stream_preview") == "on"
            e.add_field(name="Live Preview", value=("**`ON`**" if on else "`OFF`") + STREAM_PREVIEW_NOTE,
                        inline=True)
        else:
            e.add_field(name="Thought Summary", value="`Response only`", inline=True)

        e.add_field(name="\u200b", value="**Every slot**\n" + "\n".join(self._slot_rows(data)),
                    inline=False)
        e.set_footer(text="Saves as you choose")
        return e

    def _build_view(self):
        self.clear_items()

        self._lead = [self.lift(self._add_slot_select(0))]
        self._levels = [self.lift(self._add_level_select(role, 0)) for role, _l in self._ROLE_LABELS]
        self._budget = self.lift(self._add_budget_button(0))

        self._toggles = {}
        if self.slot == "response":
            for key, field, label in (("thinking_summary_visible", "Thought Summary", "Show Summary"),
                                      ("stream_preview", "Live Preview", "Live Preview")):
                on = str(self._current(key) or "off").lower() == "on"
                async def toggle_cb(i: discord.Interaction, key=key, on=on):
                    self._write(key, "off" if on else "on")
                    self._build_view()
                    await i.response.edit_message(**self._render())
                self._toggles[field] = self.lift(add_button(
                    self, f"{label}: {'ON' if on else 'OFF'}", toggle_cb,
                    style=discord.ButtonStyle.success if on else discord.ButtonStyle.secondary))

        if self.parent_model_view is not None:
            async def back_cb(i: discord.Interaction):
                parent = self.parent_model_view
                parent._build_view()
                await i.response.edit_message(**parent._picker_render())
            add_button(self, "\u2190 Back to Models", back_cb,
                       style=discord.ButtonStyle.secondary, row=0)
        self.framed(self.embed())

    def framed(self, embed: discord.Embed, *, note: Optional[str] = None, **_kwargs):
        return self._compose_thinking(embed, self._lead, self._levels, self._budget,
                                      self._toggles, note)


#: Shared by the wizard and every sub-view. Deliberately under fifteen minutes: after a
#: modal submit the panel can only be refreshed through the slash command's own
#: interaction token, and that token dies at fifteen. The views have to go first.
_BULK_TIMEOUT = 840


def _keep_wizard_alive(wizard) -> None:
    """Resets the bulk wizard's timer from a view occupying its message -- see
    `_BulkSubView.interaction_check`."""
    refresh = getattr(wizard, "_refresh_timeout", None)
    if callable(refresh):
        try:
            refresh()
        except Exception:
            pass


class _BulkSubView(ReportErrorMixin, PanelView):
    """A wizard step that borrows the wizard's message instead of opening its own.

    Every step of the bulk flow used to be a fresh `followup.send(ephemeral=True)`,
    which is why there was never a Back button: there was nothing to go back *to*, only
    a trail of dead ephemeral messages with the live one at the bottom. A sub-view is
    edited onto the same message and carries a Back that restores the panel exactly as
    it was left.
    """

    def __init__(self, wizard, *, timeout: int = _BULK_TIMEOUT):
        super().__init__(timeout=timeout)
        self.wizard = wizard
        self.cog = wizard.cog
        self.user_id = wizard.user_id
        self.session = wizard.session

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        """Keeps the wizard's timer alive while the user is working inside a sub-view.

        A view's timeout only resets when its own components are used, and a sub-view
        occupies the wizard's message -- so a long visit to the timezone or model picker
        would let the panel expire underneath it and discard everything staged.
        `_refresh_timeout` is discord.py's own mechanism for this (View.dispatch calls it
        on every interaction); guarded so a rename in a future release degrades to the
        old behaviour rather than breaking the view.

        Chains to BlockedGuard first, and does not refresh a timer for an interaction
        that is about to be refused.
        """
        if not await super().interaction_check(interaction):
            return False
        _keep_wizard_alive(self.wizard)
        return True

    def _add_back(self, row: int, label: str = "◀ Back"):
        async def cb(interaction: discord.Interaction):
            await self.wizard.refresh(interaction)
        add_button(self, label, cb, style=discord.ButtonStyle.secondary, row=row)

    def _staging_footer(self) -> str:
        """What this picker is staging *for*, asked of the host rather than assumed.

        Six sub-views wrote "N profile(s) selected - nothing is written until Apply" by
        hand, which is true of the bulk wizard and false of `/settings` -> Defaults --
        that screen hosts the same pickers against a standing preference, with no
        selection and no Apply. A picker announcing a profile count of zero there is
        worse than no footer: it reads as a selection the user failed to make.
        """
        return self.wizard.staging_footer()

    def embed(self) -> discord.Embed:
        raise NotImplementedError

    def _build_view(self):
        raise NotImplementedError

    async def refresh(self, interaction: discord.Interaction):
        self._build_view()
        await interaction.response.edit_message(view=self.framed(self.embed()))



class ModelApplyView(ModelPickerMixin, _BulkSubView):
    """The bulk model picker, as a staging step.

    It used to own a profile picker and an apply loop of its own, which is precisely
    why choosing models could not be combined with anything else -- it selected its own
    targets and finished. It now writes into the wizard's changeset and hands control
    back, so "set the primary model, raise the temperature and turn realistic typing
    on" costs one read-modify-write per profile rather than three.
    """

    #: The bulk picker refers to the shared select under its historical name.
    GenericBulkModelSelect = ModelPickerMixin.GenericModelSelect

    def __init__(self, wizard):
        super().__init__(wizard)
        self.view_mode = self.preferred_api(self.cog, self.user_id)
        self.category = 'response'
        self.ollama_working = None
        self.models_state = {k: None for k in (
            'primary_model', 'fallback_model',
            'image_generation_model', 'image_generation_fallback_model',
            'speech_model', 'speech_fallback_model',
            'grounding_rag_model', 'grounding_rag_fallback_model',
            'ltm_model', 'ltm_fallback_model',
            'ollama_host_url', 'google_service_tier')}
        self.show_fallback_indicator = None

        # Seeded from whatever an earlier visit already staged, so reopening the picker
        # shows the pending value instead of reporting "Unchanged" over the top of it.
        for key in self.models_state:
            if key in self.session.config:
                self.models_state[key] = self.session.config[key]
        if "show_fallback_indicator" in self.session.config:
            self.show_fallback_indicator = self.session.config["show_fallback_indicator"]
        #: model id -> the host tag staged for it, or None to stage its pin's removal.
        #: Absent is Unchanged. Kept apart from `models_state` because the changeset
        #: merges it into each profile's pins rather than replacing them.
        self.staged_pins: Dict[str, Optional[str]] = dict(self.session.pins)

        self._build_view()

    def _ollama_host_url(self) -> str:
        return self.models_state.get("ollama_host_url")

    def _pinnable_slots(self) -> List[tuple]:
        """(config key, wording, staged value or None) for each slot on this tab a pin
        could reach."""
        return [(key, wording, self.models_state[key])
                for key, wording, _default in self._CATEGORY_KEYS[self.category]
                if key not in self._NON_CHAT_MODEL_KEYS]

    def _staged_pins(self) -> Dict[str, Optional[str]]:
        """The pins to stage: those whose model is staged on a chat slot, on any tab.

        A pin is chosen for a staged model, so it goes when that model is swapped out --
        otherwise it would land on every selected profile that holds the old model on a
        slot this changeset leaves alone.
        """
        held = set()
        for slots in self._CATEGORY_KEYS.values():
            for key, _wording, _default in slots:
                value = self.models_state.get(key)
                if key not in self._NON_CHAT_MODEL_KEYS and str(value).startswith("OPENROUTER/"):
                    held.add(self.strip_prefix(value))
        return {m: tag for m, tag in self.staged_pins.items() if m in held}

    def _add_openrouter_buttons(self, *, row: int):
        """Hosts, onto BulkOpenRouterHostView, as the single-profile picker does."""
        staged = self._staged_pins()
        lit = any(m in staged for m in self._pinnable_openrouter_models())
        self._add_hosts_button(row=row, view_cls=BulkOpenRouterHostView, lit=lit)

    def _tier_cycle(self) -> tuple:
        """The mixin's three states plus `None`, so a tier chosen by mistake can be
        taken back out of the changeset without abandoning the model choices -- the
        same escape the fallback indicator's tri-state button offers."""
        return (None, "", "flex", "priority")

    def _current_google_tier(self):
        return self.models_state.get("google_service_tier")

    def _save_changes(self, key: str, value: Any):
        if key == "show_fallback_indicator":
            self.show_fallback_indicator = value
        else:
            self.models_state[key] = value

    def _picker_render(self) -> Dict[str, Any]:
        return {"view": self.framed(self.embed())}

    @classmethod
    def _clean(cls, val) -> str:
        """As the mixin's, plus the nothing-staged case only the bulk picker has.

        `None` means "this slot is not part of the changeset"; the explicit NONE
        sentinel means "stage the absence of a retry". They read differently because
        they do different things.
        """
        if val is None:
            return "Unchanged"
        if isinstance(val, bool):
            return "On" if val else "Off"
        if val == "":
            # Google's Standard tier. Only this key stages an empty string, and it
            # means "no tier", not "no model".
            return "Standard"
        return cls.display_model(val)

    def _pending(self) -> Dict[str, Any]:
        """The config keys this picker would stage, given what is currently chosen."""
        updates = {k: v for k, v in self.models_state.items() if v is not None}
        if self.show_fallback_indicator is not None:
            updates["show_fallback_indicator"] = self.show_fallback_indicator
        return updates

    def _get_selection_feedback_message(self) -> str:
        """Named by the mixin. This picker renders an embed, so it is only a fallback."""
        return self.embed().description or ""

    def embed(self) -> discord.Embed:
        e = discord.Embed(title="Models", colour=discord.Colour.blurple())
        e.description = self._api_note([(slot, self.models_state[key])
                                        for key, slot, _default in self._CATEGORY_KEYS[self.category]])

        for key, wording, _default in self._CATEGORY_KEYS[self.category]:
            e.add_field(name=wording, value=f"`{self._clean(self.models_state[key])}`", inline=True)
        if self.category == 'response':
            state = self.show_fallback_indicator
            e.add_field(name="Fallback Indicator",
                        value=f"`{'Unchanged' if state is None else self._clean(state)}`",
                        inline=True)
        staged_pins = self._staged_pins()
        if self.view_mode == 'openrouter' and self._tier_applies():
            pins = [f"{wording}: `{staged_pins[self.strip_prefix(value)] or 'Auto'}`"
                    for _key, wording, value in self._pinnable_slots()
                    if str(value).startswith("OPENROUTER/")
                    and self.strip_prefix(value) in staged_pins]
            if pins:
                e.add_field(name="Pinned Hosts", value="\n".join(pins), inline=True)
        self._add_openrouter_details(e, [(wording, self.models_state[key])
                                         for key, wording, _default in self._CATEGORY_KEYS[self.category]])

        pending = self._pending()
        if pending:
            lines = [f"• {k.replace('_', ' ').title()}: `{self._clean(v)}`"
                     for k, v in pending.items()]
            lines += [f"• Host Pin ({model}): `{tag or 'Auto'}`" for model, tag in staged_pins.items()]
            e.add_field(name=f"Staged from this picker ({len(lines)})",
                        value="\n".join(lines)[:1024], inline=False)

        e.set_footer(text=self._staging_footer())
        return e

    def _build_view(self):
        self.clear_items()
        self._clear_panel()
        self._settle_api()

        lead = [self.lift(self._add_category_select(0))]
        # The buttons left under the panel drop a row where Browse takes one.
        browsing = self._shows_openrouter_browse()
        if browsing:
            lead.append(self.lift(self._add_openrouter_browse_select(1)))
        button_row = 4 if browsing else 3

        model_rows = {wording: ui.ActionRow(self.GenericBulkModelSelect(
            f"Select {wording} Model...",
            self._create_model_options(self.models_state[key], key), 0, key))
            for key, wording, _default in self._CATEGORY_KEYS[self.category]}

        self._add_api_buttons(row=button_row)

        if self.category == 'response':
            state = self.show_fallback_indicator
            label = ("Fallback Indicator: Unchanged" if state is None
                     else f"Fallback Indicator: {'ON' if state else 'OFF'}")
            style = (discord.ButtonStyle.secondary if state is None
                     else (discord.ButtonStyle.success if state else discord.ButtonStyle.danger))
            async def fallback_cb(i: discord.Interaction):
                # Tri-state: unchanged -> on -> off -> unchanged, so the indicator can be
                # taken back out of the changeset without abandoning the model choices.
                self.show_fallback_indicator = True if state is None else (False if state else None)
                self._build_view()
                await i.response.edit_message(**self._picker_render())
            self._fallback_button = add_button(self, label, fallback_cb, style=style, row=1)

        self._add_back(4)
        add_button(self, "Stage Models", self._stage_callback, style=discord.ButtonStyle.success,
                   row=4, disabled=not self._pending())
        self._settle_panel(lead, model_rows)

    async def _stage_callback(self, interaction: discord.Interaction):
        pending = self._pending()
        if not pending:
            await interaction.response.send_message(
                embed=text_embed("Choose at least one model first."), ephemeral=True)
            return
        self.wizard._stage_change("models", config=pending, pins=self._staged_pins())
        await self.wizard.refresh(interaction)


class BulkOpenRouterHostView(OpenRouterHostView):
    """OpenRouterHostView for the bulk picker: stages pins and the tier, writes nothing.

    A pin belongs to a model, and the selected profiles can each hold a different one on
    a slot this changeset leaves alone -- so only a slot with a model staged on it has
    one host list to offer. Each dropdown adds Unchanged above Auto and the hosts: Auto
    stages the pin's removal, Unchanged leaves each profile's pin for that model as it
    is. `_apply_bulk_session` merges what is staged, so a profile keeps its pins on
    every other model.
    """

    _TIMEOUT = _BULK_TIMEOUT
    _HOSTS_PER_PAGE = 18

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        # This screen occupies the wizard's message, as a sub-view does.
        if not await super().interaction_check(interaction):
            return False
        _keep_wizard_alive(self.parent.wizard)
        return True

    def _chosen(self, model_id: str) -> str:
        pins = self.parent.staged_pins
        if model_id not in pins:
            return self._UNCHANGED
        return pins[model_id] or self._AUTO

    def _choose(self, model_id: str, chosen: str):
        pins = self.parent.staged_pins
        if chosen == self._UNCHANGED:
            pins.pop(model_id, None)
        else:
            pins[model_id] = None if chosen == self._AUTO else chosen

    def _head_options(self, chosen: str) -> List[discord.SelectOption]:
        auto = super()._head_options(chosen)
        auto[0].description = f"Unpins it. {auto[0].description}"[:100]
        return [discord.SelectOption(label="Unchanged", value=self._UNCHANGED,
                                     default=chosen == self._UNCHANGED,
                                     description="Each profile keeps its own host for this model.")] + auto

    def _no_host(self, value) -> tuple:
        if value is None:
            return ("Unchanged. Stage a model to pin its host; profiles may each run a different one.",
                    "stage a model to pin its host")
        return super()._no_host(value)

    def _intro(self) -> str:
        return super()._intro() + "\n-# Only staged models can be pinned; other pins are kept."

    def _footer(self) -> str:
        return self.parent.wizard.staging_footer()


class ThinkingApplyView(ThinkingPickerMixin, _BulkSubView):
    """The bulk counterpart: the same three dropdowns, staged rather than written.

    Offers an explicit **Unchanged** on both effort selects, which the single-profile
    picker has no use for: a selection can hold profiles with different answers, and
    "leave them as they are" is a real choice no value can express. It replaces the
    single-profile picker's "Same as Primary" for the same reason -- across a selection
    that is a per-profile outcome, not something this screen can promise.
    """

    _OFFERS_UNCHANGED = True

    def __init__(self, wizard):
        super().__init__(wizard)
        self.slot = "response"
        self.staged: Dict[str, Any] = {}
        self._build_view()

    def _slot_model(self, slot: str, role: str = "primary"):
        # A bulk selection has no single model per slot, so the caps note has nothing to
        # read. Reported as such rather than guessed from the first profile.
        return None

    def _current(self, key: str):
        return self.staged.get(key)

    def _write(self, key: str, value: Any):
        if value is None:
            self.staged.pop(key, None)
        else:
            self.staged[key] = value

    def _render(self) -> Dict[str, Any]:
        return {"view": self.framed(self.embed())}

    def embed(self) -> discord.Embed:
        e = discord.Embed(title="Thinking", colour=discord.Colour.blurple())
        e.description = "-# What each model honours may differ between profiles."

        for role, role_label in self._ROLE_LABELS:
            level_key, budget_key = self._slot_keys(role)
            budget = self.staged.get(budget_key)
            e.add_field(
                name=role_label,
                value=(f"Effort: `{str(self.staged.get(level_key) or 'Unchanged').title()}`\n"
                       f"Budget: `{'Unchanged' if budget is None else ('Dynamic' if budget == -1 else budget)}`"),
                inline=True)

        if self.slot == "response":
            summary = self.staged.get("thinking_summary_visible")
            e.add_field(name="Show Summary",
                        value=f"`{'Unchanged' if summary is None else summary.upper()}`",
                        inline=True)
            staged_preview = self.staged.get("stream_preview")
            e.add_field(name="Live Preview",
                        value=f"`{'Unchanged' if staged_preview is None else staged_preview.upper()}`"
                              + STREAM_PREVIEW_NOTE, inline=True)

        if self.staged:
            body = "\n".join(f"\u2022 {setting_label(k)}: `{v}`"
                             for k, v in self.staged.items())
            e.add_field(name=f"Staged from this picker ({len(self.staged)})",
                        value=body[:1024], inline=False)

        e.set_footer(text=self._staging_footer())
        return e

    def _build_view(self):
        self.clear_items()
        self._lead = [self.lift(self._add_slot_select(0))]
        self._levels = [self.lift(self._add_level_select(role, 0)) for role, _l in self._ROLE_LABELS]
        self._budget = self.lift(self._add_budget_button(0))

        self._toggles = {}
        if self.slot == "response":
            for key, name in (("thinking_summary_visible", "Show Summary"),
                              ("stream_preview", "Live Preview")):
                state = self.staged.get(key)
                label = f"{name}: Unchanged" if state is None else f"{name}: {state.upper()}"
                style = (discord.ButtonStyle.secondary if state is None
                         else (discord.ButtonStyle.success if state == "on" else discord.ButtonStyle.danger))
                async def toggle_cb(i: discord.Interaction, key=key, state=state):
                    # Tri-state, as the fallback indicator is: the setting can be taken back
                    # out of the changeset without abandoning the efforts beside it.
                    self._write(key, "on" if state is None else ("off" if state == "on" else None))
                    self._build_view()
                    await i.response.edit_message(**self._render())
                self._toggles[name] = self.lift(add_button(self, label, toggle_cb, style=style))

        self._add_back(4)
        add_button(self, "Stage Thinking", self._stage_callback,
                   style=discord.ButtonStyle.success, row=4, disabled=not self.staged)
        self.framed(self.embed())

    def framed(self, embed: discord.Embed, *, note: Optional[str] = None, **_kwargs):
        return self._compose_thinking(embed, self._lead, self._levels, self._budget,
                                      self._toggles, note)

    async def _stage_callback(self, interaction: discord.Interaction):
        if not self.staged:
            await interaction.response.send_message(
                embed=text_embed("Choose an effort or a budget first."), ephemeral=True)
            return
        self.wizard._stage_change("thinking_params", config=dict(self.staged))
        await self.wizard.refresh(interaction)


class _MediaOptionsApplyView(MediaOptionsMixin, _BulkSubView):
    """The bulk counterpart: the same settings, staged instead of written.

    Offers the *full* option set rather than one model's, because the selection can hold
    profiles on four different image models. Nothing is lost by that:
    `resolve_image_output_params` drops a setting the chosen model does not carry at
    request time, per profile, which is the same answer the single-profile picker
    reaches by filtering the list up front.
    """

    #: Subclass hooks: which keys this view stages, and under which action name.
    ACTION = ""
    TITLE = ""

    def __init__(self, wizard):
        super().__init__(wizard)
        self.voice_page = 0
        self.staged: Dict[str, Any] = {}
        self._build_view()

    def _current_value(self, key: str):
        return self.staged.get(key)

    def _apply(self, key: str, value: Any):
        self.staged[key] = value

    def _render(self) -> Dict[str, Any]:
        return {"view": self.framed(self.embed())}

    def _stage_row(self, row: int, label: str):
        self._add_back(row)
        add_button(self, label, self._stage_callback, style=discord.ButtonStyle.success, row=row,
                   disabled=not self.staged)

    async def _stage_callback(self, interaction: discord.Interaction):
        if not self.staged:
            await interaction.response.send_message(embed=text_embed("Choose something first."), ephemeral=True)
            return
        self.wizard._stage_change(self.ACTION, config=dict(self.staged))
        await self.wizard.refresh(interaction)


class ImageOutputApplyView(ImageOutputRows, _MediaOptionsApplyView):
    """Every image setting, since the selected profiles may be on different models."""

    ACTION = "image_output"
    TITLE = "Image Output"
    STAGES = True

    def framed(self, embed=None, **kwargs):
        self._build_image()  # rows with buttons, which an embed cannot hold
        return self

    def embed(self):
        return None

    def _build_view(self):
        self._build_image()

    def _image_head(self) -> str:
        return "-# Each profile's image model skips what it does not take."

    def _image_rows(self) -> list:
        # Gemini's ratios, then any only an OpenRouter image model takes.
        ratios = IMAGE_ASPECT_RATIOS_FULL + tuple(
            r for r in openrouter_image_ratios() if r not in IMAGE_ASPECT_RATIOS_FULL)
        return [
            ("Shape", "image_aspect_ratio", "Aspect ratio", ratios, ""),
            ("Shape", "image_size", "Resolution", IMAGE_SIZES_ALL, ""),
            ("Look", "image_quality", "Quality", IMAGE_QUALITY_LEVELS, "Some OpenRouter models"),
            ("Look", "image_background", "Background", IMAGE_BACKGROUNDS, "Some OpenRouter models"),
            ("Look", "image_thinking_level", "Thinking", IMAGE_THINKING_LEVELS_ALL,
             "Gemini image models"),
            ("Research", "image_grounding_mode", "Search grounding", ("rag",) + IMAGE_GROUNDING_TOOL_MODES,
             "Web Search: any model. Native: Gemini on a Google key, FLUX 3 and MAI Image. "
             "Image search: Gemini only."),
        ]

    def _image_foot(self) -> str:
        return f"-# {self._staging_footer()}"

    def _image_buttons(self):
        self._stage_row(1, "Stage Image Output")


class VoiceApplyView(_MediaOptionsApplyView):
    """Stages a voice for the TTS model staged beside it.

    Offered only once Models has staged a speech model (`_Bulk.needs`): voices differ
    per model, and profiles selected together may be on different ones, so the voice list
    is the one model the changeset is about to put them all on.
    """

    ACTION = "voice"
    TITLE = "TTS Voice"

    def _voice_model(self) -> Optional[str]:
        return self.session.config.get("speech_model")

    def embed(self) -> discord.Embed:
        chosen = self.staged.get("speech_voice")
        offered = self._offered_voices()
        if offered is None:
            about = ("Its thirty prebuilt voices, grouped by gender and described by Google's "
                     "own one-word character.")
        elif offered:
            about = "The voices this model lists on OpenRouter."
        else:
            about = "This model lists no voices to choose from, so it speaks in its own."
        e = discord.Embed(
            title=self.TITLE, colour=discord.Colour.blurple(),
            description=(f"Voices for `{self._voice_model()}`, staged in Models. {about}\n"
                         "-# Accent, mood and pacing are set in TTS Instructions."))
        described = " · ".join(d for d in (TTS_VOICE_GENDER.get(chosen),
                                           TTS_VOICE_CHARACTER.get(chosen)) if d)
        e.add_field(name="Voice",
                    value=f"`{chosen or 'unchanged'}`" + (f" ({described})" if described else ""),
                    inline=True)
        e.set_footer(text=self._staging_footer())
        return e

    def _build_view(self):
        self.clear_items()
        self._add_voice_select("speech_voice", 0)
        self._stage_row(1, "Stage Voice")


class VoiceSampleConsentView(PanelView):
    """The one step between a voice sample being uploaded and being kept.

    A cloned voice can put words in a real person's mouth, so the upload is not stored until
    its owner says the voice is theirs or theirs to use, and that is stored with it.
    Everything checkable about the file was checked by `/profile voice_sample` first.
    """

    def __init__(self, cog: 'MimicCog', user_id: int, profile_name: str, sample: discord.Attachment,
                 mime_type: str, transcript: Optional[str], *, slot: int, replaces: Optional[str] = None,
                 consent: Optional[discord.Attachment] = None, consent_mime_type: Optional[str] = None,
                 guild_id: Optional[int] = None):
        super().__init__(timeout=300)
        self.cog = cog
        self.user_id = user_id
        self.profile_name = profile_name
        self.sample = sample
        self.mime_type = mime_type
        self.transcript = transcript
        #: The speaker reading VOICE_REPLICATION_CONSENT, which Gemini clones with and
        #: nothing else needs; and the server whose key checks it with Google.
        self.consent = consent
        self.consent_mime_type = consent_mime_type
        self.guild_id = guild_id
        self.slot = slot
        #: The filename already in that slot, which confirming overwrites; None for an empty slot.
        self.replaces = replaces
        #: What happened, once something has; the screen then says only that.
        self.outcome: Optional[str] = None
        self._build_view()

    def embed(self) -> discord.Embed:
        if self.outcome:
            return discord.Embed(title="Voice Sample", description=self.outcome,
                                 colour=discord.Colour.blurple())
        catalogue = self.cog.api_service.speech_catalogue
        cloning = [catalogue.label(m) for m in catalogue.cloning_models()]
        e = discord.Embed(
            title=f"Give {self.profile_name} a cloned voice?", colour=discord.Colour.orange(),
            description=("Only continue if this is **your own voice**, or you have the speaker's "
                         "permission to clone it.\n\nThe recording is stored encrypted with this "
                         "profile and sent to the speech model whenever the profile speaks on a "
                         "model that can clone voices, while its slot is the one selected. Anyone "
                         "who borrows this profile speaks with it too. Select or remove it any "
                         "time from TTS Voice."))
        e.add_field(name="Recording",
                    value=f"`{self.sample.filename}` · {self.sample.size / 1048576:.1f} MB", inline=True)
        e.add_field(name="Transcript", value="Provided" if self.transcript else "None", inline=True)
        e.add_field(name="Slot", value=f"{self.slot} of {VOICE_SAMPLE_SLOTS}"
                    + (f" · replaces `{self.replaces}`" if self.replaces else " · empty"), inline=True)
        e.add_field(name="Models that clone voices",
                    value=", ".join(cloning + ["Gemini 3.8, with a consent recording"])[:1024], inline=False)
        e.add_field(name="Consent recording for Gemini",
                    value=(f"`{self.consent.filename}` · checked with Google once saved" if self.consent else
                           "None, so Gemini will not clone this voice. For Gemini, run the command again "
                           f"with `consent`: the same speaker saying\n> {VOICE_REPLICATION_CONSENT}")[:1024],
                    inline=False)
        return e

    def _build_view(self):
        self.clear_items()
        if self.outcome:
            return
        add_button(self, "It's my voice, or I have permission", self._confirm,
                   style=discord.ButtonStyle.success, row=0)
        add_button(self, "Cancel", self._cancel, style=discord.ButtonStyle.secondary, row=0)

    async def _finish(self, interaction: discord.Interaction, outcome: str):
        self.outcome = outcome
        self._build_view()
        self.stop()
        if interaction.response.is_done():
            await interaction.edit_original_response(view=self.framed(self.embed()))
        else:
            await interaction.response.edit_message(view=self.framed(self.embed()))

    async def _confirm(self, interaction: discord.Interaction):
        # Deferred: reading the upload back from Discord can outlast the three seconds an
        # interaction has to be answered in.
        await interaction.response.defer()
        try:
            audio = await self.sample.read()
            consent = await self.consent.read() if self.consent else None
        except discord.HTTPException:
            await self._finish(interaction, "The recording could not be read back from Discord, "
                                            "so nothing was saved. Upload it again.")
            return
        manager = self.cog.voice_samples
        saved = await manager.save_voice_sample(
            self.user_id, self.profile_name, audio, slot=self.slot, mime_type=self.mime_type,
            filename=self.sample.filename, transcript=self.transcript, consent=consent,
            consent_mime_type=self.consent_mime_type,
            consent_filename=self.consent.filename if self.consent else None)
        selected = saved and manager.voice_sample_slot(self.user_id, self.profile_name) == self.slot
        if not saved:
            outcome = VOICE_SAMPLE_NOT_OWN
        elif selected:
            outcome = (f"Saved to slot {self.slot}. **{self.profile_name}** now speaks with this voice "
                       "on models that clone voices.")
        else:
            # Not switched to: slots are there to keep a voice for later, and the one in use stays.
            outcome = (f"Saved to slot {self.slot}. Select it in TTS Voice for "
                       f"**{self.profile_name}** to speak with it.")
        if consent and selected:
            # Checked now, so a consent Google will not take is heard about here rather
            # than discovered as the wrong voice on the profile's first line.
            outcome += "\n" + await self.cog.media_service.check_cloned_voice(
                self.guild_id, self.user_id, self.profile_name)
        await self._finish(interaction, outcome)

    async def _cancel(self, interaction: discord.Interaction):
        await self._finish(interaction, "Nothing was saved.")


class _BulkSession:
    """Everything the wizard has collected, as one changeset.

    This is the whole point of the wizard shape. The four action keys the old bulk
    manager carried -- `update_config`, `set_key`, `update_both` and `update_prompts` --
    all reduce to merging into one of two dicts, so several actions staged together cost
    one read-modify-write per profile instead of one per action per profile. On the
    deployment target that is the difference between forty and a hundred and twenty
    encrypt+zstd round trips for three settings across forty profiles.

    `scope` is fixed at step one and is what lets the action list be filtered rather
    than the write silently skipping: a personal-only row is never offered against a
    selection that contains borrowed profiles.
    """

    __slots__ = ("scope", "targets", "config", "prompts", "pins", "staged")

    def __init__(self):
        self.scope = "personal"
        self.targets: Set[str] = set()
        self.config: Dict[str, Any] = {}
        self.prompts: Dict[str, Any] = {}
        # OpenRouter host pins, model id -> tag, or None to remove that model's pin.
        # Not in `config`: a profile's pins are one dict, and replacing it would drop
        # its pins on every model this changeset does not name.
        self.pins: Dict[str, Optional[str]] = {}
        # action value -> bulk label, in stage order. Drives the review screen's warning
        # list and the ✓ marks; the *values* shown on review come from config/prompts, so
        # two actions touching one key show the resolved truth rather than both writes.
        self.staged: Dict[str, str] = {}

    @property
    def has_changes(self) -> bool:
        return bool(self.config or self.prompts or self.pins)

    def clear_changes(self):
        self.config.clear()
        self.prompts.clear()
        self.pins.clear()
        self.staged.clear()


async def _apply_bulk_session(cog, user_id: int, session: _BulkSession) -> Dict[str, int]:
    """Writes the whole changeset in one pass over the targets.

    Returns counts rather than a message so the caller decides the wording:
    `changed`, plus `skipped_prompts` for the profiles a write could not legitimately
    touch. Reporting those explicitly is deliberate -- the previous apply loop saved an
    untouched config back to disk for a borrowed profile and counted it as a success, so
    it claimed to have replaced forty personas while replacing none.
    """
    counts = {"changed": 0, "skipped_prompts": 0}
    index = cog.profile_manager._get_user_index(user_id)
    borrowed = set(index.get("borrowed", []) or [])

    for position, name in enumerate(sorted(session.targets)):
        is_borrowed = name in borrowed
        touched = False

        if session.prompts:
            # Prompts live only on profiles the user owns.
            if is_borrowed:
                counts["skipped_prompts"] += 1
            else:
                prompts = cog.profile_manager._get_profile_prompts(user_id, name)
                if prompts:
                    staged = dict(session.prompts)
                    if "persona" in staged:
                        # The Persona form omits Appearance, so the profile keeps its own.
                        staged["persona"] = {**(prompts.get("persona") or {}), **staged["persona"]}
                    prompts.update(staged)
                    cog.profile_manager._save_profile_prompts(user_id, name, prompts)
                    touched = True
                    # A prompt per profile across forty would be noise, so the rule the
                    # ignored prompt applies is applied outright: listed or borrowed are
                    # re-checked, anything else drops to Unrated.
                    asyncio.create_task(cog.content_rating.resolve_stale_rating(user_id, name))

        if session.config or session.pins:
            profile = cog.profile_manager._get_profile_config(user_id, name, is_borrowed)
            if profile:
                profile.update(session.config)
                if session.pins:
                    pins = profile.get("openrouter_endpoints")
                    pins = dict(pins) if isinstance(pins, dict) else {}
                    for model_id, tag in session.pins.items():
                        if tag:
                            pins[model_id] = tag
                        else:
                            pins.pop(model_id, None)
                    profile["openrouter_endpoints"] = pins
                if "openrouter_endpoints" in profile:
                    prune_openrouter_endpoints(profile)
                cog.profile_manager._save_profile_config(user_id, name, profile, is_borrowed)
                touched = True

        if touched:
            # One profile counts once, however many files it took.
            counts["changed"] += 1

        # Each profile is a decrypt, a zstd round trip and an atomic write, and
        # a hundred of them back to back holds the loop long enough to miss a Discord
        # heartbeat. Yielding periodically costs nothing and keeps the gateway alive.
        if position % 10 == 9:
            await asyncio.sleep(0)

    if counts["changed"]:
        # Hot-swap: a live session holding a cached model for any of this user's
        # profiles would otherwise keep the pre-edit settings until eviction.
        invalidate_model_cache(cog, user_id)

    return counts


from ..utils.helpers import _resolve_zoneinfo
from .base_components import dismissible, text_embed

EXTENSIVE_TIMEZONES = [
    # --- Page 0: Americas (North & Central) ---
    ("US / Pacific (Los Angeles)", "America/Los_Angeles", "UTC-8 / UTC-7 (PT)"),
    ("US / Mountain (Denver)", "America/Denver", "UTC-7 / UTC-6 (MT)"),
    ("US / Central (Chicago)", "America/Chicago", "UTC-6 / UTC-5 (CT)"),
    ("US / Eastern (New York)", "America/New_York", "UTC-5 / UTC-4 (ET)"),
    ("US / Alaska (Anchorage)", "America/Anchorage", "UTC-9 / UTC-8 (AKST)"),
    ("US / Hawaii (Honolulu)", "Pacific/Honolulu", "UTC-10 (HST)"),
    ("US / Arizona (Phoenix - No DST)", "America/Phoenix", "UTC-7 (MST)"),
    ("Canada / Pacific (Vancouver)", "America/Vancouver", "UTC-8 / UTC-7 (PT)"),
    ("Canada / Mountain (Edmonton)", "America/Edmonton", "UTC-7 / UTC-6 (MT)"),
    ("Canada / Central (Winnipeg)", "America/Winnipeg", "UTC-6 / UTC-5 (CT)"),
    ("Canada / Eastern (Toronto)", "America/Toronto", "UTC-5 / UTC-4 (ET)"),
    ("Canada / Atlantic (Halifax)", "America/Halifax", "UTC-4 / UTC-3 (AT)"),
    ("Canada / Newfoundland (St. Johns)", "America/St_Johns", "UTC-3:30 / UTC-2:30 (NT)"),
    ("Mexico / Pacific (Tijuana)", "America/Tijuana", "UTC-8 / UTC-7"),
    ("Mexico / Central (Mexico City)", "America/Mexico_City", "UTC-6 (CST)"),
    ("Mexico / Mountain (Hermosillo)", "America/Hermosillo", "UTC-7 (MST)"),
    ("Guatemala (Central America)", "America/Guatemala", "UTC-6 (CST)"),
    ("Costa Rica (San Jose)", "America/Costa_Rica", "UTC-6 (CST)"),
    ("Panama (Panama City)", "America/Panama", "UTC-5 (EST)"),
    ("Jamaica (Kingston)", "America/Jamaica", "UTC-5 (EST)"),

    # --- Page 1: South America & Atlantic ---
    ("Brazil / Southeast (Sao Paulo)", "America/Sao_Paulo", "UTC-3 (BRT)"),
    ("Brazil / East (Rio de Janeiro)", "America/Bahia", "UTC-3 (BRT)"),
    ("Brazil / Amazon (Manaus)", "America/Manaus", "UTC-4 (AMT)"),
    ("Argentina (Buenos Aires)", "America/Argentina/Buenos_Aires", "UTC-3 (ART)"),
    ("Chile (Santiago)", "America/Santiago", "UTC-4 / UTC-3 (CLT)"),
    ("Colombia (Bogota)", "America/Bogota", "UTC-5 (COT)"),
    ("Peru (Lima)", "America/Lima", "UTC-5 (PET)"),
    ("Venezuela (Caracas)", "America/Caracas", "UTC-4 (VET)"),
    ("Ecuador (Quito)", "America/Guayaquil", "UTC-5 (ECT)"),
    ("Bolivia (La Paz)", "America/La_Paz", "UTC-4 (BOT)"),
    ("Paraguay (Asuncion)", "America/Asuncion", "UTC-4 / UTC-3 (PYT)"),
    ("Uruguay (Montevideo)", "America/Montevideo", "UTC-3 (UYT)"),
    ("Puerto Rico (San Juan)", "America/Puerto_Rico", "UTC-4 (AST)"),
    ("Dominican Republic (Santo Domingo)", "America/Santo_Domingo", "UTC-4 (AST)"),
    ("Greenland (Nuuk)", "America/Nuuk", "UTC-2 / UTC-1 (WGT)"),
    ("Azores (Ponta Delgada)", "Atlantic/Azores", "UTC-1 / UTC+0 (AZOT)"),
    ("Cape Verde (Praia)", "Atlantic/Cape_Verde", "UTC-1 (CVT)"),
    ("Iceland (Reykjavik)", "Atlantic/Reykjavik", "UTC+0 (GMT)"),
    ("UTC (Coordinated Universal Time)", "UTC", "UTC+0 (Universal Standard)"),
    ("GMT (Greenwich Mean Time)", "GMT", "UTC+0 (Standard)"),

    # --- Page 2: Europe & Africa ---
    ("UK (London / GMT / BST)", "Europe/London", "UTC+0 / UTC+1 (GMT/BST)"),
    ("Ireland (Dublin)", "Europe/Dublin", "UTC+0 / UTC+1 (IST)"),
    ("France (Paris)", "Europe/Paris", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Germany (Berlin)", "Europe/Berlin", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Italy (Rome)", "Europe/Rome", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Spain (Madrid)", "Europe/Madrid", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Netherlands (Amsterdam)", "Europe/Amsterdam", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Belgium (Brussels)", "Europe/Brussels", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Switzerland (Zurich)", "Europe/Zurich", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Sweden (Stockholm)", "Europe/Stockholm", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Norway (Oslo)", "Europe/Oslo", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Poland (Warsaw)", "Europe/Warsaw", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Austria (Vienna)", "Europe/Vienna", "UTC+1 / UTC+2 (CET/CEST)"),
    ("Greece (Athens)", "Europe/Athens", "UTC+2 / UTC+3 (EET/EEST)"),
    ("Finland (Helsinki)", "Europe/Helsinki", "UTC+2 / UTC+3 (EET/EEST)"),
    ("Ukraine (Kyiv)", "Europe/Kyiv", "UTC+2 / UTC+3 (EET/EEST)"),
    ("Romania (Bucharest)", "Europe/Bucharest", "UTC+2 / UTC+3 (EET/EEST)"),
    ("Egypt (Cairo)", "Africa/Cairo", "UTC+2 / UTC+3 (EET)"),
    ("South Africa (Johannesburg)", "Africa/Johannesburg", "UTC+2 (SAST)"),
    ("Nigeria (Lagos)", "Africa/Lagos", "UTC+1 (WAT)"),

    # --- Page 3: Middle East, Asia & Australasia ---
    ("Turkey (Istanbul)", "Europe/Istanbul", "UTC+3 (TRT)"),
    ("Russia (Moscow)", "Europe/Moscow", "UTC+3 (MSK)"),
    ("United Arab Emirates (Dubai)", "Asia/Dubai", "UTC+4 (GST)"),
    ("Saudi Arabia (Riyadh)", "Asia/Riyadh", "UTC+3 (AST)"),
    ("India (Kolkata / New Delhi)", "Asia/Kolkata", "UTC+5:30 (IST)"),
    ("Pakistan (Karachi)", "Asia/Karachi", "UTC+5 (PKT)"),
    ("Bangladesh (Dhaka)", "Asia/Dhaka", "UTC+6 (BST)"),
    ("Thailand (Bangkok)", "Asia/Bangkok", "UTC+7 (ICT)"),
    ("Vietnam (Ho Chi Minh)", "Asia/Ho_Chi_Minh", "UTC+7 (ICT)"),
    ("Indonesia (Jakarta)", "Asia/Jakarta", "UTC+7 (WIB)"),
    ("China (Beijing / Shanghai)", "Asia/Shanghai", "UTC+8 (CST)"),
    ("Hong Kong", "Asia/Hong_Kong", "UTC+8 (HKT)"),
    ("Singapore", "Asia/Singapore", "UTC+8 (SGT)"),
    ("Japan (Tokyo)", "Asia/Tokyo", "UTC+9 (JST)"),
    ("South Korea (Seoul)", "Asia/Seoul", "UTC+9 (KST)"),
    ("Australia / NSW & VIC (Sydney)", "Australia/Sydney", "UTC+10 / UTC+11 (AEST/AEDT)"),
    ("Australia / QLD (Brisbane - No DST)", "Australia/Brisbane", "UTC+10 (AEST)"),
    ("Australia / SA (Adelaide)", "Australia/Adelaide", "UTC+9:30 / UTC+10:30 (ACST/ACDT)"),
    ("Australia / WA (Perth)", "Australia/Perth", "UTC+8 (AWST)"),
    ("New Zealand (Auckland)", "Pacific/Auckland", "UTC+12 / UTC+13 (NZST/NZDT)"),
]

PARTITION_NAMES = [
    "Americas (North & Central)",
    "South America & Atlantic",
    "Europe & Africa",
    "Asia, Middle East & Australasia"
]

TIMEZONES_PER_PAGE = 20
TIMEZONE_TOTAL_PAGES = (len(EXTENSIVE_TIMEZONES) - 1) // TIMEZONES_PER_PAGE + 1


def build_timezone_options(page: int, current: Optional[str]) -> List[discord.SelectOption]:
    """The select options for one page of the timezone picker.

    Manual entry, then a jump to each region that is not the current page, then that
    page's twenty zones. Three pickers draw this list -- a single profile, the bulk
    wizard step and About Me -- and they had already grown three copies of it.
    """
    start = page * TIMEZONES_PER_PAGE
    options = [discord.SelectOption(
        label="⚙️ Custom / Manual Timezone ID...", value="custom",
        description="Enter any custom IANA timezone ID manually.", emoji="✏️")]

    for page_idx, p_name in enumerate(PARTITION_NAMES):
        if page_idx != page:
            options.append(discord.SelectOption(
                label=f"🌍 Jump: {p_name}", value=f"jump_{page_idx}",
                description=f"Switch to page {page_idx + 1} ({p_name})", emoji="📑"))

    for label, tz_val, desc in EXTENSIVE_TIMEZONES[start:start + TIMEZONES_PER_PAGE]:
        options.append(discord.SelectOption(
            label=label[:100], value=tz_val, description=desc[:100],
            default=(tz_val == current)))
    return options


class _TimezonePickerView(PanelView):
    """Shared body of the timezone pickers: the paged select, the jump, the modal.

    Three of these existed as separate views that differed only in where the current
    zone is read from, what the header says, and what `apply` writes -- and the modal
    behind "Custom / Manual" carried an isinstance ladder re-implementing one of those
    save paths a second time. Subclasses answer those three questions; the browsing is
    here, once.
    """

    def __init__(self, cog: 'MimicCog', timeout: int = 300):
        super().__init__(timeout=timeout)
        self.cog = cog
        self.current_page = 0
        self._build_view()

    def _current_tz(self) -> Optional[str]:
        raise NotImplementedError

    def _get_header_content(self) -> str:
        raise NotImplementedError

    async def apply(self, interaction: discord.Interaction, canonical_tz: str):
        raise NotImplementedError

    def _clock_line(self, current_tz: str) -> str:
        try:
            tz_obj, _ = _resolve_zoneinfo(current_tz)
            now_str = datetime.datetime.now(tz_obj).strftime("%I:%M %p (%Z)")
        except Exception:
            now_str = "Unknown"
        return (f"**Active Setting:** `{current_tz}` (Local Time: `{now_str}`)\n"
                f"Select a timezone below or jump between regional partitions:")

    def _build_view(self):
        self.clear_items()
        select = ui.Select(
            placeholder=f"Timezones: {PARTITION_NAMES[self.current_page]} "
                        f"({self.current_page + 1}/{TIMEZONE_TOTAL_PAGES})...",
            options=build_timezone_options(self.current_page, self._current_tz()), row=0)
        select.callback = self.select_callback
        self.add_item(select)

        build_pagination_controls(self, self.current_page, TIMEZONE_TOTAL_PAGES, 1, self._turn_page)

    async def _turn_page(self, i: discord.Interaction, delta: int):
        self.current_page = min(TIMEZONE_TOTAL_PAGES - 1, max(0, self.current_page + delta))
        self._build_view()
        await i.response.edit_message(view=self.framed(text_embed(self._get_header_content())))

    async def select_callback(self, interaction: discord.Interaction):
        choice = interaction.data['values'][0]

        if choice == "custom":
            await interaction.response.send_modal(CustomTimezoneModal(self))
            return

        if choice.startswith("jump_"):
            self.current_page = int(choice.split("_")[1])
            self._build_view()
            await interaction.response.edit_message(
                view=self.framed(text_embed(self._get_header_content())))
            return

        _, canonical_tz = _resolve_zoneinfo(choice)
        await self.apply(interaction, canonical_tz)


class UserTimezoneView(_TimezonePickerView):
    """Timezone picker for the user themselves, not for a character.

    Writes `index.json["about"]["timezone"]` and nothing else. It timestamps the user's
    own messages in history, and decides which day their birthday falls on.
    """

    def __init__(self, cog: 'MimicCog', parent_about_view):
        self.parent_about_view = parent_about_view
        self.user_id = parent_about_view.user_id
        super().__init__(cog)

    def _current_tz(self) -> str:
        return self.cog.user_settings.user_timezone(self.user_id)

    def _get_header_content(self) -> str:
        return "**Your Timezone**\n" + self._clock_line(self._current_tz())

    async def apply(self, interaction: discord.Interaction, canonical_tz: str):
        """Persist the choice, refresh the About Me panel behind this pop-up, close it."""
        about = self.cog.user_settings.get_user_about(self.user_id)
        about["timezone"] = canonical_tz
        self.cog.user_settings.save_user_about(self.user_id, about)

        self.parent_about_view._build_view()
        await self.parent_about_view.update_display()
        await interaction.response.edit_message(view=closed_panel(f"✅ Your timezone is now **{canonical_tz}**."))


class SingleProfileTimezoneView(_TimezonePickerView):
    def __init__(self, cog: 'MimicCog', parent_manage_view: ProfileManageView,
                 profile_config: Dict[str, Any], is_borrowed: bool):
        self.parent_manage_view = parent_manage_view
        self.profile_config = profile_config
        self.is_borrowed = is_borrowed
        super().__init__(cog)

    def _current_tz(self) -> str:
        return self.profile_config.get("timezone", "UTC")

    def _get_header_content(self) -> str:
        return (f"**Timezone Selector for '{self.parent_manage_view.profile_name}'**\n"
                + self._clock_line(self._current_tz()))

    async def apply(self, interaction: discord.Interaction, canonical_tz: str):
        self.profile_config["timezone"] = canonical_tz
        owner_id = self.parent_manage_view.user_id
        name = self.parent_manage_view.profile_name
        self.cog.profile_manager._save_profile_config(
            owner_id, name, self.profile_config, self.is_borrowed)
        invalidate_model_cache(self.cog, owner_id, name)

        await self.parent_manage_view._refresh_dashboard(interaction)
        await interaction.response.edit_message(view=closed_panel(f"✅ Timezone set to **{canonical_tz}**."))


class CustomTimezoneModal(ui.Modal, title="Enter Custom Timezone"):
    tz_input = ui.TextInput(label="Timezone ID / Acronym", placeholder="e.g. Australia/Sydney, AEST, America/New_York", required=True)

    def __init__(self, parent_view):
        super().__init__()
        self.parent_view = parent_view

    async def on_submit(self, interaction: discord.Interaction):
        _, canonical_tz = _resolve_zoneinfo(self.tz_input.value.strip())
        await self.parent_view.apply(interaction, canonical_tz)


class BulkTimezoneView(_BulkSubView):
    """Timezone picker, as a staging step.

    Four pages of twenty zones plus manual IANA entry is more than fits beside anything
    else, which is why this is a sub-view rather than a plain choice step. It no longer
    owns a profile picker or an apply loop: it produces the timezone key and hands it
    back.
    """

    def __init__(self, wizard):
        super().__init__(wizard)
        self.selected_tz = self.session.config.get("timezone")
        self.tz_page = 0
        self._build_view()

    def embed(self) -> discord.Embed:
        e = discord.Embed(
            title="Timezone",
            colour=discord.Colour.blurple(),
            description=("The zone each selected character's clock runs on.\n\nBrowse a "
                         "region, jump between regions, or enter any IANA timezone ID by hand."))
        e.add_field(name="Region", value=PARTITION_NAMES[self.tz_page], inline=True)
        e.add_field(name="Chosen", value=f"`{self.selected_tz or 'nothing yet'}`", inline=True)
        e.set_footer(text=self._staging_footer())
        return e

    def _build_view(self):
        self.clear_items()
        options = build_timezone_options(self.tz_page, self.selected_tz)

        add_select(self, options, self.tz_callback,
                   placeholder=f"Choose a timezone ({PARTITION_NAMES[self.tz_page]})...", row=0)

        self._add_back(1)
        add_button(self, "Stage Timezone", self._stage_callback,
                   style=discord.ButtonStyle.success, row=1, disabled=not self.selected_tz)

    async def apply(self, interaction: discord.Interaction, canonical_tz: str):
        """Stages rather than writes -- the wizard's Apply is what commits."""
        self.selected_tz = canonical_tz
        await self.refresh(interaction)

    async def tz_callback(self, interaction: discord.Interaction):
        val = interaction.data['values'][0]
        if val == "custom":
            await interaction.response.send_modal(CustomTimezoneModal(self))
            return
        if val.startswith("jump_"):
            self.tz_page = int(val.split("_")[1])
            await self.refresh(interaction)
            return
        _, canonical = _resolve_zoneinfo(val)
        await self.apply(interaction, canonical)

    async def _stage_callback(self, interaction: discord.Interaction):
        if not self.selected_tz:
            await interaction.response.send_message(embed=text_embed("Choose a timezone first."), ephemeral=True)
            return
        self.wizard._stage_change(
            "time", config={"timezone": self.selected_tz})
        await self.wizard.refresh(interaction)


def ProfileGenerationVisualModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    raw = current_params.get("placeholder_emoji") or ""
    name_val, id_val = "", ""
    if raw.startswith("<") and raw.endswith(">"):
        parts = raw.strip("<>").split(":")
        if len(parts) >= 3:
            name_val = f"a:{parts[1]}" if parts[0] == "a" else parts[1]
            id_val = parts[2]
    else:
        name_val = raw

    fields = [
        {"label": "Emote Name (or Native Emote)", "custom_id": "name", "default": name_val, "required": False, "max_length": 100, "placeholder": "e.g. mimic_thinking or 🤔"},
        {"label": "Emote ID (Blank if native)", "custom_id": "id", "default": id_val, "required": False, "max_length": 30, "placeholder": "e.g. 1441782350752120874"},
    ]
    def parser(v):
        c = {}
        n = _ps(v["name"]); i = _ps(v["id"])
        p_emoji = ""
        if n:
            if n.startswith("<") and n.endswith(">"): p_emoji = n
            else:
                is_a = False
                if n.startswith("a:"): is_a = True; n = n[2:]
                n = n.strip(":")
                if i: p_emoji = f"<a:{n}:{i}>" if is_a else f"<:{n}:{i}>"
                else: p_emoji = n
        c["placeholder_emoji"] = p_emoji if p_emoji else None
        return {"config": c}
    return ConfigModal(cog, profile_name, is_borrowed, "Generation Visual", fields, parser, callback, target_user_id)

class BulkResetView(_BulkSubView):
    """Wiping long-term memories or training examples across the selected profiles.

    Terminal rather than staged: this deletes shard files. There is nothing to merge
    into a changeset, and nothing sensible about running it in the same pass as a
    settings edit -- which is why the wizard refuses to open it while changes are
    pending.
    """

    def __init__(self, wizard):
        super().__init__(wizard)
        self.reset_choice = None
        self._build_view()

    def _targets(self) -> List[str]:
        """Training examples exist only on owned profiles, so borrowed ones drop out."""
        names = sorted(self.wizard.selected_profiles)
        if self.reset_choice != "reset_examples":
            return names
        index = self.cog.profile_manager._get_user_index(self.user_id)
        borrowed = set(index.get("borrowed", []) or [])
        return [n for n in names if n not in borrowed]

    def embed(self) -> discord.Embed:
        if not self.reset_choice:
            return discord.Embed(
                title="Reset Profile Data",
                colour=discord.Colour.orange(),
                description=("Choose what to wipe from the "
                             f"**{len(self.wizard.selected_profiles)} selected profile(s)**.\n\n"
                             "This deletes stored data outright and is not undoable. It runs on "
                             "its own rather than being staged with settings changes."))

        targets = self._targets()
        wording = ("training examples" if self.reset_choice == "reset_examples"
                   else "long-term memories")
        e = discord.Embed(
            title="Reset Profile Data",
            colour=discord.Colour.red(),
            description=f"⚠️ **All {wording} are deleted from {len(targets)} profile(s). "
                        f"This cannot be undone.**")
        e.add_field(name=f"Affected ({len(targets)})",
                    value=_cap_names(targets) or "*none*", inline=False)
        dropped = len(self.wizard.selected_profiles) - len(targets)
        if dropped:
            e.add_field(name="Withheld",
                        value=f"{dropped} borrowed profile(s) — training examples belong to "
                              f"the profile's owner.", inline=False)
        return e

    def _build_view(self):
        self.clear_items()
        options = [
            discord.SelectOption(label="Reset Training Examples", value="reset_examples",
                                 description="Personal profiles only.",
                                 default=(self.reset_choice == "reset_examples")),
            discord.SelectOption(label="Reset Long-Term Memories", value="reset_ltm",
                                 description="Applies to every selected profile.",
                                 default=(self.reset_choice == "reset_ltm")),
        ]
        add_select(self, options, self.reset_type_callback, placeholder="Choose what to reset...",
                   row=0)

        self._add_back(1)
        add_button(self, "Confirm & Reset Data", self.apply_action,
                   style=discord.ButtonStyle.danger, row=1,
                   disabled=not self.reset_choice or not self._targets())

    async def reset_type_callback(self, interaction: discord.Interaction):
        self.reset_choice = interaction.data['values'][0]
        await self.refresh(interaction)

    async def apply_action(self, interaction: discord.Interaction):
        await interaction.response.defer()
        targets = self._targets()
        if not self.reset_choice or not targets:
            await interaction.edit_original_response(view=closed_panel("Nothing to reset."))
            return

        if self.reset_choice == "reset_examples":
            message = await self.cog.memory_manager.bulk_reset_examples(self.user_id, targets)
        else:
            message = await self.cog.memory_manager.bulk_reset_ltm(self.user_id, targets)

        await interaction.edit_original_response(view=panel(dismissible(discord.Embed(
            description=f"✅ {message}", colour=discord.Colour.green()))))


class BulkDeleteView(_BulkSubView):
    """The confirmation for deleting the selected profiles.

    No picker of its own any more -- the wizard already knows which profiles are in
    play, and re-asking on a second screen was how a selection made under one scope
    could be silently widened under another.
    """

    def __init__(self, wizard):
        super().__init__(wizard)
        self._build_view()

    def embed(self) -> discord.Embed:
        names = sorted(self.wizard.selected_profiles)
        e = discord.Embed(
            title="Delete Profiles",
            colour=discord.Colour.red(),
            description=(f"⚠️ **{len(names)} profile(s) and all of their data are deleted "
                         f"permanently.** Personas, memories and training examples "
                         f"go with them, and deleting a personal profile also removes "
                         f"every copy other users borrowed from it."))
        e.add_field(name=f"Affected ({len(names)})", value=_cap_names(names) or "*none*",
                    inline=False)
        return e

    def _build_view(self):
        self.clear_items()
        self._add_back(0)
        add_button(self, "Confirm & Delete", self.confirm_delete_callback,
                   style=discord.ButtonStyle.danger, row=0,
                   disabled=not self.wizard.selected_profiles)

    async def confirm_delete_callback(self, interaction: discord.Interaction):
        await interaction.response.defer()
        names = sorted(self.wizard.selected_profiles)
        if not names:
            await interaction.edit_original_response(view=closed_panel("No profiles selected."))
            return
        deleted = await self.cog.profile_manager.delete_profiles(self.user_id, names)
        await interaction.edit_original_response(view=panel(dismissible(discord.Embed(
            description=f"✅ Deleted {deleted} profile(s).", colour=discord.Colour.green()))))


class AppearanceModal(ui.Modal):
    def __init__(self, cog: 'MimicCog', original_interaction: discord.Interaction, profile_name: str,
                 target_user_id: Optional[int] = None, on_saved=None, looks: List[str] = ()):
        super().__init__(title=f"Appearance: '{profile_name[:20]}'")
        self.cog = cog
        self.original_interaction = original_interaction
        #: Repaints the dashboard this was opened from (`_refresh_dashboard`).
        self.on_saved = on_saved
        self.profile_name = profile_name
        self.owner_id = target_user_id or original_interaction.user.id

        user_id_str = str(self.owner_id)
        current_data = self.cog.user_appearances.get(user_id_str, {}).get(self.profile_name, {})
        
        self.display_name_input = ui.TextInput(label="Custom Display Name (Blank to reset)", required=False, max_length=20, default=current_data.get("custom_display_name"))
        self.avatar_url_input = ui.TextInput(label="Avatar URL (Blank to reset)", required=False, default=current_data.get("custom_avatar_url"))
        self.add_item(self.display_name_input)
        self.add_item(self.avatar_url_input)
        # The URL field is filled with the current avatar, so an upload has to beat it.
        self.image_input = ui.FileUpload(required=False)
        self.add_item(ui.Label(text="Avatar Image (optional)", component=self.image_input,
                               description="Upload a picture instead of a link. It replaces the URL above."))
        # The persona's `appearance` section: prompt text, not config (stored as the Persona modal stores it).
        self.looks_before = "\n".join(cog.storage_manager._decrypt_data(line) for line in looks)[:PERSONA_TEXT_INPUT_MAX_LENGTH]
        self.looks_input = ui.TextInput(style=discord.TextStyle.paragraph, required=False,
                                        max_length=PERSONA_TEXT_INPUT_MAX_LENGTH, default=self.looks_before or None)
        self.add_item(ui.Label(text="Appearance", component=self.looks_input,
                               description="What they look like, sound like and wear."))

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer()
        new_display_name = self.display_name_input.value.strip() or None
        new_avatar_url = self.avatar_url_input.value.strip() or None
        image = self.image_input.values[0] if self.image_input.values else None
        owner_id = self.owner_id
        user_id_str = str(owner_id)

        if new_display_name:
            if len(new_display_name) > 32:
                await interaction.followup.send(embed=text_embed("❌ **Invalid Display Name:** Must be 32 characters or fewer."), ephemeral=True)
                return
            if any(r in new_display_name.lower() for r in ["clyde", "@everyone", "@here"]):
                await interaction.followup.send(embed=text_embed("❌ **Invalid Display Name:** Contains a reserved keyword or mention."), ephemeral=True)
                return
        if image is not None:
            refusal = check_portrait_upload(image)[1]
            if refusal:
                await interaction.followup.send(embed=text_embed(refusal), ephemeral=True)
                return
            # An upload is the interaction's, which Discord deletes after a while. Kept
            # before anything is written, so closed DMs refuse the whole edit, not half.
            new_avatar_url = await self.cog._keep_portrait(
                interaction.user, await image.to_file(),
                f"🖼️ The avatar of `{self.profile_name}`. Deleting this message removes it.")
            if not new_avatar_url:
                await interaction.followup.send(
                    embed=text_embed("❌ **Image Not Kept:** Your DMs are closed, so the image could not be kept as "
                    "the avatar. Open them, or give an Avatar URL instead."), ephemeral=True)
                return
        elif new_avatar_url and not is_web_url(new_avatar_url):
            await interaction.followup.send(embed=text_embed("❌ **Invalid Avatar URL:** It must be a link starting with https://."), ephemeral=True)
            return

        # The published-profile safety re-check that used to run here is gone with the
        # auto-moderator. It downloaded the avatar from this host and refused the edit
        # if it could not -- which is how a profile whose avatar Discord serves
        # perfectly well ended up unable to change its own display name. The avatar is
        # now judged by the classifier, which treats a failed download as "no image"
        # rather than as a violation, and a published profile whose appearance changes
        # is picked up as a stale rating like any other edit.

        config = self.cog.profile_manager._get_profile_config(owner_id, self.profile_name, False)
        if config:
            if new_display_name: config["custom_display_name"] = new_display_name
            else: config.pop("custom_display_name", None)
            
            if new_avatar_url: config["custom_avatar_url"] = new_avatar_url
            else: config.pop("custom_avatar_url", None)
            if new_avatar_url and accent.stored(config) is None:
                colour = await accent.avatar_accent(self.cog.bot.http, new_avatar_url)
                if colour: config["avatar_accent"] = [new_avatar_url, colour]
            
            self.cog.profile_manager._save_profile_config(owner_id, self.profile_name, config, False)
            # Display name and avatar are part of the classified surface, and they
            # live in config rather than prompts, so the prompts hook does not see
            # them. Invalidate only -- the rating going stale is resolved the same
            # way a persona edit is, rather than spending a call here.
            self.cog.content_rating._invalidate_content_rating(owner_id, self.profile_name)
            self.cog.user_appearances.setdefault(user_id_str, {})[self.profile_name] = \
                self.cog.profile_manager._appearance_entry(config)

        looks = self.looks_input.value
        if looks != self.looks_before and not await self.cog.profile_manager.update_user_profile_persona(
                owner_id, self.profile_name, {"appearance": looks.splitlines()}, interaction.channel_id):
            await interaction.followup.send(embed=text_embed(
                "❌ **Appearance Not Saved:** the description could not be written."), ephemeral=True)
            return

        # A linked child bot is not touched: its name and avatar are set on its own
        # application in the Discord Developer Portal.
        if self.on_saved is not None:
            await self.on_saved(interaction)
        await interaction.followup.send(embed=text_embed("Appearance updated."), ephemeral=True)
        # The display name and avatar are part of the classified surface, so an
        # appearance edit invalidates a rating exactly as a persona edit does.
        await maybe_prompt_rating_after_edit(self.cog, interaction, owner_id, self.profile_name)


class MoodAvatarModal(ui.Modal):
    """`config["mood_avatars"]` and its threshold: one avatar per Neuro Engine level, five
    fields, Discord's most. Saved like Appearance, and rated with it. Opened from the
    Neuro Engine screen, which `on_saved` redraws."""

    def __init__(self, cog: 'MimicCog', owner_id: int, profile_name: str, on_saved):
        super().__init__(title=f"Mood Avatars: '{profile_name[:20]}'")
        self.cog = cog
        self.profile_name = profile_name
        self.owner_id = owner_id
        self.on_saved = on_saved
        config = cog.profile_manager._get_profile_config(self.owner_id, profile_name, False) or {}
        avatars = config.get("mood_avatars") or {}
        self.inputs = {}
        for axis, reads_as in MOOD_AVATAR_LABELS:
            self.inputs[axis] = ui.TextInput(label=f"High {axis.title()} ({reads_as}): avatar URL",
                                             required=False, default=avatars.get(axis),
                                             placeholder="Blank for none")
            self.add_item(self.inputs[axis])
        threshold = config.get("mood_avatar_threshold")
        self.threshold_input = ui.TextInput(
            label="Switch at level (0-100)", required=False, max_length=3,
            default=None if threshold is None else str(threshold),
            placeholder=f"Blank for {MOOD_AVATAR_THRESHOLD}")
        self.add_item(self.threshold_input)

    async def on_submit(self, interaction: discord.Interaction):
        text = self.threshold_input.value.strip()
        if text and not (text.isdigit() and 0 <= int(text) <= 100):
            await interaction.response.send_message(embed=text_embed("❌ The level must be a whole number from 0 to 100."),
                                                    ephemeral=True)
            return
        # Sparse, as Appearance is: an unset avatar or level is no key.
        avatars = {axis: field.value.strip() for axis, field in self.inputs.items() if field.value.strip()}
        bad = next((axis for axis, url in avatars.items() if not is_web_url(url)), None)
        if bad:
            await interaction.response.send_message(
                embed=text_embed(f"❌ **Invalid Avatar URL:** High {bad.title()} must be a link starting with https://."),
                ephemeral=True)
            return
        await interaction.response.defer()
        pm = self.cog.profile_manager
        config = pm._get_profile_config(self.owner_id, self.profile_name, False)
        if not config:
            return
        for key, value in (("mood_avatars", avatars), ("mood_avatar_threshold", int(text) if text else None)):
            if value or value == 0:
                config[key] = value
            else:
                config.pop(key, None)
        pm._save_profile_config(self.owner_id, self.profile_name, config, False)
        self.cog.content_rating._invalidate_content_rating(self.owner_id, self.profile_name)
        self.cog.user_appearances.setdefault(str(self.owner_id), {})[self.profile_name] = \
            pm._appearance_entry(config)

        await self.on_saved(interaction)
        await interaction.followup.send(embed=text_embed("Mood avatars saved."), ephemeral=True)
        # Every mood avatar is judged with the usual one -- see `_fetch_avatar_parts`.
        await maybe_prompt_rating_after_edit(self.cog, interaction, self.owner_id, self.profile_name)


class LibraryIntroModal(ui.Modal):
    """The creator's introduction on a Public Library listing, `config["library_intro"]`.

    Written by the owner, never derived: the persona and instructions are the creator's
    private prompt text, and a listing that summarised them would publish them. Opened
    from the dashboard, from the owner's own listing and from the share manager.
    """

    def __init__(self, cog: 'MimicCog', owner_id: int, profile_name: str, on_saved=None):
        super().__init__(title=f"Library Intro: '{profile_name[:20]}'")
        self.cog = cog
        self.owner_id = owner_id
        self.profile_name = profile_name
        #: Awaited with the modal's interaction after a change is written, to repaint.
        self.on_saved = on_saved
        config = cog.profile_manager._get_profile_config(owner_id, profile_name, False) or {}
        self.intro_input = ui.TextInput(
            label="Intro (blank to remove)", style=discord.TextStyle.paragraph,
            required=False, max_length=LIBRARY_INTRO_MAX_CHARS,
            default=config.get("library_intro"),
            placeholder="Two or three sentences for someone browsing the Public Library.")
        self.add_item(self.intro_input)

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer(ephemeral=True)
        intro = (self.intro_input.value or "").strip()
        pm = self.cog.profile_manager
        config = pm._get_profile_config(self.owner_id, self.profile_name, False)
        if config is None:
            await interaction.followup.send(embed=text_embed("❌ Profile not found."), ephemeral=True)
            return
        if intro == (config.get("library_intro") or ""):
            await interaction.followup.send(embed=text_embed("The intro is unchanged."), ephemeral=True)
            return

        if intro:
            config["library_intro"] = intro
        else:
            config.pop("library_intro", None)
        pm._save_profile_config(self.owner_id, self.profile_name, config, False)
        # Config, not prompts, so the prompts hook does not see it -- the same as
        # appearance. Invalidate only; the stale rating is offered below.
        self.cog.content_rating._invalidate_content_rating(self.owner_id, self.profile_name)

        if self.on_saved:
            await self.on_saved(interaction)
        # A listing shows what its verdict saw (`LibraryManager._listing_text`), so a listed
        # profile's card keeps the old intro until it is rated again: say so, or it looks lost.
        listed = await asyncio.to_thread(self.cog.library._is_profile_public, self.owner_id, self.profile_name)
        await interaction.followup.send(
            embed=text_embed(("Library intro updated." if intro else "Library intro removed.")
                             + (" The Public Library shows the change once the profile is rated again."
                                if listed else "")), ephemeral=True)
        await maybe_prompt_rating_after_edit(self.cog, interaction, self.owner_id, self.profile_name)

def ProfileNeuroModal(cog, profile_name: str, current_params: Dict[str, Any], is_borrowed: bool, values_only: bool = False, callback=None, target_user_id: Optional[int] = None):
    # The resting levels: what saving sets, so what the boxes show. Not the live mood,
    # which a press of Save would otherwise make permanent.
    state = current_params.get("neuro_rest") or NEURO_DEFAULT_STATE
    fields = [] if values_only else [
        {"label": "Engine Status (on/off)", "custom_id": "neuro_engine_enabled", "default": "on" if current_params.get("neuro_engine_enabled") else "off", "required": False, "placeholder": "Enable or disable the engine."},
    ]
    fields.extend([
        {"label": "Dopamine (0-100)", "custom_id": "dopamine", "default": str(state.get("dopamine", 50)), "required": False, "placeholder": "Motivation and joy."},
        {"label": "Cortisol (0-100)", "custom_id": "cortisol", "default": str(state.get("cortisol", 20)), "required": False, "placeholder": "Stress and anxiety."},
        {"label": "Oxytocin (0-100)", "custom_id": "oxytocin", "default": str(state.get("oxytocin", 50)), "required": False, "placeholder": "Bonding and trust."},
        {"label": "Adrenaline (0-100)", "custom_id": "adrenaline", "default": str(state.get("adrenaline", 20)), "required": False, "placeholder": "Energy and urgency."}
    ])
    def parser(v):
        c = {}
        if "neuro_engine_enabled" in v:
            ns = _ps(v["neuro_engine_enabled"])
            if ns: c["neuro_engine_enabled"] = (ns.lower() == "on")
        
        nstate = {}
        for k in ["dopamine", "cortisol", "oxytocin", "adrenaline"]:
            val = _ranged(v, k, 0, 100, k.title(), _pi).get(k)
            if val is not None:
                nstate[k] = val
        if nstate:
            # The mood is put on its resting levels, so no stamp is needed: nothing to decay.
            c["neuro_state"] = nstate
            c["neuro_rest"] = dict(nstate)
        return {"config": c}
    return ConfigModal(cog, profile_name, is_borrowed, "Neuro-Endocrine Engine Configuration", fields, parser, callback, target_user_id)

_SCOPE_LABELS = {"personal": "Personal", "borrowed": "Borrowed", "both": "Both"}

#: Steps the footer counts through. "choice" is a detour inside "actions", not a step.
_WIZARD_STEPS = ("scope", "targets", "actions", "review")


def _cap_names(names, limit: int = 900) -> str:
    """A backticked name list truncated to fit an embed field.

    An embed field caps at 1024 characters and LIMIT_PROFILES is 100, so a full
    selection overruns on the names alone. Truncating here rather than at each call
    site means the review screen cannot be the one place that forgot.
    """
    names = list(names)
    out, used = [], 0
    for index, name in enumerate(names):
        piece = f"`{name}`"
        if used + len(piece) + 2 > limit:
            out.append(f"…and {len(names) - index} more")
            break
        out.append(piece)
        used += len(piece) + 2
    return ", ".join(out)


def _describe_value(value) -> str:
    """One short, readable rendering of a staged config value."""
    if isinstance(value, bool):
        return "On" if value else "Off"
    if isinstance(value, (list, tuple)):
        return f"{len(value)} item(s)"
    if isinstance(value, dict):
        return f"{len(value)} section(s)"
    text = str(value)
    for prefix in ("GOOGLE/", "OPENROUTER/", "OLLAMA/"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text if len(text) <= 60 else text[:57] + "…"


class _ActionStagingHost:
    """What a `_Bulk.run` form is handed, and the half of it that is not the wizard's.

    A bulk form's whole job is to collect a value and call `_stage_change`; it never
    writes, and it never asks who the value is for. Two screens exploit that. The bulk
    wizard stages against a selection of profiles and writes on Apply; `/settings` ->
    Defaults stages against one user's standing preferences and writes immediately.
    The forms cannot tell them apart, and must not have to -- a setting reachable on
    one screen and not the other is the drift `_Bulk` was declared to stop.

    So everything a form touches that differs between the two hosts is a method here.
    Adopters provide `cog`, `user_id`, `session`, `current_action`, `original_interaction`,
    `_build_view`, `embed`, `refresh` and `_stage_change`.
    """

    #: Said by a value picker that has taken over this host's message, in its footer.
    _EXPIRED_NOTICE = "This panel has expired, so that change was not saved."

    def staging_footer(self) -> str:
        """What a picker occupying this host's message is collecting a value for."""
        raise NotImplementedError

    def modal_seed(self, current):
        """The values a bulk modal opens on. Unchanged for a host staging against many
        profiles, which hold their own; see `gui_defaults._SparseSeed` for the other."""
        return current

    async def _modal_reply(self, interaction: discord.Interaction, text: str):
        if interaction.response.is_done():
            await interaction.followup.send(embed=text_embed(text), ephemeral=True)
        else:
            await interaction.response.send_message(embed=text_embed(text), ephemeral=True)

    def _open_choice(self, action_value: str, placeholder: str,
                     options: List[discord.SelectOption], on_pick):
        """Routes to the value step for a row whose value comes from a fixed list."""
        self._choice = {"action": action_value, "placeholder": placeholder,
                        "options": options, "on_pick": on_pick, "chosen": None}
        self.step = "choice"

    async def _stage_from_modal(self, interaction: discord.Interaction, action_value: str,
                                config: Dict, prompts: Dict):
        """Stages a modal's payload and puts the panel back where the user left it.

        ConfigModal and the persona/instruction modals defer with `thinking=True` before
        handing over, which spends the response on a placeholder message -- so the panel
        cannot be edited through that interaction at all. The placeholder is removed and
        the panel refreshed through the host's own token instead. Modals that have not
        responded (ActionTextInputModal) edit the message directly, one round trip fewer.
        """
        if not (config or prompts):
            await self._modal_reply(interaction, "Nothing was entered, so nothing was staged.")
            return

        self._stage_change(action_value, config=config, prompts=prompts)
        self._build_view()

        if interaction.response.is_done():
            try:
                await self.original_interaction.edit_original_response(
                    view=self.framed(self.embed()))
            except discord.HTTPException:
                # Sub-views keep this view's timer alive, so it can outlive the fifteen
                # minutes the slash command's token lasts. Say so rather than leaving the
                # change staged on a panel that will never show it again.
                self.stop()
                await interaction.followup.send(embed=text_embed(self._EXPIRED_NOTICE), ephemeral=True)
                return
            try:
                await interaction.delete_original_response()
            except discord.HTTPException:
                pass
        else:
            await interaction.response.edit_message(view=self.framed(self.embed()))

    async def _bulk_error_response(self, interaction: discord.Interaction):
        async def modal_callback(i: discord.Interaction, new_val: str):
            await self._stage_from_modal(
                i, "error_response",
                {"error_response": new_val.strip() or "An error has occurred."}, {})

        await interaction.response.send_modal(ActionTextInputModal(
            title="Set Custom Error Message",
            label="Error Message",
            placeholder="Shown to users when generation fails...",
            default="An error has occurred.",
            required=False,
            on_submit_callback=modal_callback))


class BulkManageView(_ActionStagingHost, BaseBulkProfileView):
    """The bulk dashboard: one message, four steps, one changeset.

    The old shape was action-first and one-action-at-a-time: pick a setting, pick the
    profiles, apply, and start again from the top for the next setting. Every step was
    a fresh `followup.send(ephemeral=True)`, so there was no Back button and no panel to
    go back to -- only a trail of dead messages with the live one at the bottom.

    Scope now comes first, and it is load-bearing rather than cosmetic. `_Bulk.scope`
    used to be enforced at write time, with the profile picker offering a Source toggle
    that let one selection span both sources; a personal-only row then silently dropped
    the borrowed half of it. Choosing Personal, Borrowed or Both up front turns scope
    into a session invariant that filters the *action list*, so a row that cannot apply
    to the selection is never offered in the first place.

    Targets then come before actions, which is what makes staging possible: with the
    profiles already settled, an action only has to produce a value. Those values merge
    into one `_BulkSession`, and the whole changeset is written in a single pass -- so
    "set the models, raise the temperature and turn on realistic typing" is one
    read-modify-write per profile instead of three, and one confirmation instead of
    three.

    Two rows do not stage. Delete and Reset Profile Data remove files rather than
    merging into a dict, so they run alone and the wizard refuses to open them while
    anything is pending.
    """

    def __init__(self, cog: 'MimicCog', original_interaction: discord.Interaction):
        # Set before super().__init__, which reaches _load_profile_lists below.
        self.session = _BulkSession()
        self.step = "scope"
        self.current_tab = "home"
        self.current_action = None
        self._choice = None
        self._anchor = None
        self._anchor_config: Dict[str, Any] = {}
        self._anchor_prompts: Dict[str, Any] = {}
        self._anchor_page = 0
        self._inherit_picks: Set[str] = set()
        super().__init__(cog, original_interaction.user.id, include_borrowed=True,
                         timeout=_BULK_TIMEOUT)
        self.original_interaction = original_interaction
        self._build_view()

    # --- Scope -------------------------------------------------------------

    def _load_profile_lists(self):
        """Scope-aware source lists, re-read whenever the scope changes.

        `_n_personal` / `_n_borrowed` keep the unscoped totals, because the scope step
        has to offer counts for the sources it is not currently showing.
        """
        index = self.cog.profile_manager._get_user_index(self.user_id)
        personal = sorted(list(index.get("personal", [])))
        borrowed = sorted(list(index.get("borrowed", [])))
        self._n_personal, self._n_borrowed = len(personal), len(borrowed)
        self.excluded_public = []

        scope = self.session.scope
        if scope == "personal":
            self.personal_profiles, self.borrowed_profiles = personal, []
            self.view_source, self.include_borrowed = "personal", False
        elif scope == "borrowed":
            self.personal_profiles, self.borrowed_profiles = [], borrowed
            self.view_source, self.include_borrowed = "borrowed", False
        else:
            self.personal_profiles, self.borrowed_profiles = personal, borrowed
            self.view_source, self.include_borrowed = "personal", True

        self._cached_personal_opts = [discord.SelectOption(label=n, value=n) for n in self.personal_profiles]
        self._cached_borrowed_opts = [discord.SelectOption(label=n, value=n) for n in self.borrowed_profiles]
        self.current_page = 0

    def _allowed(self, action) -> bool:
        """Whether a row can apply to every profile the current scope can reach."""
        return (action.bulk is not None
                and (action.bulk.scope == "all" or self.session.scope == "personal"))

    def _offered(self, action) -> bool:
        """Allowed, and everything the row is chosen against (`_Bulk.needs`) already staged."""
        return self._allowed(action) and all(self.session.config.get(k) for k in action.bulk.needs)

    def _tabs(self):
        return [t for t in PROFILE_TABS
                if any(a.tab == t and self._offered(a) for a in PROFILE_ACTIONS)]

    def _actions_for_tab(self, tab):
        return [a for a in PROFILE_ACTIONS if a.tab == tab and self._offered(a)]

    # --- Anchor (copy one profile's setup onto the rest) --------------------

    def _load_anchor(self, name: str):
        """Reads the anchor's settings once, when it is chosen.

        Prompt blobs are carried across verbatim rather than decrypted and re-encrypted:
        the recipients are the same user's profiles under the same key, so the stored
        ciphertext is already the right ciphertext.
        """
        self._anchor = name
        index = self.cog.profile_manager._get_user_index(self.user_id)
        is_borrowed = name in (index.get("borrowed", []) or [])
        self._anchor_config = self.cog.profile_manager._get_profile_config(
            self.user_id, name, is_borrowed) or {}
        # Prompts exist only on owned profiles, and every prompt-writing row is
        # personal-scope anyway, so a borrowed anchor simply offers none.
        self._anchor_prompts = ({} if is_borrowed else
                                (self.cog.profile_manager._get_profile_prompts(self.user_id, name) or {}))
        self._inherit_picks = set()

    def _anchor_present(self, action) -> int:
        """How many of a row's declared settings the anchor actually has set.

        Only what the anchor has is copied. A setting it never touched is on the
        default, and writing a default over a recipient's deliberate override would
        make "inherit" mean "reset" for some rows and not others.
        """
        return (sum(1 for k in action.bulk.keys if k in self._anchor_config)
                + sum(1 for k in action.bulk.prompt_keys if k in self._anchor_prompts))

    def _inherit_rows(self, tab: Optional[str] = None):
        """Rows the anchor can actually contribute to, in the current scope."""
        return [a for a in PROFILE_ACTIONS
                if a.bulk is not None and a.bulk.copyable and self._allowed(a)
                and self._anchor_present(a)
                and (tab is None or a.tab == tab)]

    def _inherit_tabs(self):
        return [t for t in PROFILE_TABS if self._inherit_rows(t)]

    # --- Changeset ---------------------------------------------------------

    def _stage_change(self, action_value: str, config: Optional[Dict] = None,
                      prompts: Optional[Dict] = None, pins: Optional[Dict] = None):
        """Merges one action's output into the changeset and returns to the action list."""
        if config:
            self.session.config.update(config)
        if prompts:
            self.session.prompts.update(prompts)
        if pins is not None:
            # Replaced, not merged: the model picker opens seeded with every staged pin,
            # so it hands back the whole set, less any whose model it has since swapped.
            self.session.pins = dict(pins)
        action = PROFILE_ACTIONS_BY_VALUE.get(action_value)
        self.session.staged[action_value] = action.bulk_label() if action else action_value
        self._choice = None
        self.step = "actions"

    def _warnings(self) -> List[str]:
        out = []
        for value in self.session.staged:
            action = PROFILE_ACTIONS_BY_VALUE.get(value)
            if action and action.bulk and action.bulk.destructive and action.bulk.warning:
                out.append(f"**{action.bulk_label()}** — {action.bulk.warning}")
        return out

    def _resolved_field(self) -> str:
        """The changeset as resolved fields, not as a list of actions.

        Two staged rows can touch the same key -- Response Mode and a modal that
        also carries it -- and last write wins. Showing the actions would imply two
        writes; showing the resolved keys shows the value that will actually land.
        """
        lines = [f"• {k.replace('_', ' ').title()} → `{_describe_value(v)}`"
                 for k, v in self.session.config.items()]
        lines += [f"• Host Pin ({_describe_value(model)}) → `{tag or 'Auto'}`"
                  for model, tag in self.session.pins.items()]
        lines += [f"• {k.replace('_', ' ').title()} → *replaced*" for k in self.session.prompts]
        if not lines:
            return "*nothing yet*"

        kept, used = [], 0
        for index, line in enumerate(lines):
            if used + len(line) + 1 > 960:
                kept.append(f"…and {len(lines) - index} more")
                break
            kept.append(line)
            used += len(line) + 1
        return "\n".join(kept)

    # --- Rendering ---------------------------------------------------------

    def embed(self) -> discord.Embed:
        e = getattr(self, f"_embed_{self.step}")()
        e.set_footer(text=self._footer())
        return e

    def _footer(self) -> str:
        # The value pickers and the anchor detour all resolve back to the action step,
        # which is the step the user is really on while inside them.
        step = "actions" if self.step in ("choice", "anchor", "inherit") else self.step
        bits = [f"Step {_WIZARD_STEPS.index(step) + 1} of {len(_WIZARD_STEPS)}"]
        if self.step != "scope":
            bits.append(f"{_SCOPE_LABELS[self.session.scope]} · "
                        f"{len(self.selected_profiles)} selected")
        if self.session.staged:
            bits.append(f"{len(self.session.staged)} staged")
        bits.append("nothing saves until Apply")
        return " · ".join(bits)

    @staticmethod
    def _personal_only() -> str:
        """The rows a borrow takes from its owner. Read off the table: a hand-written copy
        of this list had already lost Critic Instructions and Line Spacing."""
        return ", ".join(a.bulk_label() for a in PROFILE_ACTIONS
                         if a.bulk is not None and not a.bulk.include_borrowed)

    def _embed_scope(self) -> discord.Embed:
        e = discord.Embed(
            title="Bulk Manage — Choose a scope",
            colour=discord.Colour.blurple(),
            description=("Change settings on many profiles at once. Which profiles?\n"
                         f"-# Personal only: {self._personal_only()}. A borrow takes "
                         f"these from its owner."))
        e.add_field(name="Personal", value=f"{self._n_personal} profile(s)", inline=True)
        e.add_field(name="Borrowed", value=f"{self._n_borrowed} profile(s)", inline=True)
        return e

    def _embed_targets(self) -> discord.Embed:
        chosen = sorted(self.selected_profiles)
        e = discord.Embed(
            title="Bulk Manage — Select profiles",
            colour=discord.Colour.blurple(),
            description="Pick the profiles to change, or copy one profile's settings onto the rest.")
        e.add_field(name=f"Selected ({len(chosen)})",
                    value=_cap_names(chosen) or "*none yet*", inline=False)
        return e

    def _embed_actions(self) -> discord.Embed:
        e = discord.Embed(
            title="Bulk Manage — Stage changes",
            colour=discord.Colour.blurple(),
            description="Pick a setting and give it a value. Stage as many as you like, then Review & Apply.")
        e.add_field(name=f"Staged ({len(self.session.staged)})",
                    value=self._resolved_field(), inline=False)
        if self.session.scope != "personal":
            e.add_field(name="Personal only", value=f"{self._personal_only()}."[:1024],
                        inline=False)
        return e

    def _embed_anchor(self) -> discord.Embed:
        return discord.Embed(
            title="Bulk Manage — Copy from a profile",
            colour=discord.Colour.blurple(),
            description=("Pick the profile to copy from. You choose which settings next.\n"
                         "-# Only what it has changed is copied; its defaults are left alone."))

    def _embed_inherit(self) -> discord.Embed:
        e = discord.Embed(title=f"Bulk Manage — Inherit from `{self._anchor}`",
                          colour=discord.Colour.blurple())
        rows = self._inherit_rows()
        if not rows:
            e.description = (f"`{self._anchor}` is on defaults for everything here, so there "
                             f"is nothing to copy. Pick another profile.")
            return e

        e.description = "Tick the settings to copy onto the other selected profiles."

        picked = [PROFILE_ACTIONS_BY_VALUE[v] for v in self._inherit_picks
                  if v in PROFILE_ACTIONS_BY_VALUE]
        if picked:
            total = sum(self._anchor_present(a) for a in picked)
            body = "\n".join(f"• {a.bulk_label()}"
                             for a in sorted(picked, key=lambda a: a.bulk_label()))
            e.add_field(name=f"Selected ({len(picked)} group(s), {total} setting(s))",
                        value=body[:1024], inline=False)
            if any(a.bulk.destructive for a in picked):
                e.add_field(
                    name="⚠️ Overwrites text",
                    value="A ⚠️ row replaces the other profiles' own text. Review names them again.",
                    inline=False)
        return e

    def _embed_choice(self) -> discord.Embed:
        action = PROFILE_ACTIONS_BY_VALUE.get(self._choice["action"]) if self._choice else None
        return discord.Embed(
            title=f"Bulk Manage — {action.bulk_label() if action else 'Choose a value'}",
            colour=discord.Colour.blurple(),
            description=(action.bulk_description() if action else None) or "Pick a value.")

    def _embed_review(self) -> discord.Embed:
        warnings = self._warnings()
        names = sorted(self.selected_profiles)
        e = discord.Embed(
            title="Bulk Manage — Review",
            colour=discord.Colour.red() if warnings else discord.Colour.green(),
            description=(f"Apply **{len(self.session.staged)} change(s)** to "
                         f"**{len(names)} profile(s)**?"))
        e.add_field(name=f"Profiles ({len(names)})", value=_cap_names(names) or "*none*",
                    inline=False)
        e.add_field(name="Changes", value=self._resolved_field(), inline=False)
        if warnings:
            e.add_field(name="⚠️ Overwrites authored content, and cannot be undone",
                        value="\n\n".join(warnings)[:1024], inline=False)
        return e

    def _build_view(self):
        self.clear_items()
        getattr(self, f"_build_{self.step}_step")()

    def _build_scope_step(self):
        for scope in ("personal", "borrowed", "both"):
            if scope == "both":
                # Offering "Both" with one source empty is offering the same set twice.
                if not (self._n_personal and self._n_borrowed):
                    continue
                count = self._n_personal + self._n_borrowed
            else:
                count = self._n_personal if scope == "personal" else self._n_borrowed
            btn = ui.Button(
                label=f"{_SCOPE_LABELS[scope]} ({count})", row=0, disabled=(count == 0),
                style=(discord.ButtonStyle.primary if self.session.scope == scope
                       else discord.ButtonStyle.secondary))
            btn.callback = self._pick_scope(scope)
            self.add_item(btn)
        self._add_cancel(1)

    def _build_targets_step(self):
        self._build_profile_select_ui(row=0)  # occupies rows 0 and 1
        add_button(self, "◀ Scope", self._nav("scope", clear_changes=True),
                   style=discord.ButtonStyle.secondary, row=2)
        add_button(self, "Copy From Profile ▶", self._nav("anchor"),
                   style=discord.ButtonStyle.secondary, row=2,
                   disabled=len(self.selected_profiles) < 2)
        add_button(self, "Choose Actions ▶", self._nav("actions"),
                   style=discord.ButtonStyle.primary, row=2, disabled=not self.selected_profiles)
        self._add_cancel(2)

    def _build_anchor_step(self):
        names = sorted(self.selected_profiles)
        per_page = 25
        pages = max(1, (len(names) - 1) // per_page + 1)
        self._anchor_page = max(0, min(self._anchor_page, pages - 1))
        start = self._anchor_page * per_page

        options = [discord.SelectOption(label=n[:100], value=n, default=(n == self._anchor))
                   for n in names[start:start + per_page]]
        add_select(self, options, self._anchor_callback,
                   placeholder="Choose the profile to copy from…", row=0)

        async def turn(i: discord.Interaction, delta: int):
            self._anchor_page += delta
            await self.refresh(i)

        build_pagination_controls(self, self._anchor_page, pages, 1, turn)

        add_button(self, "◀ Profiles", self._nav("targets"), style=discord.ButtonStyle.secondary,
                   row=2)
        self._add_cancel(2)

    def _add_tab_row(self, tabs, row: int = 1) -> int:
        """The wizard's own tab strip: Inherit and Actions both draw it. Returns the first
        row below it.

        Five buttons fit a row and there are more tabs than that. Pinned to one row, the
        sixth raises "item would not fit" and the wizard cannot open, so they wrap as
        ProfileManageView's do -- filling each row before starting the next, so the two
        strips are the same shape.
        """
        if not tabs:
            return row
        per_row = _TAB_BUTTONS_PER_ROW
        for position, tab in enumerate(tabs):
            add_button(self, tab.title(), self._pick_tab(tab), row=row + position // per_row,
                       disabled=(tab == self.current_tab),
                       style=(discord.ButtonStyle.primary if tab == self.current_tab
                              else discord.ButtonStyle.secondary))
        return row + (len(tabs) + per_row - 1) // per_row

    def _build_inherit_step(self):
        tabs = self._inherit_tabs()
        if self.current_tab not in tabs and tabs:
            self.current_tab = tabs[0]

        rows = self._inherit_rows(self.current_tab)
        if rows:
            options = []
            for action in rows:
                found = self._anchor_present(action)
                label = action.bulk_label()
                if action.bulk.destructive:
                    label = f"⚠️ {label}"
                options.append(discord.SelectOption(
                    label=label[:100], value=action.value,
                    description=f"{found} setting{'' if found == 1 else 's'} to copy",
                    default=(action.value in self._inherit_picks)))
            add_select(self, options, self._inherit_callback,
                       placeholder=f"Choose {self.current_tab.title()} settings to inherit…",
                       min_values=0, max_values=len(options), row=0)

        nav_row = self._add_tab_row(tabs)

        add_button(self, "◀ Anchor", self._nav("anchor"), style=discord.ButtonStyle.secondary,
                   row=nav_row)
        add_button(self, f"Copy Selected ({len(self._inherit_picks)}) ▶", self._copy_callback,
                   style=discord.ButtonStyle.primary, row=nav_row, disabled=not self._inherit_picks)
        self._add_cancel(nav_row)

    def _build_actions_step(self):
        tabs = self._tabs()
        if self.current_tab not in tabs and tabs:
            self.current_tab = tabs[0]

        options = []
        for action in self._actions_for_tab(self.current_tab):
            label, desc = action.bulk_label(), action.bulk_description()
            if action.value in self.session.staged:
                label = f"✓ {label}"
            elif action.bulk.destructive:
                label = f"⚠️ {label}"
            elif action.bulk.terminal:
                label = f"🗑️ {label}"
            options.append(discord.SelectOption(
                label=label[:100], value=action.value,
                description=(desc[:100] if desc else None)))
        if options:
            add_select(self, options, self._action_callback,
                       placeholder=f"Choose a {self.current_tab.title()} action…", row=0)

        nav_row = self._add_tab_row(tabs)

        add_button(self, "◀ Profiles", self._nav("targets"), style=discord.ButtonStyle.secondary,
                   row=nav_row)
        if self.session.has_changes:
            add_button(self, "Clear Staged", self._nav("actions", clear_changes=True),
                       style=discord.ButtonStyle.secondary, row=nav_row)
        add_button(self, f"Review & Apply ({len(self.session.staged)})", self._nav("review"),
                   style=discord.ButtonStyle.success, row=nav_row, disabled=not self.session.has_changes)
        self._add_cancel(nav_row)

    def _build_choice_step(self):
        for option in self._choice["options"]:
            option.default = (option.value == self._choice["chosen"])
        # 25 options to a select, as on a single profile's own screen.
        chunks = _select_chunks(self._choice["options"])
        for part, chunk in enumerate(chunks):
            placeholder = self._choice["placeholder"]
            if len(chunks) > 1:
                placeholder = f"{placeholder} ({part + 1}/{len(chunks)})"
            add_select(self, chunk, self._choice_callback, placeholder=placeholder, row=part)
        add_button(self, "◀ Back", self._nav("actions"), style=discord.ButtonStyle.secondary,
                   row=len(chunks))
        self._add_cancel(len(chunks))

    def _build_review_step(self):
        destructive = bool(self._warnings())
        add_button(self, "Overwrite & Apply" if destructive else "Apply", self._apply_callback,
                   style=discord.ButtonStyle.danger if destructive else discord.ButtonStyle.success,
                   row=0, disabled=not (self.session.has_changes and self.selected_profiles))
        add_button(self, "◀ Back", self._nav("actions"), style=discord.ButtonStyle.secondary,
                   row=0)
        self._add_cancel(0)

    def _add_cancel(self, row: int):
        async def callback(interaction: discord.Interaction):
            self.stop()
            await interaction.response.edit_message(view=panel(dismissible(discord.Embed(
                description="Cancelled. Nothing was changed.", colour=discord.Colour.greyple()))))
        add_button(self, "Cancel", callback, style=discord.ButtonStyle.secondary, row=row)

    # --- Navigation --------------------------------------------------------

    async def _edit(self, interaction: discord.Interaction):
        """The hook BaseBulkProfileView's own callbacks re-render through."""
        await interaction.response.edit_message(view=self.framed(self.embed()))

    async def refresh(self, interaction: discord.Interaction):
        self._build_view()
        await interaction.response.edit_message(view=self.framed(self.embed()))

    _EXPIRED_NOTICE = ("This bulk panel has expired, so that change could not be added to "
                       "it. Nothing was written — run `/profile bulk manage` again.")

    def staging_footer(self) -> str:
        """What a sub-view of this wizard is staging for. See `_BulkSubView`."""
        return (f"{len(self.selected_profiles)} profile(s) selected · "
                f"nothing is written until Apply")

    async def start(self, interaction: discord.Interaction):
        await interaction.response.send_message(view=self.framed(self.embed()), ephemeral=True)

    def _pick_scope(self, scope: str):
        async def callback(interaction: discord.Interaction):
            self.session.scope = scope
            # A new scope is a new set of reachable profiles and a new set of applicable
            # actions, so neither the selection nor the changeset survives it.
            self.selected_profiles.clear()
            self.session.clear_changes()
            self._load_profile_lists()
            self.step = "targets"
            await self.refresh(interaction)
        return callback

    def _pick_tab(self, tab: str):
        async def callback(interaction: discord.Interaction):
            self.current_tab = tab
            await self.refresh(interaction)
        return callback

    def _nav(self, step: str, *, clear_changes: bool = False):
        async def callback(interaction: discord.Interaction):
            if clear_changes:
                self.session.clear_changes()
            if step == "review":
                self.session.targets = set(self.selected_profiles)
            if step == "anchor":
                self._anchor_page = 0
            self._choice = None
            self.step = step
            await self.refresh(interaction)
        return callback

    async def _action_callback(self, interaction: discord.Interaction):
        action = PROFILE_ACTIONS_BY_VALUE.get(interaction.data['values'][0])
        if action is None or not self._offered(action):
            await self.refresh(interaction)
            return
        if action.bulk.terminal and self.session.has_changes:
            await interaction.response.send_message(
                embed=text_embed(f"**{action.bulk_label()}** removes data rather than changing a setting, so it "
                f"runs on its own. Apply or clear your {len(self.session.staged)} staged "
                f"change(s) first."), ephemeral=True)
            return
        self.current_action = action
        await action.bulk.run(self, interaction)
        await redraw_select(interaction, self.original_interaction, self)

    async def _anchor_callback(self, interaction: discord.Interaction):
        self._load_anchor(interaction.data['values'][0])
        self.step = "inherit"
        await self.refresh(interaction)

    async def _inherit_callback(self, interaction: discord.Interaction):
        # Picks are kept across tabs, so a dropdown only ever owns its own tab's rows.
        self._inherit_picks -= {a.value for a in self._inherit_rows(self.current_tab)}
        self._inherit_picks.update(interaction.data.get('values', []))
        await self.refresh(interaction)

    async def _copy_callback(self, interaction: discord.Interaction):
        for value in sorted(self._inherit_picks):
            action = PROFILE_ACTIONS_BY_VALUE.get(value)
            if action is None or action.bulk is None or not action.bulk.copyable:
                continue
            config = {k: self._anchor_config[k] for k in action.bulk.keys
                      if k in self._anchor_config}
            prompts = {k: self._anchor_prompts[k] for k in action.bulk.prompt_keys
                       if k in self._anchor_prompts}
            if config or prompts:
                # Staged exactly as if the row had been filled in by hand, so the review
                # screen, the warnings and the apply pass need to know nothing about
                # where the values came from.
                self._stage_change(value, config=config, prompts=prompts)
        self._inherit_picks.clear()
        self.step = "actions"
        await self.refresh(interaction)

    async def _choice_callback(self, interaction: discord.Interaction):
        value = interaction.data['values'][0]
        self._choice["chosen"] = value
        # on_pick stages the value, which also returns the wizard to the action list.
        self._choice["on_pick"](self, value)
        await self.refresh(interaction)

    async def _apply_callback(self, interaction: discord.Interaction):
        await interaction.response.defer()
        self.session.targets = set(self.selected_profiles)
        counts = await _apply_bulk_session(self.cog, self.user_id, self.session)
        self.stop()

        changed = counts["changed"]
        e = discord.Embed(
            title="Bulk Manage — Applied" if changed else "Bulk Manage — Nothing Changed",
            colour=discord.Colour.green() if changed else discord.Colour.greyple(),
            description=(f"Updated **{changed}** of {len(self.session.targets)} selected "
                         f"profile(s) with {len(self.session.staged)} change(s)."))
        notes = []
        if counts["skipped_prompts"]:
            notes.append(f"• {counts['skipped_prompts']} borrowed profile(s) kept their persona, "
                         f"instructions and prompts — those belong to the profile's owner.")
        if notes:
            e.add_field(name="Skipped", value="\n".join(notes)[:1024], inline=False)

        await interaction.edit_original_response(view=panel(dismissible(e)))

    async def on_timeout(self):
        try:
            await self.original_interaction.edit_original_response(view=panel(dismissible(discord.Embed(
                description=("This bulk session timed out and nothing was written. Run "
                             "`/profile bulk manage` again to start over."),
                colour=discord.Colour.greyple()))))
        except Exception:
            pass

    # --- Bespoke rows ------------------------------------------------------

    async def _bulk_edit_persona(self, interaction: discord.Interaction):
        async def modal_callback(i: discord.Interaction, persona_data: Dict[str, List[str]]):
            # An entirely blank form stages "clear every persona section", which is a
            # legitimate thing to want and an unlikely thing to mean. Refuse it here
            # rather than carry it to a confirmation the user reads as an overwrite.
            if not any(any(line.strip() for line in lines) for lines in persona_data.values()):
                await self._modal_reply(
                    i, "Every persona section was left blank, so nothing was staged.")
                return
            await self._stage_from_modal(i, "edit_persona", {}, {"persona": persona_data})

        await interaction.response.send_modal(EditUserProfilePersonaModal(
            self.cog, "BULK_APPLY", {}, self.user_id, callback=modal_callback))

    async def _bulk_edit_instructions(self, interaction: discord.Interaction):
        async def modal_callback(i: discord.Interaction, instr_list: List[str], ticks: Dict[str, bool]):
            # Four blank parts with boxes ticked means "turn these on", which is a likely
            # thing to want across forty profiles; clearing every part is not.
            if not any(part.strip() for part in instr_list):
                if any(ticks.values()):
                    await self._stage_from_modal(i, "edit_instructions", {},
                                                 {k: True for k, on in ticks.items() if on})
                    return
                await self._modal_reply(
                    i, "Every instruction part was left blank, so nothing was staged.")
                return
            await self._stage_from_modal(i, "edit_instructions", {},
                                         {"ai_instructions": instr_list, **ticks})

        await interaction.response.send_modal(EditUserProfileAIInstructionsModal(
            self.cog, "BULK_APPLY", "", self.user_id, callback=modal_callback))


class ContentSafetyView(PanelView):
    """The Content Safety dashboard for one profile.

    Replaces the profile dashboard rather than opening beside it, because it is not
    a settings page -- it is the explanation of why the profile can or cannot do
    things, and it needs the room to say so. The actions it absorbed (submit, clear
    verdict) previously sat as unexplained rows in the Home dropdown, where a user who
    hit "this profile cannot be published" had no way to find out which applied.

    Every gate the bot enforces is rendered here from the same
    CONTENT_RATING_CAPABILITIES table the gates read, so the page cannot describe a
    rule the code does not implement.
    """
    strip_on_timeout = True

    def __init__(self, cog: 'MimicCog', original_interaction: discord.Interaction,
                 profile_name: str, is_borrowed: bool, target_user_id: Optional[int] = None,
                 is_mod_view: bool = False):
        super().__init__(timeout=600)
        self.cog = cog
        self.original_interaction = original_interaction
        self.profile_name = profile_name
        self.is_borrowed = is_borrowed
        self.is_mod_view = is_mod_view
        self.user_id = target_user_id or original_interaction.user.id
        self.mod_return_user_id = target_user_id
        self.is_bot_owner = original_interaction.user.id == int(defaultConfig.DISCORD_OWNER_ID)
        self.stale = False
        self.distributed = False
        self._build_view()

    # --- data -----------------------------------------------------------------

    async def refresh_state(self):
        """Reads the two facts that need I/O, off the interaction path.

        Staleness needs the persona decrypted and hashed, and distribution scans
        every user's borrow index. Both are far too heavy for a render, so they are
        resolved once when the view opens and reused until it is rebuilt.
        """
        try:
            self.stale = await self.cog.content_rating.rating_is_stale(self.user_id, self.profile_name)
            self.distributed = await asyncio.to_thread(
                self.cog.library.is_profile_distributed, self.user_id, self.profile_name)
        except Exception as e:
            print(f"Content Safety state read failed for {self.user_id}/{self.profile_name}: {e}")

    def _rating(self):
        pm = self.cog.profile_manager
        eff_owner, eff_name = pm._resolve_effective_profile(self.user_id, self.profile_name)
        config = pm._get_profile_config(eff_owner, eff_name, False) or {}
        return self.cog.content_rating._verdict_of(config), (config.get("content_rating") or {})

    # --- layout ---------------------------------------------------------------

    def _build_view(self):
        self.clear_items()
        verdict, rating = self._rating()

        add_button(self, "← Back to Profile", self.back_cb, style=discord.ButtonStyle.secondary,
                   row=2)

        # A borrowed profile is rated by whoever owns it. Showing the rating is
        # useful -- it explains the borrower's own gates -- but nothing here is
        # theirs to change.
        if self.is_borrowed:
            return

        # A Pending profile whose retry-after has elapsed is a failed submission, not
        # one in flight, and offering only "check again" would strand it.
        stalled = (verdict == CONTENT_RATING_PENDING
                   and rating.get("retry_after")
                   and time.time() >= rating["retry_after"])

        held = self.cog.content_rating.is_held(self.user_id, self.profile_name)
        if verdict == CONTENT_RATING_UNRATED or stalled or (
                verdict == CONTENT_RATING_GENERAL and self.stale):
            add_button(self, "Try Again" if stalled else "Submit for Rating", self.submit_cb,
                       style=discord.ButtonStyle.success, row=0)
        if verdict in (CONTENT_RATING_REFUSED, CONTENT_RATING_ADULT):
            add_button(self, "Submit for Rating" if held else "Submit for Re-rating", self.submit_cb,
                       style=discord.ButtonStyle.success, row=0)
            # Only one that settled itself: the rest are waiting on the operator, were
            # decided by them, or are never put to them (`appeal_refusal`).
            if (not self.is_mod_view and not rating.get("review") and not rating.get("upheld_by")
                    and rating.get("reason") not in UNREVIEWED_REFUSALS):
                add_button(self, "Request Review", self.appeal_cb,
                           style=discord.ButtonStyle.secondary, row=0)

        if verdict == CONTENT_RATING_PENDING and not stalled:
            add_button(self, "Check for a Verdict", self.recheck_cb,
                       style=discord.ButtonStyle.primary, row=0)

        if self.is_mod_view and self.is_bot_owner:
            if verdict in (CONTENT_RATING_ADULT, CONTENT_RATING_REFUSED) and not held:
                add_button(self, "Clear Refusal" if verdict == CONTENT_RATING_REFUSED
                           else "Clear Not Allowed", self.clear_cb,
                           style=discord.ButtonStyle.danger, row=1)
            if verdict == CONTENT_RATING_REFUSED and rating.get("review"):
                add_button(self, "Uphold Refusal", self.uphold_cb,
                           style=discord.ButtonStyle.success, row=1)

            add_button(self, "Force Re-classify", self.force_cb,
                       style=discord.ButtonStyle.secondary, row=1)

            # The model gave no verdict, so the operator gives one.
            if rating.get("flagged"):
                for choice, label in ((CONTENT_RATING_GENERAL, "Rate Allowed"),
                                      (CONTENT_RATING_ADULT, "Rate Not Allowed"),
                                      (CONTENT_RATING_REFUSED, "Refuse")):
                    add_button(self, label, self._review_cb(choice), row=1,
                               style=discord.ButtonStyle.danger if choice == CONTENT_RATING_REFUSED
                               else discord.ButtonStyle.success)

    def get_embed(self) -> discord.Embed:
        verdict, rating = self._rating()
        held = self.cog.content_rating.is_held(self.user_id, self.profile_name)

        colour = discord.Color.gold() if held else {
            CONTENT_RATING_UNRATED: discord.Color.light_grey(),
            CONTENT_RATING_PENDING: discord.Color.gold(),
            CONTENT_RATING_GENERAL: discord.Color.green(),
            CONTENT_RATING_ADULT: discord.Color.red(),
            CONTENT_RATING_REFUSED: discord.Color.dark_red(),
        }[verdict]

        emoji = "⏳" if held else CONTENT_RATING_EMOJI[verdict]
        label = "Held for rating" if held else CONTENT_RATING_LABELS[verdict]
        blurb = ("This profile runs nowhere until its content rating is in, which runs on your "
                 "own API key. It came in marked 18+ -- a card tagged NSFW, or a generated "
                 "profile -- or was rated Not Allowed before, or was declared 18+ before MimicAI "
                 "stopped hosting adult content." if held else CONTENT_RATING_BLURBS[verdict])

        embed = discord.Embed(
            title=f"{emoji} Content Safety — {self.profile_name}",
            description=f"**Rating: {label}**\n{blurb}",
            color=colour)

        # Why, when the verdict came from the classifier. A category code, never the
        # model's own words about somebody's persona.
        if verdict == CONTENT_RATING_REFUSED:
            review = rating.get("review")
            if review == "appealed":
                where = "You asked for a review, and the bot operator will look at it."
            elif review:
                where = ("A second check did not confirm this, so the bot operator will review "
                         "it. It counts as no strike unless the review upholds it.")
            elif rating.get("upheld_by"):
                where = "The bot operator reviewed it and upheld the refusal."
            elif rating.get("reason") in UNREVIEWED_REFUSALS:
                where = ("No person reviews this kind of refusal." if rating.get("confirmed_by") else
                         "A second check did not confirm this, so it counts as no strike. No person "
                         "reviews this kind of refusal.")
            else:
                where = ("Only the bot operator can clear this. If you think it is a mistake, "
                         "choose Request Review, once.")
            embed.add_field(
                name="Reason", value=(
                    f"{CONTENT_RATING_REASON_LABELS.get(rating.get('reason'), 'Refused on review')}"
                    f".\n{where}\nTo have it rated again, edit the persona and choose Submit for "
                    "Re-rating; it stays Refused until then."), inline=False)
        if held:
            if (int(self.user_id), self.profile_name) in self.cog.pending_classifications:
                value = "The rating is running now."
            elif rating.get("provider_blocked"):
                value = self.cog.content_rating.rating_failure_hint(rating)
            elif rating.get("flagged"):
                value = "The rating model gave no verdict, so the bot operator will review it."
            elif rating.get("retry_after") and time.time() < rating["retry_after"]:
                value = (f"The last check failed and it will retry "
                         f"<t:{int(rating['retry_after'])}:R>. "
                         f"{self.cog.content_rating.rating_failure_hint(rating)}")
            else:
                value = "It is rated when it is next seated, or when you choose Submit for Rating."
            embed.add_field(name="Waiting on its rating", value=value, inline=False)
        elif verdict == CONTENT_RATING_ADULT:
            reason = CONTENT_RATING_REASON_LABELS.get(
                rating.get("reason"), CONTENT_RATING_REASON_FALLBACK)
            embed.add_field(
                name="Reason", value=f"{reason}.\nTo have it rated again, edit the persona "
                                     "and submit it. It stays Not Allowed until the new "
                                     "verdict lands.", inline=False)

        # Why a Pending profile is still pending.
        if verdict == CONTENT_RATING_PENDING and not held:
            retry_after = rating.get("retry_after")
            in_flight = (int(self.user_id), self.profile_name) in self.cog.pending_classifications
            if in_flight:
                # Pending meant two different things on this page -- "a job is
                # working on it" and "a job failed and it is waiting to retry" --
                # and the embed rendered them identically, so a user watching a
                # live classification could not tell it from a stalled one.
                embed.add_field(
                    name="Analysing",
                    value="The classifier is running now. This page will update "
                          "itself when the verdict lands.",
                    inline=False)
            elif rating.get("provider_blocked"):
                embed.add_field(name="Held", value=self.cog.content_rating.rating_failure_hint(rating), inline=False)
            elif rating.get("flagged"):
                embed.add_field(
                    name="Under review",
                    value=("The rating model gave no verdict, so the bot operator will review "
                           "this profile. Until then it stays Pending; editing it and "
                           "submitting again also asks for a new verdict."),
                    inline=False)
            elif retry_after and time.time() < retry_after:
                embed.add_field(
                    name="Held up",
                    value=(f"The last attempt failed and it will retry "
                           f"<t:{int(retry_after)}:R>.\n{self.cog.content_rating.rating_failure_hint(rating)}"),
                    inline=False)

        # The capability list, rendered from the table the gates actually read.
        rows = []
        for cap, cap_label in CONTENT_CAPABILITY_LABELS.items():
            allowed, reason = self.cog.content_rating.content_capability(self.user_id, self.profile_name, cap)
            mark = "✅" if allowed else "❌"
            rows.append(f"{mark} **{cap_label}**" + ("" if allowed else f"\n　　*{reason}*"))

        access = CHANNEL_ACCESS_LABELS[self.cog.content_rating._effective_safety_level({"content_rating": rating})]
        rows.insert(0, f"💬 **Runs in:** {access}")
        embed.add_field(name="What this profile can do", value="\n".join(rows), inline=False)

        if self.stale:
            if verdict == CONTENT_RATING_ADULT:
                note = ("This profile has been edited since it was rated, so it will be "
                        "re-checked automatically. It stays Not Allowed until then.")
            elif self.distributed:
                note = ("This profile has been edited since it was rated, and it is listed in "
                        "the Public Library or borrowed, so it will be re-checked automatically.")
            else:
                note = ("This profile has been edited since it was rated, so the rating no "
                        "longer describes it. Submit it again when you want to share it.")
            embed.add_field(name="⚠️ Edited since rating", value=note, inline=False)

        if self.is_borrowed:
            embed.add_field(
                name="Borrowed profile",
                value="This profile is rated by its owner. You cannot change its rating.",
                inline=False)

        embed.add_field(
            name="What gets checked",
            value=("The profile name, display name, avatar image, persona and AI "
                   "instructions.\nNever your long-term memories, training examples, or "
                   "any conversation."
                   + ("" if self.is_borrowed else
                      "\nIt is checked on your own API key; on OpenRouter the rating models "
                      "are paid ones, so it needs credit.")),
            inline=False)

        if self.is_mod_view and self.is_bot_owner:
            detail = (f"verdict: `{verdict}`\n"
                      f"source: `{rating.get('source') or '—'}`\n"
                      f"model: `{rating.get('model') or '—'}`\n"
                      f"hash: `{rating.get('hash') or '—'}`\n"
                      f"at: `{rating.get('at') or '—'}`\n"
                      f"flagged: `{rating.get('flagged') or '—'}`\n"
                      f"provider blocked: `{rating.get('provider_blocked') or '—'}`\n"
                      f"confirmed by: `{rating.get('confirmed_by') or '—'}`\n"
                      f"review: `{rating.get('review') or '—'}`\n"
                      f"distributed: `{self.distributed}`")
            embed.add_field(name="Operator detail", value=detail, inline=False)

        return embed

    async def _rerender(self, i: discord.Interaction):
        await self.refresh_state()
        self._build_view()
        await i.edit_original_response(view=self.framed(self.get_embed()))

    async def _repaint(self, i: discord.Interaction):
        """Redraws from state already in hand.

        refresh_state hashes the persona and scans every user's borrow index, which
        is far too much to spend on the interim "it is running now" frame -- nothing
        it reads can have changed since the click that got us here.
        """
        self._build_view()
        await i.edit_original_response(view=self.framed(self.get_embed()))

    async def _await_verdict(self, i: discord.Interaction):
        """Shows that the job started, waits for it, then shows the verdict.

        Replaces a fixed `asyncio.sleep(2.5)`. The sleep was shorter than a real
        classifier call, so the repaint after it usually rendered the same Pending
        the user was already looking at, and nothing updated the page afterwards --
        which is why reopening the dashboard was the only way to see a verdict.
        """
        await self._repaint(i)
        await self.cog.content_rating.await_classification(self.user_id, self.profile_name)
        await self._rerender(i)

    # --- actions --------------------------------------------------------------

    async def back_cb(self, i: discord.Interaction):
        # Stopped: left running, its timeout would strip the dashboard's controls.
        self.stop()
        view = ProfileManageView(self.cog, self.original_interaction, self.profile_name,
                                 self.is_borrowed, self.mod_return_user_id, self.is_mod_view)
        await i.response.defer()
        await view._refresh_dashboard(i)

    async def submit_cb(self, i: discord.Interaction):
        await i.response.defer()
        ok, msg = await self.cog.content_rating.submit_for_rating(
            self.user_id, self.profile_name)
        await i.followup.send(embed=text_embed(msg), ephemeral=True)
        if ok:
            await self._await_verdict(i)
        else:
            await self._rerender(i)

    async def recheck_cb(self, i: discord.Interaction):
        """Refreshes a Pending profile, re-queueing it if nothing is actually running.

        Pending means "a job is working on this", so if no job is in flight the state
        is a lie and refreshing forever will not fix it. Re-queueing here makes the
        button self-healing for any profile stranded by an interrupted submission --
        a restart mid-classification, or a scheduling call that never created a task.
        """
        await i.response.defer()
        verdict, _ = self._rating()
        key = (int(self.user_id), self.profile_name)
        if verdict == CONTENT_RATING_PENDING and key not in self.cog.pending_classifications:
            self.cog.content_rating.schedule_content_classification(self.user_id, self.profile_name)
        if key in self.cog.pending_classifications:
            # Wait whether this call queued the job or found one already running --
            # the button's whole purpose is to answer "is it done yet", and it used
            # to return the same Pending unless it had queued the job itself.
            await self._await_verdict(i)
        else:
            await self._rerender(i)

    async def clear_cb(self, i: discord.Interaction):
        await i.response.defer()
        pm = self.cog.profile_manager
        verdict, _ = self._rating()
        cleared = await asyncio.to_thread(
            self.cog.content_rating.clear_classifier_verdict, self.user_id, self.profile_name, i.user.id)
        if cleared and verdict == CONTENT_RATING_REFUSED:
            # A refusal cleared as a false positive was never a strike. A block it caused
            # stays until lifted under Blacklist, which the operator decides.
            self.cog.server_manager.remove_strikes(
                self.user_id, pm._get_pid_from_name(self.user_id, self.profile_name))
        await self._rerender(i)

    async def appeal_cb(self, i: discord.Interaction):
        await i.response.defer()
        appealed = await asyncio.to_thread(
            self.cog.content_rating.appeal_refusal, self.user_id, self.profile_name)
        await i.followup.send(embed=text_embed("Sent to the bot operator for review." if appealed
                              else "This refusal cannot be appealed again."), ephemeral=True)
        await self._rerender(i)

    async def uphold_cb(self, i: discord.Interaction):
        await i.response.defer()
        pm = self.cog.profile_manager
        if await asyncio.to_thread(self.cog.content_rating.uphold_refusal, self.user_id, self.profile_name, i.user.id):
            self.cog.server_manager.add_strike(
                self.user_id, pm._get_pid_from_name(self.user_id, self.profile_name), self.profile_name)
        await self._rerender(i)

    def _review_cb(self, verdict: str):
        async def callback(i: discord.Interaction):
            await i.response.defer()
            pm = self.cog.profile_manager
            stored = await asyncio.to_thread(
                self.cog.content_rating.moderator_verdict, self.user_id, self.profile_name, verdict, i.user.id)
            if stored and verdict == CONTENT_RATING_REFUSED:
                self.cog.server_manager.add_strike(
                    self.user_id, pm._get_pid_from_name(self.user_id, self.profile_name),
                    self.profile_name)
            await self._rerender(i)
        return callback

    async def force_cb(self, i: discord.Interaction):
        await i.response.defer()
        self.cog.content_rating.schedule_content_classification(self.user_id, self.profile_name)
        await i.followup.send(embed=text_embed("Re-classification queued."), ephemeral=True)
        await self._await_verdict(i)


class PostEditRatingView(PanelView):
    """The ephemeral choice shown after an edit makes a profile's rating out of date.

    There are two sensible responses: stop claiming a verdict that no longer describes
    the profile, or get a new one. Choosing for the user is wrong in both directions --
    silently dropping a shared profile to Unrated takes it out of the Library, and
    silently re-classifying spends an API call on an edit they may still be in the middle
    of. So the choice is theirs, at the one moment they have the context to make it.

    While it is open, `cog.rating_prompts_open` holds the profile, so resolve_stale_rating
    (a dashboard open, a session start) cannot decide first -- it used to, and a queued
    re-check then overwrote the owner's "Set to Unrated". Left alone, the prompt settles
    the rating the way resolve_stale_rating would, and says so on the message.
    """

    TIMEOUT_SECONDS = 180
    #: Still Editing's wait after each edit, so a run of edits is rated once. Short enough
    #: that a shared profile is not left long on a verdict about text it no longer has.
    HOLD_SECONDS = 600

    def __init__(self, cog: 'MimicCog', user_id: int, profile_name: str, verdict: str,
                 listed: bool, borrowers: int, holding: bool = False):
        super().__init__(timeout=self.HOLD_SECONDS if holding else self.TIMEOUT_SECONDS)
        self.cog = cog
        self.user_id = user_id
        self.profile_name = profile_name
        self.verdict = verdict
        self.listed = listed
        self.borrowers = borrowers
        self.key = (int(user_id), profile_name)
        #: Ignored, it is re-checked rather than unrated: shared, or rated Not Allowed --
        #: dropped to Unrated, that would run again (`resolve_stale_rating`).
        self.rechecks = bool(listed or borrowers) or verdict == CONTENT_RATING_ADULT
        #: Still Editing was pressed, here or on the prompt this one replaced.
        self.holding = holding
        add_button(self, "Re-check Rating", self.recheck, style=discord.ButtonStyle.success)
        if verdict != CONTENT_RATING_ADULT:
            add_button(self, "Set to Unrated", self.unrate)
        self._still_editing = None if holding else add_button(
            self, "Still Editing", self.still_editing, style=discord.ButtonStyle.primary)
        #: The prompt's own message, for rewriting it when nobody presses anything.
        self.message: Optional[discord.WebhookMessage] = None

    def _unrated_consequences(self, done: bool) -> str:
        text = ("It keeps working in your own servers, but cannot be shared, published or used "
                "in Global Chat until you submit it again.")
        if self.listed:
            text += (" It has been taken out of the Public Library." if done
                     else " It is also taken out of the Public Library.")
        if self.borrowers:
            text += " Anyone who already borrowed it keeps it, but cannot use it in Global Chat."
        return text

    def build_embed(self) -> discord.Embed:
        embed = discord.Embed(
            title=f"⚠️ Rating Out of Date: {self.profile_name}"[:256],
            description=(f"You edited **{self.profile_name}** after it was rated "
                         f"**{CONTENT_RATING_LABELS[self.verdict]}**, so that rating no longer "
                         f"describes it."),
            color=discord.Color.orange())

        # Said as it is. This read "Other people are using this profile" whenever the
        # profile was merely listed, borrowed by nobody.
        reach = []
        if self.listed:
            reach.append("It is listed in the Public Library.")
        if self.borrowers:
            reach.append(f"{self.borrowers} {'user has' if self.borrowers == 1 else 'users have'} "
                         f"borrowed it.")
        if reach:
            embed.add_field(name="Who Relies on This Rating", value=" ".join(reach), inline=False)

        hold = self.HOLD_SECONDS // 60
        embed.add_field(name="Your Options", value=(
            "**Re-check Rating**: get a new verdict for the profile as it is now. This makes "
            "one API call."
            + ("" if self.verdict == CONTENT_RATING_ADULT else
               f"\n**Set to Unrated**: {self._unrated_consequences(done=False)}")
            + ("" if self.holding else
               f"\n**Still Editing**: wait {hold} minutes after each edit instead, so your "
               f"changes are rated once you are done.")), inline=False)

        settle = ("it is re-checked automatically, and stays Not Allowed until then."
                  if self.verdict == CONTENT_RATING_ADULT else
                  "it is re-checked automatically, since it is listed or borrowed."
                  if self.rechecks else "it is set to Unrated.")
        embed.set_footer(text=(
            f"Still editing: {hold} minutes after your last edit, if you have not chosen, {settle}"
            if self.holding else
            f"If you do not choose within {self.TIMEOUT_SECONDS // 60} minutes, {settle}"))
        return embed

    def _outcome_embed(self, text: str) -> discord.Embed:
        return discord.Embed(title=f"Content Rating: {self.profile_name}"[:256], description=text,
                             color=discord.Color.blurple())

    def _release(self):
        if self.cog.rating_prompts_open.get(self.key) is self:
            self.cog.rating_prompts_open.pop(self.key, None)

    async def close(self, text: str):
        """Stops the prompt and rewrites its message, for when it is settled elsewhere."""
        self.stop()
        self._release()
        if self.message is not None:
            try:
                await self.message.edit(view=panel(dismissible(self._outcome_embed(text))))
            except Exception:
                pass  # expired or dismissed; there is nothing left to tell

    async def recheck(self, i: discord.Interaction):
        self.stop()
        await i.response.edit_message(view=panel(
            self._outcome_embed(f"Re-checking the rating for **{self.profile_name}**…")))
        try:
            self.cog.content_rating.schedule_content_classification(self.user_id, self.profile_name)
            finished = await self.cog.content_rating.await_classification(self.user_id, self.profile_name)
            if not finished:
                text = ("Still checking. The verdict will show on the **Content Safety** page "
                        "when it lands.")
            elif await self.cog.content_rating.rating_is_stale(self.user_id, self.profile_name):
                # A failed job leaves a real verdict where it was, so the old rating is
                # still standing. This used to announce it as the new one.
                text = ("The re-check did not reach a verdict, usually because no API key was "
                        "available or its OpenRouter account is out of credit (check "
                        "`/settings`). The rating is still out of date. Try again from "
                        "**Content Safety**.")
            else:
                verdict, _rating = await asyncio.to_thread(
                    self.cog.content_rating._content_rating_state, self.user_id, self.profile_name)
                # Finished and Pending is a failed re-check of an Allowed profile, which no
                # longer keeps the verdict it had (`_record_classification_failure`).
                text = (("The re-check did not reach a verdict, usually because no API key was "
                         "available or its OpenRouter account is out of credit (check `/settings`). "
                         "Until it is rated again it cannot be shared, published or used in Global "
                         "Chat. Try again from **Content Safety**.")
                        if verdict == CONTENT_RATING_PENDING else
                        f"**{self.profile_name}** is now rated **{CONTENT_RATING_LABELS[verdict]}**.")
                if self.listed and not CONTENT_RATING_CAPABILITIES[verdict]["publish"]:
                    text += " It has been taken out of the Public Library."
        finally:
            self._release()
        await i.edit_original_response(view=panel(dismissible(self._outcome_embed(text))))

    async def unrate(self, i: discord.Interaction):
        if self.key in self.cog.pending_classifications:
            # Its verdict would land on top of Unrated and undo this.
            await i.response.send_message(
                embed=text_embed("A re-check of this profile is already running. Wait for it to finish."),
                ephemeral=True)
            return
        self.stop()
        await i.response.defer()
        try:
            await asyncio.to_thread(
                self.cog.content_rating.drop_to_unrated, self.user_id, self.profile_name)
        finally:
            self._release()
        await i.edit_original_response(view=panel(dismissible(self._outcome_embed(
            f"**{self.profile_name}** is now **Unrated**. " + self._unrated_consequences(done=True)))))

    async def still_editing(self, i: discord.Interaction):
        # The hold passes to each later edit's prompt (`maybe_prompt_rating_after_edit`):
        # a fresh message every time, since this one can be edited only within Discord's
        # fifteen minutes of the edit that sent it.
        self.holding = True
        self.timeout = self.HOLD_SECONDS
        self.remove_item(self._still_editing)
        await i.response.edit_message(view=self.framed(self.build_embed()))

    async def on_timeout(self):
        self._release()
        try:
            outcome = await self.cog.content_rating.resolve_stale_rating(
                self.user_id, self.profile_name)
        except Exception as e:
            print(f"Post-edit rating timeout failed for {self.user_id}/{self.profile_name}: {e}")
            outcome = None
        if outcome == "reclassify":
            text = "No choice was made, so the rating is being re-checked automatically."
        elif outcome == "unrated":
            text = f"No choice was made, so **{self.profile_name}** is now **Unrated**."
        else:
            text = "No choice was made, and the rating no longer needed settling."
        await self.close(text)


async def maybe_prompt_rating_after_edit(cog, interaction: discord.Interaction,
                                         user_id: int, profile_name: str):
    """Offers the post-edit choice, if there is one to make.

    Silent for the overwhelming majority of edits: an Unrated profile has no rating
    to invalidate, a Refused one waits for its owner to resubmit, and one held for its
    rating has no verdict to go stale -- it is checked when seated.
    Costs a persona hash, so it is only ever called from an interactive edit path.
    """
    key = (int(user_id), profile_name)
    view = None
    try:
        if not await cog.content_rating.rating_is_stale(user_id, profile_name):
            return
        verdict, _rating = await asyncio.to_thread(cog.content_rating._content_rating_state, user_id, profile_name)
        listed, borrowers = await asyncio.to_thread(cog.library.distribution_of, user_id, profile_name)
        # One prompt per profile: a second edit inside the window replaces the first,
        # whose buttons would otherwise act on a hold it no longer owns -- and keeps its
        # Still Editing, restarting the wait from this edit.
        previous = cog.rating_prompts_open.get(key)
        view = PostEditRatingView(cog, user_id, profile_name, verdict, listed, borrowers,
                                  holding=getattr(previous, "holding", False))
        cog.rating_prompts_open[key] = view
        if previous is not None:
            await previous.close("Replaced by the prompt for your latest edit.")

        view.message = await interaction.followup.send(
            view=view.framed(view.build_embed()), ephemeral=True, wait=True)
    except Exception as e:
        # Never cost the user their edit. The rating stays stale and
        # resolve_stale_rating settles it the next time the profile is opened.
        if view is not None:
            view.stop()
            view._release()
        print(f"Post-edit rating prompt failed for {user_id}/{profile_name}: {e}")
