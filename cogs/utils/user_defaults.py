"""Per-user default settings, applied to profiles as they are created or borrowed.

A new profile is built from one hardcoded template and a borrow from a snapshot of
whoever wrote it, so a user who prefers a different model has always had to set it
again on every profile they own. Worse, the borrow snapshot carries the *author's*
model: borrowing an OpenRouter-configured profile with only a Google key produced a
profile that could not generate at all, and said so in a message about API keys the
user had just finished setting up.

These defaults are held per user, sparsely -- only what was actually chosen -- in the
plaintext `index.json` beside the profile lists, which `_get_user_index` already keeps
in memory. Sparse matters: "unset" and "set to the value the bot happens to ship
today" have to stay distinguishable, or bumping PRIMARY_MODEL_NAME would silently
strand every user who ever opened this screen at the old value.

WHAT MAY BE DEFAULTED IS NOT DECLARED HERE. It is derived from `PROFILE_ACTIONS` --
the same table that builds the dashboard, the bulk manager and the Help Mode menu map
-- because a fourth hand-written list of setting keys is a fourth thing to forget.
Two properties of that table do the work:

* A row's `keys` are the config keys it writes; its `prompt_keys` are the prompt keys.
  Only `keys` are eligible. Prompts are not a matter of taste here: a borrow stores
  `"prompts": {}` and generation reads the *source's* prompts through
  `_resolve_effective_profile`, so a prompt written onto a borrow is not an override
  that loses to the author -- it is a write nothing ever reads. A setting that can
  only fail silently must not be offered.

* A row's `scope` already states whether it may touch a borrow at all. `scope="all"`
  means both; `scope="personal"` means the row writes something a borrower does not
  own, so those keys default onto new profiles only. Nothing new had to be decided
  for the Director's Desk or the training parameters -- they were already declared.

A row that declares neither is not offered. A content rating is no more a default than
it is a thing to propagate in bulk, so no row writes one.
"""

import functools
from typing import Any, Dict, List, Optional, Tuple

from .constants import (AUTO_DEFAULT, AUTO_MODEL_PREFIX, AUTO_SLOT_PAIRS, AUTO_TIERS, MODEL_PROVIDERS,
                        NO_FALLBACK, PROVIDER_SUBSCRIPTION,
                        OPENROUTER_SHIPPED_MODELS, UTILITY_FALLBACK_KEYS,
                        GOOGLE_SESSION_MODELS, SESSION_SLOT_PAIRS)
from .helpers import is_real_model, subscription_curated

#: Config keys that must never be defaulted regardless of what the table says.
#:
#: The resolver reads all but the last of these. `original_*` and `pointer` are how
#: `_resolve_effective_profile` and `_borrow_source` find the profile a
#: borrow points at -- overwrite one and the borrow generates with no persona, or
#: orphans. `neuro_state` is the one that is not identity: it is the *live* hormone vector,
#: rewritten as a character reacts, so defaulting it would reset a mood mid-session.
#: `neuro_rest` is denied with it: the neuro modal writes both, and defaulting it would
#: start storing levels this screen has never stored. Only those two are reachable from
#: the table today (the neuro row declares them); the rest are here so that adding one to
#: a `_Bulk` later cannot quietly expose it.
DEFAULT_DENY = frozenset({
    "original_owner_id", "original_pid", "original_profile_name", "original_profile_id",
    "pointer", "borrowed_at", "created_at", "neuro_state", "neuro_rest",
})

#: Keys forced to new-profile-only even though their row is `scope="all"`.
#:
#: The table's scope answers "may a borrower write this?", and for all of these the
#: answer is yes -- they are local config and the borrower's dashboard can set them
#: one profile at a time. This list answers a narrower question: "should *my standing
#: preference* overwrite what the author chose, on a profile I did not write?" For
#: anything that is part of how a character reads or performs, no. A persona tuned at
#: 0.4 does not survive being reset to someone's global 1.1, and it fails as bad
#: writing rather than as an error anyone can trace back to this screen.
DEFAULT_NEW_ONLY = frozenset({
    # Sampling. Authored tuning, and the most damaging to override blind.
    "temperature", "top_p", "top_k",
    "frequency_penalty", "presence_penalty", "repetition_penalty", "min_p", "top_a",
    # Voice and presentation belong to the character, not to the person borrowing it.
    "speech_voice", "placeholder_emoji",
    # Written in the character's voice. A borrow starts on the shipped one, never its
    # author's (`_accept_share_request`), and is given another by hand.
    "error_response",
})

#: Switches that only make sense turned on together: {key: companion}.
#:
#: One entry, and it earns itself. A new profile is created with Auto-Recall off, and a
#: standing default of "LTM Auto-Creation on" would otherwise produce a profile that
#: writes a memory every ten messages and never reads one back -- an archive filling up
#: behind a character that cannot see it, with nothing on any screen saying so. The
#: single-profile toggle and the bulk row already pair the two (`_ltm_creation_payload`);
#: this is the third writer, and the one nobody is watching when it runs.
#:
#: Only "on" propagates. Turning creation off says nothing about whether the memories
#: already written are worth recalling.
DEFAULT_COMPANIONS = {"ltm_creation_enabled": "ltm_recall_enabled"}

# Built once from the action table. PROFILE_ACTIONS is fixed at import, so this cannot
# change for the life of the process, and it is consulted on every profile creation.
_CACHED_KEYS: Optional[Dict[str, str]] = None


def defaultable_keys() -> Dict[str, str]:
    """Maps each defaultable config key to the scope it applies in: "both" or "new".

    Never raises. A failure to read the action table must not take profile creation
    with it -- the caller then behaves exactly as it did before defaults existed.
    """
    global _CACHED_KEYS
    if _CACHED_KEYS is not None:
        return _CACHED_KEYS

    table: Dict[str, str] = {}
    try:
        # Imported here, not at module scope: gui_profiles imports from utils, so a
        # top-level import would close a cycle. Same reason menu_map defers its own.
        from ..gui.gui_profiles import PROFILE_ACTIONS

        for action in PROFILE_ACTIONS:
            bulk = action.bulk
            if bulk is None:
                continue
            row_scope = "both" if bulk.scope == "all" else "new"
            for key in bulk.keys:
                if key in DEFAULT_DENY:
                    continue
                # A key declared by two rows keeps the narrower scope.
                if table.get(key) == "new":
                    continue
                table[key] = "new" if key in DEFAULT_NEW_ONLY else row_scope
    except Exception as e:
        print(f"Failed to derive the user-default key table: {type(e).__name__}({e})")
        table = {}

    _CACHED_KEYS = table
    return table


def sanitise_defaults(defaults: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Drops anything that is not currently defaultable.

    Stored defaults outlive the table that produced them: a setting can be removed, or
    have its row's scope tightened, long after someone chose a value for it. Filtering
    on read rather than migrating on upgrade means a stale key is inert instead of
    being written onto new profiles by a rule that no longer exists, and it comes back
    if the key does.
    """
    if not defaults:
        return {}
    allowed = defaultable_keys()
    return {k: v for k, v in defaults.items() if k in allowed}


def apply_defaults(config: Dict[str, Any], defaults: Optional[Dict[str, Any]], *,
                   borrowed: bool) -> List[str]:
    """Writes the user's defaults into `config` in place. Returns the keys applied.

    `borrowed` selects the scope: a borrow takes only the keys whose row permits it,
    a new profile takes everything. The return value exists so the borrow path can
    tell the user what it changed -- a profile that arrives already differing from the
    one they were shown in the library needs to say so.
    """
    cleaned = sanitise_defaults(defaults)
    if not cleaned:
        return []

    allowed = defaultable_keys()
    applied = []
    for key, value in cleaned.items():
        if borrowed and allowed.get(key) != "both":
            continue
        config[key] = value
        applied.append(key)
        # A companion the user set for themselves wins; this only fills the gap the
        # template left. See DEFAULT_COMPANIONS.
        companion = DEFAULT_COMPANIONS.get(key)
        if companion and value and companion not in cleaned:
            config[companion] = True
            applied.append(companion)
    return sorted(set(applied))


#: Prefix -> the provider name `_get_api_key_for_user` and the key slots use.
_PROVIDER_PREFIXES = (("OPENROUTER/", "openrouter"), ("OLLAMA/", "ollama"),
                      ("GOOGLE/", "gemini"), (AUTO_MODEL_PREFIX, "openrouter"))


def model_provider(value: Optional[str]) -> str:
    """Which provider a stored model id routes to.

    Unprefixed ids are Google: that is how `_instantiate_model` reads them, and the
    legacy bare `gemini-2.5-flash-lite` values still on older profiles depend on it.
    """
    text = str(value or "").upper()
    for prefix, provider in _PROVIDER_PREFIXES:
        if text.startswith(prefix):
            return provider
    return "gemini"


_SHORT_PREFIXES = {"gemini": "GO", "openrouter": "OR", "ollama": "OL"}


def auto_wording(value: Optional[str]) -> str:
    """`Auto · Free` for `AUTO/free`, short to fit a dropdown label; the bare value for an
    unknown tier."""
    tier = str(value or "")[len(AUTO_MODEL_PREFIX):]
    wording = next((w for t, w, _d in AUTO_TIERS if t == tier), None)
    return f"Auto \u00b7 {wording}" if wording else str(value)


def short_model_name(value: Optional[str]) -> str:
    """`OR/nova-micro-v1` for `OPENROUTER/amazon/nova-micro-v1`: the profile dashboard's
    spelling. Display only -- the vendor segment is gone, so it cannot be routed back."""
    if not is_real_model(value):
        return "None"
    if str(value).startswith(AUTO_MODEL_PREFIX):
        return auto_wording(value)
    return f"{_SHORT_PREFIXES[model_provider(value)]}/{str(value).rsplit('/', 1)[-1]}"


def chain_lines(label: str, primary: str, fallbacks, shown=short_model_name) -> List[str]:
    """One `model_chain` as the profile dashboard's Models field spells it: the Primary in
    bold on the label line, each fallback on a subtext line of its own. The session tabs
    that carry a model pair show theirs the same way."""
    rest = [m for m in dict.fromkeys(fallbacks) if m != primary]
    return [f"**{label}** → **`{shown(primary)}`**", *(f"-# ↳ `{shown(m)}`" for m in rest)]


def platform_model_defaults() -> Dict[str, str]:
    """Every model slot mapped to the value a fresh profile ships with.

    Read off `ModelPickerMixin._CATEGORY_KEYS`, the table the pickers already build
    their dropdowns from, so a seventh category is covered the day it is added.
    """
    out: Dict[str, str] = {}
    try:
        from ..gui.gui_profiles import ModelPickerMixin
        for slots in ModelPickerMixin._CATEGORY_KEYS.values():
            for key, _label, default in slots:
                out[key] = default
    except Exception as e:
        print(f"Failed to read the platform model defaults: {type(e).__name__}({e})")
    return out


#: Every model category's primary slot -> its fallback slot, the response pair included.
MODEL_SLOT_PAIRS = {"primary_model": "fallback_model", **UTILITY_FALLBACK_KEYS}


def other_provider(provider: Optional[str]) -> str:
    return "gemini" if provider == "openrouter" else "openrouter"


def offered_providers(sells: bool) -> Tuple[str, ...]:
    """What Override Defaults offers, the recommended first, with the subscription where it is
    sold (`subscriptions.sells`). None is no longer offered. `/start` leaves out Google, which is
    Legacy, for anyone not already on it (`gui_start.start_providers`)."""
    return ("openrouter",) + ((PROVIDER_SUBSCRIPTION,) if sells else ()) + ("gemini",)


def _served(primary_key: str, provider: str) -> List[str]:
    """The category's shipped models `provider` serves, Primary first."""
    if provider == "openrouter":
        return list(OPENROUTER_SHIPPED_MODELS.get(primary_key, ()))
    if primary_key in GOOGLE_SESSION_MODELS:
        return list(GOOGLE_SESSION_MODELS[primary_key])
    shipped = platform_model_defaults()
    return [name for name in (shipped.get(primary_key), shipped.get(MODEL_SLOT_PAIRS[primary_key]))
            if is_real_model(name)]


@functools.lru_cache(maxsize=None)
def shipped_chain(primary_key: str, preferred: Optional[str]) -> Tuple[str, ...]:
    """Primary and Fallback, as a category ships them for this preference.

    The preferred provider's models, then the other's. A provider serving fewer than two
    -- OpenRouter ships one researcher -- gives the Fallback's place to the other. Image and
    speech ship nothing on either, so both are None. Cached: the table is fixed at import and
    this is read on every utility call.
    """
    preferred = preferred if preferred in MODEL_PROVIDERS else "gemini"
    chain: List[str] = []
    for name in _served(primary_key, preferred) + _served(primary_key, other_provider(preferred)):
        if name not in chain:
            chain.append(name)
    return tuple(chain[:2]) or (NO_FALLBACK, NO_FALLBACK)


def model_slot_defaults(preferred: Optional[str]) -> Dict[str, str]:
    """Both slots of every category as they ship for this preference.

    `platform_model_defaults()` for Google, which is what an unchosen preference means.
    """
    out: Dict[str, str] = {}
    for primary_key, fallback_key in MODEL_SLOT_PAIRS.items():
        chain = shipped_chain(primary_key, preferred)
        out[primary_key] = chain[0]
        if len(chain) > 1:
            out[fallback_key] = chain[1]
    if preferred == "openrouter":
        # Auto rather than the day's ids, which OpenRouter withdraws -- see AUTO_MODEL_PREFIX.
        out.update(dict.fromkeys((key for pair in AUTO_SLOT_PAIRS.items() for key in pair), AUTO_DEFAULT))
    return out


def model_chain(config: Optional[Dict[str, Any]], primary_key: str,
                preferred: Optional[str]) -> Tuple[str, Tuple[str, ...]]:
    """(primary, fallbacks) for one category of one profile, as `run_with_fallback` takes them.

    The profile's own Primary and Fallback, or the shipped ones where it set none. An
    explicit NO_FALLBACK stops at the Primary: it has always meant "do not retry on anything".

    `primary_key` may also be a session's own chain (SESSION_SLOT_PAIRS), read the same way.
    """
    config = config or {}
    shipped = shipped_chain(primary_key, preferred)
    primary = config.get(primary_key) or shipped[0]
    stored = config.get({**MODEL_SLOT_PAIRS, **SESSION_SLOT_PAIRS}[primary_key])
    if stored and not is_real_model(stored):
        return primary, ()
    fallback = stored or (shipped[1] if len(shipped) > 1 else None)
    return primary, (fallback,) if is_real_model(fallback) else ()


def subscription_chain(cog, config: Optional[Dict[str, Any]],
                       primary_key: str) -> Optional[Tuple[str, Tuple[str, ...]]]:
    """`model_chain` where a MimicAI subscription pays, or None for a category it doesn't run --
    the caller's own chain then meets `_instantiate_model`'s backstop, which says so.

    Each slot runs the profile's subscription pick (`subscription_models`), else its own model,
    while that is curated (`subscription_curated`), else the category's default. So a profile set
    up for Gemini still runs, and a pick taken off the list falls back by itself. A Fallback
    picked as NO_FALLBACK there is none. A session's chains are read the same way, off their
    own keys.
    """
    curated = subscription_curated(cog, primary_key)
    if not curated:
        return None
    config = config or {}
    picks = config.get("subscription_models") or {}

    def pick(key: str) -> Optional[str]:
        return next((v for v in (picks.get(key), config.get(key)) if v in curated), None)

    primary = pick(primary_key) or curated[0]
    fallback_key = {**MODEL_SLOT_PAIRS, **SESSION_SLOT_PAIRS}[primary_key]
    if fallback_key in picks and not is_real_model(picks[fallback_key]):
        return primary, ()
    fallback = pick(fallback_key) or next((m for m in curated if m != primary), None)
    return primary, (fallback,) if fallback and fallback != primary else ()


def model_slot_labels() -> Dict[str, str]:
    """Model slot keys mapped to "Category · Slot" wording for user-facing messages.

    Built from the same two tables the picker labels itself with, so a slot never has
    one name in the dashboard and another in the message explaining it was changed.
    """
    out: Dict[str, str] = {}
    try:
        from ..gui.gui_profiles import ModelPickerMixin
        titles = {cat: title for cat, title, _desc in ModelPickerMixin._CATEGORY_LABELS}
        for category, slots in ModelPickerMixin._CATEGORY_KEYS.items():
            for key, label, _default in slots:
                title = titles.get(category, category.title())
                # The primary slot of most categories is named after the category
                # itself ("Critic"), and "X · X" reads as a bug.
                out[key] = label if label == title else f"{title} · {label}"
    except Exception as e:
        print(f"Failed to read the model slot labels: {type(e).__name__}({e})")
    return out


#: Readable wording for the non-model keys that show up in user-facing messages.
#: Cosmetic only: `setting_label` title-cases anything missing here, so a key added
#: without an entry reads slightly awkwardly rather than breaking anything. The model
#: slots are not listed -- they come from `model_slot_labels`, which is generated.
SETTING_LABELS = {
    "stm_length": "Short-Term Memory",
    "always_read_synopsis": "Always Read Synopsis",
    "ltm_creation_enabled": "LTM Auto-Creation",
    "ltm_recall_enabled": "LTM Auto-Recall",
    "ltm_recall_tool_enabled": "Memory Search",
    "ltm_creation_interval": "LTM Creation Interval",
    "ltm_creation_mode": "LTM Creation Mode",
    "ltm_context_size": "LTM Recall Depth",
    "ltm_relevance_threshold": "LTM Relevance Threshold",
    "thinking_level": "Reasoning Effort",
    "thinking_budget": "Thinking Budget",
    "thinking_summary_visible": "Thinking Summary",
    "stream_preview": "Live Preview",
    "fallback_thinking_level": "Response Fallback \u00b7 Reasoning Effort",
    "fallback_thinking_budget": "Response Fallback \u00b7 Thinking Budget",
    "grounding_thinking_level": "Grounding Summariser \u00b7 Reasoning Effort",
    "grounding_thinking_budget": "Grounding Summariser \u00b7 Thinking Budget",
    "grounding_fallback_thinking_level": "Grounding Fallback \u00b7 Reasoning Effort",
    "grounding_fallback_thinking_budget": "Grounding Fallback \u00b7 Thinking Budget",
    "ltm_thinking_level": "LTM Summariser \u00b7 Reasoning Effort",
    "ltm_thinking_budget": "LTM Summariser \u00b7 Thinking Budget",
    "ltm_fallback_thinking_level": "LTM Fallback \u00b7 Reasoning Effort",
    "ltm_fallback_thinking_budget": "LTM Fallback \u00b7 Thinking Budget",
    "media_input_resolution": "Media Input Resolution",
    "realistic_typing_enabled": "Realistic Typing",
    "typing_cursor": "Typing Cursor",
    "typing_mode": "Typing Chunking",
    "typing_cps": "Typing Speed",
    "typing_max_delay": "Typing Maximum Delay",
    "timezone": "Timezone",
    "response_mode": "Response Mode",
    "grounding_mode": "Grounding",
    "url_mode": "URL Context",
    "url_fetching_enabled": "URL Fetching",
    "help_mode_enabled": "Help Mode",
    "neuro_engine_enabled": "Neuro Engine",
    "bond_engine_enabled": "Bonds",
    "image_generation_enabled": "Image Generation",
    "image_background": "Image Background",
    "speech_tts_enabled": "Text-to-Speech",
    "speech_temperature": "Speech Temperature",
    "speech_speed": "Speech Speed",
    "speech_language": "Speech Language",
    "show_fallback_indicator": "Fallback Indicator",
    "openrouter_endpoints": "OpenRouter Host Pins",
    "google_service_tier": "Google Service Tier",
    "ollama_host_url": "Ollama Host URL",
}


def setting_label(key: str) -> str:
    """How one config key is named to a user. Falls back to a title-cased key."""
    labels = model_slot_labels()
    if key in labels:
        return labels[key]
    if key in SETTING_LABELS:
        return SETTING_LABELS[key]
    return key.replace("_", " ").title()
