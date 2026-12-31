"""The dashboard tree shown to profiles running in Help Mode.

This map used to be a hand-written string literal in `constants.py`, and it drifted:
by the time anyone noticed, it was still telling users to click "Edit Personal Key"
in a `/settings` tab that had been replaced by the four-slot key manager, and it
listed a `Set Response Mode` action under a tab that no longer owned it. A map that
lies is worse than no map, because the model states the wrong path confidently.

The `/profile manage` half is therefore *generated* from `PROFILE_ACTIONS` -- the same
declarative table that builds the real dropdown -- so a new action appears here the
moment it appears in the UI, and a removed one disappears. Nothing to remember.

The other four dashboards are not registry-driven; their tabs and buttons are built
imperatively across `gui_settings`, `gui_sessions`, `gui_hub` and `gui_mod`. Scraping
those reliably is not worth the fragility, so they stay declared here, adjacent to the
generated half and easy to diff against the views.
"""

from typing import List, Optional

# Rendered map, built once on first use. The action table is fixed at import, so this
# never changes for the life of the process -- and Help Mode is a per-turn path, which
# is not the place to re-render a 60-line tree.
_CACHED_MAP: Optional[str] = None

# Wording for the `/profile manage` tab buttons, keyed by the tab ids in PROFILE_TABS.
_TAB_TITLES = {
    "home": "Home (profile-level operations)",
    "persona": "Persona (identity)",
    "params": "Params (model and sampling)",
    "tools": "Tools (external systems and per-turn behaviour)",
    "images": "Images (what the character draws)",
    "audio": "Audio (how the character sounds)",
    "memory": "Memory (what the character remembers, and how it recalls it)",
    "training": "Training (example replies that shape how it writes)",
    "sharing": "Sharing (publish to the Public Library, offer as a borrow or a clone, see and withdraw borrowers, and the library intro)",
    "misc": "Misc (error wording, the typing placeholder and line spacing)",
}

# Dashboards whose views are built imperatively. Kept as (heading, [(tab, [actions])]).
_STATIC_DASHBOARDS = [
    (
        "`/start` (the guided setup wizard; works in a DM or a server)",
        [
            ("Setup", [
                "A context banner: where you are, your role there, whether that server has a key",
                "A five-step checklist, probed live: account, key, character, add to channel, speak",
                "Under it, the current step's text and buttons; a dropdown jumps to any step",
                "Steps that cannot be done from here are greyed with the reason, not hidden",
                "Step 1 Create your account: Create Account opens a form with one tick to accept the Terms and "
                "Privacy Policy and confirm you are 18 or older; it runs on the MimicAI "
                "Subscription where sold (listed first), or OpenRouter. Google is Legacy and shown only to those already on it; submitting registers you, and nothing is stored before it. "
                "Read the Terms opens /terms. Picked again later, Change provider reopens the form with only the provider",
                "Step 2 Add your API key: Get a key (link), Paste key (made your Personal key), "
                "with the Subscription, Choose a tier (the tiers, then Stripe; a purchase becomes Personal, and is assigned to this server where you run it); "
                "servers you administer, ticked in a paged dropdown and saved as ticked",
                "Step 3 Get a character: Start with a ready-made character (borrows the bot owner's pick, else the Library's most borrowed), Browse Library or Generate one (after step 1)",
                "Step 4 Add it to this channel: opens the cast editor (administrators, or Open casting); once it is in the cast, just talk in the channel",
                "Refresh re-probes; Guide opens the manual (/help → Docs) at the current step's page",
            ]),
            ("Home (once nothing is left to set up where you ran it)", [
                "One dropdown, What would you like to do?: Manage a character (then pick which), "
                "Session (this channel's cast editor; where you can't use it, it says why), Library, "
                "Settings, Subscription (where sold), Using it, Help, and Setup (back to the steps)",
            ]),
            ("Using it (once setup is done)", [
                "Just talk to it; Other ways to talk; Memory; Pictures and voice; "
                "When something is wrong",
            ]),
        ],
    ),
    (
        "`/help` (anywhere; answers only you)",
        [
            ("Home (one dropdown, What would you like to do?; above it, how many tickets have something new)", [
                "Docs: the manual, browsed by category and page",
                "Ask MimicGuide: a form for one question, answered from the docs, only to you, on your own API key",
                "MimicGuide here / Remove MimicGuide: the guide into this channel's session or out; "
                "administrators, or anyone under Open casting; servers only; where you can't, its line says why",
                "Tickets: your support tickets; without an account, only Report a message",
            ]),
            ("Tickets", [
                "Your tickets, a bell on any with something new; a dropdown opens one",
                "New Ticket: what it is about, your message, and an optional link to a "
                "character's reply, whose generation trace is attached",
                "A ticket: the conversation, Reply, Close Ticket, Back",
            ]),
            ("Inbox (the bot owner, in place of Tickets)", [
                "Every open ticket, unread first, paged; Show closed / Show open",
                "A ticket: who wrote it and from which server, Reply, Close Ticket, View Trace",
            ]),
        ],
    ),
    (
        "`/settings` (anywhere; answers only you)",
        [
            ("Home", ["Integration summary: key slots, server assignments (and child bots, for the bot owner)",
                      "What would you like to do? dropdown: About Me, API Keys, Override Defaults "
                      "(and Child Bots, for the bot owner). Each screen has Back, to Home"]),
            ("API Keys", [
                "Four key slots: OpenRouter 1-2, Google 1-2 (Legacy)",
                "Submit Key / Edit Key / Delete Key on the selected slot",
                "Sign in with OpenRouter (link) on an OpenRouter slot, where the bot offers it",
                "Personal is always on; Make Personal, on a second key for a provider, switches to it at once",
                "Use this key in servers you run... (any server you administrate)",
                "Save Assignments (an assignment is not stored until this is clicked)",
            ]),
            ("About Me", [
                "The user's own timezone and birthday, not a character's",
            ]),
            ("Override Defaults", [
                "Open once /start has registered you, as all of /settings is",
                "Provider: OpenRouter, Subscription where sold, or Google (Legacy), stepped through by a button beside Clear. "
                "Each runs every model Primary -> Fallback; None, no longer offered, ships no "
                "models, so new profiles start on what Models here names",
                "Standing preferences applied to profiles created LATER and to a first borrow, and offered on "
                "later ones (Use my defaults / Keep the original's)",
                "The same tabs and settings as `/profile manage`: Params, Tools, Images, "
                "Audio, Memory, Training, Misc. Choosing a row opens the form "
                "`/profile bulk manage` opens for it",
                "Models gives every slot a Platform default option, which clears it",
                "Anything left on Platform default follows the bot's own value, "
                "including if that value changes later",
                "Clear... takes a setting, or everything, back to Platform default",
                "Saved as chosen -- there is no Save button on this tab",
                "Does not change existing profiles; /profile bulk manage does that",
            ]),
            ("Child Bots (tab shown to the bot owner only)", [
                "Create New Child Bot (bot owner only; links a PID to a bot token)",
                "Unlink & Delete (disconnects the client and deletes its config)",
                "Set presence: online status and activity",
            ]),
        ],
    ),
    (
        "`/session` (server administrators)",
        [
            ("Cast", ["Add or remove participants (max 200)",
                      "Source: personal, borrowed, System, each with its count, opening on the first that has any; administrators also get In This Session, and the bot owner Child Bots",
                      "Choosing a profile seats and saves it; it does not start the session",
                      "A profile can be seated only once",
                      "Cast Access (administrators): whether any member may seat characters here",
                      "Clear Cast empties every source at once",
                      "Use Saved Setup (an empty, unstarted session): the cast and settings `/end` kept with End and Keep Setup"]),
            ("(in every category)", [
                "What would you like to do?: Cast, Reactivity, Replies, Scene, Proactivity, Memory, Reaction Triggers; "
                "one is shown at a time, each setting with its own button",
                "Start / Update Session: marks the session started, saves the configuration, "
                "and loads the transcript. "
                "Until it is pressed the screen reads Draft and nothing in the channel runs. "
                "An empty cast is allowed.",
                "Token Advice; Refresh",
            ]),
            ("Reactivity", [
                "Pick characters to set their chance and wakewords (probability rolls and exact-match interjection)",
                "Names as Wakewords: On/Off",
            ]),
            ("Replies", [
                "Response Order: sequential or random",
                "Response Limit (maximum replies per round)",
                "Settle Window (quiet gap, maximum wait and typing wait before a round "
                "reads the channel); blank boxes are the defaults",
                "Content Policy: On/Off (bot owner only)",
            ]),
            ("Scene", [
                "Master Prompt (the scene prompt every participant sees)",
                "Server Context: On/Off; Timestamps: On/Off; Animated Images: up to 4 frames or the first",
                "Read Reactions, Image Generation and Whispers: Disabled, Admins only or Everyone; Text-to-Speech: On/Off",
                "Critic, on its own screen: Off, Lexical, Full; Scope; Strictness; Lookback & "
                "Persistence; a dropdown of the cast to leave characters out; Critic Instructions and Critic Model "
                "(with Thinking and Hosts), greyed outside Full",
            ]),
            ("Proactivity", [
                "Proactivity: On/Off (the quiet-channel round), Chance and Cooldown",
                "AI Director: On/Off, Director Instructions, Director Model (opens Models for the AI Director "
                "on the same message, with Back: Primary and Fallback, the API button, Browse and Hosts "
                "on OpenRouter, Thinking, Reset to Default)",
                "Follow-ups: On/Off (characters coming back to someone later; works without Proactivity)",
            ]),
            ("Compaction", [
                "Rolling Synopsis: On/Off; when it folds, how much and how long; Summariser Model",
                "Compact Now, Uncompact, Read Synopsis",
            ]),
            ("Reaction Triggers", [
                "Regenerate, Next Speaker, Speak Again, Continue Round (and /continue) and Mute Turn: Disabled, "
                "Admins only (the default) or Everyone",
                "Set all: the five together",
            ]),
        ],
    ),
    (
        "`/profile hub`",
        [
            ("Public Library (opens here)", [
                "Browse published profiles four cards to a page, each with its own Borrow button "
                "(Edit Intro on your own); Sort steps through Most Borrowed, Newest and Recently Updated",
                "Search by profile name, creator, display name or intro; Generate",
                "Publish Yours: list or unlist your profiles (Apply Changes), Edit Intro with one "
                "selected; a profile not rated yet is rated by the press"]),
            ("Incoming Shares", ["Accept, reject or block the sender of profiles offered to you",
                                 "Open/Closed toggle for new offers; a user dropdown of who is blocked"]),
            ("Profile Sharing", ["Offer profiles to registered users as a borrow (no message is sent); "
                                 "a profile not rated yet is rated by Send"]),
            ("Profile Cloning", ["Offer profiles to registered users as an independent copy with "
                                 "Send as Clone (no message is sent)"]),
            ("Stats", ["Library totals and its most borrowed profile; your profiles, how many "
                       "are published, and how many people borrow them"]),
        ],
    ),
    (
        "`/chat` (one card, no tabs; runs in a server channel or a DM)",
        [
            (None, [
                "One embed, edited in place: the profile's latest reply is the body, "
                "and the messages it answered are listed under it by name",
                "A normal channel message, not ephemeral -- everyone who can read the "
                "channel reads it; only your unplayed draft is private",
                "Footer: who may reply, and who is still writing",
                "Reply (opens a pop-up box; the queue it fills is shown to its author alone)",
                "Play (sends everything queued as a single turn; reads how many people "
                "it is waiting on while they write)",
                "Host only 🔒 / Open to all 🔓 (who may press Reply and Play -- "
                "never who may see the card)",
            ]),
        ],
    ),
    (
        "`/mod` (bot owner only)",
        [
            ("Stats", ["Instance-wide usage and model statistics"]),
            ("Profiles", ["Inspect any user's profiles; clear classifier verdicts",
                          "Reset All Content Ratings (instance-wide, one-off baseline reset)",
                          "Trace Message: who ran the character behind a message link, from its signature "
                          "(the bot owner's View Generation Trace shows it too), when and where it was posted, "
                          "and the user messages logged ahead of it; under the answer, Delete Message "
                          "removes it, turn and all, and Open Runner's Profiles points this tab at them"]),
            ("Prompts", ["Override the global system prompts, including CONTENT_POLICY, HARD_LIMITS and HELP_MODE_INJECTION",
                         "System Models: the attachment describer, content classifier, profile "
                         "generator and Ask MimicGuide (per provider preference), embeddings, System profiles and Gemini "
                         "key checks; each tab's Primary and Fallback, with its Thinking and Hosts",
                         "System Models -> Auto · Free, Budget and Recommended: each tier's "
                         "OpenRouter Primary and Fallback, with Thinking and Hosts for every "
                         "profile on it"]),
            ("Docs", ["Edit the documentation shards backing Help Mode; re-embeds on save",
                      "Retrieval: the match thresholds for Help Mode and MimicGuide, and documents per reply"]),
            ("Blacklist", ["Block users and servers (leave, or quarantine), silently; "
                           "blocks may be temporary",
                           "Ban Effects: stop their child bots, unpublish, suspend their sessions"]),
        ],
    ),
]


def _render_profile_dashboard() -> List[str]:
    """Renders the `/profile manage` tree from the live action table."""
    # Imported here, not at module scope: gui_profiles imports from utils, so a
    # top-level import would close a cycle.
    from ..gui.gui_profiles import PROFILE_ACTIONS, PROFILE_TABS

    lines = ["DASHBOARD: `/profile manage [profile_name]`"]
    tabs = [t for t in PROFILE_TABS if any(a.tab == t for a in PROFILE_ACTIONS)]

    for tab_index, tab in enumerate(tabs):
        is_last_tab = tab_index == len(tabs) - 1
        tab_prefix = "└──" if is_last_tab else "├──"
        continuation = "    " if is_last_tab else "│   "
        lines.append(f"  {tab_prefix} Tab: [{_TAB_TITLES.get(tab, tab.title())}]")

        actions = [a for a in PROFILE_ACTIONS if a.tab == tab]
        for action_index, action in enumerate(actions):
            is_last_action = action_index == len(actions) - 1
            action_prefix = "└──" if is_last_action else "├──"
            lines.append(f"  {continuation}{action_prefix} {action.menu_label}: {action.description}")

        if not is_last_tab:
            lines.append("  │")

    return lines


def _render_bulk_dashboard() -> List[str]:
    """Renders the `/profile bulk manage` tree from the same table.

    Absent from this map entirely until the bulk manager became table-driven, so
    Help Mode could describe every way to change one profile and no way to change
    forty. Generated rather than declared for the same reason the dashboard above is:
    a row that gains or loses a bulk form changes both at once.

    The step order matters to anyone being guided through it and is stated up front:
    scope, then profiles, then as many actions as they like, then one review. A model
    telling a user to "pick the setting first" is describing the flow this replaced.
    """
    from ..gui.gui_profiles import PROFILE_ACTIONS, PROFILE_TABS

    lines = [
        "",
        "DASHBOARD: `/profile bulk manage` (a four-step wizard on a single message)",
        "  Step 1 — Scope: Personal, Borrowed, or Both. This fixes which actions are",
        "           offered: the ones writing owner-only content appear under Personal only.",
        "  Step 2 — Profiles: select any number; 'Select Page' and 'Select All' are options",
        "           inside the dropdown itself. Two ways forward from here:",
        "           'Choose Actions' to set values, or 'Copy From Profile' to inherit them.",
        "  Step 3 — Actions: stage as many as wanted; each is applied to every selected",
        "           profile. Staged rows show a tick. Every step has a Back button.",
        "           'Copy From Profile' instead names one of the selected profiles as an",
        "           anchor, then offers its settings by group to copy onto the rest --",
        "           only settings the anchor has actually set, with the count shown per",
        "           group. Inherited values are staged like any others, so they can be",
        "           reviewed, added to by hand, or cleared before applying.",
        "  Step 4 — Review: shows the profile count, the resolved values and any warnings.",
        "           Nothing is written anywhere until Apply is pressed here.",
        "  Actions available at step 3, by tab:"]
    tabs = [t for t in PROFILE_TABS
            if any(a.tab == t and a.bulk is not None for a in PROFILE_ACTIONS)]

    for tab_index, tab in enumerate(tabs):
        is_last_tab = tab_index == len(tabs) - 1
        tab_prefix = "└──" if is_last_tab else "├──"
        continuation = "    " if is_last_tab else "│   "
        lines.append(f"  {tab_prefix} Tab: [{_TAB_TITLES.get(tab, tab.title())}]")

        actions = [a for a in PROFILE_ACTIONS if a.tab == tab and a.bulk is not None]
        for action_index, action in enumerate(actions):
            is_last_action = action_index == len(actions) - 1
            action_prefix = "└──" if is_last_action else "├──"
            notes = []
            if action.bulk.scope == "personal":
                notes.append("personal profiles only")
            if action.bulk.destructive:
                notes.append("destructive, named again on the review step")
            if action.bulk.terminal:
                notes.append("runs on its own, not staged with other changes")
            suffix = f" ({'; '.join(notes)})" if notes else ""
            lines.append(f"  {continuation}{action_prefix} {action.bulk_label()}: "
                         f"{action.bulk_description()}{suffix}")

        if not is_last_tab:
            lines.append("  │")

    lines.append("  (Rows marked destructive overwrite authored content and are named again "
                 "on the review step. Delete Profiles and Reset Profile Data remove data "
                 "rather than changing a setting, so they run on their own and refuse to "
                 "start while other changes are staged.)")
    return lines


def _render_static_dashboards() -> List[str]:
    """Renders the hand-written half of the map.

    A group name of None means the surface has no tabs -- `/chat` is a
    single card with three buttons -- and its entries are rendered directly under the
    heading. Printing `Tab: [...]` there would invent navigation Help Mode would then
    tell people to look for.
    """
    lines: List[str] = []
    for heading, tabs in _STATIC_DASHBOARDS:
        lines.append("")
        lines.append(f"DASHBOARD: {heading}")

        # Flattened first, so the last node draws its corner whether it is a tab or a
        # bare entry -- the two kinds can sit side by side under one heading.
        nodes = []
        for tab_name, actions in tabs:
            if tab_name is None:
                nodes.extend((None, action) for action in actions)
            else:
                nodes.append((tab_name, actions))

        for node_index, (tab_name, payload) in enumerate(nodes):
            is_last = node_index == len(nodes) - 1
            prefix = "└──" if is_last else "├──"
            if tab_name is None:
                lines.append(f"  {prefix} {payload}")
                continue
            continuation = "    " if is_last else "│   "
            lines.append(f"  {prefix} Tab: [{tab_name}]")
            for action_index, action in enumerate(payload):
                is_last_action = action_index == len(payload) - 1
                action_prefix = "└──" if is_last_action else "├──"
                lines.append(f"  {continuation}{action_prefix} {action}")
    return lines


def build_menu_map() -> str:
    """Returns the full dashboard map, building it on first call.

    Never raises: Help Mode degrades to documentation-only rather than losing the turn
    if the action table cannot be read for any reason.
    """
    global _CACHED_MAP
    if _CACHED_MAP is not None:
        return _CACHED_MAP

    try:
        lines = (_render_profile_dashboard() + _render_bulk_dashboard()
                 + _render_static_dashboards())
        _CACHED_MAP = "\n".join(lines)
    except Exception as e:
        print(f"Failed to build the documentation menu map: {type(e).__name__}({e})")
        _CACHED_MAP = "(The dashboard map is unavailable in this instance.)"

    return _CACHED_MAP
