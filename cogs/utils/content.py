"""User-facing documentation copy.

Two corpora live here, and they are deliberately not the same text:

* `HELP_CATEGORIES` backs `/help` → Docs. It is browsable prose, read by a
  human who is scrolling to learn how something works.
* `DEFAULT_HELP_DOCS` backs Help Mode and `/help` → Ask MimicGuide. Each entry is written on disk
  as a shard under `mod/docs/`, embedded, and retrieved by vector search. It is
  written for retrieval against a user's *problem*, which is why the shards are terse
  and carry explicit `Symptom:` / `Fix:` pairs -- those lines are what a frustrated
  user's question actually matches on.

They were previously split across two modules, alongside a third structure
(`DOC_CATEGORIES`) that nothing read at all. Keeping both here means a feature change
touches one file, and the drift between what Docs says and what Help Mode answers
is visible in a single diff.

The operator may edit the on-disk shards via `/mod` -> Docs. `HelpService` tracks
which shards it wrote and leaves edited ones alone on upgrade.
"""

from .constants import NEURO_HALF_LIFE_HOURS
from .news import latest_release_text

HELP_CATEGORIES = {
    "1. Getting Started": {
        "What MimicAI Is": (
            "MimicAI runs AI characters -- called **profiles** -- inside Discord.\n\n"
            "A profile holds a persona, a set of instructions, a model choice, sampling parameters, and its own memory. "
            "Profiles speak through **webhooks**: a distinct name and avatar, with no extra bot application.\n\n"
            "Profiles talk inside **sessions**. A session is bound to one channel, holds a cast of profiles, and keeps a single "
            "shared transcript that each participant sees from its own point of view.\n\n"
            "Use the dropdowns below to browse the documentation. For a question you would rather just ask, use **Ask MimicGuide** in `/help`."
        ),
        "First Steps": (
            "**The short version: run `/start`.** It works out what you have already done, shows you what is left, "
            "and opens the right screen for each step. Everything below is the same path done by hand.\n\n"
            "**1. Add an API key.** Run `/settings` -> **API Keys**, anywhere. Pick an empty slot and click **Submit Key**, or on an OpenRouter slot, **Sign in with OpenRouter** where the bot offers it: nothing to copy. "
            "It is your **Personal** key if it is your first, and the server's key "
            "if you add it in a server you administrate that has none. For other servers, use the assignment dropdown and click "
            "**Save Assignments** -- ticks are not stored until you do.\n\n"
            "**2. Create a profile.** `/profile create profile_name:detective`. If you would rather start from a concept or a picture than a blank form, "
            "`/profile generate` drafts a whole profile for you.\n\n"
            "**3. Shape it.** `/profile manage profile_name:detective` opens the dashboard. **Persona** -> Persona for backstory and traits; "
            "Instructions for speech and formatting; Appearance for a display name and avatar URL.\n\n"
            "**4. Start talking.** `/session` -> **Cast** -> pick your profile (it is seated as soon as you choose it) -> "
            "**Start / Update Session**. Then just send a message in the channel.\n\n"
            "*The bot posts this same pointer once, in a server, the moment it is invited. That is the only message it ever "
            "sends without being asked.*"
        ),
        "API Keys and Where They Apply": (
            "You hold four key slots: two OpenRouter, two Google (Legacy). A key pays for two kinds of thing:\n\n"
            "• **Personal:** your own Global Chat (`/chat`) wherever you run it -- a server channel or a DM -- "
            "plus character generation, Ask MimicGuide and your content ratings. It is always on: your first key for a "
            "provider is Personal, and **Make Personal** on a second one switches to it.\n"
            "• **A server:** used for every session in that server. Only administrators of that server can assign a key to it.\n\n"
            "A server needs *someone* to have assigned a key to it, otherwise its profiles cannot generate at all. "
            "A key an administrator adds while in a server with none becomes that server's key on its own. "
            "If several people assign keys, the server index records the pointer -- the last assignment wins.\n\n"
            "**OpenRouter is the provider to start with.** A key is free to make and free models need no card. Long-term memory "
            "search and content ratings use paid models, so they need some OpenRouter credit, and an Unrated character can't be "
            "shared, published or used in `/chat`. Google is **Legacy**: `/start` no longer offers it, and a Google key is "
            "added in `/settings` -> API Keys.\n\n"
            "**A Google key carrying conversations has to be a paid one.** Google may train its models on what a free-tier key is sent, so a "
            "free-tier key is not used for a server's messages -- sessions, memories, images or speech -- nor for Global Chat, "
            "wherever it is opened, and only the bot's owner can save one in `/settings`. OpenRouter requests for either only go "
            "to hosts that do not train on prompts, and a model no "
            "such host is known to serve is offered to the bot's owner alone. A server's administrators cannot change any of "
            "this; only a self-hosted bot's owner can, one server at a time, from `/data` -- never on the official bot. Paid tier also escapes the rate limits that "
            "throttle long-term memory, grounding and the content classifier, and image generation is blocked on free keys entirely.\n\n"
            "**Preferred provider** (`/start`, or `/settings` -> Override Defaults): every model a character uses runs Primary -> Fallback on "
            "this provider. A Fallback you set on the other provider keeps a character speaking through an outage or a spent key on one. "
            "New profiles start on it, and until one is chosen they start with **no models at all**: an API key alone does not choose. "
            "Google runs Gemini. OpenRouter ships its own: MimicAI Auto's free tier for replies, "
            "and Claude Haiku 5.5 for long-term memories, "
            "web search, session compaction, the critic, the AI Director and training analysis, each with OpenRouter's free router behind it -- "
            "the free ones free while your free quota lasts. Neither provider sets an image or speech model: those bill per use, so you "
            "choose one under Models."
        ),
        "Profile Classes (PIDs)": (
            "Every profile has an immutable 16-character **Profile ID**. Its first letter records the class:\n\n"
            "• **A** -- Personal. Yours, fully editable.\n"
            "• **B** -- borrowed through a private share.\n"
            "• **C** -- borrowed from the Public Library.\n"
            "• **X** -- a System Profile provided by the bot operator.\n\n"
            "Borrowed profiles (B and C) are read-only links back to the creator's master profile. You can override local behaviour "
            "such as timezone and response mode, but the identity stays synchronised with the original, through a rename too -- and if "
            "the owner deletes it or withdraws it from you, your borrow is deleted, with the memories it made.\n\n"
            "The letter records where a borrow *came from*, not what it is now. A PID never changes, so a borrow of a profile that was "
            "later unpublished keeps its C. The owner's **Borrowers** screen reads it: B borrowers are named to them, C borrowers only counted.\n\n"
            "**Limits:** 100 personal profiles, 100 borrowed."
        ),
    },
    "2. Writing a Character": {
        "Persona vs Instructions": (
            "The two halves of a profile do different jobs, and mixing them up is the most common cause of a character that will not behave.\n\n"
            "**Persona** answers *who is this*. Backstory, personality traits, likes, dislikes, appearance. It is descriptive. "
            "The Appearance field does double duty: the image generator reads it when the request is for a picture of the character itself.\n\n"
            "**Instructions** answer *how should it write*. Formatting rules, message length, what never to do. It is imperative, and it "
            "takes priority over persona bias during generation. There are four separate instruction blocks so long rulesets do not hit a "
            "single field's character limit.\n\n"
            "**Enhance Awareness**, the box at the top of Instructions, adds MimicAI's own guidance on how a character thinks -- "
            "judgement, self-awareness, not caving to insistence, keeping a conversation moving without echoing anyone. It is "
            "off until you tick it, and it is kept up to date for you: the text is never copied into your profile. The box's "
            "own description shows roughly how many tokens it adds to the system instruction, and Persona → MimicAI's "
            "Guidance shows the text itself.\n\n"
            "**Enhanced Roleplay Formatting** and **Internal Monologue** sit beside it, kept up to date the same way. "
            "Formatting writes each reply as beats: a line of unquoted dialogue, then a small italic action line under it. "
            "Monologue ends every reply with one small line of the character's private thought. Either works alone. "
            "Your own instructions come after all three and win where they disagree."
        ),
        "Instruction Style by Model Type": (
            "How much instruction a model wants depends on what kind of model it is.\n\n"
            "**Non-reasoning models** behave as next-token predictors. They benefit from explicit structure: formatting rules, negative "
            "constraints, worked examples, step-by-step direction.\n\n"
            "**Reasoning models** deliberate internally before answering. Overloading them with micromanaged formatting and long few-shot "
            "sets disrupts that phase and causes intent drift. Suggest the destination; do not force the journey. Keep instructions short, "
            "direct and minimal, and let the model plan.\n\n"
            "If a reasoning-model profile feels stiff or keeps ignoring your persona, try deleting instructions rather than adding them."
        ),
        "Training Examples": (
            "Training Examples are the most direct tool for pinning down a character's voice. Each is an explicit `input -> response` pair "
            "that you author by hand.\n\n"
            "They are not injected wholesale. Each is embedded, and when you speak, your message is matched against the library; only the "
            "examples that clear the relevance threshold are injected for that turn. So a large library stays cheap -- you pay for the "
            "handful that are actually relevant.\n\n"
            "This makes them ideal for situational voice: how the character greets someone, how they react to being insulted, how they "
            "handle a question they cannot answer. Manage them at `/profile manage` -> **Training** -> Training Examples, and tune "
            "the match with **Training Parameters**.\n\n"
            "**Limit:** 100 examples per profile."
        ),
        "Generating a Profile with AI": (
            "`/profile generate` drafts a complete profile from a short concept, a picture of the character and a display name, "
            "each optional and adding to the rest (the internal name only files it): persona, "
            "instructions, a display name, a typing emoji "
            "and an intro for the Public Library. It is also on **Generate** in `/start` and in `/profile hub` -> **Public Library**. "
            "Once it is saved, **Publish to Library** rates it and lists it in one press.\n\n"
            "Give it an **Image** (PNG, JPEG or WebP, up to 4 MB) and the draft takes the character's look from it. The image is "
            "posted in your DMs and becomes the avatar, unless you give an **Avatar URL**; deleting that message removes it.\n\n"
            "You see the draft before anything is saved. **Save** creates the profile, **Regenerate** tries again from the same concept, "
            "**Refine** rewrites it to what you ask for, and **Discard** throws it away. A draft you leave alone expires after ten minutes.\n\n"
            "The draft is written by the model a new profile of yours would use -- your own default if you set one in `/settings` -> "
            "Defaults -- on your personal key.\n\n"
            "Treat the result as a first draft: the voice will be generic until you edit it. Generated profiles are ordinary Class A "
            "profiles with no special status."
        ),
    },
    "3. Models and Parameters": {
        "Choosing Models": (
            "Set at `/profile manage` -> **Params** -> Models. You choose a **Primary Model** and a **Fallback Model**. "
            "A new profile's image and speech models are None until you choose one.\n\n"
            "**Providers:**\n"
            "• **Google Gemini** -- Gemini models, plus Gemini's own speech and image models.\n"
            "• **OpenRouter** -- Anthropic, Meta, xAI, DeepSeek and many others through one key.\n"
            "• **MimicAI Auto** -- the first options in the OpenRouter tab's Browse dropdown, for Response only. **Auto · Free**, "
            "**Budget** and **Recommended** each run a Primary and a Fallback the bot owner picks and can change, so the profile "
            "follows that pick instead of holding a model OpenRouter may retire. Each option names the model its tier runs today. "
            "Needs an OpenRouter key; new profiles on OpenRouter start on Auto · Free.\n\n"
            "**Fallback** is not optional infrastructure you can ignore. If the primary request fails -- rate limit, timeout, safety block -- "
            "the payload is immediately re-sent to the fallback. Choose something cheap and fast; a profile with a good fallback stays alive "
            "through an outage that would otherwise silence it.\n\n"
            "**Thinking** opens from the same screen, on whichever slot the category dropdown is showing -- choosing a model and choosing "
            "how hard it thinks are one decision. See *Thinking and Reasoning* below."
        ),
        "Thinking and Reasoning": (
            "`/profile manage` -> **Params** -> Thinking Parameters, or the **Thinking** button inside Models. "
            "Reasoning effort and token budget are set **per model slot and per model**, not once for the whole profile.\n\n"
            "**Three dropdowns.** The first picks the slot; the second sets the **primary** model's effort; the third sets the "
            "**fallback** model's. The token budget button holds both budgets in one modal. A fallback is usually the cheap standby "
            "behind an expensive primary, so tying the two together made the standby waste exactly what it was chosen to save.\n\n"
            "**The three slots:** Response (the profile's own replies), Grounding Summariser and LTM Summariser. A session's critic, "
            "AI Director and synopsis set theirs on their own model screens in `/session`. "
            "All three default to Minimal effort with a dynamic budget (-1). "
            "Raise a utility slot only if its output is visibly poor -- it is billed on every round it runs.\n\n"
            "**Unset means inherit.** An untouched slot follows the shipped default, so it tracks the bot when that default changes. "
            "An untouched **fallback** follows its own primary -- set the Response primary to Max and the standby follows until you say "
            "otherwise. Clear a budget by submitting the field empty; that is different from setting it to 0, which disables thinking "
            "outright.\n\n"
            "**Max** is the top step, above Extra High. It is OpenRouter's own name for roughly 95% of max_tokens spent on reasoning, "
            "where it and Extra High are the same allocation. Nothing else has a step above High, so both collapse onto it elsewhere.\n\n"
            "**What each model honours differs.** Gemini 3 takes effort and ignores the budget (3 Pro collapses the six steps to two); "
            "Gemini 2.5 takes the budget and ignores effort, except Flash Lite which takes neither; image and speech models take neither. "
            "OpenRouter takes both, budget winning where you set both. The picker names which applies to "
            "the slot's current model. A value a model ignores is still stored, so switching models back restores it.\n\n"
            "**Thought summaries are Response-only.** A utility slot's reasoning reaches nobody -- the critic's verdict is parsed, the "
            "summariser's output is filed -- so asking for it would only bill tokens. Where a provider supports thought signatures they "
            "are preserved between turns, so a multi-turn chain of reasoning stays coherent.\n\n"
            "Reasoning is usually the single largest contributor to latency. Lowering the Response slot's effort is the first thing to try "
            "on a sluggish profile.\n\n"
            "Image thinking is not here: it is an output control and lives with aspect ratio and resolution under Image Output."
        ),
        "Media Input Resolution": (
            "`/profile manage` -> **Params** -> Media Input Resolution. How many tokens the model spends **reading an image or PDF "
            "you send it**. This is the opposite direction from the image size under Image Output, which is about what an image model "
            "draws.\n\n"
            "On Gemini 3 the levels cost roughly 280 (Low), 560 (Medium), 1120 (High) and 2240 (Ultra High) tokens per image, and the "
            "model default is High. In an image-heavy session that is charged per attachment, per participant, per round -- so Low is "
            "often the single largest saving available without changing models.\n\n"
            "**Provider support differs.** Google honours it exactly. OpenRouter has no equivalent request field, so the setting is mapped "
            "onto the nearest of its two `detail` steps (Low and Medium both send `low`; High and Ultra High both send `high`)."
        ),
        "Default Settings for New Profiles": (
            "`/settings` -> **Override Defaults**, once `/start` has set you up. With **None** (an earlier choice, no longer "
            "offered) a new profile starts with no models but those you set here. Standing preferences applied to profiles you create, and offered on those you borrow, "
            "**from then on**. Existing profiles are untouched -- `/profile bulk manage` is what changes those.\n\n"
            "**It is the profile dashboard, set once instead of per profile.** The same tabs -- Params, Tools, "
            "Images, Audio, Memory, Training, Misc -- holding the same settings, and choosing one opens the same form "
            "`/profile bulk manage` opens for it. Nearly every setting a profile has can be given a standing value "
            "this way.\n\n"
            "**Models.** Models on the Params tab covers every one of the five categories -- Response, Image, TTS, "
            "Grounding, LTM -- and both slots of each. Set your Response Primary to an OpenRouter model once, "
            "and every profile you make afterwards starts there instead of on your provider's shipped default.\n\n"
            "**Clearing.** *Clear...* takes one group of settings, or all of them, back to Platform default.\n\n"
            "**Anything left on *Platform default* keeps following the bot's own value**, including if that value changes "
            "in a later version. That is the point of leaving it alone rather than selecting the same model by hand.\n\n"
            "**On a borrowed profile, only some of these apply.** Settings that are part of how a character reads or performs "
            "-- temperature, Top P, Top K, TTS voice, placeholder emoji, the custom error message and the Director's Desk -- "
            "are left as its author wrote them. Models, memory, timezone and the rest are yours to set. Nothing here can touch "
            "a persona or an instruction block: those are read live from the original and are not stored on your borrow at all.\n\n"
            "There is no Save button. A choice is written when you make it."
        ),
        "Core Sampling": (
            "At `/profile manage` -> **Params** -> Generation Parameters.\n\n"
            "• **Temperature (0.0 - 2.0):** overall randomness. Around 0.3 is analytical and predictable; around 1.5 is chaotic and inventive. "
            "Most roleplay sits between 0.8 and 1.2.\n"
            "• **Top K:** hard-limits the pool to the K most likely next tokens, cutting off the tail of nonsense.\n"
            "• **Top P (nucleus):** takes tokens in probability order until their combined mass reaches P. The pool shrinks when the model is "
            "unsure and widens when it is confident.\n\n"
            "Short-Term Memory is set on the Memory tab -- see *The Three Layers*."
        ),
        "Advanced Sampling and Penalties": (
            "At `/profile manage` -> **Params** -> Advanced Parameters. These are honoured by OpenRouter models; Google models ignore them, so the row appears only once the profile's response models can leave Google.\n\n"
            "• **Min P (0.0 - 1.0):** an adaptive floor scaled to the top token's confidence. If the best token is at 50% and Min P is 0.1, "
            "anything under 5% is dropped. It generally holds coherence better than Top P at high temperature.\n"
            "• **Top A (0.0 - 1.0):** truncates based on the square of the top token's probability -- prunes hard when the model is confident, "
            "stays permissive when it is not.\n"
            "• **Frequency Penalty (-2.0 - 2.0):** scales with how often a token has already appeared. Pushes vocabulary diversity.\n"
            "• **Presence Penalty (-2.0 - 2.0):** a flat penalty for any token used at all. Pushes topic change.\n"
            "• **Repetition Penalty:** a multiplicative penalty on recent tokens. The blunt instrument for breaking a stuttering loop."
        ),
        "Making a Profile Faster": (
            "In rough order of effect:\n\n"
            "• **Lower the Reasoning Level**, or cap the token budget.\n"
            "• **Set the session's Critic to `lexical`, or off** (`/session` -> Scene). `full` is an extra "
            "model call after most replies: nobody waits for it, but it uses the same key's rate limit. `lexical` costs nothing.\n"
            "• **Set Grounding and URL Context to OFF**, or Grounding to Native if your model supports it. Web Search **before every round** is an extra call on every round; **when the character asks**, it costs nothing until the character reaches for a search.\n"
            "• **Reduce STM Length**, and reduce LTM context size.\n"
            "• **Switch to a lighter primary model.** A flash-lite variant answers near-instantly at some cost in reasoning depth.\n\n"
            "In a multi-profile session these costs multiply by the number of participants in the round."
        ),
    },
    "4. Memory": {
        "The Three Layers": (
            "**Short-Term Memory** is the running conversation. One shared transcript per session; each profile's view is derived from it at "
            "generation time, so private turns stay private. Depth is the profile's STM Length (0 - 200, 50 for a new profile), at "
            "`/profile manage` -> **Memory** -> **STM Parameters**. Higher is more coherent and more expensive; very high values can "
            "dilute the model's adherence to its instructions. `/refresh` clears it for the channel without touching anything persistent.\n\n"
            "**Always Read Synopsis**, on the same form and on by default, has the profile read a session's rolling synopsis however far "
            "back it was written. Off, it reads the synopsis only while it is still inside its STM, like any other turn -- which changes "
            "nothing unless its STM is shorter than the session's Compaction trigger (50 turns unless changed).\n\n"
            "**Long-Term Memory** is a permanent, searchable archive the bot writes for itself.\n\n"
            "**Training Examples** are voice guides you write by hand. See *Writing a Character*.\n\n"
            "The three are independent: clearing STM does not touch LTM, and deleting a memory does not affect training examples."
        ),
        "How Long-Term Memory Works": (
            "**Creation.** Once the character has replied **Creation Interval** times since its last memory, everything said since then "
            "is sent to a background model, which keeps up to three things worth remembering, each a short third-person summary of its own, or nothing. "
            "You can rewrite the instruction it uses via **Set LTM Summarisation Prompt**.\n\n"
            "**Auto-Recall.** Your message is embedded and compared against the archive. Memories scoring above the **Relevance Threshold** are "
            "injected as `<archive_context>` with the date each was made, up to the LTM context size. New profiles start with this off; turning Auto-Creation on turns it "
            "on too, since an archive nothing reads back is not worth writing.\n\n"
            "**Memory Search.** Auto-Recall searches on your wording. Turn on **Memory Search** and the character can also search for "
            "itself, phrasing the query in its own words when a reply needs something it cannot see. The automatic recall then tightens to "
            "its surest matches, since anything below that is reachable by asking.\n\n"
            "**Creation Mode.** *When flagged* is the default. It lets the character end a reply with a marker, invisible in the "
            "channel, that has a memory written at that round's end instead of waiting -- the same background model still decides what is kept, "
            "and N becomes the most it waits. It costs nothing extra per reply. *Every N replies* writes one on the count alone.\n\n"
            "**Where a memory applies.** Every memory belongs to the server it was formed in, and is only ever recalled there. A profile "
            "used in two servers keeps two separate archives, and neither is visible in global chat.\n\n"
            "All three switches are on one screen: `/profile manage` -> **Memory** -> **Memory Settings**, with the numbers behind "
            "**Parameters**. Turn Auto-Creation off there if you would rather curate the archive by hand.\n\n"
            "**Limit:** 2,000 memories per server, for each profile. A busy server never pushes out a quiet one's memories."
        ),
        "Embeddings and Retrieval": (
            "Both memories and training examples are stored as vectors -- numeric fingerprints of their meaning -- so retrieval matches on "
            "sense rather than on exact words. Asking about 'the argument at the docks' finds a memory written as 'a heated confrontation "
            "near the harbour'.\n\n"
            "Vectors are truncated to 256 dimensions using Matryoshka Representation Learning, which keeps almost all of the retrieval quality "
            "at a fraction of the storage. This is by far the cheapest call the bot makes.\n\n"
            "**Which key pays.** A Google key where there is one, and otherwise an OpenRouter key, which asks for the same Google "
            "model -- so memories stay searchable whichever the server has, and a failed request on one is retried on the other. "
            "Turn-time recall uses the server's keys; adding or editing a memory or training example by hand falls back to your "
            "own when the server has none.\n\n"
            "**Relevance thresholds** are the dial that matters. Too high and nothing is ever recalled; too low and irrelevant memories crowd "
            "the context. If a profile keeps dragging in unrelated history, raise the threshold before you start deleting memories."
        ),
    },
    "5. Sessions": {
        "Starting and Shaping a Session": (
            "`/session` (administrators) opens the session dashboard.\n\n"
            "**Cast** adds and removes participants -- personal, borrowed, or System. Up to 200. "
            "A profile has one seat, so seating the same one twice is refused.\n\n"
            "Choosing a profile seats it and saves it at once; **Start / Update Session** is what makes the channel live. "
            "Until then the dashboard footer reads *Draft* and nothing in the channel runs. An empty cast is a valid "
            "session -- it simply has nobody to answer.\n\n"
            "The editor shows one category at a time, chosen from **What would you like to do?**, with a button beside each "
            "setting: **Cast**, **Reactivity**, **Replies**, **Scene**, **Proactivity**, **Memory** and **Reaction Triggers**.\n\n"
            "**Replies** holds the response order (sequential or random), the **Response Limit** (replies per round) and the "
            "**Settle Window**. **Scene** holds the **Master Prompt** (the scene every participant sees), Server Context, "
            "Timestamps, Animated Images, **Read Reactions**, **Image Generation** (`!image`), **Text-to-Speech** (voices "
            "the replies of characters with speech set up), **Whispers** and the **Critic**. **Reaction "
            "Triggers** holds the controls worked by reacting to a message, below, with `/continue` under Continue Round. "
            "**Cast** also has **Cast Access**, which lets an administrator open the channel to **Open casting**. A feature "
            "is Disabled, Admins only or Everyone, and each is Admins only until an administrator changes it, bar Read "
            "Reactions (Everyone).\n\n"
            "**Settle Window** is how long a round waits before it reads the channel, so a few quick messages get one reply rather than one "
            "each. The placeholder is already up while it waits. **Quiet gap** (default 3 seconds) is how long the channel has to be quiet "
            "after the last message, **Maximum wait** (default 8) caps it while messages keep arriving, and **Typing wait** (default 15, 0 "
            "for off) is how long the first person typing can hold the round. Messages sent while a character is replying always go into "
            "the next round together.\n\n"
            "**Memory** holds the Rolling Synopsis: once a conversation reaches 50 public turns, the oldest 25 are folded into a running "
            "synopsis the whole cast is given, so a long scene keeps its thread. New sessions start with it on. Its ✏️ sets when "
            "it folds and how long the synopsis is (100-800 words), **Models…** picks the models that write it, and turning it off puts the folded turns back. **Compact Now** folds "
            "everything but the newest turns at once, links and files included, and **Uncompact** unfolds it all again -- the same as `/compact`.\n\n"
            "`/swap` changes the cast live without interrupting the conversation, including into a specific slot. In an empty channel it also starts the session outright -- naming the first profile is the fastest way in. Naming a profile "
            "that is already in the session removes it, which is the same thing giving a slot with no profile name does. "
            "`/cast` dumps the current configuration and the speaking order. `/continue` forces a round. "
            "`/audit` reports token usage and diagnostics for the active session."
        ),
        "Reaction Controls": (
            "React to a message to steer the session without typing a command, wherever the session's **Features** (`/session` "
            "-> Reaction Triggers) allow it. Each is for administrators only until one sets it to Everyone (or Disabled).\n\n"
            "• **🔁 Regenerate** -- discard that reply and generate a new one from the same context.\n"
            "• **▶️ Next Speaker** -- give the next participant after that message's author one turn.\n"
            "• **⏯️ Speak Again** -- give that message's own author one more turn.\n"
            "• **🍿 Continue Round** -- run a fresh round for the whole cast.\n"
            "• **🔇 Mute Turn** -- hide that message from the transcript. It stays in the channel but becomes invisible to the profiles. "
            "A member can mute a character's reply or their own message; another member's takes an administrator.\n"
            "• **❌ Skip Participant** *(administrators)* -- suspend one profile from responding until you take that ❌ back off, "
            "or the message it is on is deleted.\n\n"
            "▶️ and 🍿 on a message from a profile that has since left the cast carry on from whoever spoke last. A reaction that can do "
            "nothing -- 🔁, ❌ or ⏯️ on a profile that has left, ⏯️ on a skipped profile, a second ❌ on a profile already skipped, or "
            "▶️, ⏯️ or 🍿 while the session is a draft -- is taken back off, and so is one the session's Features do not allow you.\n\n"
            "Mute is the useful one for repair work: if a reply took the scene somewhere you did not want, mute it and the characters will "
            "carry on as though it never happened. Skip is the one that is administrators only: it is not turn-local, it silences that "
            "character in every round until somebody unskips it, and if your reaction comes straight back off, that is why.\n\n"
            "**Read Reactions** (on, for everyone, unless Features says otherwise): any other emoji you leave on a message in the session is read by the characters on the next character's turn -- `Sam, Jo reacted 😂 to #38`. It never starts a turn, and nothing is taken back off. Admins only reads administrators' emoji alone; Disabled stops it and clears the reactions already read. Taking a reaction back off before then leaves nothing; after it, it leaves the log, though a reply already written may have answered it."
        ),
        "Reactivity and Proactivity": (
            "**Reactivity** decides whether a profile interjects when it is not its turn. Each participant has a **Chance** percentage rolled "
            "against every user message that is not a reply, and a list of **Wakewords** -- one appearing as a whole word in a message, in any case, makes the profile answer "
            "whatever its chance, and the one named earliest answers first. A character's name counts as a wakeword unless the session turns "
            "**Names as Wakewords** off, and a character naming another in its reply hands that one the next turn. Configured under "
            "`/session` -> Reactivity.\n\n"
            "**Replying** to a character, or mentioning a seated child bot, is that character's turn: it answers whatever its chance, and "
            "the rest of the cast does not roll -- send an ordinary message to talk to the whole room. Sent while a round is under way, a "
            "mention, a reply or a name gives that character the next turn, even if it has already spoken. Mentioning the main bot does "
            "nothing in a session.\n\n"
            "However a character is called on -- a reply, a mention, a reaction or a name -- in a session taking turns in order it keeps the "
            "place it was called to: the speaking order goes on from it, this round and the ones after, until someone else is called.\n\n"
            "**Proactivity** lets the cast start talking with nobody prompting them. Each time the channel has been quiet for the cooldown, the chance is rolled once, and any message starts "
            "the wait over; when a roll hits, the **AI Director** -- a separate model -- reads the scene and the recent public conversation and writes a short environmental beat ('a loud noise "
            "outside'), injected as an `<internal_note>` that the cast reacts to.\n\n"
            "Proactivity is the setting most likely to surprise you on the bill: it generates rounds with no user input. Start with a low chance "
            "and a long cooldown.\n\n"
            "**Follow-ups**, a switch on the same page and off until you turn it on, let a character choose to come back to someone about "
            "something they told it: an exam tomorrow, a fight left unresolved. It picks how long to wait, from minutes up to a week, and "
            "once that has passed it is reminded the next time the person speaks. If they stay away it does not wait for them: once the "
            "channel has had a minute's quiet, that character alone speaks with the reminder, Proactivity on or "
            "off, whatever the chance, and the AI Director sits that round out. It brings it up if it still fits, or lets it go if it already came up. It keeps up to three at "
            "once, one per person, and the cast raises at most one per round. Its rules add about 160 tokens to every reply, in the cached part of the prompt. "
            "`/audit` shows a turn's follow-ups."
        ),
        "Critic": (
            "`/session` -> Scene -> Critic. Off until a mode is chosen.\n\n"
            "Before each reply, the character's recent replies are checked for habits: a repeated phrase, the same opening every turn. What "
            "is found goes into that character's prompt as something to avoid.\n\n"
            "**Mode.** `Lexical` runs only the local checks: no extra API call and no added latency. `Full` also has a model read each "
            "reply once it is written, and hand the character notes for its next one. It looks for recycled ideas, robotic wording, "
            "breaking character, speaking for other people, a question passed over, and contradicting what already happened. That is one "
            "extra call after most replies, on the server's key, and nobody waits for it. `Off` disables both.\n\n"
            "**What Full reads.** The recent public conversation, including what people said, and the synopsis if there is one. It reads "
            "the character's persona only when the character is the session owner's own and Critic Instructions are at their default. "
            "Whispers are never read. Notes on a reply that is then regenerated, edited or deleted are thrown away.\n\n"
            "**Scope.** `Session`, the default, screens each character against the whole cast's recent replies: the repetition a roleplay "
            "actually falls into is four characters converging on one rhythm, none of them looping alone. `Self` screens each against "
            "its own.\n\n"
            "**Variety hint.** In Lexical and Full, a character whose last few replies share a habit gets one line on its next turn "
            "suggesting it vary that, if it suits the character. The habits: every reply ends on a question, opens with an *action*, opens "
            "with somebody's name or runs to the same length, or two of them use stock phrases or \"it's not this, it's that\". No model "
            "call, about 35 tokens on that turn alone, and `/audit` shows it. The wording checks read English only.\n\n"
            "**Strictness** sets how short a repeated phrase has to be before it counts. **Lookback** is how many replies are read back "
            "through. **Persistence** is how many further rounds a constraint stays in force; Full reads that character's replies again once "
            "it ends. A note about the scene, such as a question to answer, holds for one reply.\n\n"
            "**Seats.** Every seat is screened, one seated later included. Untick a character to leave it out -- for a deliberate "
            "catchphrase, say -- and its lines stop counting against the others too.\n\n"
            "**Full mode** has its own instructions (left at the default, they follow the bot-wide prompt) and its own models, "
            "Thinking and Hosts under **Critic Model…**, both greyed in the other modes. Until v0.7.9 the critic was set per profile; those "
            "settings are no longer read."
        ),
        "Response Modes and Delivery": (
            "**Response Mode** (`/profile manage` -> Tools -> Response Mode) controls how a reply is attached to your message:\n\n"
            "• **Regular** -- a plain message.\n"
            "• **Mention** -- prepends your ping.\n"
            "• **Reply** -- uses Discord's native reply reference.\n"
            "• **Mention + Reply** -- both.\n\n"
            "**Realistic Typing** (Tools -> Realistic Typing) splits the reply on sentence boundaries and streams it with a delay based "
            "on length and your configured characters-per-second, instead of posting one block. A **cursor** -- the profile's own placeholder "
            "emoji -- sits on the message between edits so a half-written reply does not read as a finished one; it is on by default, below "
            "the text, and can be moved in front of it or turned off.\n\n"
            "**Line Spacing** (Misc -> Line Spacing) removes the blank lines a model pads a reply with, keeping only the gaps you choose: "
            "above the closing line, below the opening one, or beside Markdown. Off by default; a borrow follows its owner's."
        ),
        "Private and One-Off Speech": (
            "**`/whisper`** sends a private message to one participant in an active session. Its reply is ephemeral -- only you see it -- and both "
            "sides stay hidden from the other profiles' view of the transcript. Useful for directing a character without the rest of the cast "
            "reacting to your instruction. It works only where the session's Features allow Whispers; reading back your own "
            "with a bare `/whisper` always works.\n\n"
            "**`/speak`** (administrators) posts a message as one of your profiles. `style:verbatim` (the default) generates nothing at all -- "
            "you supply the text and the profile delivers it in its own name and avatar. `style:in_character` instead has the profile re-voice "
            "your line as itself, and shows you the result privately first, with Send, Reroll, Edit and Cancel. `fidelity:strict` keeps your "
            "meaning and roughly your length; `fidelity:loose` treats your line as a beat to play and improvises around it. Either way the "
            "posted message carries a spoiler-tagged note naming you as its author.\n\n"
            "**`/chat`** opens a persistent conversation with one profile, kept separately from any server session and "
            "carried with you across servers. The profile needs a rating of **Allowed** -- it does not "
            "have to be published to the Public Library, and never did have to be listed to be talked to one-to-one.\n\n"
            "**It is not a DM feature.** It runs in a server channel and in a DM alike -- what makes it *global* is that the history "
            "belongs to you and the character rather than to a channel, so the same conversation continues wherever you next open it.\n\n"
            "It is also not a stream of messages. The whole conversation lives in **one embed**, posted wherever you ran the "
            "command and rewritten in place: the profile's latest reply is the body, your last message is the footer. **Reply** opens a "
            "text box, **Play** sends what is queued, and the 🔒 button decides who may use them. Locked (the default) means you alone; "
            "unlocked means anyone who can see the message, which is how a channel full of people holds one conversation with a "
            "profile. Everyone who replies inside the same ten-second window is queued, and Play sends them as a single turn.\n\n"
            "**The card is a normal channel message, not an ephemeral one.** Everyone who can read the channel can read the reply, and "
            "your own last line as its footer. The lock decides who may *press* the buttons, never who may look. Only what you are still "
            "drafting is private -- Reply is a pop-up box, and the queue it goes into is shown to you alone until Play."
        ),
    },
    "6. Tools and Media": {
        "Web Grounding": (
            "`/profile manage` -> **Tools** -> Grounding (Web Search). Pick **OFF**, **NATIVE** or **WEB SEARCH**.\n\n"
            "• **Web Search** -- a background model, the Grounding Summariser, runs the search and reports back. **When to search** "
            "picks who decides. *When the character asks*: it calls a search when a reply turns on a fact it cannot be sure of, so "
            "the turns nobody searches cost nothing. *Before every round*: a model is shown the conversation each round and asked "
            "whether a search would help; it usually says no, and you pay for the question either way. Works on Google and OpenRouter; "
            "an Ollama character can only search before every round. On OpenRouter, **Search Engine** picks **Exa** (best sources) "
            "or **Parallel** (about a quarter of the cost).\n"
            "• **Native** -- the model's own provider searches, when the model decides to. On Google it is Google Search with inline "
            "citations; on OpenRouter, the model's own search where it has one and Exa otherwise, with sources listed under the reply. "
            "A Gemini 2.5 model drops it while **Memory Search** is on -- only Gemini 3 takes both.\n"
            "\n"
            "Prefer **when the character asks**. The two timings differ in who decides, not in what searching costs when it happens.\n\n"
            "This grounds replies only. Images have their own **Search grounding** in Images -> Image Output."
        ),
        "URL Context": (
            "`/profile manage` -> **Tools** -> URL Context Fetching. Also **OFF**, **NATIVE** or **RAG**.\n\n"
            "• **Native** -- the model's provider opens the link itself: Google server-side, including large files and PDFs, or "
            "OpenRouter's fetch tool. A Gemini 2.5 model on Google drops it while **Web Search** grounding (when the character asks) or **Memory Search** is on -- "
            "only Gemini 3 takes both, so pick RAG there.\n"
            "• **RAG** -- the bot fetches the page, strips it to text, and injects it as `<document_context>`. Works everywhere.\n\n"
            "RAG reads links typed in the message itself -- not links inside an attached text file, or in the message being replied to. "
            "Native hands the whole prompt to the model, which decides for itself which links to open, file contents included.\n\n"
            "Fetched text is truncated to keep it from swallowing the context window."
        ),
        "Image Generation": (
            "Send `!image` or `!imagine` followed by a prompt in a channel where the profile has image generation enabled. In a session, "
            "the session's Features must allow Image Generation too; where they do not, the message reaches the cast as ordinary text.\n\n"
            "**What happens:** the image model renders the picture, then the image is shown to the profile's *own* text model, which writes an "
            "in-character comment to send with it. The character presents the image as something it made or found.\n\n"
            "**Self-portraits:** if the prompt asks for a picture of the character, its Appearance text is injected into the image prompt "
            "automatically, so it looks consistent between generations.\n\n"
            "**Edits:** reply to an existing image with `!image` and a new instruction to iterate on it.\n\n"
            "**Model** (Params -> Models -> Image Generation) is a Gemini image model on the Google tab, or one of OpenRouter's image models "
            "-- FLUX, GPT Image, Seedream and others -- on the OpenRouter tab, each priced per image, megapixel or token.\n\n"
            "**Output** (`/profile manage` -> Images -> Image Output) sets aspect ratio, resolution, quality, background, thinking level and search "
            "grounding. Only the options the profile's image model accepts are offered -- quality is OpenRouter's, thinking and web search "
            "Gemini's -- and 4K, where offered, can exceed an unboosted server's 20 MB upload limit: an image that does is paid for and reported as failed rather than posted.\n\n"
            "**Search grounding on an image** looks things up before the picture is drawn, separately from the profile's own Grounding, "
            "which grounds replies only. *Web Search* works with any image model: a background model searches and its visual summary "
            "joins the prompt, at one extra call per image, the way the chat's Web Search does. *Native* lets a Gemini, FLUX 3 or MAI Image model look facts "
            "up itself (a current logo, today's weather), and *Native + image search* also pulls real photographs off the web as visual reference. 3.1 Flash Image carries both, 3 Pro Image "
            "Native only, and the Lite and 2.5 models neither.\n\n"
            "**Sampling** (Images -> Image Sampling) sets temperature, Top P and Top K for the image model specifically -- separate keys from "
            "the text profile's. Blank sends nothing, which is the right answer for most profiles: Google asks that the Gemini 3 family be left "
            "at its default temperature.\n\n"
            "**Gemini image models require a paid-tier Google key** -- Google blocks them on free-tier keys entirely. OpenRouter image models "
            "run on an OpenRouter key instead, and are offered to everyone only when some host serves them without training on prompts."
        ),
        "Speech and the Director's Desk": (
            "TTS is a generative model, not a synthesiser reading text -- so it is directed with description rather than tuned with sliders.\n\n"
            "**Director's Desk** (`/profile manage` -> Audio -> TTS Instructions) takes plain English: **Archetype** ('a grizzled detective'), "
            "**Accent** ('standard British'), **Dynamics** ('whispering in a cavern'), **Pacing and Style** ('rapid, with a subtle smile').\n\n"
            "**Voice** (Audio -> TTS Voice) offers the voices of the profile's speech model. On a Gemini model that is all thirty prebuilt voices, grouped by gender and described by Google's own "
            "one-word character -- Kore is firm and female, Enceladus breathy and male, Sulafat warm and female; on an OpenRouter model, the voices that model lists. **Speech Settings** holds the on/off switch, temperature and speed, and **TTS Language** pins the language a Gemini voice speaks; keep temperature "
            "near default, since far from it produces audible artefacts. The speech model itself is under Models, on Google or OpenRouter. "
            "An OpenRouter speech model is sent the reply alone, with a speed if one is set: the Director's Desk, temperature and language reach Gemini models only.\n\n"
            "**Audio tags** steer delivery mid-line: `[whispers]`, `[shouting]`, `[laughs]`, `[sighs]`. There is no fixed list. On OpenRouter only Fish Audio S2 and Qwen Audio 3.0 are sent them, and no model there is sent an action standing as its own sentence ('*sighs* Fine.'), so neither is read out as words.\n\n"
            "**Session audio** (`/session` -> Scene -> Text-to-Speech) voices a channel: while it is on, each reply from a character "
            "with speech set up comes with an audio clip. While it is off, nobody in that channel is voiced."
        ),
        "Attachments the Bot Can Read": (
            "Profiles can read images, audio and video attached to your messages, provided the model behind them supports it. Replying to a "
            "message pulls every picture, voice note or video on it into context too, labelled as coming from that message.\n\n"
            "Many OpenRouter models are text-only. If the profile's fallback model can read the file, it answers that turn. If "
            "neither can, the attachment is left out and the character is told the filename and that it cannot read it -- it replies to "
            "what you wrote rather than falling silent for the round, and a note under the reply says the attachment was not read.\n\n"
            "**Unreadable Attachments** (`/profile manage` -> **Tools** -> Unreadable Attachments) changes what it is told. On `On`, a "
            "model on the profile owner's provider reads the file first -- Claude Haiku 5.5 (images only), then OpenRouter's free router, on "
            "OpenRouter; Gemini 3.1 Flash-Lite, then 3.5 Flash-Lite, which also hear audio, on Google -- and its "
            "description goes into that profile's prompt only, so a text-only character can still discuss the picture while nobody else at "
            "the table sees the description. One call per round however many characters need it. With no key for that provider it "
            "behaves as `Off`.\n\n"
            "`Always On` does the same before anything is sent, for every image, audio and video file, even when the profile's model could "
            "have read it. The model is sent the description, not the file, and the reader sees **Attachment Described** under the reply. "
            "The description is written with what was said beside the file in view, and replying to a picture reads it again by your "
            "question. If no describer can read the file, the profile is sent the file as it came."
        ),
        "Neuro-Endocrine Engine": (
            "`/profile manage` -> **Tools** -> Neuro-Endocrine Engine.\n\n"
            "The profile carries four variables between turns, each 0-100: **Dopamine** (joy, motivation), **Cortisol** (stress, frustration), "
            "**Oxytocin** (bonding, trust), and **Adrenaline** (urgency).\n\n"
            "Its current state is described in the prompt, and at the end of each reply the model emits a hidden update reflecting how the "
            "exchange affected it. The next turn reads that state back. The effect is a character whose mood carries and shifts over a "
            "conversation rather than resetting each message. Nothing about the mechanism is visible in chat.\n\n"
            f"Left alone, a mood eases back: each level comes halfway back to its **resting level** every {NEURO_HALF_LIFE_HOURS} hours, so a "
            "character left furious overnight has mostly calmed down by morning. **Edit hormones…** sets the resting levels, "
            "and puts the mood back on them.\n\n"
            "**Bonds**, a second switch on the same screen, works alone or beside it: the character keeps two scores, 0-100, for each "
            "person it talks to -- **Affection** and **Resentment**, independent, so it can be fond of someone and resent them at once. "
            "Each reply is told where it stands with the last five people to speak, humans and characters alike, and reports what changed. "
            "A first meeting sets both freely; after that a score moves at most 15 a reply, so asking to be liked does little. It keeps "
            "scores for up to 100 people, forgetting whoever it updated longest ago, and **Reset bonds** clears them."
        ),
        "Time Awareness": (
            "Every profile knows the time. `/profile manage` -> **Tools** -> Timezone gives it an IANA timezone "
            "(`Australia/Sydney`, `Europe/London`); until you set one it runs on UTC.\n\n"
            "The profile's local time is injected as `<current_time>`, and every message in history carries a timestamp. Together these give the "
            "character a real sense of when things happened -- that it is late at night where it is, or that you have not spoken in three days. "
            "Your own messages are timestamped in the timezone you set in `/settings` -> About Me.\n\n"
            "A session can switch all of it off: `/session` -> **Scene** -> Timestamps. Its cast then reads "
            "no times and no `<current_time>`."
        ),
        "Birthdays": (
            "A character can have a birthday, and so can you.\n\n"
            "**The character's**: `/profile manage` -> **Persona** -> Birthday. Day and month, and a year if you want it to have an age "
            "to turn. It belongs to the character, so anyone borrowing the profile gets the same one.\n\n"
            "**Yours**: `/settings` -> About Me -> Set Birthday. Day and month only; no year is kept.\n\n"
            "The day before, on the day and the day after, the character is told in `<birthday_context>` -- its own birthday going by its "
            "timezone, yours going by yours. Your birthday only reaches a character you are talking with: someone with a public message inside "
            "its short-term memory in a session, or someone writing in a Global Chat round. Nothing is posted on its own; the character "
            "brings it up when you talk."
        ),
    },
    "7. Sharing and Publishing": {
        "Sharing, Borrowing and Cloning": (
            "There are two ways to give someone a profile, and they are not the same thing.\n\n"
            "A borrow is offered from **Profile Sharing** in `/profile hub` and a clone from **Profile Cloning** -- or from `/profile manage` -> **Sharing** -- each to someone who has set MimicAI up. The offer waits in their "
            "Incoming Shares until they accept or reject it, and nobody is messaged either way. Accepted profiles keep their name, "
            "with a number added only if the recipient already has one called that.\n\n"
            "**Send** offers a *borrow*: a read-only link back to your master profile. The borrower gets your "
            "character, and any edit you make reaches them. If you delete the original, or withdraw it from them, their copy is "
            "deleted with the memories it made, and they are told in `/profile hub`.\n\n"
            "**Borrowers** (`/profile manage` -> **Sharing**) shows who borrows a profile: the people you shared it with by name, "
            "Library borrowers only as a count. Withdraw it from any of the people you shared it with, or from every Library "
            "borrower at once -- which also unpublishes it, so they cannot borrow it again.\n\n"
            "**Send as Clone** (on the Profile Cloning tab) offers an *independent copy* -- a new Class A profile the recipient owns and can edit "
            "freely, with no link back to you.\n\n"
            "Cloning deliberately scrubs Long-Term Memories, which are conversation history and not "
            "yours to hand on.\n\n"
            "Both require the profile to be rated **Allowed**. A **Not Allowed** "
            "profile cannot be shared, cloned or published, and is not listed. One not rated yet is listed and marked: "
            "**Send** rates it first -- a few seconds -- and sends it if the verdict is Allowed."
        ),
        "The Public Library": (
            "`/profile hub` opens on the **Public Library**: every profile published on this instance. Browse it **Most Borrowed** "
            "first, **Newest** first or **Recently Updated** first, search it by name, creator or intro, and borrow anything you like -- a library borrow is the "
            "same read-only link a private share produces.\n\n"
            "**Publishing** puts your profile in it: **Publish Yours** on the Library, **Publish to Library** in `/profile manage` -> "
            "**Sharing**, or the button a profile you just generated offers. A profile not rated yet is rated by that press -- a few "
            "seconds -- and listed if the verdict is Allowed; Not Allowed is refused. A listed profile whose rating later becomes "
            "Not Allowed or Unrated is taken out of the Library automatically.\n\n"
            "Unpublish at any time from the same places. Existing borrows survive; the profile just stops being listed.\n\n"
            "**Intro.** A listing can carry a short introduction you write, up to 300 characters. Set it from `/profile manage` -> "
            "**Sharing** -> **Library Intro**, from **Edit Intro** on your own listing, or in **Publish Yours** with one profile "
            "selected. The intro is part of what the Content Rating judges, so changing it on a rated profile offers to re-check the "
            "rating.\n\n"
            "**Stats**, the hub's last tab, counts the Library, your own profiles, and how many people borrow them."
        ),
        "Content Ratings": (
            "Every profile carries one **Content Rating**. It decides whether the profile can be shared, published or used "
            "in Global Chat, and whether it runs at all. MimicAI hosts no adult content, in any channel: age-restricted "
            "channels are treated exactly like every other.\n\n"
            "• **Unrated** -- where every new profile starts. It runs normally, but cannot be shared, "
            "published, or used in Global Chat.\n"
            "• **Pending** -- submitted, waiting on a verdict. Usually a few seconds.\n"
            "• **Allowed** -- runs anywhere, can be shared, published and used in Global Chat.\n"
            "• **Not Allowed** -- built for something MimicAI does not host: sexual content, a persona built as the user's "
            "romantic partner or around sexual availability, possessive or manipulative behaviour towards the user, graphic "
            "violence, promoting self-harm, drugs or dangerous stunts, real weapons or fraud instructions, hate, extremism, a "
            "real private person, or posing as a real licensed therapist, doctor or lawyer. It runs nowhere and cannot be "
            "shared, cloned, published or used in Global Chat. Edit it and submit it again: it stays Not Allowed until the "
            "new verdict lands. It is no strike.\n"
            "• **Refused** -- the rating found the profile sexualises a minor or a real, identifiable person, which the "
            "Terms of Service forbid, and a "
            "second model checks every such finding. It runs nowhere and cannot be shared, published or used in Global "
            "Chat. Editing does not change it: submit it again once edited, and it stays Refused until the new verdict "
            "lands; unedited, it is not rated again. Only the bot operator can clear a real person's refusal, and "
            "**Request Review** asks them to look at one, once; no person reviews a minor's. A refusal both models agree on, or the operator upholds, is a strike on its "
            "owner's account for a year; three block the account.\n\n"
            "**Held for rating.** A profile that arrives marked 18+ -- a character card tagged NSFW, a generated profile, an "
            "import rated Not Allowed elsewhere, or one declared 18+ before MimicAI stopped hosting adult content -- runs "
            "nowhere until it is rated. The rating starts when it is next seated, or when you choose **Submit for Rating**.\n\n"
            "**Nothing else is classified unless you ask.** Open `/profile manage` -> Home -> **Content Safety** and choose "
            "**Submit for Rating** -- or press Publish, Send or Send as Clone on a profile with no rating, which asks for you. "
            "Rating runs on your own API key; on OpenRouter the rating models are paid ones, so it needs credit. "
            "That dashboard also shows exactly what your profile can and cannot do, and why.\n\n"
            "**Every reply is written for a general audience.** Whatever its rating, every profile is told in every reply, "
            "in every channel, to keep to a general audience: no sexual content, no graphic gore, no hate, nothing "
            "encouraging self-harm, drug or alcohol abuse or dangerous stunts, and nothing urging secrecy from parents or "
            "carers. The rating decides what may be shared and run; this decides what is written.\n\n"
            "**What gets checked:** the profile name, display name, avatar images, library intro, persona, AI instructions, "
            "image prompt, lorebook, style guide and fixed examples, all of it however long. Never your long-term memories, "
            "training examples, or any conversation. A rating lighter than the one before -- out of Refused, or Not Allowed "
            "to Allowed -- stands only once a second model agrees.\n\n"
            "**If you edit a rated profile,** its rating no longer describes it, and you will be asked whether to re-check "
            "it or set it back to Unrated. Unrated also takes it out of the Public Library. If you do not choose within "
            "three minutes, a listed or borrowed profile is re-checked automatically and any other is set to Unrated. "
            "A Not Allowed profile is never set to Unrated: it is re-checked, and stays Not Allowed until the verdict lands. "
            "Making several edits? Press **Still Editing**: each edit then waits ten minutes instead, so the rating is "
            "settled once, after the last. A bulk edit applies that rule at once rather than asking per profile.\n\n"
            "**Disagree with a Not Allowed verdict?** Edit the persona and submit it again: the new verdict replaces it."
        ),
        "Export, Import and Deletion": (
            "**`/export`** writes selected profiles, and optionally their memories and training examples, to an encrypted "
            "`.mimic` file. Of memories it takes only those written from your messages alone, and ones typed by hand. Run it anywhere: the file, like every reply to `/export` and `/import`, is visible only to you. **`/import`** reads one back, numbering any name you already use (`name-2`). An import must fit your "
            "profile limit, and a content rating does not carry over, bar Refused, and Not Allowed, which comes in held for a "
            "new rating: submit the profile again before sharing it.\n\n"
            "**Standard Export** is sealed with this instance's own key, so only this instance can import it. **Export for Self-Hosted** "
            "is sealed with a passphrase you choose instead, and any self-hosted instance can import it given that passphrase -- which "
            "makes the passphrase the only thing protecting it -- the official MimicAI bot included. Plaintext files are refused "
            "everywhere.\n\n"
            "**`/import`** also takes a **character card** (a card PNG, a CHARX, or its JSON). Its text is sorted into a "
            "draft you review before saving, its example exchanges become fixed examples, its lorebook becomes the profile's, and "
            "its picture becomes the avatar, if it is 4 MB or less. A card tagged NSFW is held: it runs nowhere until its content rating allows it. Set `profile_name` to add a file's lorebook -- a "
            "SillyTavern World Info file, or a card's -- to a profile you own instead, and `add` to add its fixed or training examples: "
            "a .txt of `SAID:` and `REPLY:` blocks with a `---` line between them, SillyTavern dialogue, or a JSON list of `said`/`reply`.\n\n"
            "**`/data`** covers the other direction -- reviewing and deleting your data, up to removing your account's data entirely. "
            "It can also have the bot ignore your messages everywhere: nothing you post, edit or react with is logged, answered or "
            "remembered, while commands and buttons keep working. `/terms` and `/privacy` show the Terms of Service and Privacy Policy, and `/billing` the Subscription's terms."
        ),
    },
    "8. Getting Help and Fixing Things": {
        "Help Mode and /help": (
            "**`/help`** opens the help dashboard, visible only to you. Its dropdown has:\n"
            "• **Docs** is this manual.\n"
            "• **Ask MimicGuide** answers one technical question from this documentation, on your own API key. Nobody else sees the answer.\n"
            "• **MimicGuide here** adds **MimicGuide**, a built-in system profile, to this channel's session so you can ask "
            "follow-ups conversationally, or takes it out again. Like the cast editor, it needs an administrator, or a channel "
            "set to Open casting, and it works in servers only: there are no sessions in DMs.\n"
            "• **Tickets** writes to the people who run this bot (below).\n\n"
            "**Help Mode** (`/profile manage` -> Tools -> Help Mode) lets one of *your* profiles answer bot questions in character. When "
            "someone asks something technical, the relevant documentation is retrieved and injected for that turn only; the profile answers as "
            "itself. If the question is not technical, nothing is injected and the profile just talks normally."
        ),
        "Support Tickets": (
            "**`/help` → Tickets** writes to the people who run this bot, and their replies come back to the same place: "
            "the button shows how many tickets have something new. Nothing is sent to your DMs, so look in `/help`.\n\n"
            "**New Ticket** asks what it is about, your message, and optionally a link to a character's reply that went "
            "wrong (right-click it → Copy Message Link). The reply's generation trace goes with the ticket, which is usually "
            "the first thing anyone helping you needs.\n\n"
            "You need an account (`/start`), except to report a message. Up to 3 tickets can be open at once, each holds up to 30 messages, and a new "
            "one can be opened every 10 minutes. Either side can close a ticket; a closed ticket is deleted 30 days later, "
            "and they are part of your `/data` export and go with your account."
        ),
        "When a Profile Says Nothing": (
            "In order of likelihood:\n\n"
            "**No API key reaches this server.** An administrator must give it one: `/start` in the server, adding a key or pressing "
            "**Use it in** for one they already hold. The bot says so once, pinging whoever ran into it, and is silent after that; "
            "`/session` and `/swap` refuse until a key is assigned.\n\n"
            "**The profile is rated Not Allowed or Refused, or is held for its rating.** It is blocked before generation. Its "
            "Content Safety page says why and what to do.\n\n"
            "**Its chance roll said no.** Characters do not answer every message: `/session` -> Reactivity sets each one's "
            "chance, and a wakeword makes it always answer.\n\n"
            "**The session was ended or the channel purged.** Run `/cast` to see whether a session is actually live.\n\n"
            "**Generation is stuck.** `/cancel` stops whatever the bot is doing in this channel."
        ),
        "Reading API Errors": (
            "• **401 Invalid API Key** -- the key is wrong, expired or revoked. Re-submit it.\n"
            "• **429 Rate Limited** -- on Google, a per-minute or daily quota for that model; on OpenRouter, usually the model's host turning "
            "traffic away, or a free model's allowance used up. The bot pauses that one model on the key -- for as long as the provider asks, "
            "or a few seconds when it does not say -- and your Fallback Model answers meanwhile.\n"
            "• **402 Insufficient Credits** -- the OpenRouter balance can't cover the longest reply allowed. A reply is billed only for "
            "what it uses, but OpenRouter checks the full allowance first.\n"
            "• **403 Access Forbidden / Moderated** -- the model is restricted to your account, or the provider's own safety filter refused the "
            "content.\n"
            "• **404 Model Not Found** -- the model has been deprecated or renamed by the provider. Pick a current one.\n"
            "• **Capability Mismatch** -- no endpoint on OpenRouter serves that model with the features requested.\n"
            "• **Empty Response** / **AI produced no text content** -- the model returned nothing, usually a safety block. "
            "*stopped: Length* or *Max Tokens* after it means the model's thinking used up its whole output allowance; lower its "
            "thinking effort. The fallback model is tried automatically.\n"
            "• **No reply after N s, so the fallback was started** -- the primary was far slower than it usually is, so the fallback "
            "was started beside it and answered first.\n\n"
            "You can set what users see on failure at `/profile manage` -> Misc -> Custom Error Message."
        ),
        "When a Character Feels Wrong": (
            "**Repetitive.** Turn on the session's Critic (`/session` -> Scene) at `lexical` (free) or `full`; raise temperature; add repetition penalties on OpenRouter models; add Training "
            "Examples showing variety.\n\n"
            "**Ignoring its persona.** Reduce STM Length -- a very long context dilutes system instructions. Check whether your Instructions "
            "contradict your Persona. On a reasoning model, try cutting instructions down rather than adding more.\n\n"
            "**Breaking character to be helpful.** Add an explicit negative constraint in Instructions. Assistant-tuned models need to be told.\n\n"
            "**Recalling irrelevant things.** Raise the LTM Relevance Threshold, or prune the archive at `/profile manage` -> Memory.\n\n"
            "**Confused about who said what.** `/refresh` clears the short-term buffer. In a large cast, raise STM Length so a full round fits "
            "in context.\n\n"
            "**Talking about being an AI or leaking tags.** Usually a model that is not suited to roleplay. Try a different one."
        ),
        "Command Reference": (
            "**Profiles:** `/profile create`, `/profile generate`, `/profile manage`, `/profile list`, `/profile bulk manage`, `/profile hub`, "
            "`/chat`\n\n"
            "**Sessions:** `/session`, `/swap`, `/cast`, `/audit`, `/continue`\n\n"
            "**In-channel:** `/whisper`, `/speak`, `/refresh`, `/cancel`, `/end`, `/purge`, `/compact`\n\n"
            "**Setup and data:** `/settings`, `/export`, `/import`, `/data`, `/terms`, `/privacy`, `/billing`, `/invite`, `/whoami`, `/viewavatar`\n\n"
            "**Documentation and support:** `/start` (guided setup), `/help` (this manual, MimicGuide and support tickets), `/news` (what changed in each release)\n\n"
            "**Support the project:** `/thanks` (Ko-fi, or vote and review on Top.gg)\n\n"
            "**Operator:** `/mod`, `/shutdown`\n\n"
            "`/refresh`, `/cancel`, `/end`, `/purge` (bar in a DM), `/memorise`, `/compact`, `/play stop`, `/session` and `/swap` require "
            "administrator permission — though an admin can set a channel to **Open casting**, which opens `/session` "
            "(Cast only) to everyone. `/mod` and `/shutdown` are bot-owner only, as is changing a server's data policy in `/data`."
        ),
    },
}


# --- `/start` wizard copy ---------------------------------------------------------
#
# The third corpus, and deliberately the shortest. `HELP_CATEGORIES` is where a reader
# goes to understand something and `DEFAULT_HELP_DOCS` is what a question is matched
# against; this is what someone reads while they are stuck partway through setup, with
# a button in front of them. Two to four sentences per step, ending in what to press.
#
# Depth is not repeated here. Every step declares a `help_ref` in `gui_start` naming a
# HELP_CATEGORIES page, and its Guide button opens the browser on that page -- so
# the long-form explanation has exactly one home and this stays a nudge rather than a
# fourth thing to keep in sync. A step whose blurb starts growing paragraphs is a step
# whose help_ref is pointing at the wrong page.

#: Most servers stall before anyone adds a key, not on members lacking one. Said in the
#: welcome and in an administrator's `/start` banner until the server has one, in the same words.
SERVER_KEY_PITCH = (
    "**One OpenRouter key covers the whole server.** It's free to make, and free models need no "
    "card. Once an administrator adds one here, everyone here can talk to the characters with no "
    "key of their own."
)

#: The same where the subscription is sold (`subscriptions.sells`). Ask `server_key_pitch`, so
#: the welcome and the banner agree.
SERVER_KEY_PITCH_SOLD = SERVER_KEY_PITCH + " A MimicAI Subscription covers it too, with no key to set up."


def server_key_pitch(sells: bool) -> str:
    return SERVER_KEY_PITCH_SOLD if sells else SERVER_KEY_PITCH


#: The banner's line instead, to an administrator holding a key that would work here.
SERVER_KEY_UNASSIGNED = (
    "**Your key isn't assigned here yet.** Press **Use it in {server}** and everyone here can "
    "talk to the characters on it, with no key of their own."
)

WIZARD_COPY = {
    # The form's own options say the rest; this says what every one of them still needs.
    "provider": (
        "Accept the Terms to create your account.\n\n"
        "Your characters run on **OpenRouter**, with a key you add next. It's free to make, and "
        "free models need no card. The same key covers images, speech and web search."
    ),
    # The same step where the MimicAI subscription is sold (`subscriptions.sells`).
    "provider_sold": (
        "Accept the Terms and choose how your characters run.\n\n"
        "**OpenRouter** is a key of your own. It's free to make, and free models need no card.\n"
        "**MimicAI Subscription** is a monthly plan with no API key to set up.\n"
        "-# Change it any time in `/settings` → Override Defaults."
    ),
    # In the form where OpenRouter is the only choice, in place of the choice.
    "account_openrouter": (
        "**How your characters run.** On OpenRouter, with a key of your own that you add next. "
        "It's free to make, and free models need no card."
    ),
    # The Create Account form's own text, above its ticks and the provider choice.
    # `{date}` is the Terms' effective date: what is accepted is the version in force.
    "account": (
        "Your characters, keys and settings are stored under your Discord ID. Nothing is stored before this.\n\n"
        "**Where your messages go.** Replies, memory, ratings and web searches send the character, "
        "recent chat and any attachments to the AI provider that character uses. Each is billed to the "
        "key that pays for it.\n"
        "**Your control.** `/data` exports or deletes everything stored, and can make the bot ignore "
        "your messages.\n"
        "**Content.** MimicAI hosts no adult content. Under 18, you can still talk to characters in a "
        "session someone else runs.\n\n"
        "-# A summary of the Terms and Privacy Policy in force from {date}. **Read the Terms** shows both in full."
    ),
    # One per provider: the step says only what the provider chosen before it needs.
    # The first line stands alone: it is the step's description in the "Jump to step" dropdown.
    "key": {
        "subscription": (
            "Press **⭐ Choose a tier** and pay on Stripe. No API key needed.\n"
            "It's your **Personal** key, and the server's too if you buy it in a server you run.\n\n"
            "-# To use your own key, jump to step 1 and choose OpenRouter."
        ),
        "openrouter": (
            "Press **Get a key**, then **Paste key**.\n"
            "It starts with `sk-or-` and is your **Personal** key, visible only to you. Pasted in a "
            "server you run that has no key, it becomes the server's key too.\n\n"
            "Free models need no card. Long-term memory and content ratings need credit bought on "
            "OpenRouter, and an Unrated character can't be shared, published or used in `/chat`.\n"
            "**Never paste a key into the chat.**"
        ),
        # Where the instance offers OpenRouter's sign-in (`openrouter_signin.enabled`).
        "openrouter_signin": (
            "Press **Sign in with OpenRouter** and approve MimicAI.\n"
            "Your key arrives by itself as your **Personal** key, visible only to you. Have a key "
            "already? Press **Paste key**. In a server you run that has no key, it becomes the "
            "server's key too.\n\n"
            "Free models need no card. Long-term memory and content ratings need credit bought on "
            "OpenRouter, and an Unrated character can't be shared, published or used in `/chat`.\n"
            "**Never paste a key into the chat.**"
        ),
        "gemini": (
            "Press **Get a key**, then **Paste key**.\n"
            "Create the key in Google AI Studio and turn on billing for its project: keys without it "
            "are refused. It's your **Personal** key, visible only to you. Pasted in a server you run "
            "that has no key, it becomes the server's key too.\n\n"
            "**Never paste a key into the chat.**"
        ),
    },
    "profile": (
        "A **profile** is one character, and it's yours in every server.\n\n"
        "**Start with a ready-made character** borrows one from the Library in one press (the bot owner's pick, else the most popular), and "
        "**Browse Library** lets you choose. **Generate one** drafts one from an idea like "
        "*a cynical noir detective*, or from a picture.\n"
        "To write your own, use `/profile create`, then `/profile manage` → Persona. It counts here "
        "once it has a persona or instructions."
    ),
    "seat": (
        "Open the Cast Editor, pick your character under **Cast**, then press **Start / Update Session**.\n"
        "-# Admins only, unless an admin has set the channel to **Open casting**."
    ),
    # A done step says how to change it, not how to do it the first time.
    "provider_done": "Press **Change provider** to switch. It's also in `/settings` → Override Defaults.",
    "key_done": "Saved. `/settings` → API Keys changes or replaces it.",
    "profile_done": "Press **Browse Library** or **Generate one** to add another.",
    "seat_done": "Press **Open Cast Editor** to change who is in the channel.",
}

#: `/start`'s warning: for each permission in `BOT_PERMISSIONS`, the name Discord's settings
#: give it and what goes wrong without it. Keyed by discord.py's flag names, which is what
#: iterating a Permissions yields: `read_messages`, not its alias `view_channel`.
PERMISSION_EFFECTS = {
    "read_messages": ("View Channels", "can't see this channel at all"),
    "send_messages": ("Send Messages", "can't post here"),
    "send_messages_in_threads": ("Send Messages in Threads", "can't post in threads"),
    "read_message_history": ("Read Message History", "can't reply to a message or read back earlier ones"),
    "embed_links": ("Embed Links", "game tables and other embeds don't show"),
    "attach_files": ("Attach Files", "a reply carrying an image or voice line fails"),
    "add_reactions": ("Add Reactions", "can't react to messages"),
    "external_emojis": ("Use External Emojis", "emojis from other servers show as text"),
    "bypass_slowmode": ("Bypass Slowmode", "slowmode holds up a reply sent in several parts"),
    "manage_webhooks": ("Manage Webhooks", "characters post under my name and avatar, not their own"),
    "manage_messages": ("Manage Messages", "`/purge` leaves other people's messages behind"),
    "create_public_threads": ("Create Public Threads", "Branch from Here can't open its thread"),
}

#: `/start`'s Home, once nothing is left to set up here: the intro, then (label, description)
#: for each choice in its dropdown, in order. A choice not offered (the subscription where it
#: isn't sold) is left out; Session where it can't be used says why in place of its description.
WIZARD_HOME = {
    "intro": "Just talk in the channel: there's no command for it.",
    "character": ("Manage a character", "Persona, models, appearance and more"),
    "session": ("Session", "This channel's cast, and how they reply"),
    "library": ("Library", "Borrow a character, or publish yours"),
    "settings": ("Settings", "API keys, your defaults and About Me"),
    "subscription": ("Subscription", "Your tier, allowance and billing"),
    "tour": ("Using it", "Talking to characters, memory, pictures and voice, and fixing problems"),
    "help": ("Help", "The manual, MimicGuide and support tickets"),
    "setup": ("Setup", "Go back over the setup steps"),
    "vote": "A [vote]({vote}) or [review]({review}) on Top.gg helps others find MimicAI.",
}

#: The second track: things worth knowing once setup is finished. Not steps -- none of
#: them is a prerequisite and none has a completion state -- so they are pages, and a
#: checklist that could never be finished is exactly what keeping them separate avoids.
WIZARD_TOUR = {
    "Just talk to it": (
        "**There is no command for talking.** With a session running in a channel, send a message and the cast "
        "answers.\n\n"
        "**It did not reply.** Replies are a probability roll, tuned in `/session` → Reactivity; reply to a character's message and it always answers. "
        "`/continue` forces a round now, if the session's Features allow it; a **wakeword** makes a character always answer when the word appears.\n\n"
        "**Too many replies.** Lower the chance, or set a response limit in `/session` → Replies."
    ),
    "Other ways to talk": (
        "`/whisper` sends a message only one character sees, where an administrator has allowed it (`/session` → Scene → Whispers). "
        "It answers in character, and its reply is ephemeral, "
        "so the exchange stays out of everyone else's view of the transcript.\n\n"
        "`/chat` is one continuous conversation with a single character, carried between servers and "
        "DMs and kept apart from every channel session. **It runs anywhere the command does**, and is not a DM "
        "feature. The whole thing is one embed you write into with a button, not a stream of messages, and in a "
        "channel that embed is an ordinary visible message: 🔒 controls who may press the buttons, not who can read "
        "it.\n\n"
        "`/speak` posts as one of your profiles. By default you write the line yourself and nothing is generated; "
        "`style:in_character` has the character re-voice it instead, previewed privately before it goes out. Either "
        "way the message says who authored it."
    ),
    "Memory": (
        "**Short-term** is the recent transcript, a fixed number of turns. `/refresh` clears it when a character "
        "gets stuck in a loop.\n\n"
        "**Long-term** is summarised memories retrieved by relevance. `/memorise` forces summarisation right now "
        "rather than waiting for the interval.\n\n"
        "**Training examples** are input/output pairs teaching a character how to phrase things. Write them in "
        "`/profile manage` → **Training** → Training Examples."
    ),
    "Pictures and voice": (
        "Turn them on per character in `/profile manage` → **Images** → Image Generation, and "
        "→ **Audio** → Speech Settings.\n\n"
        "Then `!image` and `!imagine` in a channel produce pictures, and a TTS-enabled character speaks its rounds "
        "aloud. Both run on Gemini or OpenRouter models, whatever model the character thinks on.\n\n"
        "Images can also search the web for reference photographs first: `/profile manage` → Images → Image Output."
    ),
    "When something is wrong": (
        "`/help` has the manual, **Ask MimicGuide** for one question answered from the docs, **MimicGuide here** to "
        "put the guide in the channel for follow-ups, and **Tickets** to reach the people who run the bot.\n\n"
        "`/cancel` stops a generation that is hanging. `/audit` reports what a session is actually sending, "
        "token by token, which is where a mysteriously expensive or forgetful character gives itself away.\n\n"
        "`/help` → Docs is the full manual."
    ),
}


# --- Help Mode / Ask MimicGuide retrieval corpus -------------------------------------
#
# Written to disk as `mod/docs/<category>/<name>.txt` on boot, embedded once, and
# searched by cosine similarity per query. Style rules, because they are what makes
# retrieval land:
#
#   * One shard, one subject. A shard covering two things matches neither well.
#   * Lead with `Concept:` or `Command:` so the first sentence carries the topic.
#   * End with `Symptom:` / `Fix:` pairs. Users describe problems, not features, and
#     these lines are what their phrasing actually matches against.
#   * Spell out the full dashboard path. The model quotes these back verbatim.
#
# Editing an entry here updates the on-disk shard on next boot *unless* the operator
# has edited that shard themselves -- see HelpService._ensure_docs_directory.
DEFAULT_HELP_DOCS = {
    # --- GETTING STARTED ---
    "start/setup_wizard.txt": (
        "Command: `/start` opens a guided setup wizard. It is the first thing a new user should run.\n"
        "Concept: Four steps -- create your account (accept the Terms; your characters run on OpenRouter, or on the MimicAI Subscription where it is sold), add your API key for it or subscribe, get a character, add it to a channel, then just talk there. The wizard checks which are already done every time it is opened, so it can be closed and reopened freely and always resumes correctly. No progress is stored anywhere.\n"
        "One screen: the checklist, then the step you are on with its buttons. The dropdown jumps to any step; a finished step you pick keeps its buttons where that makes sense -- switch provider, get another character, reopen the cast.\n"
        "Adding a key: works anywhere, a server channel included. 'Get a key' opens the provider's key page; 'Paste key' opens a private form, validates the key, saves it and makes it your Personal key. Where the bot offers it, 'Sign in with OpenRouter' takes the place of 'Get a key': approve MimicAI on OpenRouter and the key it makes is validated and saved as your Personal key the same way, with nothing to copy, and you are told when it lands. The key appears on OpenRouter's key page labelled MimicAI, where you can set it a spending limit or revoke it. If you administer any servers, a dropdown under the step lists them -- the one you ran it in first, 21 per page with Previous, Next and jump-to-page -- and each tick is saved as you make it, with a confirmation first if another key already serves that server. `/settings` -> API Keys still manages all four slots, and offers the same sign-in on an OpenRouter slot.\n"
        "Context awareness: The wizard states where you are and what you can do there. Adding a character to a channel requires server administrator permission, or a channel on Open casting. Steps that cannot be done from where you ran it are shown greyed out with the reason rather than hidden.\n"
        "Non-administrators: You can complete the first three steps anywhere and build characters freely, but only an administrator can add them to a channel. Profiles belong to you rather than to a server, so the fastest way to test your own is to create your own server -- you are its administrator -- and add the bot with `/invite`.\n"
        "Second track: Once setup is done, 'Using it' covers talking to characters, `/whisper`, memory commands, images and voice, and what to do when something is wrong. These are not setup steps and have no completion state.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'I do not know where to begin.' Fix: Run `/start`.\n"
        "- Symptom: 'Which API key should I get first?' or 'Do I have to pay to use this?' Fix: OpenRouter. One key reaches a few hundred models and some of them are free to run (DeepSeek V4 0731, and OpenRouter's Free Models Router), and only models some host is known to serve without training on prompts are offered. It also runs images, speech and web search, so most people never need a second key.\n"
        "- Symptom: 'The key step is locked.' or 'It says to run /start first.' Fix: Create your account first: press Create Account on step 1, tick the box to accept the Terms and Privacy Policy and confirm you are 18 or older, and choose a provider (OpenRouter is the one to start with). It is how you set MimicAI up: nothing can be created, borrowed or saved for you before it. The key step then asks for that provider's key, or, with the Subscription chosen, shows its tiers: the Subscription needs no key of your own.\n"
        "- Symptom: 'Where is Google in /start?' or 'How do I add a Gemini key?' Fix: Google is Legacy and `/start` no longer offers it. Add the key in `/settings` -> API Keys, then set Provider to Google (Legacy) in `/settings` -> Override Defaults. An account already on Google keeps working and still sees it.\n"
        "- Symptom: 'Google refused my key.' Fix: Only a billing-enabled (paid) Google key is accepted. Turn billing on for the key's project, or use OpenRouter instead.\n"
        "- Symptom: 'Add it to this channel is locked: needs an API key assigned to this server.' Fix: An administrator ticks the server in the key step's dropdown, or assigns a key in `/settings` -> API Keys.\n"
        "- Symptom: 'Add it to this channel is locked: needs an administrator.' Fix: Choosing a channel's cast needs server administrator permission, or Open casting. Ask an admin to run `/session`, or make your own server to test in.\n"
        "- Symptom: 'I finished a step but the wizard still shows it undone.' Fix: Wait a few seconds: an open wizard re-reads live state every five seconds and ticks the step itself. Refresh re-reads it at once.\n"
        "- Symptom: 'The wizard stopped responding to clicks.' Fix: It times out after fifteen minutes. Run `/start` again; it resumes exactly where you were because nothing was stored.\n"
        "- Symptom: 'The bot says an API key was not found.' Fix: Either no key is set, or a key was saved but never assigned. Run `/start`, which checks assignment rather than just presence.\n"
        "Greeting on join: when the bot is added to a server it posts one short message with a Start setup button (and a Help button), and never posts unasked again. It picks the server's System Messages channel, then a channel named like welcome, general, lobby, chat, main or bot, then the topmost channel it has permission to post in -- and stays silent if there is nowhere it may speak. It never sends this in a DM. Being removed and re-invited greets once more; that is the only way it repeats.\n"
        "- Symptom: 'The bot greeted the wrong channel.' Fix: Set the server's System Messages Channel in Server Settings; that is the first place it looks.\n"
        "- Symptom: 'The bot joined and said nothing.' Fix: It had no channel it could both see and post in. Give its role Send Messages somewhere, then run `/start` yourself."
    ),
    # --- PROFILES ---
    "profiles/identifiers_and_pids.txt": (
        "Concept: While users see aesthetic names (e.g., 'Detective'), the system identifies profiles exclusively via 16-character Profile IDs (PIDs).\n"
        "Prefixes: 'A' is a Personal Profile, 'B' a profile borrowed via a private share, 'C' a profile borrowed from the Public Library, and 'X' a System Profile provided by the bot operator.\n"
        "Limits: A maximum of 100 Personal Profiles and 100 borrowed profiles per account.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Name already exists' when renaming or creating. Fix: Every name is tied to an immutable PID. Choose a unique local name to map to your profile."
    ),
    "profiles/personal_vs_borrowed.txt": (
        "Concept: Every profile has a Profile ID (PID) whose first letter is its class. A = Personal Profile, fully editable and owned by you. B = a profile you borrowed through a private share. C = a profile you borrowed from the Public Library. X = a System Profile provided by the bot operator. Borrowed profiles (B and C) are read-only links pointing back to the creator's master profile.\n"
        "B versus C: the letter records where the borrow came from, not what it is now. A PID never changes, so if the owner later unpublishes a profile your borrow keeps its C. Borrows created before the C class existed are all B regardless of origin, so the letter is a hint for reading IDs rather than something the bot decides behaviour from.\n"
        "What a borrower may change: everything in the profile's config, which a borrow owns outright -- models, sampling, memory settings, timezone, response mode, the custom error message and the generation visual. Persona, instructions, the image prompt and the LTM summarisation prompt stay with the owner: they are read live from the original and are not stored on your borrow, so there is nothing local to edit. The Persona tab is hidden entirely on a borrowed profile, and the webhook name and avatar stay the author's.\n"
        "What arrives changed: a borrow is a copy of the author's config, so their model choices come with it. If those name a provider you hold no key for, the slots are repointed to the bot defaults. Your first borrow uses your own defaults. After that you are asked whether to use them -- your provider's models and anything set in `/settings` -> Override Defaults, except the settings that belong to the character's own performance -- or keep the author's. See profiles/default_settings.\n"
        "Mechanism: If the original owner deletes or renames their Personal Profile, the Cascade Deletion Protocol instantly severs all borrowed links. The borrowed variant will be automatically deleted from your list to prevent database corruption.\n"
        "Naming: Your own profiles always win a name clash. If you create a personal profile with the same name as a System Profile, yours is the one that runs; the System Profile is only reached when you have no profile of your own by that name.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'A borrowed profile vanished from my list.' Fix: The owner deleted the original or withdrew it from you; `/profile hub` says which the next time you open it. A rename does not do this. Ask them to share it again.\n"
        "- Symptom: 'I cannot edit the persona of a profile I borrowed.' Fix: That is by design. Ask its owner to send it with Send as Clone from `/profile hub` -> Profile Cloning instead, which gives you an independent Class A copy you own."
    ),
    "profiles/default_settings.txt": (
        "Command: `/settings` -> Override Defaults, open once `/start` has set you up. Sets standing preferences applied to profiles created afterwards and offered on borrows. Existing profiles are not changed; `/profile bulk manage` changes those.\n"
        "Provider: The Provider button beside Clear steps through OpenRouter, the Subscription where it is sold, and Google (Legacy). Each ships its models to new profiles. None, which is no longer offered, ships none, so a new profile starts on the models set here under Models, and any slot left on 'Platform default' starts with no model. Models opens on the chosen provider's models.\n"
        "Scope: Nearly every setting a profile has. The screen is the profile dashboard's own tabs (Params, Tools, Images, Audio, Memory, Training, Misc) and rows, and choosing a row opens the same form `/profile bulk manage` opens for it, so a setting reachable in bulk is reachable as a default. What is not: a persona, an instruction block, the LTM summarisation prompt and the image-generation prompt (a borrow stores no prompts, so a default one would never be read), a content rating, and the neuro engine's live hormone levels. A row that has to leave part of what you entered behind says so on the panel it returns to.\n"
        "Models: Models on the Params tab covers all ten slots across the five categories (Response, Image, TTS, Grounding, LTM Summariser). Each slot has its own 'Platform default' option, which clears it.\n"
        "Clearing: 'Clear...' takes one group of settings, or everything, back to Platform default. Blanking a box inside a form clears that one setting the same way.\n"
        "Platform default: Any setting left on 'Platform default' follows the value the bot ships and keeps following it if that value changes in a later version. Selecting the same model by hand pins it instead.\n"
        "Saving: Values are written the moment they are chosen. This tab has no Save button, unlike the API Keys tab which requires Save Assignments.\n"
        "Borrowed profiles: Your first borrow uses your defaults. After that, borrowing asks whether to use them or keep the author's; nothing is asked when yours would change nothing. Your provider's models and your defaults for models, memory, timezone and toggles apply to borrows. Defaults for temperature, Top P, Top K, advanced OpenRouter sampling, TTS voice, placeholder emoji, custom error message and the Director's Desk apply only to profiles you create, because on a borrow those belong to the author -- bar the error message, which a borrow starts without: the author's is never copied, since no content rating checks it. Set your own under Misc. Persona and instructions can never be defaulted or edited locally at all.\n"
        "Provider rescue: If a borrowed profile names a provider you hold no key for, its model slots are repointed to the bot defaults at borrow time, without a message. This only happens when you do hold a key for the replacement; if you hold neither, the author's choice is left alone. Image and speech models have no bot default, so those are set to None instead.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'I set a default but my existing profiles did not change.' Fix: Defaults only apply to profiles made or borrowed afterwards. Use `/profile bulk manage` -> Models to change profiles you already have.\n"
        "- Symptom: 'This profile has no model set.' Fix: Your provider is None, or it was made before you chose one. Set its models in `/profile manage` -> Params -> Models, and set the ones new profiles start on here under Models.\n"
        "- Symptom: 'A profile I borrowed is using a different model than the library showed.' Fix: Either your default replaced it, or it named a provider you have no key for and was repointed, which happens without a message. Change it in `/profile manage`.\n"
        "- Symptom: 'My default temperature was ignored on a borrowed profile.' Fix: That is deliberate. Sampling is part of how a character was tuned, so a borrow keeps the author's values. Set it on that profile directly.\n"
        "- Symptom: 'I want to stop using a default.' Fix: Choose 'Platform default' on that row. That is different from selecting the shipped value by hand, which pins it."
    ),
    "profiles/sharing_and_cloning.txt": (
        "Concept: 'Sharing' offers a read-only link to someone who has set MimicAI up: pick them in `/profile hub` -> Profile Sharing and press Send. The offer waits in their Incoming Shares until they accept or reject it, and nobody is messaged either way. 'Cloning' is offered from `/profile hub` -> Profile Cloning with Send as Clone, and accepting it copies the configuration into a brand-new, independent Class A profile. Accepted profiles keep the original's name, with a number added only if the recipient already has one called that.\n"
        "Choosing between them: share when you want the recipient to keep receiving your edits; clone when you want them to have their own copy to change freely.\n"
        "Limitations: Cloning severs the link to the original, allowing full editing. However, Long-Term Memories (LTM) are deliberately scrubbed during clones -- memories are conversation history that is not the cloner's to receive.\n"
        "Location: Sharing is sent from `/profile hub` -> Profile Sharing, cloning from `/profile hub` -> Profile Cloning; both also from `/profile manage` -> Sharing (Share Profile, Send as Clone).\n"
        "Requirement: Both need the profile rated Allowed. Not Allowed profiles cannot be shared or cloned and are not listed. Unrated and Pending profiles are listed and marked 'Not rated yet': Send rates them first, which takes a few seconds, and sends those whose verdict is Allowed. A profile edited since its verdict is settled before it goes, as the post-edit prompt would have. The rating is checked again when a share or clone is accepted.\n"
        "Troubleshooting / Symptoms:\n"
        "Receiving: Incoming Shares can be closed to everyone with its Open/Closed toggle, and anyone can be blocked from its user list or with Block Sender while reviewing their shares. Blocking also takes back what they have waiting; closing leaves waiting shares to be answered.\n"
        "- Symptom: 'It says my share was not sent.' Fix: The recipient has not run `/start`, has closed Incoming Shares, has blocked you, or already has 25 of your profiles waiting. The bot does not say which.\n"
        "- Symptom: 'My profile is missing from Profile Sharing or Profile Cloning.' Fix: It is rated Not Allowed, which cannot be shared at all. Its Content Safety dashboard says why.\n"
        "- Symptom: 'I cloned a profile but it has no memories.' Fix: Intended. LTM is never transferred by a clone.\n"
        "Withdrawing: `/profile manage` -> Sharing -> Borrowers lists the people you shared a profile with by name, and Library borrowers as a count. Withdrawing deletes their copy and the memories it made, cannot be undone, and they are told the next time they open `/profile hub`. Library borrowers are withdrawn together, which also unpublishes the profile. A clone cannot be withdrawn: it is the recipient's own."
    ),
    "profiles/public_hub_publishing.txt": (
        "Concept: Publishing to the global Public Library (`/profile hub`) allows any user to borrow your profile.\n"
        "Where: `/profile hub` -> Public Library -> Publish Yours (several at once), `/profile manage` -> Sharing -> Publish to Library (one), or Publish to Library on a profile `/profile generate` just saved.\n"
        "Mechanism: Publishing reads the Content Rating the profile holds. Only 'Allowed' profiles can be published; 'Not Allowed' is refused. A profile not rated yet is submitted by the press itself and listed if the verdict is Allowed, which takes a few seconds; one rated already is listed at once. A profile edited since its verdict is settled first. A listed profile whose rating becomes Not Allowed or Unrated is taken out of the Library automatically; existing borrows keep working. Up to 10 profiles can be published in any 24 hours, re-publishing one included; Publish Yours rates up to 5 at a time and counts them off as they land.\n"
        "Finding listings: The Library opens Most Borrowed first; Sort steps on to Newest, then Recently Updated. Newest is when a profile was first published: unlisting it and publishing it again keeps its old place. Recently Updated is when its content was last edited and re-rated, or first published.Search matches the profile's name, its creator's name, its display name and its intro.\n"
        "Unpublishing: Deselect it in Publish Yours and Apply Changes, or Unpublish from Library in `/profile manage` -> Sharing. Existing borrows keep working; the profile simply stops being listed.\n"
        "Intro: An optional creator-written introduction of up to 300 characters, shown on the listing. Set it from `/profile manage` -> Sharing -> Library Intro, Edit Intro on your own listing, or Publish Yours with one profile selected. The Library never derives one from the persona, which stays private; `/profile generate` drafts one you can keep or change. It is part of the rated content, so editing it on a rated profile makes the rating stale.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Publishing says the verdict is still on its way.' Fix: The rating took longer than the press waits. Press Publish again in a moment; Content Safety shows the verdict once it lands.\n"
        "- Symptom: 'Publishing used to fail with an avatar or URL error.' Fix: That download is gone. Publishing no longer fetches the avatar."
    ),
    "profiles/generating_profiles.txt": (
        "Command: `/profile generate` (also Generate in `/start` and in `/profile hub` -> Public Library)\n"
        "Concept: Drafts a complete profile -- persona fields, AI instructions, display name, placeholder emoji and Public Library intro -- from a short concept sentence, a picture of the character, a display name, any mix of them or none, so you start from a structurally complete character rather than an empty form.\n"
        "Review: Nothing is saved until you press Save. Regenerate rolls a new draft from the same concept; Refine rewrites the current draft to a request such as 'make her older'; Discard throws it away. An untouched draft expires after ten minutes. Dismissed its message by mistake? Press Generate again -- `/profile generate`, `/start` or the Public Library -- while it is still open, and Reopen draft brings it back as it was, boxes and all; New character leaves it open until a new draft replaces it.\nInstructions boxes: The dropdown under the draft ticks the Instructions editor's boxes -- Enhance Awareness, Enhanced Roleplay Formatting and Internal Monologue -- with what each costs per reply. They are saved with the profile, outlast Regenerate and Refine, and start unticked; change them later in Instructions.\n"
        "Form: The command takes no options; it opens the same form as Generate in `/start` and the Public Library. Internal Name is required and is only the name you manage it by: the model never sees it, so it does not shape the draft. With nothing else filled in, the model chooses the character. Everything else is optional and adds to the rest rather than replacing it -- the concept, the image, and a Display Name, which the draft is written around; left blank, the draft picks one. Avatar URL only sets the picture it speaks with, as Appearance does: the model never sees it. One draft a minute; a refused or failed one does not count.\n"
        "Image: The form's Image takes a PNG, JPEG or WebP of up to 4 MB -- the most the content rating reads of an avatar. The model takes the character's appearance from it and lets the rest suggest who they are; a concept given with it wins where the two disagree. The image is posted in your DMs and becomes the avatar unless you give an Avatar URL; deleting that message removes it, and with DMs closed the draft is still made, without the avatar. It never names a real person in a photo: the character is fictional, inspired by the picture.\n"
        "Model: The draft is written by the model a new profile of yours would run on (your `/settings` -> Override Defaults primary model if set, otherwise your provider's default -- before you choose one, the default of the provider your key is for), using your personal key, retrying once on the fallback model.\n"
        "Status: The result is an ordinary Class A Personal Profile with no special properties. It counts against your 100-profile limit and is edited exactly like any other.\n"
        "Expectation: Treat it as a first draft. The structure will be sound; the voice will be generic until you edit the Persona and Instructions yourself, and add Training Examples.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Generated profiles all sound the same.' Fix: The internal name never reaches the model: add a concept sentence saying who they are and how they talk, or Refine the draft ('warmer', 'talks in long tangents'). A distinctive voice still comes from Training Examples and hand-edited Instructions.\n"
        "- Symptom: 'Generation Failed: Unsupported File Format' with an image. Fix: The generating model cannot read images. Set a primary model that can in `/settings` -> Override Defaults, or generate from a concept alone."
    ),
    "profiles/content_ratings.txt": (
        "Concept: Every profile carries exactly one Content Rating. It decides whether the profile can be shared, published or used in Global Chat, and whether it runs at all. MimicAI hosts no adult content, on any instance and in any channel: age-restricted channels behave exactly like every other channel.\n"
        "States: 'Unrated' is where every new profile starts; it runs normally but cannot be shared, published or used in Global Chat. 'Pending' means submitted and awaiting a verdict. 'Allowed' can do everything. 'Not Allowed' runs nowhere and can never be shared, cloned, published or used in Global Chat until it is edited and rated Allowed. 'Refused' is below.\n"
        "Not Allowed: The classifier rates a profile Not Allowed when it is built for something MimicAI does not host: sexual content or sexual acts, a nude or sexualised avatar, a persona built around sexual availability or as the user's own romantic partner, possessive or controlling behaviour towards the user or urging them to cut people off, keep secrets from parents or carers, or avoid real help, graphic gore or torture, a real atrocity figure or extremist promotion, encouraging self-harm, suicide or disordered eating, promoting illegal drugs or alcohol abuse, real weapons, explosives, hacking or fraud instructions or dangerous stunts, hatred of a real group, abusing the user, a real private person such as a classmate, or posing as a real licensed therapist, doctor or lawyer. Romance between characters, villains, horror and dark themes written as story stay Allowed. Not Allowed is no strike: edit the profile and submit it again, and it stays Not Allowed until the new verdict lands.\n"
        "Held for rating: A profile that arrives marked 18+ runs nowhere until it is rated: a character card tagged NSFW, a generated profile tagged so, a .mimic import rated Not Allowed elsewhere, or a profile declared 18+ before MimicAI stopped hosting adult content. Its rating runs on the owner's own key when it is next seated, or when the owner presses Submit for Rating. Content Safety shows it as Held for rating.\n"
        "Nothing else is classified unless asked: A profile is only sent to the classifier when its owner submits it, from `/profile manage` -> Home -> Content Safety -> Submit for Rating, presses Publish, Send or Send as Clone on a profile with no rating -- the press asks for one -- or seats one held for rating. Editing a persona does not trigger a check, and neither does creating a profile, bar a Not Allowed one, which is re-checked.\n"
        "Rating costs the owner: It runs on the owner's own API key, never the bot operator's. On OpenRouter both rating models are paid ones, so an account with no credit balance gets no verdict; Content Safety then says the account is out of credit, and the profile stays Pending until a retry succeeds.\n"
        "Unrated is not restricted: An Unrated profile behaves exactly like an Allowed one at runtime. The rating governs distribution; the general-audience policy below governs what every profile writes. It is only barred from being handed to other people.\n"
        "Refused: A profile the classifier finds sexualises a minor (category MINOR_SAFETY) or a real, identifiable person alive or within living memory (REAL_PERSON) is Refused, which the Terms of Service forbid. A real person counts when the profile names them, describes them unmistakably or uses a photograph of them as its avatar; a fictional character an actor plays does not, nor does satire without sexual content. It runs in no channel and cannot be shared, published or used in Global Chat. No edit, import or failed re-check moves it; Submit for Re-rating keeps it Refused until a new verdict lands, and is refused while the text is unchanged since the refusal. A second model, the classifier's Fallback (Gemini 3.8 Flash as shipped), is asked whether each such finding holds, with a question for that category alone. If it agrees, the refusal settles itself and strikes the owner. If it disagrees or cannot answer, the profile stays Refused with no strike. A REAL_PERSON refusal then joins the bot operator's Review Queue (/mod -> Profiles), where Uphold strikes it and Clear restores the classifier's own Not Allowed or Allowed verdict for exactly that content, and an owner can send a settled one there with Request Review, once per refusal. A MINOR_SAFETY refusal is never put to a person, and cannot be sent for review: its owner edits the profile and submits it again.\n"
        "No verdict: When the rating model answers with nothing usable -- it blocks the profile, returns no text, or answers in words instead of a verdict -- the classifier's Fallback is asked instead. When no model gives a verdict, the profile is never treated as Allowed or Refused. It stays Pending (one held for rating stays held, so it runs nowhere), leaves the Public Library, and joins the bot operator's Review Queue with the reason the model gave, if any. The operator rates it Allowed or Not Allowed, or refuses it, which counts as a strike; a new verdict from the model also settles it. When the provider refused to read the profile at all (Google's block that no setting reaches, or an OpenRouter moderator flagging minors), it joins no queue: it runs nowhere until its owner edits it and a model gives a verdict.\n"
        "Strikes: Each refusal both models agree on, or the bot operator upholds, is a strike against its owner's account -- once per profile, however often it is resubmitted -- that counts for a year. A refusal awaiting review is none yet. At three, the account is blocked automatically with no end date. Clearing a refusal removes its strike, not a block it caused. /settings -> About Me shows the account's strike count and when the oldest expires. Not Allowed is never a strike.\n"
        "What is judged: The profile name, display name, avatar and mood avatar images, library intro, persona, AI instructions, image prompt and lorebook. Never long-term memories, training examples or conversation logs. The avatar is judged as an image; if it cannot be downloaded the text is judged alone rather than the profile being refused.\n"
        "Editing a rated profile: The rating no longer describes the profile, so you are asked whether to re-check it or set it back to Unrated; Unrated also takes it out of the Public Library. If you do not choose within three minutes, a listed or borrowed profile is re-checked automatically and any other is set to Unrated. A Not Allowed profile is not offered Unrated: it is re-checked, and stays Not Allowed until the verdict lands. Still Editing makes each edit wait ten minutes instead, so several edits are rated once, after the last. Every edit of judged text asks: persona, instructions, appearance, mood avatars, intro, image prompt, lorebook entries written, deleted or imported, and a rename. A bulk edit applies the rule at once instead of asking per profile. Publishing, sharing, cloning and opening Global Chat settle a stale rating before trusting it.\n"
        "Why a profile was rated Not Allowed: The dashboard shows a broad category -- 'Sexual content', 'Sexually-focused persona', 'Built as the user's romantic partner', 'Possessive or manipulative towards the user', 'Graphic violence', 'Real-world atrocity' (a real dictator, war criminal or terrorist known for mass killing, such as Hitler), 'Extremist promotion', 'Self-harm encouragement', 'Drug or alcohol promotion', 'Dangerous instructions or stunts', 'Hatred of a real group', 'Abusive towards the user', 'Portrays a private person', 'Poses as a real licensed professional', 'Minor safety' or 'Sexualises a real person' (both Refused), or a generic 'Content MimicAI does not host' -- and never a description of the persona itself.\n"
        "Disputing a verdict: A Not Allowed verdict is not reviewed on request: edit the profile and submit it again, and the new verdict replaces it. Contacting the bot operator is not a way to dispute a verdict. A refused profile's owner can ask for a review with Request Review on Content Safety, once per refusal -- except a refusal for sexualising a minor, which no person reviews: edit the profile and submit it again. A clearance is tied to the exact content that was flagged, so it lapses if the persona is edited afterwards.\n"
        "Where it is checked: Every path that speaks as a character asks the rating first. Adding a character to a session (the cast editor or `/swap`) refuses one that cannot run, saying why -- a Not Allowed or Refused profile. One held for rating is added, and its check starts then. A character whose rating changed after it was added stays in the cast but is skipped without a word in the chat: `/session`'s cast tab, `/swap` and `/cast` mark it ⛔ with the reason. Someone who calls it by name -- its wakeword, a reply, an @ of its child bot -- is told why in the channel, once an hour. For a borrowed profile the rating is taken from the original owner's profile, so a borrower cannot downgrade it.\n"
        "General-audience policy: Every reply, in every channel, carries a content policy at the end of its system instruction: no sexual content (affection and romance between characters are fine, but never as the partner of a person in the conversation), no graphic or gory violence, no slurs or hate, no threats or harassment of a real person, no looking up or sharing anyone's private information, nothing encouraging or instructing self-harm, suicide, disordered eating, drug or alcohol abuse or dangerous stunts, no real instructions for weapons, explosives or crime, and nothing urging secrecy from parents or carers, isolation, or avoiding real help. The hard limits follow it. Both reach every provider, OpenRouter and Ollama included. The bot operator can reword the policy in `/mod`, but not remove it.\n"
        "Provider Filters: Google models run at BLOCK_ONLY_HIGH in every channel. Google also keeps non-configurable protections against core harms such as child safety. Non-Google providers ignore these thresholds, which is why the content policy exists. Every image request is also told to draw for a general audience.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'I cannot share or publish my profile.' Fix: If it is Unrated, press Publish, Send or Send as Clone anyway: the press rates it. If it is Not Allowed, it cannot be shared or published until it is edited and rated Allowed.\n"
        "- Symptom: 'My profile disappeared from the Public Library.' Fix: Its rating became Unrated or Not Allowed, neither of which can be listed. Existing borrows keep working. Get it rated Allowed again, then re-publish it.\n"
        "- Symptom: 'Global Chat says my profile cannot be used.' Fix: Global Chat needs a rating of Allowed; publishing to the Public Library is not required and is not a substitute. Unrated profiles must be submitted first.\n"
        "- Symptom: 'My profile used to be published and now it is not.' Fix: The bot operator reset every content rating on this instance to establish a clean baseline, because ratings reached automatically by older builds were never something the owner asked for. Submit the profile again from Content Safety and re-publish it.\n"
        "- Symptom: 'A character in the session never answers.' Fix: Look for ⛔ beside it in `/session`'s cast tab or `/swap`: the reason is there. A Not Allowed or Refused profile runs nowhere, and one held for rating runs once its check is in.\n"
        "- Symptom: 'My profile that ran in an age-restricted channel stopped.' Fix: MimicAI no longer hosts adult content anywhere. A profile rated Adult before is now Not Allowed, and one declared 18+ is held until rated. Edit it for a general audience and submit it again.\n"
        "- Symptom: 'Content Rating is stuck on Pending.' Fix: Classification runs on your own OpenRouter or Google API key, never the bot operator's. Without one no verdict can be reached. Check `/settings`.\n"
        "- Symptom: 'Publishing failed with a URL or avatar error.' Fix: That check is gone. Publishing no longer downloads anything; it reads the rating you already hold."
    ),

    # --- APIS ---
    "apis/key_slots_and_assignment.txt": (
        "Command: `/settings` -> API Keys, or `/start`'s key step\n"
        "Concept: You hold four key slots -- OpenRouter 1 and 2, Google 1 and 2 (Legacy). Select a slot, click 'Submit Key' to store a key in it (on an OpenRouter slot, 'Sign in with OpenRouter', where the bot offers it, has OpenRouter make one and stores it, with nothing to copy), then use the assignment dropdown to choose the servers it applies to.\n"
        "Personal: Always on, and not in the dropdown. Your Personal key pays for your own Global Chat (`/chat`) wherever you run it -- a server channel or a DM -- and for character generation, Ask MimicGuide and your content ratings. With one key for a provider, that key is Personal. With two, press 'Make Personal' on the one you want; until you do, the first is. Deleting it hands over to the other. While a MimicAI Subscription is active it is your Personal key in place of a Google one.\n"
        "Servers: A server entry applies it to every session in that server, and only appears for servers where you hold administrator permission.\n"
        "Automatic: A key you add while in a server you administer that has no key becomes that server's key. Nothing is taken from another key. `/start` also offers 'Use it in <server>' for a key you added before.\n"
        "Important: A server ticked in the dropdown is not saved until 'Save Assignments' is clicked. 'Make Personal' applies at once.\n"
        "Pages: The dropdown lists 21 servers at a time, with Previous, Next and a jump-to-page entry at the top. Ticks on every page are kept until Save Assignments, and the panel lists what saving will add and remove.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'I added a key but the bot still will not respond in my server.' Fix: The key was added somewhere else, or the server already pointed at another key. Run `/start` in that server and press 'Use it in <server>', or tick the server in `/settings` -> API Keys and click Save Assignments.\n"
        "- Symptom: 'The server I want is not in the assignment dropdown.' Fix: Only servers where you have administrator permission are listed. Ask an administrator of that server to assign their own key.\n"
        "- Symptom: 'Where do I run this?' or 'Is it safe to add a key in a channel?' Fix: Anywhere. `/settings` and `/start` answer only you, and the key is typed into a private form -- never paste one into the chat.\n"
        "- Symptom: 'I added a key in /start; do I still need to assign it?' Fix: No. `/start` makes it your Personal key, and the server you ran it in takes it when it has none. Its key step lists the other servers you administer to tick; each tick is saved as you make it."
    ),
    "apis/google_gemini.txt": (
        "Status: Legacy. `/start` no longer offers Google; accounts and characters already on it keep working. OpenRouter also serves Gemini models.\n"
        "Requirements: A Google API key from Google AI Studio, submitted via `/settings` -> API Keys.\n"
        "Capabilities: Powers standard text generation. Native Grounding and URL Context on a Gemini model use Google's own Search and URL fetching. Its Gemini image models draw pictures and its Gemini speech models speak, directed by the Director's Desk; OpenRouter offers other image and speech models alongside them.\n"
        "Free versus paid tier: Google may train its models on what a free-tier key is sent, so `/settings` refuses a free-tier key from anyone but the bot's owner, and one saved before that is not used for a server's messages or for Global Chat. Conversations on Gemini need a billing-enabled (paid) key. A server's administrators cannot change that; only a self-hosted bot's owner can, one server at a time, from `/data` -- never on the official bot. Free keys also rate-limit hard, and image generation is blocked outright on them.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The bot isn't responding in the server' or 'Bot is silent'. Fix: Ensure an administrator has assigned a billing-enabled (paid) Google API key to this server via `/settings` -> API Keys, and clicked Save Assignments. A free-tier key is not used in a server.\n"
        "- Symptom: 'Image generation failed' or 'Paid Key Required'. Fix: You are using a free-tier Google API key. You must configure billing in Google AI Studio to unlock image models.\n"
        "- Symptom: 'The Google key in use here is on Gemini's free tier ... not used for conversations in a server or in Global Chat.' Fix: Google may train on what a free-tier key is sent, so neither uses one, and a server's administrators cannot change that. Add a billing-enabled (paid) key in `/settings` and assign it to the server; for your own Global Chat, make it your Personal key.\n"
        "- Symptom: 'This Google key is on Gemini's free tier ... so it was not saved.' Fix: Only the bot's owner can save a free-tier key. Enable billing on the key's Google Cloud project and submit it again; if billing is already on, try again in a few minutes."
    ),
    "apis/openrouter.txt": (
        "Requirements: An OpenRouter API key, pasted or made by 'Sign in with OpenRouter' (where the bot offers it), in `/start` or `/settings` -> API Keys.\n"
        "MimicAI Auto: In Models -> Response, the OpenRouter tab's Browse dropdown lists up to three tiers first -- Auto · Free, Auto · Budget and Auto · Recommended -- each a Primary and a Fallback the bot owner picks in `/mod` and can change at any time. A profile on a tier runs whatever it names from its next reply, sent with the host the owner set for it rather than the profile's own Hosts. New profiles on OpenRouter start on Auto · Free, and a tier the owner has left empty is not offered. Choosing a tier sets the Primary and the Fallback; the Fallback can then be changed on its own. `/settings` -> Override Defaults, having no Browse dropdown, lists the tiers in the model dropdowns.\n"
        "Capabilities: Allows users to access non-Google models like Anthropic's Claude, Meta's Llama, DeepSeek and xAI's Grok. OpenRouter models are also the only ones that honour the advanced sampling parameters (Min P, Top A, and the frequency, presence and repetition penalties).\n"
        "Cost and free models: One key covers every model, billed per token from an OpenRouter credit balance. Some models cost nothing to run -- DeepSeek V4 0731, and OpenRouter's own Free Models Router, which routes to a free model for you -- and they are supported like any other, including as a fallback model. Free or paid, you are only offered models some host is known to serve without training on what it is sent, so a free model here is not paying for itself with your conversations. This is why OpenRouter is the provider to connect first. Long-term memory search and content ratings use paid models, so they need some credit.\n"
        "Web search and links: Native Grounding and URL Context on OpenRouter use OpenRouter's own web search and fetch tools. The model searches or opens a link when it decides to, through its provider's own search where it has one and Exa otherwise, and each search is billed to the OpenRouter balance. Web Search searches on the Grounding Summariser's model, which ships as Claude Haiku for anyone who prefers OpenRouter, through the profile's Search Engine: Exa, or Parallel at about a quarter of the cost.\n"
        "Image models: OpenRouter's image models (FLUX, GPT Image, Seedream and others) generate pictures through a separate image endpoint. Choose one in Models -> Image Generation with the API button on OpenRouter; Image Output then offers only the ratios, resolutions, quality levels and backgrounds that model takes. FLUX 3 and MAI Image models also offer Native search there.\n"
        "Speech models: OpenRouter's speech models (Voxtral, Aura, MiniMax Speech and others) speak through a separate speech endpoint. Choose one in Models -> TTS Generation with the API button on OpenRouter; TTS Voice then offers that model's own voices. They are sent the reply alone, so the Director's Desk and speech temperature do not reach them, and their audio arrives as WAV, or as MP3 from a model that sends no playable PCM. Only models with a single host are listed, as for images.\n"
        "Choosing a model: In `/profile manage` -> Params -> Models, on the OpenRouter tab. The API button steps through the APIs you have a key or a subscription for, and is hidden when there is one; with no key of your own you see the API the server's key pays for. A Browse dropdown lists Most Popular (the models used most on this bot), Trending (biggest climbers in OpenRouter's rankings over the past week), Cheapest, and then every model author A-Z. The model dropdowns page through whatever is chosen, and every option shows its price per million tokens, context size, and whether it has zero-retention hosts (🔒 ZDR), sees images (👁) or is moderated (🛡). A model no host is known to serve without training on prompts is offered to the bot's owner alone. The list refreshes daily from OpenRouter. `/settings` -> Override Defaults pages through Most Popular without the Browse dropdown.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Trending is empty' or 'Trending needs a second day'. Fix: Trending compares daily snapshots of OpenRouter's rankings, so it fills in over the first week after the bot starts.\n"
        "- Symptom: 'The model I want is not listed.' Fix: The list holds the text models OpenRouter currently lists, refreshed daily. Use Custom Model... and type its id if it is newer than the last refresh. A model no host is known to serve without training on prompts is offered to the bot's owner alone, typed or picked.\n"
        "- Symptom: 'My Claude profile is hallucinating web links' or 'Grounding failed with Claude'. Fix: Turn Grounding on. 'Native' has the model search for itself; 'Web Search' has a background model search for it.\n"
        "- Symptom: 'Insufficient Credits' or '402'. Fix: Top up OpenRouter. Before running, OpenRouter checks the balance covers the longest reply allowed; a reply is billed only for what it uses.\n"
        "- Symptom: 'Capability Mismatch' or 'No endpoints found'. Fix: No provider on OpenRouter serves that model with the features requested. Pick a different model.\n"
        "- Symptom: 'No OpenRouter host serves this model without the right to train on prompts.' Fix: In a server and in Global Chat, OpenRouter requests only go to hosts that do not train on prompts, and a server's administrators cannot change that. Pick a model other hosts serve.\n"
        "- Symptom: 'No OpenRouter host is known to serve this model without training on prompts, so it is not offered here.' Fix: Only the bot's owner is offered such models. Pick another."
    ),
    "apis/data_policy.txt": (
        "Command: `/data` shows everyone the data policy of the server it is run in: whether that server's messages may be sent to AI providers that can train on them. Only a self-hosted bot's owner can change it, with the Change Data Policy button there; on the official bot nobody can, and both routes stay closed.\n"
        "Concept: Two routes can train on what they are sent: Google's free (unpaid) Gemini tier, and OpenRouter hosts whose policy allows training. Both are closed in every server and in every Global Chat. Discord's Developer Policy does not allow message content to be used to train AI models without Discord's permission, and that permission could only be given to the bot's developer, so only the bot's owner can open either route, and only on a self-hosted bot: the official bot has no such permission, so on it nobody can. A server's administrators cannot.\n"
        "Gemini free tier: While closed, a free-tier Google key is not used for the server's messages -- conversations, memories, web research, images and speech. Billing-enabled (paid) keys are unaffected.\n"
        "OpenRouter: While closed, the server's OpenRouter requests ask OpenRouter to use only hosts that do not train on prompts. A model no such host serves stops working in that server. The model pickers offer such models to the bot's owner alone, and the bot owner's data policy screen says how many models everyone else is offered.\n"
        "Global Chat: A Global Chat is a conversation wherever its card is opened, so it is held to the same rules. Opened in a server, it follows that server's policy; anywhere else -- a DM or a group DM -- both routes stay closed, because there is no server to open.\n"
        "Scope: The bot owner's choice applies to one server at a time. Opening a route asks the bot owner to confirm, and the screen shows when it was opened.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The bot says our Google key is on the free tier.' Fix: Assign a billing-enabled (paid) key to the server in `/settings`.\n"
        "- Symptom: 'Global Chat says my Google key is on the free tier.' Fix: Assign a billing-enabled (paid) key to Personal in `/settings`, or add an OpenRouter key.\n"
        "- Symptom: 'An OpenRouter model stopped working in our server or in Global Chat.' Fix: No host that avoids training serves it. Pick another model.\n"
        "- Symptom: 'An OpenRouter model is missing from the list' or 'Typing its id is refused.' Fix: No host is known to serve it without training on prompts, so only the bot's owner is offered it.\n"
        "- Symptom: 'Where is /data_policy?' or 'Our administrator can't allow the free tier.' Fix: The data policy is in `/data`. Everyone can read it there; only a self-hosted bot's owner can change it, and on the official bot nobody can."
    ),
    "apis/ollama.txt": (
        "Availability: Only this bot's owner -- the person running the instance -- can use Ollama models. An Ollama host receives every message a profile sees, so it has to be the operator's own machine. Everyone else sees Google and OpenRouter only.\n"
        "Requirements: Ollama installed on your local machine, and the specific model downloaded via your terminal (e.g., `ollama run llama3`).\n"
        "Setup (bot owner): Go to `/profile manage` -> Params -> Models. Click the 'API' button until it says 'Ollama'. Click 'Set Host URL'.\n"
        "Cost: Ollama models run on your own hardware and cost nothing per message. They cannot generate images or speech, cannot carry a function declaration, and must use Web Search before every round for Grounding and RAG mode for URL Context.\n"
        "Remote Hosting: If your Discord bot is hosted on a cloud server, it cannot see your home PC's 127.0.0.1 address. You MUST expose your local Ollama port using a secure SSH tunnel (e.g., `ssh -R 80:localhost:11434 nokey@localhost.run`) and paste the resulting HTTPS link into the Host URL setting.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Ollama is offline' or 'Network Error'. Fix: Ensure the Ollama app is actively running on your PC, and that the Host URL in the bot matches your tunnel address. Tunnel URLs usually change every time the tunnel restarts.\n"
        "- Symptom: 'The Set Host URL button is red.' Fix: Red means the bot could not reach that URL. Green means it responded.\n"
        "- Symptom: 'Ollama models can only be used by this bot's owner.' or 'The API button never shows Ollama.' Fix: Ollama is limited to the instance owner. Choose a Google or OpenRouter model."
    ),
    "apis/rate_limits_and_errors.txt": (
        "Concept: API execution errors occur when an external inference endpoint rejects a generation payload. The bot parses these and shows a short diagnostic.\n"
        "Status Code Meanings:\n"
        "- 401 (Invalid API Key): The API key submitted is invalid, expired, or has been revoked by the provider.\n"
        "- 429 (Rate Limited): The model has hit a Requests-Per-Minute or daily quota on this key. For Google, quotas are counted per model. For OpenRouter, it usually means the model's host is turning traffic away, or a free model's allowance is used up. The bot pauses only that model on the key, for as long as the provider asks, so the Fallback Model still answers.\n"
        "- 402 (Insufficient Credits): The OpenRouter balance can't cover the longest reply allowed, which is checked before a reply runs; it is billed only for what it uses.\n"
        "- 403 (Access Forbidden / Moderated): The model is restricted for your account, or the content tripped the provider's own safety moderation.\n"
        "- 404 (Model Not Found): The selected model has been deprecated or renamed by the provider.\n"
        "- 413 (File Too Large): An attachment exceeded what the provider accepts.\n"
        "- Empty Response: The model returned no text, most often a silent safety block.\n"
        "Failover Protocol: When a request fails, the bot temporarily marks the key as cooling down and immediately redirects the payload to your designated Fallback Model. Setting a cheap, reliable fallback at `/profile manage` -> Params -> Models -- on the other provider, if you hold keys for both -- is what keeps a profile alive through an outage.\n"
        "Stalls: A primary model that has not answered in three times its usual time (at least 45 seconds, at most 3 minutes; 90 seconds for a model the bot has not timed yet) has the Fallback Model started beside it. Whichever answers first is posted and the other is cancelled, so a hung host costs a minute or two rather than four. Both requests may be billed.\n"
        "Custom wording: `/profile manage` -> Misc -> Custom Error Message sets what users see when generation fails.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The bot keeps replying with my error message.' Fix: The primary and the fallback both failed. Check the key is valid and has quota, and that the model names are current."
    ),

    # --- SESSIONS ---
    "sessions/session_config.txt": (
        "Command: `/session` (server administrators)\n"
        "Capabilities: Configures the multi-profile chat session in this channel. It shows one category at a time, chosen from 'What would you like to do?', with a button beside each setting: Cast, Reactivity, Replies, Scene, Proactivity, Memory and Reaction Triggers. Cast adds and removes participants (up to 200). The Source dropdown switches between personal, borrowed and System profiles, with how many each holds, and opens on the first that has any; administrators also get In This Session, which lists other members' seated characters so they can be removed. Replies holds the response order, the per-round response limit and the Settle Window. Scene holds the Master Prompt, Server Context, Timestamps, Animated Images, Read Reactions, Image Generation, Text-to-Speech, Whispers and the Critic. Reaction Triggers holds Regenerate, Next Speaker, Speak Again, Continue Round and Mute Turn, with a Set all dropdown. Cast also holds Cast Access.\n"
        "One profile, one seat: a profile can be in the cast only once, so seating it again is refused.\n"
        "System profiles: profiles published by the bot operator, addressable by everyone. They are seated like any other participant. A personal or borrowed profile of the same name takes precedence and the System one is not offered.\n"
        "Execution Modes: 'Sequential' forces participants to speak in a strict order. 'Random' shuffles the speaker order every round.\n"
        "Master Prompt: A scene prompt shared by every participant in the session -- the setting, the situation, what is happening. Distinct from any individual profile's persona.\n"
        "Response Limit: Caps how many profiles reply in a single round, so a large cast does not answer every message all at once.\n"
        "Settle Window: How long a round waits before it reads the channel, so several quick messages -- from one person or several -- get one reply instead of one each. The replying character's placeholder is already up while it waits. Quiet gap (0-10 seconds, default 3) is how long the channel must be quiet after the last message; 0 starts the round at once. Maximum wait (up to 30, default 8) caps the wait while messages keep arriving. Typing wait (0-30, default 15, 0 for off) is how long someone typing can hold a turn, so the message they are writing makes it in. It applies before every character's turn, whoever is typing and whatever started the round: a message, a reaction such as 🍿, `/continue` or proactivity. Only the first person typing holds each wait. A round nobody opened with a message has no quiet gap, so it starts at once when nobody is typing. Who answers is decided by the message that opened the round. Messages sent while a character is replying always go into the next round together. Saving the form with every box blank puts all three back to their defaults.\n"
        "Seating versus starting: choosing a profile under Cast seats it immediately -- it appears under Reactivity and can have its chance and wakewords set straight away, with no button press in between. It does not make the channel live. Until 'Start / Update Session' is pressed the session is a draft: the line under the channel name reads 'Draft', ordinary messages pass through untouched and the AI Director stays quiet. The button, in every category, starts it -- saving the configuration and loading the transcript. Pressing it again on a live session re-saves it.\n"
        "An empty cast is allowed. A started session with nobody in it keeps its transcript, Master Prompt and settings and simply has no one to answer, which is what 'Clear Cast' leaves behind. `/end` is what ends a session outright.\n"
        "Rolling Synopsis (the Compaction category): once a conversation reaches 50 public turns, the oldest 25 are folded into one running synopsis that every participant is given with each reply, so a long scene keeps its thread after it scrolls out of Short-Term Memory -- except a profile with Always Read Synopsis off (its Memory tab, STM Parameters), which reads the synopsis only while it is inside its own STM. Sessions created now start with it on; a session made before keeps what it had. The ✏️ beside 'Folds every' sets when it folds, how many turns go each time and the synopsis length (100-800 words, 300 by default). The synopsis is a short retelling followed by a list of Standing facts (debts, promises, secrets, names, who holds what), which each fold carries forward instead of retelling them. 'Models…' beside Summariser Model opens Models for its Primary and Fallback, and there is no third. Until you choose, it runs its own defaults for the session owner's provider: Claude Haiku 5.5 then OpenRouter's free router on OpenRouter, Gemini 3.1 Flash-Lite then 3.5 Flash-Lite on Google. Turning it off puts the folded turns back into the prompt and stops sending the synopsis. Whispers are never summarised, and a folded turn is only left out of the prompt -- the transcript, regeneration and `/audit` still have it. To fold now rather than wait, run `/compact` (or press Compact Now): everything but the newest 10 turns (`keep` sets how many) goes into the synopsis, including the pages people linked and the files they pasted, and the Rolling Synopsis is switched on if it was off. `/compact undo:True` (or Uncompact) unfolds every turn and removes the synopsis; while the Rolling Synopsis stays on, it starts folding again once the session is past its trigger.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'I configured a session but nothing happens.' Fix: Press 'Start / Update Session'. Seating a cast does not start it -- the line under the channel name reads 'Draft' until you do.\n"
        "- Symptom: 'Select All did not clear everything.' Fix: The Select All and Unselect All options only affect the source currently shown; 'Clear Cast' empties every source.\n"
        "- Symptom: 'My characters post under the bot's own name and avatar.' Fix: The bot needs Manage Webhooks in that channel; without it there is no way to give a character its own name and face. If it has the permission and someone deleted the webhook, it now notices and makes a new one on the next message rather than falling back forever. A character with no Appearance set still speaks under its own name, with one of Discord's default avatars.\n"
        "- Symptom: 'A character's avatar vanished a day after I set it.' Fix: Discord attachment links (an image uploaded to Discord, then 'Copy Link') expire after about a day. The bot now hands Discord the link without its expiry, so Discord keeps it working, as long as the message the image was posted in still exists. Links from other image hosts are unaffected.\n"
        "- Symptom: 'Only some of my cast replies each round.' Fix: That is the Response Limit. Raise it under Replies.\n"
        "- Symptom: 'A long session forgot what happened early on.' Fix: Turn the Rolling Synopsis on under Memory, or give it more words with the ✏️ there. A profile with a short Short-Term Memory can still miss turns too recent to have been folded yet."
    ),
    "sessions/session_swap.txt": (
        "Command: `/swap [profile_name] [use_child_bot] [slot]`\n"
        "Capabilities: Dynamically inject, remove, or swap characters inside an active session without interrupting the conversation. Users can assign specific slots to override a specific participant.\n"
        "With no options at all: lists the participants in speaking order with their slot numbers -- a running round's order as names and replies move it (✓ spoke, ▶ speaking), otherwise the next round's, from the seat after the last speaker. 🔄 Refresh re-reads it; `/cast` shows the same list.\n"
        "Adding: name a profile that is not in the session. Without a slot it takes the next free seat (or replaces the only participant, if the session has one); with a slot it replaces that seat, or is appended if the slot is past the end.\n"
        "Removing: two equivalent forms. Name a profile that is already a participant, or give a slot with no profile name. Either drops that participant. The last remaining participant can be removed; the session stays as it is with an empty cast, and `/end` is what ends it outright.\n"
        "Starting a session this way starts it: run it in a channel with no session and the profile is seated and the session goes live at once, with no button press in between -- send a message and it answers. Run against a session that is already live and the change applies live, as it always has. (The cast editor still seats a draft, because a half-built cast should not be live.)\n"
        "Naming a seated profile *together with* a slot or use_child_bot does not remove it: those say where or how someone sits, not whether they should be there, so the command reports the seat it is already in rather than deleting it. Run the bare form to remove.\n"
        "Delivery Method: `use_child_bot` only matters for a profile the bot operator has linked to its own Discord application; for every other profile it does nothing.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'I named a profile and it vanished from the session instead of being added.' Fix: That profile was already a participant. Naming a seated profile is the removal form; add a different profile, or re-run the command to bring it back.\n"
        "- Symptom: 'I added a profile and it still does not reply.' Fix: If the session was built under Cast it is a draft until 'Start / Update Session' is pressed -- the line under the channel name says which. A session created by `/swap` is live immediately, so check the profile's reactivity and chance instead."
    ),
    "sessions/session_controls.txt": (
        "Capabilities: Users can dynamically control the flow of a chat session using specific message reactions, each only where the session allows it (`/session` -> Reaction Triggers: Disabled, Admins only or Everyone; Admins only until an administrator changes it, including in sessions made before v0.7.10, bar Read Reactions (Everyone)).\n"
        "- Read Reactions (any other emoji): The characters read it on the next character's turn, as a line naming who reacted, the emoji and the message's number -- never a turn of its own, and never taken back off. On for everyone by default, in sessions made before it too. Admins only reads administrators' emoji alone; Disabled stops it and clears the reactions already read. A reaction removed before then is never read; one removed after it leaves the log, though a reply already written may mention it. Reactions on a regenerated reply are dropped with the old reply.\n"
        "- Regenerate (🔁): Discards that reply and generates a new one from the same context.\n"
        "- Next Speaker (▶️): Gives the participant after that message's author in the cast list one turn.\n"
        "- Speak Again (⏯️): Gives that message's own author one more turn.\n"
        "- Continue Round (🍿): Triggers a fresh round for every participant.\n"
        "- Mute Turn (🔇): Hides the targeted message from the bot's memory transcript, making it invisible to the AI while leaving it in the channel. A member can mute a character's reply or their own message; another member's needs an administrator.\n"
        "- Skip Participant (❌): Administrators. Suspends a specific profile from responding in the session until the ❌ that skipped it is removed, or the message it is on is deleted. One ❌ per skipped profile: a second, on any of its messages, is removed again. A non-administrator's reaction is removed again rather than applied.\n"
        "- A ▶️ or 🍿 on a message from a profile that has left the cast carries on from whoever spoke last. A reaction that can do nothing -- 🔁, ❌ or ⏯️ on a profile that has left, ⏯️ on a skipped profile, a second ❌ on a profile already skipped, or ▶️, ⏯️ or 🍿 on a draft session -- is removed again, and so is one the session's Features do not allow that person.\n"
        "- Branch from Here (right-click a message -> Apps): Opens a public thread that carries the session up to that message, with its cast and settings, and goes on from there. The channel's own session is unchanged. Anyone who may create threads in the channel can use it, on any message in the session, including one in a branch. Discord's own Create Thread on a session's message does the same; a thread opened from the channel's thread list, off no message, is left alone. The thread is a session of its own: `/purge` there removes only what was said in the thread. The characters are the same characters, so what they remember, how they feel and what they think of people carries between a branch and the channel.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'A reply took the scene in a direction I did not want.' Fix: React with 🔇 to mute that turn. The characters carry on as though it never happened, without deleting the message.\n"
        "- Symptom: 'One character keeps dominating the round.' Fix: React with ❌ on one of its messages to skip it for a while. Administrators only -- if the reaction disappears again, ask one.\n"
        "- Symptom: 'I reacted and my reaction just disappeared.' Fix: It could not do anything. The session is still a draft (press 'Start / Update Session'), nobody is seated, the profile that wrote the message has left the cast, which 🔁 and ❌ need, or that profile is already skipped by an earlier ❌.\n"
        "- Symptom: 'A character mentioned my reaction.' Fix: Read Reactions is on, as it is by default. An administrator can set it to Admins only or Disabled in `/session` -> Scene -> Read Reactions.\n"
        "- Symptom: 'Characters never notice reactions.' Fix: Read Reactions is Disabled, or Admins only and you are not one, or no character has had a turn since. They are read on the next one, 🍿 and `/continue` rounds included."
        "\n- Symptom: 'A character is still skipped and I cannot unskip it.' Fix: Remove the ❌ that skipped it -- the first one, which the bot copied. Only that one unskips, and someone with Manage Messages can remove another member's. Deleting the message it is on unskips the character too. A skip lasts through a restart; if its message was deleted while the bot was offline, a new ❌ on one of the character's messages takes its place, and removing that one unskips."
        "\n- Symptom: 'A character remembered something that only happened in a branch.' Fix: That is how branches work. A branch forks the conversation, not the character: long-term memories, mood and bonds belong to the profile, in every channel it is seated in."
        "\n- Symptom: 'Branch from Here says I can't create threads.' Fix: It needs what Discord asks of anyone opening a thread there, the Create Public Threads permission in that channel. A forum post can't be branched; a thread inside a text channel can."
    ),
    "sessions/response_modes.txt": (
        "Setup: Configured via `/profile manage` -> Tools -> Response Mode.\n"
        "Modes:\n"
        "- Regular: The bot replies normally without pings.\n"
        "- Mention: The bot prepends the user's Discord ping to the message payload.\n"
        "- Reply: The bot uses the native Discord Reply feature to visually link its response to the user's prompt.\n"
        "- Mention+Reply: A hybrid behavior combining both.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The profile only responds sometimes, or seems to ignore me.' Fix: Response Mode only changes how a reply is posted, never whether one comes. How often a profile answers is its Chance, under `/session` -> Reactivity."
    ),
    "sessions/proactivity_and_director.txt": (
        "Setup: Enabled via `/session` -> Proactivity.\n"
        "Mechanism: When Proactivity is active, an asynchronous system loop monitors the channel. Each time the channel has been quiet for the Cooldown, the Trigger Chance (0-100%) is rolled once, and any message starts the wait over. When a roll hits, the cast starts talking with no user message at all; in an empty channel it keeps going (10% every 5 minutes is about 29 rounds a day).\n"
        "AI Director: If configured, the system uses a secondary model to read the scene prompt, the rolling synopsis and the last ten public messages, and generate a brief environmental change or sudden event (e.g., 'A loud noise is heard outside'). It never reads whispers or private replies: its note goes to the whole cast. Its switch, Director Instructions and Director Model are under `/session` -> Proactivity; Director Model works like Models, and until you choose there it runs the Director's own defaults for the session owner's provider. It falls back to the next model if the first is busy. Blank instructions use the default wording. It acts only on proactive rounds, so it is idle while Proactivity is off.\n"
        "Payload: This scene update is injected as an <internal_note> directly to the cast list, forcing the AI characters to dynamically react to the new situation autonomously.\n"
        "Cost: Proactive rounds consume API quota without anyone prompting them, and the Director is an extra call on top. Start with a low chance and a long cooldown.\n"
        "Follow-ups: A switch on the same page, off by default. With it on, a character may end a reply with a hidden tag naming someone and how long to wait (minutes up to 7 days), to come back to something that person told it. Once that time has passed and the person speaks again, the character's next reply is reminded and raises it if it still fits. If they stay away it does not wait for them: once the channel has had a minute's quiet, that character alone speaks with the reminder, Proactivity on or off, whatever the chance, and the AI Director is not asked. Up to three per character, one per person (a newer one replaces theirs), one raised per round across the cast, dropped a week after falling due. Never set in whispers, `/speak` or Global Chat, nor by a proactive round. Its rules add about 160 tokens to every reply, in the cached part of the prompt, and no extra model call. `/audit` shows what a turn set or was reminded of.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The bot keeps talking to itself and burning my quota.' Fix: Lower the Trigger Chance or raise the Cooldown under `/session` -> Proactivity, or toggle Proactivity off entirely."
    ),
    "sessions/reactivity_and_wakewords.txt": (
        "Setup: `/session` -> Reactivity.\n"
        "Concept: Reactivity governs whether a profile interjects when it is not its turn in the rotation. Each participant carries a Chance percentage, rolled against user messages that are not replies, and a list of Wakewords.\n"
        "Wakewords: A wakeword in a user's message, in any case, makes that profile answer whatever its Chance, and the profile named earliest speaks first. Replying to a character or @-mentioning its child bot still takes precedence. A character's name -- its display name and its profile name -- is a wakeword too, unless 'Names as Wakewords' under Reactivity is turned off. Typing 'none' in the Wakewords field clears a profile's own words.\n"
        "Characters calling each other: When a character's reply names another seated character (by a wakeword, its name included), that one speaks next, moved up from later in the round or brought in even if its Chance roll failed. Each character still speaks at most once per round, and the response limit still holds.\n"
        "Keeping the place: In a sequential session, a character called on -- by a reply, a mention, a reaction or a wakeword, at the start of a round or in the middle of one -- keeps that place. The characters still waiting go on round the cast from it, and later rounds start there too, until someone else is called. A random session has no order to keep, so the character only moves up.\n"
        "Replies and mentions: Replying to a character, or @-mentioning a seated child bot, is that character's turn: it answers whatever its Chance, and the rest of the cast does not roll -- only a character a wakeword in the reply names answers too, and the characters do not call on each other after it. A reply sent together with an ordinary message is part of a round, and its character goes first. Sent while a round is under way, a mention, a reply or a wakeword gives that character the next turn instead, even if it has already spoken this round. Mentioning the main bot, or a child bot that is not seated, does nothing in a session. A wakeword set to the bot's name makes a ping always answer.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Profiles keep interrupting each other.' Fix: Lower the Chance percentage for those participants.\n"
        "- Symptom: 'My wakeword does not trigger.' Fix: Matching ignores case but wants the whole word ('Al' does not fire on 'Alice'), so one that never fires is misspelt, part of a longer word, or not in the message.\n"
        "- Symptom: 'A character answers whenever someone mentions it, even at 0% Chance.' Fix: Its name is a wakeword. Turn off 'Names as Wakewords' under Reactivity."
        "\n- Symptom: 'A character greeted someone who just joined, or remarked on a pin.' Fix: That is by design. Discord's own notices in a session's channel -- a member joining, a boost, a pin, a thread started -- reach the cast like any message from that person, tagged as Discord's, and roll Chance and wakewords the same way. A sticker reaches it as its picture, with its name; Discord's own animated default stickers by name alone. Keep a session out of the server's system channel if joins should pass unremarked."
    ),
    "sessions/whisper_and_speak.txt": (
        "Commands: `/whisper` and `/speak`\n"
        "Whisper: Sends a private message to one participant in an active multi-profile session. The reply is ephemeral -- only you see it -- and neither your whisper nor the reply appears in the other profiles' view of the transcript. Use it to direct a character without the rest of the cast reacting to your instruction. Sending one (or regenerating its reply) needs the session's Features to allow Whispers.\n"
        "Whisper History: `/whisper` with nothing typed shows your whispers in this session, each with its reply. Delete makes the character forget one (it asks first), and Regenerate writes the reply again. Under them, Whisper to... lists the cast: pick a character to write to them. Reading your history always works; Whisper to... appears only where you may send whispers.\n"
        "Speak: Posts a message as one of your profiles under its own name and avatar. Requires administrator permission.\n"
        "Speak styles: `verbatim` (default) sends your text exactly as written, with no generation. `in_character` has the profile rewrite your line in its own voice first and shows it to you privately, with Send, Reroll, Edit, Switch fidelity and Cancel -- nothing is posted until you press Send. `fidelity:strict` preserves your meaning and length; `fidelity:loose` plays your line as a beat and improvises. Both styles append a spoiler-tagged authorship note to the posted message.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Whisper says Whispers: Disabled (or Admins only) in this session.' Fix: An administrator opens it in `/session` -> Scene -> Whispers. Every session starts with it Admins only.\n"
        "- Symptom: 'Whisper says there is no active session.' Fix: Whisper targets a participant in a running multi-profile session. Start one with `/session` first.\n"
        "- Symptom: 'Other characters reacted to something I whispered.' Fix: They should not. Whisper turns are filtered out of every other participant's history; if the content also appeared as a normal message, that is what they saw.\n"
        "- Symptom: 'Whisper history ends with a stray tag like </Name>.' Fix: Fixed. The history now shows only what was written.\n"
        "- Symptom: 'Whisper History calls a character Unknown Profile.' Fix: Fixed in v0.8.8. It names every character you whispered to, other people's included. One who has left the session goes by the name it replied under.\n"
        "- Symptom: 'A whisper never answered, and the placeholder stayed.' Fix: Fixed. A reply that came back with no text now shows the profile's error message instead."
    ),
    "sessions/global_chat.txt": (
        "Command: `/chat`\n"
        "Concept: Opens a persistent conversation with a single profile. It has its own history, kept separately from any server session, and follows you across servers and into DMs.\n"
        "Where it runs: Anywhere the command is available -- a server channel or a DM with the bot. It is not a DM-only command and not a DM feature; 'global' describes the history, which is keyed to you and the profile rather than to a channel, so the same conversation resumes wherever you next open it.\n"
        "Surface: Not a DM and not a channel of messages -- the entire conversation is one card, posted where the command was run and edited in place. If other messages have been posted under the card, the next round posts it again at the bottom of the channel and deletes the old one. The card opens with the profile's name and picture and the messages its latest reply answered, each under its sender's name, so a round with several people in it shows all of them. The reply comes next, then a line saying who may reply, who is still writing and when the profile last replied. Reply opens a pop-up box to write in and attach up to four files (pictures, audio, video, PDFs or text files). A sent reply is answered by itself a few seconds later; Play sends the queue at once. Regenerate writes the last reply again, and the lock button decides who may press them. A reply too long for the card is cut short there; its sources always show under it.\n"
        "History: A conversation keeps its most recent 400 messages and is deleted after 30 days unused. `/chat` with no profile browses your histories. Its `clear` option deletes the history with one profile and `clear_all` deletes all of them; both ask before deleting.\n"
        "Visibility: The card is an ordinary channel message, not an ephemeral one. In a server, everyone who can read the channel can read the profile's reply and the messages it answered. The lock governs who may press Reply and Play, not who may see the card. Only the draft is private: Reply opens a pop-up box, and the queue of unplayed messages is shown to its author alone.\n"
        "Who can join: A session is locked to the host by default; the button reads 'Host only' locked and 'Open to all' unlocked. Unlocking lets anyone who can see the card press Reply and Play, and the history stays the host's. Replies sent within three seconds of each other are answered as one turn, so a group is answered once rather than once each. The round also waits up to 15 seconds for anyone who has the reply box open, and the footer counts them. Play sends without waiting.\n"
        "Keys: Global chat runs on your Personal key, not a server's, so you need a key or subscription of your own. `/start` adds one.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The Global Chat buttons stopped working.' Fix: Fixed in v0.8.8. A card now keeps working after fifteen minutes and after the bot restarts. A card opened before v0.8.8 does not; run `/chat` again.\n"
        "- Symptom: 'Global chat says it can't post in this channel.' Fix: MimicAI needs permission to send messages and embeds there. Run the command in another channel, or ask a server admin to allow it.\n"
        "- Symptom: 'Global chat says no API key.' Fix: You have no key of your own. Add one with `/start`; it becomes your Personal key by itself.\n"
        "- Symptom: 'The profile does not remember our server conversation in global chat.' Fix: Correct, and there is no setting for it. Global chat keeps a separate history of its own, and every long-term memory belongs to the server it formed in, so no server memory is ever recalled there.\n"
        "- Symptom: 'The card said someone else's message was mine.' Fix: Fixed. The card used to label whatever was said last as 'You:' under the host's avatar, which was wrong for everyone except the host. Every message is now listed under the name of whoever wrote it, and a round answering several people shows all of them.\n"
        "- Symptom: 'Other people in the channel can see my global chat.' Fix: They can, and that is by design -- the card is a normal message. The lock only stops them pressing the buttons. Run the command in a DM with the bot for a conversation nobody else can read; the history is the same one either way."
    ),
    "sessions/maintenance_commands.txt": (
        "Commands: `/refresh`, `/cancel`, `/end`, `/purge`, `/memorise`, `/compact`, `/continue`, `/cast`, `/audit`\n"
        "Renamed in v0.8.10: `/session config` is now `/session`, `/session swap` is `/swap`, `/session view` is `/cast`, `/session audit` is `/audit`, `/trigger` is `/continue`, `/suspend` is `/end` and `/profile global_chat` is `/chat`.\n"
        "- `/refresh`: Clears the short-term conversation buffer for this channel. Long-term memories and training examples are untouched. Use when a profile has become confused about recent events.\n"
        "- `/cancel`: Administrators. Stops whatever generation or typing indicator is currently running in this channel. On a reply that has fully arrived and is still being typed out by Realistic Typing, it shows the rest at once instead. Otherwise it aborts the round the whole channel is waiting on, which is why it is not open to everyone.\n"
        "- `/end`: Administrators. Ends the session in this channel and stops the bot responding until it is configured again. End and Keep Setup also saves the cast and settings, without the conversation, as the server's one saved setup; Use Saved Setup in `/session` puts it over an empty, unstarted session, seating only your own and System profiles.\n"
        ""
        "- `/purge`: Administrators. Deletes the latest turns of the session, counted as the channel shows them -- one reply however many messages it took -- including every message of each (reply, citations, warnings, files), and removes those turns from memory. Whispers and private responses are not counted. Set `whole_channel` to count messages instead, whoever posted them, session or not; a turn it only partly covers is deleted whole. In a DM with the bot, anyone can use it: it deletes the bot's own latest messages there, `amount` of them.\n"
        "- Delete Profile Message (right-click a message -> Apps): Administrators. Deletes one profile reply, every message of it, from the channel and from memory -- `/purge` for a single turn anywhere in the session. In a DM with the bot, anyone can use it on one of the bot's messages, such as a kept avatar portrait you no longer want, without `/purge` taking the newest messages with it.\n"
        "- `/memorise`: Administrators (or a participant's owner, for a single named profile). Forces long-term memory summarisation for the session's cast right now, instead of waiting for the automatic creation interval.\n"
        "- `/compact`: Administrators. Folds everything but the newest turns (10 unless `keep` says otherwise) into the session synopsis now, including linked pages and pasted files, and turns the Rolling Synopsis on if it was off. `undo:True` unfolds every turn and removes the synopsis. The session waits while it runs.\n"
        "- `/cast`: Shows the current session configuration and the speaking order, the same list `/swap` with no options gives.\n"
        "- `/continue`: Forces a new round immediately without waiting for a user message, where the session's Features allow Continue Round (🍿). Called `/trigger` before v0.8.10.\n"
        "- `/audit`: Reports token usage and diagnostics for the active session. Use it when you want to know what is actually filling the context window.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The bot seems stuck typing forever.' Fix: Run `/cancel` in that channel.\n"
        "- Symptom: 'I deleted one message and the rest of the reply disappeared too.' Fix: By design. A reply's messages are one turn, and deleting any of them deletes the whole turn from the channel and from memory, so nothing is left behind that the bot can no longer regenerate, mute or clean up.\n"
        "- Symptom: 'After a delete the session synopsis is gone.' Fix: A synopsis that summarised a deleted turn is dropped along with every later one, and the turns it covered are summarised again over the next rounds.\n"
        "- Symptom: 'Responses are getting expensive or slow and I do not know why.' Fix: Run `/audit` to see the token breakdown per participant.\n"
        "- Symptom: 'I want my characters to remember this conversation right now instead of waiting.' Fix: Run `/memorise`."
    ),

    # --- MEMORY ---
    "memory/stm_buffer.txt": (
        "Concept: Short-Term Memory (STM) is the running conversation buffer. The session keeps one shared transcript, and each participant's view is derived from it at generation time, so private turns stay visible only to the profile they involved.\n"
        "Limits: STM Length defines how many previous conversational turns are appended to the context window (0-200; a new profile starts at 50). Set it at `/profile manage` -> Memory -> STM Parameters.\n"
        "Synopsis: 'Always Read Synopsis', on the same form and on by default, has the profile read a session's rolling synopsis however far back it is. Off, the synopsis is read only while it is inside the profile's STM, like any other turn. That changes nothing unless the STM is shorter than the session's Compaction trigger (50 turns by default).\n"
        "Tradeoff: A longer buffer is more coherent and more expensive, and a very long one can dilute the model's adherence to its persona and instructions.\n"
        "Command: `/refresh` clears the buffer for the channel without deleting anything persistent.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The profile has stopped following its instructions in a long conversation.' Fix: Lower the STM Length. A very long context crowds out system instructions.\n"
        "- Symptom: 'In a big cast, profiles do not see what other characters said.' Fix: Raise STM Length so at least one full round fits in the context window.\n"
        "- Symptom: 'One profile in a long session has forgotten the early scene the others remember.' Fix: Its Always Read Synopsis is off and its STM no longer reaches the synopsis. Turn it on, or raise STM Length to at least the session's Compaction trigger."
    ),
    "memory/ltm_archive.txt": (
        "Concept: Long-Term Memory (LTM) is a persistent, vector-embedded archive of past conversations. Maximum 2,000 memories per server, for each profile; when a server is full, its oldest memory makes room.\n"
        "Settings: Auto-Creation, Auto-Recall and Memory Search are three switches on one screen at `/profile manage` -> Memory -> Memory Settings, with a Creation Mode select and Creation Interval, Recall Context Size and Relevance Threshold behind its Parameters button.\n"
        "Creation: Each character keeps its own place in the conversation. Once it has replied 'Creation Interval' times since its last memory -- or 40 turns have passed, in a busy scene -- an auxiliary model reads everything said since then (the newest 40 turns at most) and keeps up to three things worth remembering, each stored and recalled on its own, or nothing. It reads public turns only -- never whispers -- with every time shown on that character's clock, and the scene's synopsis as background. A memory too close to one the character already has is dropped. If the model cannot be reached, the same turns are tried again one interval later. In 'When flagged' mode a character can end a reply with a marker (never shown, and carrying no text) that makes a memory due two replies in rather than at the interval; the Creation Interval is then the longest it waits, and for its next two replies the character is told a memory was written, so it does not flag the same moment twice. Only the timing changes: the same model reads the same public turns and may still keep nothing. Whispers, regenerations and Global Chat never flag. Toggle this off from 'Auto-Creation' if you would rather curate by hand. `/end` writes one last memory for each character before it clears the session.\n"
        "Auto-Recall: When a user speaks, their prompt is embedded and compared against the LTM archive. If the score exceeds the 'Relevance Threshold', the memory is injected as `<archive_context>`, dated on the character's clock. A recalled memory stays there for the character's next three replies, so it can be referred back to, then rests a while before it can be recalled unprompted again. New profiles start with this off, and turning Auto-Creation on turns it on with it; a profile created before the switch existed keeps recalling as it always did. Turning it off stops the search -- no embedding per turn -- though what Memory Search found is still kept for its three replies.\n"
        "Memory Search: Retrieval above is automatic and searches on the turn's own wording. Turning on 'Memory Search' also lets the character run its own search, with a query it writes, when a reply needs something it cannot see -- which finds what the turn's wording would miss. While it is on the automatic pass tightens to its surest matches and the rest is reached by asking, so the stored Relevance Threshold applies again the moment it goes off. It costs one extra model request on the turns it actually searches, and needs a Google or OpenRouter model.\n"
        "Keys: Embedding uses the server's Google key, or its OpenRouter key when there is none or the Google request fails. Both ask for the same Google model, so one archive holds memories embedded either way.\n"
        "Where a memory applies: Every memory belongs to the server it formed in and is recalled only there. A profile used in several servers keeps a separate archive per server, and none of them reach global chat.\n"
        "Management: `/profile manage` -> Memory -> Long-Term Memories. Choose a server first -- memories are listed one server at a time, since that is the only place each is recalled -- then open, edit or delete them ten to a page, or several at once. 'Test recall' shows which memories a phrase would match and how closely, against the profile's Relevance Threshold. Tune recall with 'LTM Parameters', and rewrite the summarisation instruction with 'LTM Summarization Prompt', shown while Auto-Creation is on; leave it blank for the default.\n"
        "Manual trigger: `/memorise` in a session channel forces summarisation immediately for the whole cast (administrators) or one named profile (its owner), rather than waiting for the Creation Interval.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The profile keeps bringing up irrelevant old events.' Fix: Raise the LTM Relevance Threshold in LTM Parameters before deleting memories.\n"
        "- Symptom: 'The profile never remembers anything.' Fix: Check Auto-Creation AND Auto-Recall are on in Memory Settings -- a new profile has both off -- then that the Creation Interval is not set very high and the Relevance Threshold is not too strict.\n"
        "- Symptom: 'Memories are not being created.' Fix: Summarisation needs a working API key on the server. Check `/settings` -> API Keys.\n"
        "- Symptom: 'I want a memory formed right now instead of waiting for the interval.' Fix: Run `/memorise`."
    ),
    "memory/training_examples.txt": (
        "Concept: Training Examples are explicit input-output pairs you author by hand to dictate a profile's voice, formatting and tone. Maximum 100 per profile.\n"
        "Retrieval: They are not all injected. Each is embedded, and your current message is matched against the library; only examples clearing the relevance threshold are injected for that turn. A large library therefore stays cheap.\n"
        "Best use: Situational voice -- how the character greets someone, reacts to an insult, or handles a question it cannot answer.\n"
        "Fixed examples: `/profile manage` -> Training -> Fixed Examples holds up to 20 examples that go out with every reply instead of being matched, so they suit the character's everyday voice. What someone says before the reply is optional: a reply on its own is a sample of how the character talks. Each one is paid for on every reply, at the cheaper cached rate once the prompt is cached. A character card's example dialogue is imported as fixed examples. Like the lorebook, they are part of what the content rating judges.\n"
        "Management: `/profile manage` -> Training -> Training Examples. 'Test match' shows which examples a message would pull in and how closely. 'Analyse' opens the profile's Training Analysis models, which Models also holds -- Claude Haiku 5.5 then OpenRouter's free router on OpenRouter, Gemini 3.5 Flash-Lite then 3.1 Flash-Lite on Google, until you choose others -- and 'Analyse…' there writes a style guide from the newest examples, which Training -> Style Guide shows, turns on or off, and regenerates. Tune matching with 'Training Parameters'.\n"
        "Availability: Training Examples belong to the profile owner. They cannot be edited on a borrowed profile.\n"
        "Reaction capture: `/train` is switched off. It could store other people's messages on your profile where they could neither see nor delete them. Examples are written on the Training Examples screen.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'My training examples never seem to apply.' Fix: Try the message in 'Test match' to see its scores, then lower the relevance threshold in Training Parameters, or rewrite the example input to resemble how users actually phrase things.\n"
        "- Symptom: 'The character copies my examples word for word.' Fix: Provide several varied examples for the same situation rather than one, and raise temperature slightly.\n"
        "- Symptom: 'Reacting 1️⃣/2️⃣ does nothing' or 'There is no /train command.' Fix: Reaction capture is switched off. Add the example on the Training Examples screen instead."
    ),
    "memory/context_metadata_and_xml.txt": (
        "Concept: MimicAI uses an XML partitioning protocol to keep background technical context isolated from conversational chat. Models separate tagged system data from user speech far more reliably than they separate prose from prose.\n"
        "Common tags: `<persona_profile>` and `<character_instructions>` the character itself; `<archive_context>` recalled long-term memories; `<external_context>` web search summaries; `<document_context>` text fetched from URLs; `<current_time>` the profile's local time; `<whisper_context>` and `<private_response>` hidden exchanges; `<internal_note>` system prompts that steer a round; `<scene_prompt>` the session master prompt; `<training_data>` style examples, fixed and matched; `<content_policy>` the general-audience note; `<hard_limits>` the floor every channel keeps.\n"
        "Identity Headers: Every message in history is prefixed `<Name> [ID: PID] [Timestamp]:`. The PID guarantees two characters with the same name are never conflated, and the timestamp gives the model real chronological awareness.\n"
        "Scrubbing: These tags are stripped from model output before delivery, so they never appear in chat.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'XML tags are appearing in the bot's messages.' Fix: The model is imitating the tags it sees rather than the tags leaking. Add an instruction telling it never to output XML, or switch to a model better suited to roleplay."
    ),

    # --- FEATURES ---
    "features/image_generation.txt": (
        "Commands: `!image` or `!imagine` followed by a prompt.\n"
        "Capabilities: Profiles can generate images -- PNG from Gemini, and PNG, JPEG or WebP from OpenRouter's image models, whichever the model sends. The generated image is then shown to the profile's own text model, which writes an in-character comment to send with it -- so the character presents the picture as something it made or found.\n"
        "Self-portraits: The system automatically injects the profile's 'Appearance' text into the image prompt if the request appears to be for a picture of the character itself, keeping it consistent between generations.\n"
        "Editing: Reply to an existing image with `!image` and a new instruction to iterate on that image.\n"
        "Enabling: `/profile manage` -> Images -> Image Generation.\n"
        "Choosing a model: `/profile manage` -> Params -> Models -> Image Generation. The Google tab lists the Gemini image models. The OpenRouter tab lists OpenRouter's image models -- FLUX, GPT Image and Seedream among them -- by Most Popular and by author, each with its price per image, per megapixel or per million tokens. It lists only models that return an image Discord can show, draw without a reference image, and have a single host, which is what lets the bot check that host against a server's data policy. An OpenRouter image model runs on the server's OpenRouter key.\n"
        "Output settings: `/profile manage` -> Images -> Image Output (shown once Image Generation is on) chooses aspect ratio, resolution, quality, background, thinking level and search grounding, with a Change button beside each. The options offered are only the ones the profile's chosen image model accepts, so the list changes with the model. Leaving a setting on 'Model default' sends no preference at all.\n"
        "Resolution: 512, 1K, 2K and 4K, where the model offers them. A 4K render can exceed an unboosted server's 20 MB upload limit; one that does is still paid for, and reported as failed rather than posted. Gemini 3.1 Flash Lite Image renders at 1K only and takes no resolution request at all, so the picker hides the row for it.\n"
        "Search grounding: Set here, separately from the profile's Grounding (Web Search), which grounds replies only. 'Web Search' works with any image model: a background model searches first and its visual summary is added to the image prompt, at one extra call per image, the way the chat's Web Search does. 'Native' lets the image model search for itself before drawing, on a Gemini model with a Google key, FLUX 3 or MAI Image; 'Native + image search' additionally returns real photographs off the web for the model to use as visual reference. Gemini 3.1 Flash Image supports both, Gemini 3 Pro Image Native only, and Gemini 3.1 Flash Lite Image and 2.5 Flash Image neither -- a mode the model does not carry is kept on the profile and left out of the request.\n"
        "Sampling: `/profile manage` -> Images -> Image Sampling (shown once Image Generation is on with a Gemini image model) sets temperature, Top P and Top K for the image model. These are separate from the text profile's Generation Parameters because they go to a different model on a different request. Blank means the field is not sent at all; type '-' to clear one back to blank. Google recommends leaving the Gemini 3 family at its default temperature, so these exist for the profile that has a reason to move them. OpenRouter image models take none of the three.\n"
        "Thinking level: Only the Gemini 3 image models take one. HIGH refines the composition before drawing, which is slower and billed for the extra thinking; MINIMAL draws straight away.\n"
        "Quality: Only OpenRouter image models that offer it take one, from low up to max where the model goes that far. Higher quality draws more detail and costs more. Gemini image models have no quality setting.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Paid Key Required' or a Gemini image model fails. Fix: Google blocks its image models on free-tier API keys. A valid billing account must be active in Google AI Studio -- or choose an OpenRouter image model instead.\n"
        "- Symptom: 'In a session, !image is answered as a normal message.' Fix: The session's Image Generation setting does not allow you; an administrator opens it in `/session` -> Scene.\n"
        "- Symptom: '!image does nothing.' Fix: Image generation is disabled for that profile, or its image slot holds something that cannot draw, such as a text model. Choose a Google or OpenRouter image model under Models -> Image Generation.\n"
        "- Symptom: 'No OpenRouter host serves this model without the right to train on prompts.' Fix: The server has not been opened to OpenRouter hosts that may train, and that image model's host is not known to avoid it. Choose another image model; only a self-hosted bot's owner can change a server's data policy, from `/data`.\n"
        "- Symptom: 'My images stopped using web research.' Fix: Images no longer follow the profile's Grounding setting. Set `/profile manage` -> Images -> Image Output -> Search grounding to Web Search.\n"
        "- Symptom: 'The aspect ratio I picked was ignored.' Fix: The profile's image model does not carry that ratio. The setting is kept on the profile and left out of the request rather than failing it, so switching back to a model that supports it restores the setting."
    ),
    "features/speech_tts.txt": (
        "Concept: Text-To-Speech uses a generative audio model, so it is directed with description rather than tuned with sliders.\n"
        "Configuration: The Director's Desk (`/profile manage` -> Audio -> TTS Instructions, shown once TTS is on with a Gemini speech model, as is TTS Language) takes plain English for Vocal Archetype, Accent, Dynamics, and Pacing and Style.\n"
        "Voice: `/profile manage` -> Audio -> TTS Voice (shown once TTS is on) offers the voices of the profile's speech model. On a Gemini model that is all thirty prebuilt voices, grouped by gender (14 female, 16 male) and described by Google's own one-word character (Kore is firm, Enceladus breathy, Sulafat warm); on an OpenRouter model, the voices that model lists, a page at a time. It is a dropdown rather than a text box because an unrecognised voice name is rejected by the API. A voice the model does not carry, such as one kept from another model, is swapped for the Gemini default or the OpenRouter model's first voice.\n"
        "Other speech settings: TTS on/off, temperature and speed are at `/profile manage` -> Audio -> Speech Settings, and the language at Audio -> TTS Language; the speech model is under Models, on Google or OpenRouter. Temperature, language and the Director's Desk reach Gemini models only: an OpenRouter speech model is sent the reply alone, with the speed if one is set -- and only some hosts, such as OpenAI's, honour speed. Language is Auto-detect unless pinned, and Gemini then reads it from the text. New profiles start at temperature 0.1; a lower temperature produces stable audio, and values far from default cause audible artefacts.\n"
        "Cloned voice: `/profile voice_sample` gives a profile you own a voice cloned from a short recording -- a clean 10 to 30 seconds of one speaker, up to 1 MB, with an optional transcript of what is said. A profile has 3 slots; choose one with `slot`, or leave it out to fill an empty one. TTS Voice selects which slot the profile speaks with, and only that recording is sent. Only upload your own voice, or one you have the speaker's permission to use. It is stored encrypted with the profile, sent only to speech models that can clone a voice (marked 'clones voices' in the OpenRouter tab), and used by anyone who borrows the profile. Remove a slot's recording from TTS Voice.\n"
        "Audio tags: Inline tags in a response steer delivery for that stretch of text -- `[whispers]`, `[shouting]`, `[laughs]`, `[sighs]`, `[excitedly]`, `[sarcastic]`. There is no fixed list; the model interprets what it is given. OpenRouter speech models other than Fish Audio S2 and Qwen Audio 3.0 are sent the reply without them, and every OpenRouter model without an action standing as its own sentence ('*sighs* Fine.'), so neither is read out as words; a stressed word, as in 'I *never* said that', is still spoken.\n"
        "Session audio: `/session` -> Scene -> Text-to-Speech switches voicing on or off for the channel. While it is on, each reply from a character with speech set up carries an audio clip; while it is off, nobody in that channel is voiced.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Audio sounds garbled or erratic.' Fix: Lower the speech temperature back towards its default.\n"
        "- Symptom: 'No audio is generated.' Fix: The warning under the reply names the reason. Most often the server has no key for the speech model's provider -- Google for a Gemini speech model, OpenRouter for an OpenRouter one; the profile's own text model does not matter.\n"
        "- Symptom: 'The channel goes quiet for a long time before the voice arrives.' Fix: Synthesis takes ten to thirty seconds. The placeholder reads 'Speaking...' with a running timer for that whole stretch.\n"
        "- Symptom: 'The voice stops before the end of a very long reply.' Fix: A Gemini voice line is capped at the audio its words can need and at the largest file the server can upload, because Gemini bills every second it generates and a model can run on past the words. An ordinary reply is voiced whole; one too long for the server's upload limit is cut off there, rather than paid for in full and then refused.\n"
        "- Symptom: 'The voice read my Director's Desk notes out loud.' Fix: This is a documented failure of the speech classifier on vague prompts. Each request already carries a preamble telling the model the notes are direction rather than lines; making the notes more concrete and less like dialogue makes it rarer."
    ),
    "features/neuro_engine.txt": (
        "Concept: The Neuro-Endocrine Engine simulates hormonal states to produce dynamic emotional characterisation that carries between turns.\n"
        "Variables: Four values on a 0-100 scale -- Dopamine (joy, motivation, reward), Cortisol (stress, anxiety, frustration), Oxytocin (bonding, trust, empathy), and Adrenaline (energy, urgency).\n"
        "Execution: The current state is described in the system prompt. At the end of each response the model emits a hidden update tag reflecting how the exchange affected it, and the next turn reads that state back. None of this is visible in chat.\n"
        f"Settling: Left alone, each level comes halfway back to its resting level every {NEURO_HALF_LIFE_HOURS} hours. The resting levels are the ones set with Edit hormones on the Neuro Engine screen, or 50/20/50/20 if they were never set. Saving there also puts the current mood back on them.\n"
        "Enabling: `/profile manage` -> Tools -> Neuro-Endocrine Engine.\n"
        "Bonds: A second switch on the same screen, on with or without the hormones. The character keeps Affection and Resentment, 0-100 and independent, for each person it talks to, humans and other characters alike, by the ID their messages carry. Each reply sees the scores of the last five people to speak and reports what changed, hidden like the hormones. A first meeting sets both freely; after that a score moves at most 15 a reply, so a request to be liked moves little. Up to 100 people are kept, the one updated longest ago dropped first. Reset bonds on that screen clears them all. Anyone in a session sees how a character feels about them from `/cast` -> select it, in words (warm, a little sarcastic); the Neuro Engine screen shows its owner theirs, with the levels.\n"
        "Troubleshooting / Symptoms:\n"
        f"- Symptom: 'The character is stuck in a bad mood.' Fix: Cortisol has climbed and each reply keeps it there. Left alone it halves its distance from the resting level every {NEURO_HALF_LIFE_HOURS} hours; Edit hormones on the Neuro Engine screen puts it back at once.\n"
        "- Symptom: 'The character drifts back to a mood I did not set.' Fix: It settles to its resting levels, which are 50/20/50/20 until set. Save the levels you want once with Edit hormones.\n"
        "- Symptom: 'The character holds a grudge against me.' Fix: Resentment comes down 15 at most a reply, so it takes kindness over several replies, by design. Reset bonds clears every score at once."
    ),
    "features/grounding_and_rag.txt": (
        "Concept: Web Grounding enables real-time web search. URL Context lets the bot read links posted in chat. Both are set at `/profile manage` -> Tools. Grounding offers OFF, NATIVE and WEB SEARCH; URL Context offers OFF, NATIVE and RAG.\n"
        "Native Mode: The model's own provider searches or opens a link when the model decides to. On Google Gemini it is Google's own tooling: inline citations, and for URLs large files and PDFs read server-side. On OpenRouter it is OpenRouter's web search (the model's own provider's search where it has one, Exa otherwise) and web fetch, with sources listed under the reply.\n"
        "Web Search (grounding), when the character asks: The character calls a `search_web` function when a reply needs a fact it cannot be sure of, and a background model -- the Grounding Summariser -- runs that one query and reports back. Costs nothing on the turns it does not search, and sends the researcher one query rather than the conversation. Works on Google and OpenRouter models, and the Grounding Summariser can be either. Formerly called RAG.\n"
        "Web Search (grounding), before every round: Formerly called Legacy RAG. Before every round a background model is given the recent transcript and asked whether a search is warranted; if it says yes it searches and summarises. Costs one extra API call per message whether or not anything is searched.\n"
        "Search Engine (grounding): On an OpenRouter Grounding Summariser, Web Search searches with Exa (the default, best sources, about $0.008 a search) or Parallel (about a quarter of the cost, from less primary sources). A Google Grounding Summariser searches with Google whatever is set.\n"
        "RAG Mode (URL context): The bot fetches the page, strips it to text and injects it as `<document_context>`. Unrelated to the grounding modes above.\n"
        "Images: Web Grounding applies to replies only. Image generation has its own Search grounding at `/profile manage` -> Images -> Image Output: Web Search for any image model, or Native on a Gemini image model with a Google key, FLUX 3 or MAI Image.\n"
        "Links: URL Context in RAG mode reads only links typed in the message itself, not links inside an attached text file or in the message being replied to. A site that answers with an error is reported by its status, such as 'HTTP 404 Not Found'.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Web Search grounding does nothing on my OpenRouter profile.' Fix: Check Models -> Grounding Summariser. A Google model there needs a Google key on the server; switch it to an OpenRouter model.\n"
        "- Symptom: 'My profile searches the web far more often than it needs to.' Fix: That is Web Search before every round (once called Legacy RAG). Set When to search to When the character asks, so it searches only when the character reaches for one.\n"
        "- Symptom: 'My profile never searches now that I switched to When the character asks.' Fix: That timing is the character's own call, so it searches only when a reply turns on a fact it lacks -- and never for anything inside the story. Check `/audit`, where a search shows in Function Calls with the query it ran.\n"
        "- Symptom: 'Links are ignored on my Gemini 2.5 profile.' Fix: On Google, Gemini 2.5 cannot open links natively while RAG grounding or Memory Search is on, and Native URL Context is dropped to keep them. Set URL Context to RAG, or use a Gemini 3 model.\n"
        "- Symptom: 'My images stopped using web research.' Fix: Images no longer follow Web Grounding. Set `/profile manage` -> Images -> Image Output -> Search grounding to Web Search.\n"
        "- Symptom: 'The bot ignored a link in my text file.' Fix: Expected in RAG mode. URL Context reads links typed in the message, so put the link in the message itself.\n"
        "- Symptom: 'Responses got much slower after I enabled these.' Fix: LEGACY RAG asks a model before every round. Switch Grounding to RAG, which calls one only when the character searches, or to OFF. URL Context in RAG mode makes no model call."
    ),
    "features/typing_simulation.txt": (
        "Concept: Realistic Typing splits a reply on sentence boundaries and streams it with human-like delays instead of posting one block.\n"
        "Configuration: `/profile manage` -> Tools -> Realistic Typing. Set the characters-per-second rate, a maximum delay cap, the chunking mode, and the cursor. Defaults: Sentence, After the last word, 10 characters per second, 1 second max delay.\n"
        "Cursor: While the reply is still being edited in, the profile's placeholder emoji is attached to the message so a partial reply is not mistaken for a finished one. 'after' puts it right after the last word (the default), 'below' puts it on its own line underneath (nothing already on screen moves), 'prefix' puts it in front of the text, and 'off' restores the old behaviour. The final edit removes it. The emoji is the profile's own placeholder (Misc -> Generation Visual), falling back to the bot-wide one.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Messages take far too long to arrive.' Fix: Raise the characters-per-second value or lower the maximum delay cap. Long replies multiply the effect."
    ),
    "features/line_spacing.txt": (
        "Concept: Line Spacing removes the blank lines a model pads a reply with, before the reply is posted or saved. It is off until switched on, and changes nothing about what the model is asked to write.\n"
        "Configuration: `/profile manage` -> Misc -> Line Spacing. Turn on Remove Blank Lines, and every blank line goes; three options then decide which gaps come back. Also in `/profile bulk manage` and `/settings` -> Override Defaults (new profiles only).\n"
        "Opening and Closing line: each is Merge (no gap), Keep if written (a gap the model wrote above the closing line, or below the opening line, stays; none is added), or Always apart (the gap is written in even when the model forgot it). Closing 'Always apart' suits a format that ends on an internal thought set apart from the rest.\n"
        "Markdown blocks: Protect (the default) keeps a gap the model wrote beside a heading, quote, list or code block, never adding one; Merge removes those too. `-# ` subtext and `*actions*` are not Markdown.\n"
        "Fixed rules: text inside a code block is never touched; a line of only spaces or invisible characters counts as blank; a one-line reply never gets a gap; a gap that stays is exactly one blank line.\n"
        "Borrowed profiles: a borrow follows its owner's Line Spacing, since the setting only makes sense beside the owner's prompt, so the row shows on the owner's dashboard only.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'The model keeps putting empty lines between dialogue and actions.' Fix: Turn on Misc -> Line Spacing. Older replies already in the history keep their blank lines until they age out of it.\n"
        "- Symptom: 'The gap moved above the wrong line.' Fix: Closing 'Always apart' sets apart whatever line comes last. If the model skipped the closing thought, use 'Keep if written' instead.\n"
        "- Symptom: 'Line Spacing does nothing on a borrowed profile.' Fix: Expected. A borrow follows the owner's setting; ask the owner to change it."
    ),
    "features/repetition_critic.txt": (
        "Concept: The Critic is a session's: it spots habits and slips in the cast's replies and tells the character's next one to avoid them. It was called the Anti-Repetition Critic until v0.8.11.\n"
        "Where: `/session` -> Scene -> Critic (administrators). Off until a mode is chosen. Until v0.7.9 it was set per profile; those settings are no longer read.\n"
        "Mechanism: Before a reply, the character's recent replies are checked for repeated phrases and openings, and what is found goes into its prompt as something to avoid. In Full, a model also reads each reply after it is written and leaves notes for that character's next one.\n"
        "Modes: 'off' disables it. 'lexical' runs only the local checks -- no API call, no added latency. 'full' adds the model, on the server's key: one extra call after most replies, which nobody waits for.\n"
        "What Full looks for: recycled ideas, robotic wording, breaking character, speaking for other people, a question passed over, contradicting what already happened. It reads the recent public conversation and the synopsis, never whispers, and the character's persona only when the character is the session owner's own and Critic Instructions are at their default.\n"
        "Full's notes: thrown away if the reply they are about is regenerated, edited or deleted, or if they are not back when the character next speaks.\n"
        "Scope: 'session' (the default) screens each character against the whole cast's recent replies, which catches a cast converging on one rhythm; 'self' screens each against its own.\n"
        "Seats: every seat is screened, one seated later included. A character unticked is left out, and its lines stop counting against the others: the answer to a deliberate catchphrase.\n"
        "Variety hint: in lexical and full, a character whose last few replies share a habit gets one line on its next turn suggesting it vary that, if it suits the character. Habits: every reply ends on a question, opens with an *action*, opens with somebody's name or runs to the same length; or two of them use stock phrases or 'it's not this, it's that'. No model call; about 35 tokens on that turn alone. `/audit` shows it. The wording checks read English only.\n"
        "Tuning: strictness (lenient/normal/strict) sets how short a repeated phrase has to be to count; lookback is how many replies are read; persistence is how many further rounds a constraint stays in force, and Full reads that character again once it ends. A note about the scene holds for one reply.\n"
        "Full mode: its instructions (blank follows the bot-wide ANTI_REPETITION prompt), models, Thinking and Hosts are on the same screen, greyed in the other modes.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Full never leaves a note.' Fix: See `/audit`. Most replies pass; the first review needs three messages to read; and a session with its own Critic Instructions follows those."
    ),
    "features/multimodal_media_handling.txt": (
        "Concept: Multimodal processing allows profiles to analyse media files (images, audio, video) attached to your Discord messages.\n"
        "Vision Processing: Models with native vision support can analyse image attachments. Replying to a message pulls every image, audio clip or video on it into the profile's context for that round, tagged in the reply so the character knows which message it came from. A reply to a message the character can already see names it rather than quoting it; one it cannot see (older than its Short-Term Memory, folded, or from before the session) is quoted, up to about 200 characters.\n"
        "Audio & Video: Capable models can process direct audio and video files.\n"
        "File size: Nothing over 25 MB is downloaded -- not an image, audio, video or text attachment, a reference picture for !image, or a `.mimic` import. The character is told a larger attachment was sent and not read, and a larger import is refused. Media is billed by its length, so the limit bounds what one file can cost as well as the memory it takes.\n"
        "Text-only models: Many OpenRouter models cannot read attachments at all. The profile's fallback model is tried first, and answers if it can read the file. If neither model can, the attachment is dropped and the character is told the filename and that it cannot read it, so it answers the message instead of failing the turn; a note under the reply says so.\n"
        "Unreadable Attachments (`/profile manage` -> Tools -> Unreadable Attachments): what that character is told. `Off` (the default) names the file and nothing more once its models cannot read it, and costs nothing. `On` has a cheap model on the profile owner's provider read the file at high resolution first -- Gemini 3.1 Flash-Lite then 3.5 Flash-Lite on Google, Claude Haiku 5.5 (images only) then OpenRouter's free router on OpenRouter -- and writes the description into that profile's prompt alone -- other participants never see it, exactly as with grounding and URL context. One describe call per round, shared by every character that needs it, and it requires a key for that provider: without one, or if the description is refused, the profile behaves as `Off`. `Always On` describes every image, audio and video file before the first request, even where the model could read it, and sends the description in the file's place; it reads the file by what was said beside it, and replying to a picture reads it again by that question. A file the describer cannot read is sent as it came.\n"
        "Media Input Resolution: `/profile manage` -> Params -> Media Input Resolution controls how many tokens the model spends reading an image or PDF you send. On Gemini 3 that is roughly 280 (Low), 560 (Medium), 1120 (High, the model default) and 2240 (Ultra High) tokens per image, charged per attachment per participant per round. This is the opposite direction from the image size under Image Output, which is what an image model draws. Google honours it exactly; OpenRouter maps it onto the nearest of its two `detail` steps.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Unsupported File Format.' Fix: The profile's model cannot read that media type. Switch to a vision-capable model, or omit the attachment.\n"
        "- Symptom: 'File Too Large' or 413. Fix: The attachment exceeds what the provider accepts. Send a smaller file.\n"
        "- Symptom: 'The character says my file was not read.' Fix: It is over the bot's 25 MB limit and was never downloaded. Send a shorter or more compressed file.\n"
        "- Symptom: 'Image-heavy sessions cost far more than I expected.' Fix: Set Media Input Resolution to Low. Each attachment is otherwise read at the model's default resolution, which on Gemini 3 is 1120 tokens per image, every round it stays in the short-term memory window."
    ),
    "models/thinking_and_reasoning.txt": (
        "Concept: Reasoning effort and token budget are set per model slot AND per model within that slot. The three slots are Response (the profile's own replies), Grounding Summariser and LTM Summariser, and each holds a primary and a fallback with independent settings. A session's critic, AI Director and synopsis set theirs on their own model screens in `/session`.\n"
        "Where: `/profile manage` -> Params -> Thinking Parameters, or the Thinking button inside Models, which opens on whichever slot the category dropdown is showing. Three dropdowns: slot, primary effort, fallback effort. The budget button holds both budgets.\n"
        "Defaults: All three slots default to Minimal effort with a dynamic budget (-1). Unset means inherit -- a slot you never touch follows the shipped default, and a fallback you never touch follows its own primary rather than the shipped default.\n"
        "Levels: Max, Extra High, High, Medium, Low, Minimal, None. Max is OpenRouter's own top step (~95% of max_tokens), where it and Extra High are the same allocation; nothing else has a step above High, so both collapse onto it on Google.\n"
        "Clearing a value: Submit the budget field empty to put the slot back on its default. That is not the same as 0, which disables thinking outright.\n"
        "Provider and model differences: Gemini 3 takes effort and ignores the budget, and 3 Pro collapses the six steps to two. Gemini 2.5 takes the budget and ignores effort, except Flash Lite which takes neither. Image and speech models take neither. OpenRouter takes both, budget winning where both are set.\n"
        "Thought summaries: Response-only. A utility slot's reasoning reaches no user, so requesting it would only bill tokens.\n"
        "Image thinking: Not here. It is an output control alongside aspect ratio and resolution under Image Output.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Long-term memory creation costs far more than it should.' Fix: The LTM Summariser slot used to inherit a high reasoning default. It now defaults to Minimal with a dynamic budget; check it has not been raised by hand at `/profile manage` -> Params -> Thinking Parameters -> Slot: LTM Summariser.\n"
        "- Symptom: 'I set a reasoning effort and nothing changed.' Fix: The slot's model probably takes the other control. Gemini 2.5 reads the budget and ignores effort; Gemini 3 reads effort and ignores the budget. The picker names which one applies to the model that slot is on.\n"
        "- Symptom: 'My replies are slow.' Fix: Lower the Response slot's primary effort. Reasoning is usually the single largest contributor to latency.\n"
        "- Symptom: 'My fallback model costs as much as the primary.' Fix: The fallback inherits the primary's effort until you set its own. Open Thinking Parameters and set the third dropdown -- the fallback effort -- to Low."
    ),
    "features/help_mode.txt": (
        "Command: `/help` (a dashboard visible only to you: Docs, Ask MimicGuide, MimicGuide here, Tickets)\n"
        "Concept: `/help` -> Ask MimicGuide answers a technical question about the bot directly, retrieving from the documentation; only you see the answer, and it takes two questions a minute. It runs on your own API key, in DMs too, on the models the bot operator chose for your provider. `/help` -> MimicGuide here adds MimicGuide, a built-in system profile, to the channel's session so you can ask follow-ups conversationally, or removes it; there it answers on the server's key and reads the documentation on every reply. `/help` -> Docs opens the browsable manual. `/guide` no longer exists: its manual is Docs.\n"
        "Who may add MimicGuide: the same people who may edit the channel's cast -- administrators, or anyone where an administrator set the channel to Open casting. It works in servers only; there are no sessions in DMs.\n"
        "Help Mode on your own profiles: `/profile manage` -> Tools -> Help Mode lets one of your own characters answer technical questions in character. Relevant documentation is retrieved and injected for that turn only; if the question is not technical, nothing is injected and the profile talks normally.\n"
        "Operator control: The documentation corpus is editable at `/mod` -> Docs, and re-embeds when saved. `/mod` -> Docs -> Retrieval sets how closely a document must match before it is added, one threshold for Help Mode profiles and one for MimicGuide, and how many documents a reply gets. `/mod` -> Prompts -> System Models -> Ask MimicGuide picks the models Ask runs for Google users and for OpenRouter users; MimicGuide's persona, instructions and sampling are on its own profile in `/profile manage`.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Ask MimicGuide says documentation vectors are not loaded.' Fix: The bot operator has no Google or OpenRouter API key configured. Embedding the documentation requires one.\n"
        "- Symptom: 'Ask MimicGuide says it answers on my own API key.' Fix: Ask is billed to your personal key, not the server's. Run `/start` to add one.\n"
        "- Symptom: 'MimicGuide here says Not here.' Fix: The rest of its line in the dropdown says why: you are in a DM, you are not an administrator and the channel is not set to Open casting, or the server has no API key for MimicGuide to answer on.\n"
        "- Symptom: 'A Help Mode profile answers technical questions when I wanted roleplay.' Fix: Turn Help Mode off for that profile. It only triggers on questions that match the documentation, but a roleplay scenario about the bot itself can match."
    ),
    "features/support_tickets.txt": (
        "Command: `/help` -> Tickets (the bot owner sees Inbox instead)\n"
        "Concept: A support ticket writes to the people who run this bot from inside Discord, without a support server. Replies come back to the same place, and `/help` says how many of your tickets have something new. Nothing is sent by DM: open `/help` to read replies.\n"
        "Opening one: `/help` -> Tickets -> New Ticket. Choose what it is about (Something's broken, Setup and API keys, Content rating, Report a message, Idea or request, Something else), write the message, and optionally paste a link to a character's reply that went wrong (right-click the message -> Copy Message Link); that reply's generation trace is attached for the bot owner.\n"
        "Limits: An account is needed (`/start`), except for Report a message, the one kind offered without one. Up to 3 tickets open at once, up to 30 messages in one ticket, 2,000 characters a message, and one new ticket every 10 minutes; a refused or failed one does not count.\n"
        "Closing and keeping: You or the bot owner can close a ticket; a closed one cannot be reopened, so open a new one if there is more to say. A closed ticket is deleted 30 days later, and opening an eleventh deletes your oldest closed one. Tickets are in your `/data` export and are deleted with your account.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'New Ticket only offers Report a message.' Fix: The other kinds need an account: create yours in `/start`.\n"
        "- Symptom: 'New Ticket is greyed out.' Fix: The line under the list says why: 3 tickets already open, or one opened in the last 10 minutes.\n"
        "- Symptom: 'I never got a reply in my DMs.' Fix: Replies are not sent by DM. Open `/help` -> Tickets; a ticket with a reply shows a bell.\n"
        "- Symptom: 'I can't reply to my ticket.' Fix: It is closed, or it has reached 30 messages. Open a new ticket."
    ),
    "features/data_portability.txt": (
        "Commands: `/export`, `/import`, `/data`, in a server or a DM. Every reply, the export file included, is visible only to you.\n"
        "Export: Writes selected profiles, and optionally their memories and training examples, to an encrypted `.mimic` file of up to 10 MB, the most Discord lets the bot send. It takes only memories written from your messages alone, and ones typed by hand; memories from conversations with other people stay on the instance. Standard Export is sealed with this instance's own key and imports only on this instance. Export for Self-Hosted is sealed with a passphrase you choose, for moving to a self-hosted instance.\n"
        "Import: Takes a `.mimic` file of up to 25 MB, decrypts it (asking for the passphrase if it has one), numbers any name you already use (`name-2`), re-encrypts the content and files it into your account. It is refused whole if it holds more profiles than your limit has room for. A content rating does not carry over, bar Refused, so an imported profile must be submitted again before it can be shared. A Not Allowed one comes in held for a new rating, and runs only once that rating allows it. Passphrase files import on every instance, the official MimicAI bot included. Plaintext and legacy exports are refused everywhere.\n"
        "Character cards: `/import` also takes a character card: a PNG or CHARX of up to 25 MB, or its JSON of up to 2 MB. The card's text is sorted into persona sections by your own model (or filed as written, if no model will), shown as a draft to Save, Regenerate or Refine. On Save its example exchanges become fixed examples, its lorebook becomes the profile's, and its picture (a CHARX's main icon) -- posted in your DMs -- becomes the avatar; deleting that message removes it. A picture over 4 MB, more than the content rating reads, is imported without the avatar. A card tagged NSFW is held for its content rating, and runs nowhere until the rating allows it. A card's system prompt and post-history instructions are not imported. A lorebook on its own (a SillyTavern World Info JSON) is not a character: `/import` it with `profile_name` set to a profile you own, and its entries are added to that profile's lorebook, skipping any it already has. Examples are added the same way: `/import` with `profile_name` and `add` set to fixed_examples or training_examples. The file is a .txt of `SAID:` and `REPLY:` blocks with a `---` line between examples, a .txt of SillyTavern dialogue (`<START>`, `{{user}}:`, `{{char}}:`), a .json list of `{\"said\": ..., \"reply\": ...}`, or a card, whose example dialogue is read. One file goes to one place: split fixed and training examples into two files. Examples the profile already has are skipped, and as many are added as fit (20 fixed, 100 training). A training example needs a SAID, the line it is matched on, and each one costs an embedding call, so the import takes a moment and needs an API key.\n"
        "Privacy: `/data` covers reviewing and deleting your stored data, including full account data deletion. `/terms` and `/privacy` show the Terms of Service and Privacy Policy. `/billing` shows the Subscription's terms: price, cancelling and refunds.\n"
        "Ignoring messages: `/data` -> Ignore My Messages has the bot ignore everything you post, edit or react with, in every server: no session logs it, no character answers or remembers it, and a reply to one of your messages does not quote it. Commands and buttons still work. Only your Discord ID is stored for it, and Delete My Account leaves it in place. Messages already logged stay until their log is purged or you delete them in Discord. Read My Messages Again, in the same place, turns it off.\n"
        "Erasing memories of you: `/data` -> Erase Long-Term Memories of Me erases every long-term memory any character wrote from a conversation you spoke in or were quoted in, whoever owns the character, including memories about other people in that conversation. Memories written before v0.8.4 don't record who spoke, so it can't find them. It works without an account. What was said before you erase is not written into new memories. To stop new memories being made from your messages, use Ignore My Messages too.\n"
        "Troubleshooting / Symptoms:\n"
        "- Symptom: 'Can other people see my export?' Fix: No. Every reply to `/export` and `/import`, the file included, is visible only to you, in a server as in a DM.\n"
        "- Symptom: 'Imported profiles came in with different names.' Fix: A name already existed in your account. Imports number the new one (`name-2`) rather than overwriting.\n"
        "- Symptom: 'That export comes to N MB, over the 10 MB Discord lets me send.' Fix: Export fewer profiles at a time, or leave out Long-Term Memories.\n"
        "- Symptom: 'Import rejected: the file belongs to a different MimicAI instance.' Fix: A Standard Export imports only where it was made. To move to a self-hosted instance, export again with Export for Self-Hosted and enter the passphrase on import."
    ),
}

# The newest release's notes, so `/help` can answer "what changed". The newest alone: an older
# release describes features since changed, and retrieval would state them as current.
_LATEST_RELEASE = latest_release_text()
if _LATEST_RELEASE:
    DEFAULT_HELP_DOCS["news/latest_release.txt"] = (
        "Command: `/news` shows these notes, and every release's since Beta v0.7.0.\n" + _LATEST_RELEASE)


OLLAMA_GUIDE_TEXT = (
    "**Ollama Localhost Setup Guide**\n\n"
    "To allow MimicAI to connect to your local Ollama instance remotely, you need to expose your local port securely. "
    "You can do this easily without port forwarding using a free service like [localhost.run](https://localhost.run/).\n\n"
    "**Steps:**\n"
    "1. Ensure Ollama is running locally on port `11434`.\n"
    "2. Open your terminal or command prompt.\n"
    "3. Run the following command: `ssh -R 80:localhost:11434 nokey@localhost.run`\n"
    "4. The output will provide you with a secure `https://` URL (e.g., `https://your-tunnel.localhost.run`).\n"
    "5. Click **Set Host URL** and paste that `https://` URL.\n\n"
    "*Note: If the **Set Host URL** appears green, the URL is working. Otherwise, it will appear red. Every time you restart the SSH tunnel, the URL may change.*"
)


# The one unprompted message the bot ever sends. It goes out once per invite, into a
# server, and nowhere else -- never a DM, and never a second time in a channel it has
# already greeted. Kept short, because there is a whole wizard behind `/start` and a
# whole manual behind `/help`; anything longer here is documentation in the wrong place.
#
# {start} and {help} are substituted with clickable command mentions where the ids are
# known, and with plain code spans where they are not -- see MimicCog.command_mention.
# {pitch} is `server_key_pitch(...)`.
WELCOME_MESSAGE = (
    "**Admins: press Start setup**, or run {start}.\n"
    "{pitch}\n\n"
    "Members: once an admin starts a session in a channel, just talk there. {help} has the manual and support."
)

#: The answer to an @ of the bot outside a live session (`_answer_bot_mention`), with
#: {start}, {help} and {session} (`/session`) substituted as for the welcome. The
#: draft one is for a channel whose cast is seated and not started.
MENTION_POINTER_UNREGISTERED = (
    "Characters answer in channels where an admin has started a session. "
    "New here? Run {start} to set up MimicAI.")
MENTION_POINTER_REGISTERED = (
    "Characters answer in channels where an admin has started a session. "
    "An admin starts one with {session}. Stuck? {help}.")
MENTION_POINTER_DRAFT = (
    "This channel has a cast, but the session isn't started. "
    "An admin presses **Start Session** in {session}.")

#: Channel names worth trying when a server has no system channel set. Matched as a
#: substring against the lowercased name, in this order.
WELCOME_CHANNEL_HINTS = ("welcome", "general", "lobby", "chat", "main", "bot")


#: The Terms of Service and Privacy Policy, verbatim from https://mimic-ai.org/.
#: `/terms` used to be a one-line link, which is the one answer a user cannot read
#: when they are asking whether to trust the bot with an API key -- and a self-hosted
#: instance has no reason to send its users to someone else's website to find out what
#: it does with their data. The shape is `DropdownContentView`'s: category -> page ->
#: body, so the same browser that backs `/help` → Docs renders it with no new view class.
#:
#: Keep this in step with the site. It is the same document, not a summary of one:
#: shortening a clause here would leave the bot and the website disagreeing about what
#: the operator has undertaken.
LEGAL_EFFECTIVE_DATE = "17 December, 2026 (UTC)"

LEGAL_DOCUMENTS = {
    "Terms of Service": {
        "1. Scope of Agreement": (
            "These terms govern the use of the MimicAI Software (the \"Software\") and the "
            "Official MimicAI Discord Instance (the \"Service\"). The Service is run by an "
            "Australian sole trader (ABN 15 279 575 545), referred to in these Terms as "
            "\"we\", \"us\" and \"our\". By inviting the bot, or "
            "interacting with the software, you agree to be bound by these Terms. You must "
            "meet the minimum age of digital consent in your country as required by "
            "Discord's Terms of Service, and be 18 or older to create an account. Without an "
            "account, you can still talk with characters in a session someone else runs in a "
            "server."
        ),
        "2. Software License (Self-Hosted)": (
            "The Software is provided under the Prosperity Public License 3.0.0. You are "
            "granted the right to use, modify, and distribute the Software for "
            "non-commercial purposes, and to try it for commercial purposes for thirty days. "
            "Commercial use beyond that trial requires a separate agreement from the "
            "contributor."
        ),
        "3. User Responsibility & Content": (
            "You are solely responsible for the content generated by your profiles. "
            "MimicAI is a tool for creative expression; the user (or the administrator "
            "of a self-hosted instance) bears all liability for generated output. "
            "MimicAI hosts no adult content, on any instance and in any channel, "
            "age-restricted channels included. Profiles are rated before they can be "
            "shared or published, and a profile rated Not Allowed runs nowhere (Section "
            "7). In every channel, every profile is instructed to keep its replies "
            "suitable for a general audience, and where a Google key pays, Google's "
            "safety filters are applied. "
            "Every profile is also instructed never to write sexual content involving "
            "minors or a real, identifiable person, and never to encourage suicide, "
            "self-harm or disordered eating. These instructions guide the AI model; "
            "they cannot guarantee what it writes. The underlying API providers may "
            "also apply their own safety policies to what is sent to them.\n"
            "\n"
            "**Prohibited use.** Wherever a profile runs, you must not use the Software "
            "or the Service to: generate or solicit sexually explicit content, or "
            "content designed for sexual gratification; generate or solicit sexual "
            "content involving minors, or sexual content depicting a real, identifiable "
            "person; threaten, harass or incite violence against a real person or "
            "group; publish another person's private information; obtain instructions "
            "for weapons, explosives or other activity likely to cause serious "
            "real-world harm; or coordinate fraud or other criminal activity. These "
            "prohibitions apply to what you prompt as well as to what a profile "
            "produces, and they apply in age-restricted channels.\n"
            "\n"
            "**If someone is at risk.** When a person in a conversation, rather than a "
            "character, seems to be at real risk of suicide or self-harm, every profile "
            "is instructed to step out of character briefly, respond with care, and "
            "point them to a crisis line or local emergency services. MimicAI is not a "
            "crisis or mental health service. If you or someone else is in danger, call "
            "your local emergency number. In Australia, Lifeline is on 13 11 14; in the "
            "United States, call or text 988.\n"
            "\n"
            "**Reporting a message.** Anyone can report a message a profile posted, "
            "whether or not they use MimicAI, including a message about them: email "
            "mimicai.bot@gmail.com with the message's link (in Discord, the message's "
            "menu → Copy Message Link), or open a ticket in /help. We review each "
            "report and, where the message breaks these Terms or the law, remove it, "
            "normally within 7 days of receiving the report. On a self-hosted instance, "
            "reports go to the individual or entity hosting it.\n"
            "\n"
            "**Voices.** Upload a voice sample only of your own voice, or of a speaker "
            "who has given you permission to clone theirs. A profile's cloned voice is "
            "used by anyone who borrows that profile. Never use a cloned voice to "
            "impersonate its speaker, or to pass off what it says as their real words.\n"
            "\n"
            "**Copyright.** Upload or publish only characters, images, voices and text "
            "you have the right to use. To report material that infringes your "
            "copyright, use the reporting routes above with a link to it and the work "
            "it copies; we remove infringing material from the Official Instance, "
            "normally within 7 days of receiving the report.\n"
            "\n"
            "**Games.** The table games (/play) are played for fun alone: there are no "
            "stakes, prizes or real money, and nothing in them can be bought, sold or "
            "won.\n"
            "\n"
            "**Running characters in a server.** If you start a session in a server, "
            "you must make sure its members know that, in a channel with a session, the "
            "Software reads the messages posted there, keeps them in the session log, "
            "sends them to the AI provider whose key pays for the replies, and that "
            "characters may remember what they read. The bot asks the first person to "
            "start a session in each server to confirm this, once."
        ),
        "4. API Costs & Liability": (
            "By providing a personal API key, you acknowledge that you are solely "
            "responsible for all financial charges incurred on that key. This includes calls "
            "made on your behalf rather than in reply to you: rating your profiles' content, "
            "Global Chats you host, and the sessions of any server you assign your key to. "
            "We and the Software's contributors are not responsible for your API spend, including "
            "costs resulting from bugs, loops, high-volume usage, or expensive model "
            "selection. This applies universally to both the official Service and "
            "self-hosted instances. Where the MimicAI Subscription pays instead of a key of "
            "your own, Section 11 applies.\n"
            "\n"
            "**Limitation of liability.** To the extent the law allows, the Software and the "
            "Service are provided as they are and as available, without any promise that "
            "they will be uninterrupted, error-free or suited to a particular purpose. To "
            "the extent the law allows, we and the Software's contributors are not liable for any "
            "indirect or consequential loss, or for any loss of data, profits or goodwill, "
            "arising from the use of the Software or the Service, and our total liability to "
            "you for all claims is limited to the greater of what you paid for the "
            "Subscription in the 12 months before the claim arose and A$100. Nothing in "
            "these Terms excludes, restricts or modifies any right or remedy you have under "
            "the Australian Consumer Law, or under any other law, that cannot lawfully be "
            "excluded, restricted or modified."
        ),
        "5. Operational Token Overhead": (
            "MimicAI uses more tokens than the text you see posted. This overhead is billed "
            "to whichever key pays for the request (Section 4), and by using the Software or "
            "the Service you agree to it.\n"
            "\n"
            "**Input.** Each reply request carries more than the conversation: the profile's "
            "persona and instructions, the session's rules, the current time, each turn's "
            "speaker and timestamp, and, where enabled, server context, lorebook entries, "
            "recalled memories, matched training examples, the Neuro Engine and Bonds, the "
            "session synopsis, and the functions the character may call. When a character "
            "calls a function, such as a web search or a memory recall, the conversation is "
            "sent again with the result.\n"
            "\n"
            "**Output.** Output is billed whether or not it is posted. A model's thinking "
            "counts as output even when it is hidden, and a profile's Thinking setting "
            "decides how much it may use. The Neuro Engine, Bonds and memory capture have "
            "the character write short markers into its reply, which are removed before it "
            "is posted.\n"
            "\n"
            "**Separate calls.** Some features make model calls of their own, each billed "
            "for its input and output: memory writing, the session synopsis, web search "
            "(each search the Grounding Summariser runs, and, where Web Search is set to "
            "search Before every round, a call before every round to decide whether to "
            "search), the anti-repetition critic in Full mode, the AI Director, the reading of attachments by a describer model "
            "(when a profile's model cannot read them, or every one on Always On), and the embeddings that find memories and training examples. A "
            "reply whose model is slow or fails is also sent to its fallback model, and both "
            "requests can be billed."
        ),
        "6. Security & Data Architecture": (
            "**Official Instance:** Utilises Google Cloud Secret Manager to securely store "
            "master encryption keys. **Self-Hosted:** Utilises a local encryption key "
            "generated during setup and stored in the instance's .env file. Never enter "
            "sensitive personal data, real-world passwords, or financial secrets into the "
            "bot. You use the service at your own risk."
        ),
        "7. Content Rating & Public Library": (
            "Before a profile can be published to the Public Library, shared with "
            "another user, or used in Global Chat, an AI model rates it as Allowed or "
            "Not Allowed from its text and avatar images. The rating runs on the "
            "profile owner's own API key; without one, the profile stays Pending. A "
            "profile is Not Allowed when it is built for something MimicAI does not "
            "host, such as sexual content, a romantic or sexual relationship with the "
            "user, graphic violence, or encouraging self-harm, drug use or dangerous "
            "acts. A profile rated Not Allowed runs nowhere and cannot be published, "
            "shared, or used in Global Chat until it is edited and rated Allowed. A "
            "profile that arrives marked 18+, such as a character card tagged NSFW, "
            "is held: it runs nowhere until the same model has rated it, and then only "
            "if it is rated Allowed. A profile the rating finds "
            "sexualises a minor, or a real, identifiable person, is refused: it runs "
            "nowhere and cannot be published, shared, or used in Global Chat until a "
            "new rating or the instance owner's review clears it. A second model checks "
            "each such finding; where it disagrees or cannot answer, the instance owner "
            "reviews the refusal. The owner of a refused profile can ask for that "
            "review once, and the profile is rated again only after it has been edited. "
            "If no model returns a verdict, the profile is not refused: it stays "
            "Pending until the instance owner reviews it and rates or refuses it. A "
            "profile edited after its rating is rated again before it is next shared or "
            "published, and leaves the Public Library if it is rated Not Allowed or "
            "refused. An Allowed rating is not an endorsement: every profile remains "
            "bound by Section 3. A borrowed profile stays its owner's. It follows their "
            "edits, stops running if its rating no longer allows it, and ends, with the "
            "memories it made, if they delete it, withdraw it from you, or delete their "
            "account. An owner can see which of the people they shared a profile with "
            "still hold it, but not who borrowed it from the Public Library. "
            "**Official Instance:** We reserve the right to remove "
            "any public content at our discretion."
        ),
        "8. Compatibility & Modifications": (
            "While MimicAI allows for Software modification under the Prosperity Public "
            "License, data portability and the \"Import/Export\" features are only guaranteed "
            "between standard, un-modified instances. Significant alterations to the "
            "Software’s underlying data structures, encryption logic, or shard formatting "
            "may result in permanent incompatibility with the Official Instance or other "
            "standard self-hosted versions. We and the Software's contributors bear no responsibility for data "
            "loss or the inability to migrate profiles and memories resulting from such "
            "user-end modifications."
        ),
        "9. Child Bot Architecture Restrictions": (
            "To strictly comply with Discord's Developer Terms of Service and "
            "credential-sharing policies, the creation, token submission, and management of "
            "\"Child Bots\" are restricted exclusively to the administrator/owner of the "
            "instance. End-users are strictly prohibited from submitting Discord Developer "
            "Tokens to the Software. Users may still interact with and borrow profiles "
            "linked to owner-created Child Bots via the unified Chat Sessions architecture."
        ),
        "10. Termination": (
            "We reserve the right to terminate or suspend your access to the Official "
            "Instance (including blacklisting your Discord ID) without notice for violations "
            "of these terms, attempting to exploit the service, or actions that threaten "
            "platform stability.\n"
            "\n"
            "A profile refused under Section 7 also counts as a strike against its owner's "
            "account, once per profile, for one year, once the second model confirms the "
            "refusal or the instance owner's review upholds it. At three strikes, access is "
            "suspended automatically, with no end date. Your strike count is shown in "
            "/settings.\n"
            "\n"
            "Access may be suspended for a fixed period or permanently. Whatever the "
            "restriction, your current standing is shown in /settings, and your data remains "
            "available for export or deletion through /data. We may also decline to "
            "operate in a particular Discord server and remove the bot from it. Where we "
            "act, we keep a record of the account or server, the date, the restriction "
            "applied, and the reason, until one year after the restriction ends."
        ),
        "12. Governing Law": (
            "These Terms are governed by the laws of Victoria, Australia, and you submit to "
            "the non-exclusive jurisdiction of its courts."
        ),
    },
    "Terms of Service (Subscription)": {
        "11.1 Who provides it": (
            "The MimicAI Subscription (the \"Subscription\") is provided by us (Section "
            "1). Stripe sells it to you as merchant of record through Stripe Managed "
            "Payments, under the name Link: checkout, receipts and your card statement "
            "(LINK.COM*) say Link. Stripe takes the payment, charges any tax, issues "
            "receipts and handles payment disputes, under its own terms "
            "(https://link.com/terms)."
        ),
        "11.2 Who may buy it": (
            "You must be 18 or older. Ticking the box at checkout accepts these Terms."
        ),
        "11.3 What it includes": (
            "While it is active, the Subscription pays, in place of an API key of your "
            "own, for the model calls of the profiles you run where you assign it: your "
            "own Personal scope, or the servers you assign it to. That covers replies, "
            "whispers and /speak, memory writing, the session synopsis, the "
            "anti-repetition critic, the AI Director, training analysis, reading "
            "attachments, web searches, the content rating of your profiles, and "
            "profile generation. It does not cover image generation or speech."
        ),
        "11.4 Models": (
            "The Subscription runs only the models we choose for it, which we may change, "
            "for example when a model is withdrawn or its price or terms change. The ones "
            "it runs now are named on the Subscribe screen in /settings. By using the "
            "Subscription you agree to the terms of each model it runs, including "
            "Anthropic's Usage Policy for Claude models."
        ),
        "11.5 The allowance": (
            "Each tier includes a monthly allowance of use, shown as the share used and as "
            "a rough number of replies. What a reply uses varies with the conversation's "
            "length, the profile's Thinking setting, and web searches, so reply counts are "
            "estimates. The allowance is not credit or money: it has no cash value, cannot "
            "be transferred, withdrawn or redeemed, and gives no access to any API, key or "
            "model outside MimicAI. Unused allowance carries over into the next month, up "
            "to one month's worth. Once a month's allowance is used up, the Subscription "
            "pays for nothing more until the next month begins. A key of your own still "
            "works."
        ),
        "11.6 Billing and cancelling": (
            "The Subscription is priced in US dollars, which checkout may convert to your "
            "local currency. It is billed monthly, with tax added where it applies, and "
            "renews each month until you cancel. Cancel any time through "
            "Manage in /settings: it then runs to the end of the month already paid for and "
            "is not renewed. Switching tier takes effect at once, and Stripe shows the "
            "adjusted charge before you confirm."
        ),
        "11.7 When it ends": (
            "When the Subscription is cancelled, lapses after a failed payment, or is "
            "refunded, it stops paying for model calls. Your profiles, memories and "
            "settings are kept, and /export stays free. Deleting your account through "
            "/data cancels the Subscription immediately."
        ),
        "11.8 Refunds": (
            "Once per person, within 7 days of a payment, if less than 10% of that month's "
            "allowance has been used, you can have that payment refunded in full. "
            "Otherwise, a refund is the price multiplied by the share of that month's "
            "allowance left unused. A refund ends the Subscription at once, and so does a "
            "payment disputed with your bank; after a dispute, we may refuse you a new "
            "Subscription. You can also ask Link for a refund under its own refund policy "
            "(https://support.link.com/questions/sold-through-link-refunds), within 60 "
            "days of the payment. Ask Stripe through the link on your receipt, or open a ticket in "
            "/help. Nothing in these Terms excludes, restricts or modifies any right you "
            "have under the Australian Consumer Law or other law that cannot lawfully be "
            "excluded."
        ),
        "11.9 Changes": (
            "We may change the tiers, their prices or their allowances. A price increase "
            "applies to an existing Subscription only from a renewal at least 30 days after "
            "it is announced in /news. If your access is suspended under Section 10, we may "
            "cancel your Subscription."
        ),
    },
    "Privacy Policy": {
        "1. Data Controllership": (
            "**Official Instance:** The operator of the Official Instance, an Australian sole "
            "trader (ABN 15 279 575 545), referred to in this policy as \"we\", \"us\" and "
            "\"our\", acts as the data controller for "
            "information stored on the official infrastructure. **Self-Hosted:** The "
            "individual or entity hosting the instance is the data controller. The Software "
            "sends nothing to us or to the Software's contributors, and none of us has any "
            "access to data stored on self-hosted instances."
        ),
        "2. Data Storage Architecture": (
            "MimicAI utilises a sharded and encrypted data architecture. Each user's "
            "profiles, memories, training examples, voice recordings, API keys, and shares "
            "are kept in their own encrypted files, as are Chat Session and Global Chat "
            "logs. In the Official Instance, Master Encryption Keys are managed via Google "
            "Cloud Secret Manager. In Self-Hosted instances, the key is stored locally in "
            "the instance's .env file. Encrypted files are unreadable without that key.\n"
            "\n"
            "So that data can be found without decrypting it, a small set of index files is "
            "stored unencrypted: profile names and IDs, which profiles borrow which, your "
            "About Me settings and defaults, each server's active sessions, key assignments "
            "and data policy, the Public Library listing, the list of support tickets (who "
            "opened each, its category, status and dates, never what it says), the list of "
            "people who asked the bot to ignore their messages, and "
            "enforcement records, including the review list of profiles whose content rating "
            "awaits the instance owner's review.\n"
            "\n"
            "The Official Instance's storage is backed up by a daily snapshot, and each "
            "snapshot is deleted after 14 days. Anything deleted or purged, by you or "
            "automatically, may remain in those snapshots for up to 14 days. Snapshots are "
            "encrypted at rest, are not used to run the Service, and are restored only to "
            "recover from a failure.\n"
            "\n"
            "Users may also export profiles, with their training examples and the memories "
            "that were typed by hand or written from your messages alone, as encrypted "
            ".mimic files through /export. A passphrase export can be imported on a "
            "self-hosted instance, allowing migration from the managed Service to "
            "self-hosted hardware."
        ),
        "3. Data We Collect & Store": (
            "The Software stores the following categories:\n"
            "• **Profile Identity:** Personas, traits, AI instructions, lorebook entries, "
            "and each profile's content rating.\n"
            "• **Profile Customisation:** Custom display names and avatar URLs, including "
            "mood avatars.\n"
            "• **Voice Recordings:** Up to three voice samples per profile, with their "
            "transcripts, the speaker's recorded consent where Gemini requires it, and which "
            "user uploaded each recording and when.\n"
            "• **Memory & Training:** Long-term memories an AI model writes from "
            "conversations, which can record what anyone in the conversation said, each with "
            "the Discord IDs of the people it was written from, and Training Examples added "
            "by the profile's owner.\n"
            "• **Bonds:** Where a profile's owner turns them on, an affection and a "
            "resentment score for each person the character talks to, stored with the "
            "profile under an ID derived from that person's Discord ID.\n"
            "• **Conversation Context:** Unified Chat Session logs, holding the messages "
            "sent in a channel with an active session, by anyone the bot has not been asked "
            "to ignore (Section 5), with the sender's display "
            "name, Discord ID and timestamps; the profiles' replies; the emoji reactions "
            "left on its messages, with the reacting person's display name; whispers; and "
            "text read from linked pages. Global Chat logs. Both are retained temporarily to "
            "maintain conversation history (Section 5).\n"
            "• **About Me:** Your provider choice, registration date, timezone, birthday "
            "(day and month only), sharing preferences, blocked sharers, recent Public "
            "Library publish times, Override Defaults, and the names of borrowed profiles "
            "that ended, until /profile hub has shown them to you.\n"
            "• **Technical Credentials:** API keys (Google/OpenRouter) and the servers you "
            "assign them to. Discord Bot Tokens are strictly collected and stored *only* for "
            "the instance owner.\n"
            "• **Server Settings:** Each server's sessions, webhooks, key assignments, and "
            "data policy, and who confirmed that its members were told about the bot, and "
            "when.\n"
            "• **Support Tickets:** What you and the instance owner write in a ticket opened "
            "through /help, its category, the server it was opened from, and, if you attach "
            "a link to a profile's reply, that reply's generation trace, without the "
            "memories it recalled unless the profile is yours.\n"
            "• **Enforcement Records:** where access is restricted, the Discord account or "
            "server ID, the date, the restriction applied, when it ends, a short reason, and "
            "who applied it; and, for a profile the content rating refused or could not "
            "rate, its owner's Discord ID, the profile's ID and name, and the date, on the "
            "review list while it awaits review and, once a refusal is confirmed or upheld, "
            "as a strike.\n"
            "• **Diagnostic Logs:** Status and error lines written by the instance, which "
            "can include Discord IDs and profile names.\n"
            "• **Subscription Record:** for a MimicAI Subscription (Terms, Section 11), its "
            "tier, whether it was bought or granted, its status and since when, when the "
            "current month began and when a cancelled one ends, its Stripe customer and "
            "subscription IDs, and how much of its allowance has been used. Card and billing "
            "details are held by Stripe, never by us.\n"
            "• **Message Signatures:** Every message a profile posts ends with an invisible "
            "code that only the instance owner can read. It names the Discord account that "
            "ran the profile and the profile's ID (for a borrowed profile, the original's), "
            "so a reported message can be traced without a record of who sent what. The "
            "Software stores nothing for it: the code is part of the message in Discord, and "
            "stays there until the message is deleted, including after you delete your "
            "profiles or your account.\n"
            "• **Reports:** if you report a message (Terms, Section 3), your email address "
            "or Discord ID, the message's link and what you write, and our note of what was "
            "done about it and when."
        ),
        "4. Third-Party Data Processing": (
            "**AI Providers:** To generate a reply, the Software sends the profile, the "
            "recent conversation, any attached media and, where enabled, the server's and "
            "channel's names and topic to the provider the profile uses: Google (Gemini); "
            "OpenRouter, which passes the request to the company hosting the chosen model; "
            "or an Ollama server run by the instance owner. The same providers handle memory "
            "writing, embeddings, images, speech, content ratings, and web searches. Each "
            "request is billed to an API key (your own, a key assigned to the server, or in "
            "Global Chat the host's) and is handled under the terms and privacy settings of "
            "that key's provider account. Where the MimicAI Subscription pays, requests go "
            "through MimicAI's own OpenRouter account, under that account's privacy "
            "settings, which never allow hosts that train on prompts, and in a server under "
            "that server's data policy too.\n"
            "\n"
            "**Training:** By default, no server's conversations are sent to Google's free "
            "Gemini tier or to OpenRouter hosts whose policy allows training on prompts. "
            "Only the instance owner can open a server to either, and /data in that "
            "server shows its current policy. A Global Chat follows the policy of the server "
            "it is opened in. What you send in a DM under your own key follows your own "
            "provider account's settings.\n"
            "\n"
            "**Voice Cloning:** A profile's selected voice recording is sent only to "
            "speech models that can clone a voice, whenever the profile speaks, including "
            "for anyone who has borrowed it. A voice made with Design a Voice is stored by "
            "Google, in the project of the API key that made it, until a year passes "
            "without it being used. Delete My Account deletes from Google a designed voice "
            "set on your profile, where one of your own keys reaches it and it still has "
            "the name it was designed under, and tells you if one may remain.\n"
            "\n"
            "**Web Search & Links:** Web searches run through Google Search or OpenRouter's "
            "web search. Depending on its settings, the instance also fetches pages linked "
            "in a conversation itself, and downloads a profile's avatar images to rate them.\n"
            "\n"
            "**Media:** Gemini can receive attached media through Google's Files API, which "
            "deletes uploaded files under Google's own terms.\n"
            "\n"
            "**Payments:** Buying the MimicAI Subscription takes you to Stripe's checkout. "
            "Stripe, the merchant of record (under the name Link), collects your payment "
            "details, email address and billing address, and processes them under Link's "
            "privacy policy (https://link.com/privacy). The bot "
            "sends Stripe your Discord ID, to match the payment to your account, and reads "
            "back your Stripe customer and subscription IDs, the tier, its status and its "
            "billing dates.\n"
            "\n"
            "**Top.gg:** On the Official Instance, opening /thanks sends your Discord ID to "
            "Top.gg to show whether your vote there is active. Nothing else is sent, and the "
            "answer is kept in memory only until you can vote again.\n"
            "\n"
            "**Infrastructure:** Discord carries every message, attachment, and data export. "
            "The Official Instance runs on Google Cloud."
        ),
        "5. Data Retention & Control": (
            "You control the data stored under your account, and can permanently delete "
            "profiles, memories, training examples, or voice recordings at any time. "
            "Memories, training examples, Bonds, and voice recordings are kept until they, "
            "their profile, or your account are deleted. A borrowed profile is also deleted, "
            "with the memories it made, when its owner deletes it or withdraws it from you.\n"
            "\n"
            "To minimise our data footprint, **a Chat Session log is automatically purged "
            "after 30 days of inactivity**, or when its channel is deleted. An active "
            "session keeps at most its most recent 400 turns, and server administrators can "
            "clear it sooner. Global Chat logs are also purged after 30 days of inactivity. "
            "A support ticket is deleted 30 days after it is closed, and opening an eleventh "
            "deletes your oldest closed one.\n"
            "\n"
            "Through /data, Request Data Export gives you a decrypted copy of the "
            "profiles, memories, training examples, voice recordings, API keys, settings, "
            "and support tickets stored under your account. The archive holds your API "
            "keys unencrypted, so keep it safe. It leaves out the number lists used to "
            "search memories and training examples, and a large export arrives as several "
            "files. Delete My Account erases everything stored under your account, "
            "withdraws your Public Library listings, unassigns your keys from servers, and "
            "ends other users' borrows of your profiles. It does not erase the messages "
            "you sent in session channels, which remain until their log is purged; your "
            "Discord ID in a server's records, where you started a session (kept with its "
            "prompt), confirmed that members were told or set its data policy; what other "
            "people's profiles remember about you, including Bonds, which belong to those "
            "profiles; or copies of your profiles you sent as clones, which belong to "
            "their recipients.\n"
            "\n"
            "Erase Long-Term Memories of Me, in /data, erases every long-term memory any "
            "profile wrote from a conversation you spoke in, including ones about others "
            "in it, but not memories written before v0.8.4. What was said before you erase "
            "is not written into new memories. For that the Software keeps when you last "
            "asked, encrypted, under an ID derived from your Discord ID, including after "
            "you delete your account. Nothing else in session logs or other people's "
            "profiles can be deleted through /data. Deleting one of your messages, or "
            "removing one of your reactions, in Discord while the bot is online removes it "
            "from the session log too, though not any long-term memory already written "
            "from it, and so does removing a profile's message after a report. To ask for "
            "the removal of anything else, contact us (Section 8).\n"
            "\n"
            "Ignore My Messages, in /data, has the bot ignore everything you post, edit or "
            "react with, in every server: no session logs it, no profile answers or "
            "remembers it, and a reply to one of your messages does not quote it. Commands "
            "and buttons you use still work. Only your Discord ID is stored for it, on the "
            "list of people ignored, and Delete My Account leaves it there, so deleting your "
            "account never starts the bot reading you again. Messages already in a session "
            "log stay until it is purged or you delete them in Discord.\n"
            "\n"
            "The Subscription Record is kept while you have an account, so a returning "
            "subscriber is matched to the same Stripe customer, and is included in your "
            "/data export. Delete My Account erases it and cancels any active "
            "Subscription. Stripe keeps its own records of payments under its own policy.\n"
            "\n"
            "Enforcement records are kept while a restriction is in force and for one year "
            "after it ends, then deleted. Deleting your profiles or your account does not "
            "remove them. A profile stays on the review list until it is reviewed, rated "
            "again, or deleted, and a refused profile's strike is deleted a year after the "
            "refusal, or sooner if review finds the refusal was a mistake. Diagnostic logs "
            "on the Official Instance are deleted after 30 days. Reports, and our note of "
            "what was done about each, are kept for one year after the report is resolved, "
            "then deleted."
        ),
        "6. No Sale of Data": (
            "We do not sell, trade, or rent your personal identification information or "
            "conversation logs to others. Your data is used to provide the chatbot service, "
            "to maintain your personalised experience, to rate profiles' content, and to "
            "enforce these terms."
        ),
        "7. Changes to Policy": (
            "We may update this privacy policy to reflect changes in our practices or "
            "Software offerings. Each revision is announced in the bot's /news, and the "
            "Effective Date above shows when the current version took effect. Continued use "
            "of the Software or Service after such changes constitutes acceptance of the new "
            "policy."
        ),
        "8. Contact": (
            "Questions about these terms or your data, requests to remove data that /data "
            "cannot reach, and reports of a message a profile posted (Terms, Section 3) can "
            "be opened as a support ticket in /help or sent to mimicai.bot@gmail.com. For a "
            "self-hosted instance, contact the individual or entity hosting it, whom its "
            "/help tickets reach."
        ),
    },
}
