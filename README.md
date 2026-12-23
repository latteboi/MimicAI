# MimicAI

A self-hosted Discord bot that runs AI characters — as webhooks inside your server, or as
their own bot applications in the member list — with persistent personas, long-term memory,
and multi-character roleplay sessions.

**Beta.** Prosperity Public License 3.0.0 (free for non-commercial use).
[mimic-ai.org](https://mimic-ai.org/)

---

## What it does

You write a character: backstory, personality, speech patterns, appearance. MimicAI gives it
a name and an avatar in Discord, a memory that survives restarts, and a model of your
choosing behind it. Then you put several of them in a channel and let them talk — to your
users, and to each other.

Everything runs on your own hardware, under your own API keys. Profile data is encrypted at
rest with a key only your instance holds.

- **Three providers.** Google Gemini and OpenRouter over their HTTP APIs, plus **Ollama**
  for models running on your own machine.
- **Two ways to appear.** Automatic webhook management gives every profile a distinct name
  and avatar with no extra bot applications. The operator can also link a profile to a
  *child bot* — a real Discord application with its own presence, status and member-list
  entry — managed from the same process.
- **Multi-profile sessions.** Put up to 200 profiles in a channel's cast and let them take
  turns, sequentially or randomly, up to a per-round response limit.
- **Three memory layers.** Short-term conversation history, long-term memories written by
  the model as it goes, and training examples you author by hand to pin down voice.

---

## Gallery

**Web search, in character.** Each character searches when a reply needs something current,
and cites its sources under the message.

<!-- SCREENSHOT 1: 01-web-search.png -->

**A cast in one channel.** `/session` seats a child bot and two webhook profiles —
then they argue.

<!-- SCREENSHOT 2: 02-cast.png -->

**Memory past a reset.** `/refresh` clears the channel's conversation; what the character
remembers long-term survives it.

<!-- SCREENSHOT 3: 03-memory.png -->

**Images and whispers.** `!imagine` draws, and the character comments on its own picture. A
`/whisper` to another participant stays between the two of you.

<!-- SCREENSHOT 4: 04-images-and-whispers.png -->

**A voice.** With text-to-speech on for the session, replies arrive with an audio clip.

<!-- SCREENSHOT 5: 05-voice.png -->

**Getting started.** The greeting on joining a server, and `/start`'s live checklist.

<!-- SCREENSHOT 6: 06-getting-started.png -->

**Thinking, shown.** With Thought Summary on, each reply carries the model's reasoning as an
attached file.

<!-- SCREENSHOT 7: 07-thinking-and-reasoning.png -->

**A follow-up, and its trace.** Left hanging, a character with Proactivity on keeps talking.
**View Generation Trace** on any reply shows its model, cost, recalled memories and the
neuro engine's four levels at that moment.

<!-- SCREENSHOT 8: 08-follow_up-generation_trace-and-neuro_engine.png -->

**Table games.** `/play eights` deals the cast into Mimic Eights, and `/play dice` sits it
down to Mimic Dice; each character plays its own hand, and the table reacts when someone wins.

<!-- SCREENSHOT 9: 09-mimic_eights.png -->

---

## Features

The feature surface is large and moves quickly, so the authoritative map lives inside the
bot: run **`/help`** for the manual (Docs), to ask a question and get an answer retrieved
from the bundled documentation (Ask MimicGuide), or to open a support ticket. What follows
is the shape of it.

### Characters

Personas are split into character, backstory, traits, likes, dislikes and appearance, with four
separate instruction segments for behaviour and formatting. `/profile generate` will draft
a whole profile from a one-line concept, a picture, or both, if you would rather start from something than from
nothing. Profiles can be offered directly to another user, as a borrow or an independent clone,
or published to the **Public Library** for anyone to borrow.

### Sessions

`/session` builds a channel's cast and its rules: turn order, a scene prompt shared
by every participant, a response limit per round, and TTS stitching for the whole round.
Reactivity settings let profiles interject on a chance roll or on wakewords. Proactivity
hands a timer to an **AI Director** model that decides when the cast should start talking
on its own.

Alongside the main session loop: `/whisper` for a private, ephemeral exchange with one
participant, `/speak` to post as one of your profiles — either verbatim, or re-voiced
in character with a private preview before it goes out — `/continue` to force a round,
and `/audit` for token telemetry and diagnostics. The **View Generation Trace**
context menu opens the same telemetry for a single reply, **Branch from Here** carries the
session into a thread from any message and goes on from there, and **Edit Profile Message** lets
a server admin rewrite any profile's reply, marked as edited by them; **Delete Profile
Message** removes one, every message of it, from the channel and memory.

`/play eights` seats the cast, and any people who join, at a table of **Mimic Eights**, a
Crazy Eights variant for two to six players. Moves cost no model call: each character's
temperament and neuro state weight what it plays, and it speaks only when something happens
to it and once more at the end.

`/play dice` is **Mimic Dice**, Liar's Dice for two to six: everyone rolls under a cup, bids
on how many of one face lie under every cup, or calls Liar. Characters bid and call by
temperament, and a character's bluffs show on its mood: an anxious one looks rattled, a
steady one keeps a straight face.

### Memory

Long-term memories are summarised by a model at an interval you set, embedded, and
retrieved semantically — with scopes for global, server-only or user-only recall. Training
examples work the same way, matching your current message against a library of
`input → response` pairs to inject the most relevant examples for the moment. Both are
editable by hand from the profile dashboard.

### Tools and multimodality

Image generation (`!image` / `!imagine`) renders through a Gemini image model, then shows
the result to the character's own model so it can comment in voice; appearance text is
injected automatically when the request is for a picture of the profile itself. Grounding
and URL context each cycle through **off → native → RAG**, so they work on models with no
native tool support. Text-to-speech has a director's desk for archetype, accent, dynamics
and pacing.

### Tuning

Temperature, Top P and Top K, plus Min P, Top A, and frequency, presence and repetition
penalties where the provider supports them. Reasoning models get a thinking budget,
reasoning level, and optional thought summaries. Beyond the sampler: realistic typing
delays, response-mode gating (mention and/or reply only), per-profile timezone awareness,
a critic that spots repeated habits and slips and tells the next reply to avoid them, and a
neuro-endocrine engine that carries four emotional variables between turns.

### Ownership and safety

`/export` and `/import` move profiles and memories as encrypted `.mimic` files. A standard
export imports only on the instance that made it; a passphrase export moves to a
self-hosted one. `/import` also reads character cards: PNG, CHARX or JSON.
`/data` covers data deletion, and has the bot ignore someone's messages if they ask;
`/terms` and `/privacy` show the Terms and Privacy Policy. Server administrators get channel suspension and purge;
the bot owner gets a `/mod` dashboard with a blacklist, an automatic moderator, and a
content classifier. MimicAI hosts no adult content: every reply, in every channel, is
written for a general audience, and a profile rated Not Allowed runs nowhere.

---

## Requirements

- **Python 3.10 or newer.**
- A Discord bot application (free).
- An **OpenRouter** API key. It is free to make, and free models need no card. A **Google
  AI Studio (Gemini)** key also works, as a Legacy option in `/settings`. A Gemini key has
  to be paid-tier for conversations: Google may train on what a free-tier key is sent, so
  the bot keeps server messages and Global Chat off one (see `/data`). Paid tier also avoids the
  rate limits that throttle memory summarisation, training retrieval, grounding and image
  generation. Alternatively, point a profile at a local **Ollama** server and pay nothing.
- Linux, macOS or Windows. Production runs on a **GCP e2-micro** (1 GB RAM, 0.25 vCPU)
  24/7; see [ARCHITECTURE.md](ARCHITECTURE.md) for what that constraint did to the design.

---

## Quick start

### 1. Create your Discord bot

1. Go to the [Discord Developer Portal](https://discord.com/developers/applications).
2. Click **New Application** and name it.
3. Under **Bot**:
   - **Reset Token** to get your bot token.
   - Under *Privileged Gateway Intents*, enable **Server Members** and **Message Content**.
     Both are required; Presence is not used.

There is no invite link to build: the bot prints its own once it runs (step 3).

### 2. Install

```bash
git clone https://github.com/latteboi/MimicAI.git
cd MimicAI
python3 setup.py      # Windows: python setup.py
```

The setup utility creates a virtual environment, installs dependencies from
`requirements.txt`, builds the data directories, and prompts for your bot token and Discord
user ID. On Linux it will offer to install a systemd service for 24/7 uptime.

To update, `git pull` and run `python3 setup.py` again. It keeps your `.env`, shows what would
change in the service file before replacing it, and offers to restart. **Back up `.env`**: without
its encryption key your saved data cannot be read.

`python3 remove.py` uninstalls. It keeps your data and `.env` unless you type `DELETE`, and offers
a backup first.

Rust is optional: with `cargo` installed, setup also builds `native/mimic_media`, which shows
characters the frames of an animated GIF or WebP (Klipy's GIFs are WebP). Without it, they go
to models as sent.

### 3. Run

```bash
# Linux / macOS
source .venv/bin/activate && python3 BotManager.py

# Windows
.venv\Scripts\python.exe BotManager.py
```

Once it is online the console prints `Invite link: …`. Open it to add the bot to your
server; `/invite` posts the same link from inside Discord. It asks only for the permissions
the bot uses, never **Administrator**.

### 4. Add an API key

Run `/start` in your server. It creates your account, then takes an OpenRouter key: added
there, it is your **Personal** key (for `/chat` and generating characters) and the server's.

`/settings` → **API Keys** manages all four slots, two for OpenRouter and two for Google
(Legacy). To use a key in more servers, tick them in the dropdown and save the assignments.

To use Ollama instead, set the host URL per profile under
`/profile manage → Params → Models`.

### 5. Create a character

```
/profile create profile_name:detective
/profile manage profile_name:detective
```

From the dashboard: **Persona** for backstory and traits, **Instructions** for
speech and formatting, **Appearance** for a display name and avatar URL. (Tip: upload
an image to any Discord channel and copy its URL to use as an avatar.)

Then start a session:

```
/session
```

Add "detective" to the cast, click **Start / Update Session**, and send a message in the
channel.

---

## For developers

[**ARCHITECTURE.md**](ARCHITECTURE.md) covers the layout of the codebase, the storage
format, the turn-rotation engine, how child bots run without subprocesses, and the
performance constraints that shaped all of it. Start there before changing anything on a
per-message path.

---

## Built by AI

Every line of code here was written by AI models: first Gemini 2.5 Pro in Google AI Studio,
now coding agents. I didn't write the code. I directed it: what to build, what it had to run
on, and what it must never do.

- **Held to a 1 GB box.** Production is a GCP e2-micro (1 GB RAM, 0.25 vCPU) serving every
  session and child bot from one process. Every per-message path is judged against that;
  [ARCHITECTURE.md](ARCHITECTURE.md) records what it cost.
- **Rules, not patches.** [CLAUDE.md](CLAUDE.md) is a size-capped list of invariants: each
  entry is a mistake that would otherwise ship silently, with no error and no failing test.
- **Tested.** 104 standalone test scripts cover the rules that can be asserted.
- **Run for real.** Live 24/7 on public Discord servers, with daily snapshots.

The trade-off is visible: comments that argue at length for their code, a god-cog that grew
before it was split, mixins layered on rather than redesigned. There are bugs a hand-written
codebase this size would have shaken out differently. They are being worked through.

---

## Beta status

- Some features cost an extra model call per turn: the critic in Full mode, after the
  reply, and RAG-mode grounding, before it, which adds a wait.
- Interfaces still move between releases. The in-bot manual (`/help` → Docs) is regenerated with the code
  and is always more current than any external documentation.
- Bug reports are welcome.

### Roadmap

- **Parallel responses** — an alternative to sequential turn rotation, letting multiple
  profiles speak at once for genuinely chaotic group conversation.

---

## Licence

Released under the **Prosperity Public License 3.0.0**.

- **Non-commercial use** — free for individuals and non-profits.
- **Commercial use** — requires a separate license agreement.

See the `LICENSE` file for the full terms.

---

Developed by **latteboi** · [mimic-ai.org](https://mimic-ai.org/)
