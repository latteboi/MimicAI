# Architecture

How MimicAI is put together, and why. Read the [Performance contract](#the-performance-contract)
before changing anything that runs per message or per turn.

---

## The deployment target dictates the engineering

Production is a **GCP e2-micro: 1 GB RAM, 0.25 vCPU baseline (burstable), zram + swap**,
running 24/7 under systemd. Almost every non-obvious decision in this codebase traces back
to that box. It is not a hypothetical constraint being designed around — it is the machine
the bot actually lives on, hosting every session, every child bot and every model call in a
single Python process.

Three consequences run through everything below:

1. **Memory that grows is memory that never comes back.** A 24/7 process on 1 GB has no
   quiet period to recover in. Anything keyed by channel, user or profile is bounded.
2. **CPU is a shared, throttled resource.** At 0.25 vCPU, anything over ~10 ms of pure
   Python stalls Discord's heartbeat. `asyncio.to_thread` does not rescue GIL-bound work —
   it only helps for genuinely blocking syscalls.
3. **Dependencies cost resident set even when idle.** Vendor SDKs were removed in favour of
   hand-rolled REST adapters, which is why `api_service.py` is 1,600 lines.

---

## Process model

Everything is one process, one event loop.

```
BotManager.py
  └── tune_allocator()          glibc M_ARENA_MAX / M_MMAP_THRESHOLD, before any import
  └── event_loop.run()          uvloop when installed, asyncio otherwise
  └── commands.Bot              parent gateway connection, max_messages=None
       └── MimicCog             the god-cog: all shared state, all slash commands
            ├── managers        own persisted state
            ├── services        own operations
            ├── listeners       gateway events, inherited by MimicCog
            └── ChildBotManager
                 └── commands.Bot × N     child bots, as asyncio tasks
```

`tune_allocator()` runs at the very top of `BotManager.py`, before any other import. This is
deliberate: `M_ARENA_MAX` only governs arenas that do not yet exist, and pinning
`M_MMAP_THRESHOLD` early keeps large buffers on the `mmap` path where freeing actually
returns pages to the OS. See `cogs/utils/memory_tuning.py` for the full argument. It is a
no-op off glibc.

The same module exposes `maybe_trim_malloc()`, a rate-limited `malloc_trim` for the call
sites that churn the allocator hardest — media transfers especially. It is rate-limited
precisely so that a four-participant round sharing one attachment trims once rather than
four times.

`cogs/utils/loop_probe.py` measures the thing CPU percentage cannot see: how long the loop
thread is actually held. The bot averages a fraction of a percent of a CPU and can still
block for hundreds of milliseconds inside one synchronous step, and it is the block that
drops a gateway heartbeat. The probe sleeps a fixed interval and reports the overshoot,
with RSS sampled alongside. Its summary line also gives the window's CPU per model reply
(`note_reply`, counted in `_generate_with_heartbeat`). This all-in figure includes the gateway
and discord.py, which the load test below cannot count, so `GENERATION_SLOTS` is sized from
it. Off unless `MIMIC_LOOP_PROBE` is set — see the module docstring for its environment
variables.

`prod_tests/load_sessions.py` is the capacity test, and not part of the suite. It builds the real
cog over a temporary `MIMIC_DATA_DIR` (which moves the instance lock too, so it can run beside
the live bot), feeds real `discord.Message` objects to `on_message`, and fakes only the
network: OpenRouter and Google answer in-process after a delay, Discord's REST calls go to a
stub. It reports CPU per reply, loop lag, RSS, the generation gate's peak and where the time
went (`--profile`). Baseline on an M-series Mac, Python 3.13: 100 two-character sessions at
8 s model latency and 30 s between posts ran at 4 replies a second, ~16 ms of CPU each, p99
loop lag under 10 ms, under 100 MB peak, ~50 model calls in flight. No single step
dominates the CPU. Profile reads, session tail writes, prompt building and the OpenRouter
round trip each take 5–15 % of it. The e2-micro is slower per core, so run the test there
for its own figure. It prints the `MIMIC_GENERATION_SLOTS` that fits.

The loop is uvloop when it is installed (`cogs/utils/event_loop.py`, `MIMIC_UVLOOP=0` to
turn it off). Nothing depends on which: `tests/test_event_loop.py` runs the bot's signal,
executor and HTTP edges on both. Falling back to asyncio is silent by nature, so the boot
line names the reason — not installed, older than 0.18 (uvloop.run), or turned off.

Secrets are read once. `constants._get_gcp_client()` builds the Secret Manager client on
first use and `_release_gcp_client()` drops it the moment `defaultConfig` is built, because
its gRPC channel holds roughly ten threads — timers, four `event_engine` workers, a
lifeguard — for the life of the process, in a bot that caps its own executor at two. The
client is lazy rather than eager so that a later caller rebuilds it instead of silently
receiving the default.

`max_messages=None` disables discord.py's 1,000-`Message` cache. Nothing reads it — every
delete and edit listener uses the `on_raw_*` variants, which consult the gateway payload
rather than the cache. Left on, that deque is the one baseline term that grows forever.

### Child bots are not subprocesses

`ChildBotManager.launch_bot` constructs an additional `commands.Bot` and runs it as an
asyncio task **in the main event loop**. No subprocess, no socket IPC — `cog.manager_queue`
is a plain in-process `asyncio.Queue`.

This is the single most important thing to understand before touching child bots. Every
child is another gateway connection heartbeating inside the same 1 GB process. They are
created with `Intents.none()` plus guilds, and `max_messages=None` for the same reason as
the parent, which matters more here because the cost would be paid once per child.

### Instance locking

`MimicCog` writes a lock file at boot. An instance that fails to acquire it starts in
**INACTIVE** mode and polls to reacquire, rather than competing for the same data
directory. This is what makes a restart-during-shutdown survivable.

---

## Module layout

```
cogs/
  MimicCog.py              god-cog: all caches, all slash commands, LRUCache definition
  managers/
    storage_manager.py     IOManager: AES-GCM + zstd + orjson persistence primitives
    profile_manager.py     cog.profile_manager: profile CRUD, PIDs, personal/borrowed/system
                           resolution, the user index, catalogue, signatures. Its
                           attach_profile_managers wires it and the managers below.
    user_settings.py       cog.user_settings: About Me, Override Defaults, provider preference
    borrow_index.py        cog.borrows: borrows.json, the source -> borrowers reverse index
    sharing_manager.py     cog.sharing: share queue, accepting/cloning/converting borrows
    library_manager.py     cog.library: the public index, publishing, distribution
    setup_counts.py        cog.setup_counts: daily totals of the setup steps, no IDs (/mod Stats)
    content_rating_manager.py  cog.content_rating: classifier, verdicts, refusals, channel access
    voice_sample_manager.py    cog.voice_samples: voice sample recordings and consent
    persona_content.py     cog.persona_content: lorebook, fixed examples, bonds, birthday
    ticket_store.py        cog.tickets: /help support tickets -- tickets.json + sealed bodies
    session_manager.py     hydration/dehydration, eviction, proactivity clocks
    session_history.py     history projection: one reader's view of a log (pure functions)
    memory_manager.py      LTM, embeddings, cosine/MMR retrieval, training examples
    server_manager.py      per-guild index, webhooks, global prompts, system models
    child_bot_manager.py   child-bot client lifecycle and command dispatch
  services/
    api_service.py         provider adapters + model instantiation/routing
    generation_service.py  _multi_profile_worker — the core turn-rotation engine
    generation/            mixins: heartbeat, prompt_builder, delivery, regeneration,
                           speak, global_chat, whisper, triggers, image_round, reply,
                           critic
    media_service.py       TTS and image-generation queue workers
    tools_service.py       web grounding, URL context, the Critic's scan and call
    help_service.py        RAG over bundled documentation
    profile_generation.py  /profile generate: draft, parse, model choice, save on accept
    transfer_service.py    cog.transfer: .mimic export/import, privacy export, account deletion
  listeners/               gateway events; inherited by MimicCog
  gui/                     Discord UI views and modals; profile_dashboard.py is
                           cog.profile_dashboard, the profile dashboard's words
  utils/                   constants, helpers, content, fuzzy, http_client, memory_tuning,
                           loop_probe, discord_cdn
```

**Managers own persisted state. Services own operations.** Both take a back-reference to
the cog in `__init__` — a transitional dependency-injection pattern, not a finished design.
State still lives on `MimicCog`; the managers and services are extraction seams rather than
independent components.

`GenerationService` is assembled from mixins in `cogs/services/generation/`. The split is by
generation *mode* — a whisper, a regeneration, a global chat and a multi-profile round each
have their own history-assembly and delivery path — rather than by layer. The one shared
step is `reply.py`: the round worker and regeneration both generate through
`_attempt_reply` (primary, then fallback), `_reply_text` and `reply_meta`, so a new
model or trace field lands in both at once. A primary slower than its own recent median
allows (`generation/latency.py`) has the fallback started beside it rather than after its
hard timeout; the first to answer is the reply.

---

## State and bounded caches

`MimicCog.__init__` is where every shared cache is declared, and nearly all of them are
`LRUCache` — an `OrderedDict` subclass (defined in `MimicCog.py`) that moves keys on read
and evicts the oldest past `max_size`.

```python
self.user_indices          = LRUCache(max_size=20)
self.server_indices        = LRUCache(max_size=50)
self.decrypted_key_cache   = LRUCache(max_size=100)
self.content_rating_cache  = LRUCache(max_size=512)
self.channel_models        = LRUCache(max_size=CHANNEL_MODEL_CACHE_MAX_SIZE)
...
```

**The rule: any dict keyed by channel, user or profile must be an `LRUCache` or have an
explicit eviction path.** A plain dict on any of those keys grows for the life of the
process. `channel_models` and `channel_model_last_profile_key` were both plain dicts once;
that is why they are called out here.

Sessions have their own eviction: `session_last_accessed` plus an `eviction_heap`, swept by
`SessionManager.evict_inactive_sessions_task`. An evicted session is *dehydrated* to disk,
not lost — `_ensure_session_hydrated` reloads it on the next trigger.

A live session (`cogs/managers/session_state.py`) is three parts with three lifetimes:
`SessionConfig`, what the blueprint saves; `SessionRuntime`, the worker, its queue and the
busy flags (`runtime.busy()`), kept across an eviction; and the `Session` itself — cast, log,
the log's cold boundary and what is derived from it, which `Session.dehydrate` drops.

A session's blueprint — `active_sessions` in `servers/<guild_id>/index.json` — outlives its
channel dropping out of discord.py's cache, which an archived thread does and a guild in an
outage looks like. Boot restores it while the bot is still in the guild, a save files it
where it already is (`_blueprint_homes`), and only a channel Discord answers with a 404 is
suspended (`_drop_deleted_channel_sessions`).

`/end`'s End and Keep Setup files one more blueprint per server, `saved_setup` in the same index
(`SessionManager.keep_setup`): the settings and cast by PID, without the log, its bookmarks, `started`
or the starter. It is applied by a button in `/session`, over an empty unstarted session, through
`use_setup`, which seats only what the applier may seat in the cast editor.

### The shard cache is opt-in, and the question is frequency

`read_json_gzip_cached` keeps *decrypted plaintext* per path, stamped with
`(mtime_ns, size, inode)`. Because every write is a temp file plus `os.replace`, a changed
file has a new inode, so invalidation is exact rather than a bet on mtime granularity. It
caches bytes and re-parses per call, which is what makes it safe to add under callers that
mutate what they are handed.

A path opts in when it **re-reads the same file** — profile shards (several times a turn),
`keys.json.gz` (every key resolution and `/settings` screen), LTM and training shards
(the screens that list them, and every write), and the child-bot rescan, which re-reads every profile whenever any one
of them changes and shares its entries with the turn path. A one-shot sweep of every shard
must not: the daily orphan pass, the boot share scan and the content-rating reset each
touch a file once and never again, so caching them evicts the working set to hold data
nobody will read.

Size is not the caller's problem. `_SHARD_CACHE_MAX_ENTRY_BYTES` caps any single entry at
an eighth of the budget, so an outlier is read straight from disk and evicts nothing, while
the ordinary small one is kept. That is why opting in is a judgement about frequency alone.
Retrieval does not come through here: see the vector cache under Memory and embeddings.

---

## Storage

```
users/<user_id>/
  index.json                          plaintext: name -> pid maps (personal/borrowed/system);
                                      its "catalogue" is one Fernet token -- see below
  keys.json.gz                        API key slots + provider assignments
  shares.json.gz                      incoming profile shares
  tickets/<n>.json.gz                 a support ticket's messages and attached trace
  profiles/<pid>/
    profile.json.gz                   unified: {name, config, prompts, child_bot}
    name.json                         plaintext sidecar: {name, class} -- see below
    ltm/<guild_id>.json.gz            long-term memories formed in that server + b64 float16
                                      embeddings (one file per server, LIMIT_LTM each)
    training.json.gz                  training examples + embeddings (fixed ones are in prompts)
    bonds.json.gz                     {speaker ID: [affection, resentment]}, cogs/utils/bonds.py
    global_chat.json.gz               `/chat` log, keyed (host, profile)
servers/<guild_id>/
  index.json                          active sessions, user profile prefs, key pointers,
                                      who confirmed members were told (`members_informed`)
  api_keys.json.gz
  webhooks.json.gz
  sessions/<channel_id>/multi/session_log.json.gz
public_profiles/                      the shared library index: each listing under its PID,
                                      with its display name and intro (plaintext: public)
borrows.json                          plaintext reverse index: source PID -> borrow PIDs
ltm_people.json.gz                    sealed index: Discord ID -> memory files holding one
                                      written from their words (`forget_person`)
ltm_erased.json.gz    sealed: keyed ID -> when that person last erased, so a capture leaves
                      out what was said before then (`rememberable`)
tickets.json                          plaintext ticket index: who, category, status, times,
                                      unread flags -- never the text (`TicketStore`)
mod/                                  blacklist, global prompt and system model overrides, docs
```

`index.json` also carries two stat stamps, so the boot-and-hourly consistency check can
verify with a `stat` what would otherwise cost a decrypt: `key_file_stamp`, the
`[mtime_ns, size]` of the `keys.json.gz` that `has_personal_key` was computed from, and
`profiles_stamp`, the `mtime_ns` of `profiles/` — a directory's mtime moves when an entry is
created or removed in it and not when a file inside a child is rewritten, which is exactly
when the name maps can go stale.

`users/<id>/` exists only once a user registers, by choosing a provider in `/start` --
Google, OpenRouter or None, stored as `about.provider` (`UserSettings.is_registered`).
Reading someone with no directory -- autocomplete, a message in a session channel -- answers
an empty index held in memory and writes nothing (`_get_user_index`), and every path that
would create their data refuses until then (`refuse_unregistered`). A private share is
offered only to the registered, who may close Incoming Shares or block a sharer (`about`'s
`shares_closed` and `blocked_sharers`); it waits there, and nobody is messaged. The daily
cleanup clears a directory holding nothing chosen: no profiles, keys or shares, and no
About Me or Override Defaults, which live in `index.json` alone.

### index.json is a cache, and rebuilding it is cheap

Every name -> PID entry is reconstructible from the `profiles/` directory, so a repair is
cache regeneration rather than data recovery. What made it expensive was that the two facts
the index holds about a profile — its name and its class — lived only inside the encrypted
shard, so `_repair_user_index` decrypted every profile a user owned to read one string out
of each. That cost is why repair was something to be tiptoed around.

Both facts now sit outside the blob. The class is the PID's first letter (`A` personal, `X`
System, `B`/`C` borrowed — `PID_CLASS_PREFIXES`), tested through `_is_pid` on the full
16-character shape, because a pre-PID install's folders are named after profiles and one
called `Bob` is not a borrow. The name is in `name.json` beside the shard, plaintext for the
same reason `index.json` is. Rebuilding a 100-profile tree measures ~3.7 ms against ~39 ms
of decrypts.

What a *list* shows is in the index too: the catalogue, PID -> `{d: display name, r: verdict,
src: a borrow's [owner, PID, snapshot]}`, sparse. Autocomplete, the Share/Publish dropdown, the
Library page and `_borrow_source` read it (`catalogue_entry`), so none of them opens a profile:
listing 100 measures ~0.07 ms against 8-29 ms opening each. One Fernet token on disk, a dict in
the cached index. `_save_profile_by_pid` writes a card on every save, saving the index only when
it changed; `_save_user_index` drops a card whose folder is gone; and the consistency check fails
on a profile with no card, so the boot repair is its migration. It holds copies, and no gate
reads it: what lets a profile out reads the profile.

The Library keeps its own copy: each listing's display name and intro sit in its public-index
entry, which is in memory whole, so a search reads no profile either. The same save refreshes a
listed profile's entry (one dict lookup for the unlisted, so the turn path pays nothing), and the
boot sweep (`_prune_public_index`), which already opens every listing to check its rating, files
each under its PID with its text: legacy string entries and non-PID keys are converted there.

The other half is write ordering: **the shard is written before the index, everywhere.** A
crash then leaves a profile nothing names, which the next rebuild adopts — rather than a
name pointing at a directory that was never created, which a rebuild deletes. Reversed, the
same crash undid a create and, on the delete path, resurrected a deleted profile.

### The store answers lookups, not queries

Every read is "give me this path": `user_id -> pid -> shard`. There are no joins and no
ad-hoc queries, which is why a filesystem is the right shape for it and why SQL would buy
a query planner nothing uses while costing per-shard encryption, `rmtree` deletion and the
blast radius of a single corrupt file.

The exception is the question a key-value store cannot answer: *who points at this?*
`is_profile_distributed` and `_cascade_delete_borrowed_profiles` both ask it, and both used
to walk every user directory and decrypt every borrowed profile config. `borrows.json` is
the index built for that one question -- see CLAUDE.md for the invariants that keep it
honest. A new question of that shape gets its own derived index; it does not get a scan.

It is keyed `"<owner_id>:<source_pid>" -> {borrower_id: [borrow_pid, ...]}`: **PIDs on both
ends.** A profile name is mutable and a PID is not, and keying either end by name made a
rename -- which moves no file and changes no relationship -- look like a delete plus a
create. Keyed by PID, `_reconcile_borrow_index` is a set comparison over immutable values
that reads no files, and a rename is not an event it has to hear about at all.

A borrow's own pointer back to its source is `original_pid`, never `original_profile_name`:
that field is a snapshot taken at borrow time and goes stale the moment the owner renames.
`_migrate_borrow_pointers` resolves the pre-PID population's names to real PIDs once at
boot, which is what allows a single key form rather than two unioned lookups.

### Every `.json.gz` is AES-256-GCM over zstd

Not gzip. The extension is historical and nothing depends on it. `index.json` files are
plaintext orjson, since they hold only name-to-PID mappings.

Nothing about the *shape* is detected from the name. `read_json_gzip` decrypts, attempts
`zstd.decompress`, and falls back to `gzip.decompress` on `ZstdError`, so archives from
older builds still load. Writes are atomic: a temp file named for the writing thread, so two
threads saving one path never share it, then `os.replace` (`_atomic_write`).

A file that will not decode -- a failed tag, a frame neither zstd nor gzip takes, JSON that
does not parse -- is renamed to `<path>.corrupt` by the read that found it (`quarantine`),
which then returns None. Every caller reads None as "nothing there yet" and its next save
writes a fresh file, so left in place the bad file would be overwritten; set aside, it stays
recoverable with `decrypt_dump.py`. A failed *open* -- EMFILE, EIO, a permission -- says
nothing about the bytes and leaves the file where it is. Nothing deletes `.corrupt` files.

The encryption was Fernet until it was measured. Fernet is a *token* format — it base64s
its output so a token can be a URL-safe string — and for a binary file that is 33% wasted
bytes and, on a 9 KB payload, more time than the AES and the HMAC put together (17 µs of
38, since `urlsafe_b64encode` is an encode pass and then a `translate()` pass). It also
runs AES-CBC, which is serial, then a separate HMAC pass, where GCM authenticates in the
same parallelisable pass. Through the real `IOManager`, including the disk:

| | on disk | read | write |
|---|---|---|---|
| 17 KB profile shard | 25% smaller | 1.40× | 1.05× |
| ~1 KB `keys.json.gz` | 41% smaller | 1.47× | 1.08× |
| 400-entry LTM shard | 25% smaller | 1.81× | 1.38× |

Writes gain least because the atomic temp-file-and-`os.replace` dominates them, which is
correct and is not worth changing. The 25% is the base64 inflation going away, and on a
1 GB box it is page cache as much as it is disk.

**Both formats are read; only the new one is written.** A file converts the next time it
is saved, so there is no migration pass, no flag day, and no window where a half-migrated
tree is unreadable. Detection is exact rather than heuristic: `seal_blob` writes a `MAI1`
magic, and a Fernet token is base64 of a leading `0x80` version byte, so it always starts
`gAAAAA` — a prefix base64 cannot produce for the magic and vice versa.

`cog.fernet` holds a `MasterCipher`, not a `Fernet`. It carries both ciphers derived from
the one `ENCRYPTION_KEY` — HKDF gives the AEAD an independent key rather than borrowing
one of Fernet's two halves — and delegates `.encrypt` / `.decrypt` to Fernet so that every
*text* site is untouched: API keys and bot tokens stored as strings inside JSON, and the
`.mimic` export container, which travels between installs and must stay interoperable.
`decrypt_dump.py` is standalone by design and duplicates the derivation; the two must move
together or a dump silently stops reading current files.

GCM brings one rule Fernet did not: **a nonce may never repeat under a key.** `seal_blob`
takes 12 bytes from `os.urandom` per write. The birthday bound on a random 96-bit nonce is
about 2³² writes per key, which a bot writing once a second reaches in 136 years; a
counter would be faster and would need somewhere durable to live across restarts, which is
not a trade worth making. `tests/test_blob_format.py` holds the format contract.

### zstd contexts are thread-local, and must stay that way

`ZstdCompressor` and `ZstdDecompressor` each own a native `ZSTD_CCtx` / `ZSTD_DCtx`, and the
C backend releases the GIL while working on it. Two threads sharing one instance therefore
run libzstd on the same context concurrently and corrupt it.

Every `IOManager` read and write is reached through `asyncio.to_thread`, so *any*
module-level compressor singleton is a live data race. Use the `_get_compressor()` /
`_get_decompressor()` helpers. Never hoist a context to module scope.

All persistence goes through `IOManager` / `StorageManager`. There is no direct file I/O
elsewhere, and adding some would bypass both the encryption and the atomic-write guarantee.

---

## The turn engine

`GenerationService._multi_profile_worker(channel_id)` is one long-lived task per active
channel. Its shape:

1. **Hydrate.** `_ensure_session_hydrated` pulls the session from memory or disk, and
   lazily validates every participant (once per distinct owner, not once per participant —
   that scan decrypts profile files).
2. **Block on the queue.** `session.runtime.task_queue.get()` waits for a trigger.
3. **Batch.** Everything already queued is drained into one round, and a round with
   a message in it then waits behind its placeholder (step 5) for the channel to go quiet
   (`ROUND_SETTLE_SECONDS`, capped at `ROUND_SETTLE_MAX_SECONDS`) and drains again — so a
   burst produces one reply, not one to its first message and another to the rest, and the
   reply lands below the burst (delivery replaces the placeholder with a fresh message).
   Who speaks is rolled before the wait. The wait is not idle: `_look_ahead` runs the intake
   on a copy of the session and starts the text files, links and web search, which the round
   then picks up; a follow-up keeps the reading and has the search asked again. Messages arriving mid-round are drained
   again at each handoff, after `_settle_round(typing_only=True)`, which waits only if someone is
   typing -- anyone, whether or not the round answers them. A round with no message in it (a press,
   `/continue`, proactivity, a game beat) opens with the same typing-only wait. Every drain goes through `withdraw_cancelled_triggers`, which drops
   reactions pulled back and messages deleted while they waited, and keeps what it took in
   `runtime.in_hand` so `/cancel` can log those messages unanswered (`log_unanswered`); a round left with nothing
   ends there. The round's messages are exempt from STM only up to
   `ROUND_EXEMPT_USER_TURNS` / `ROUND_EXEMPT_USER_CHARS` (`bound_reserved_tail`), and each
   character is sent the newest `ROUND_MEDIA_MAX` attachments (`_round_media`).
4. **Yield.** A queued whisper or an in-flight purge/regeneration takes precedence, using
   flag counters rather than polling — see the comments around `whisper_waiting` for why
   the naive version starves.
5. **Pick the speakers and show the first one working.** `_select_round_speakers` reads only
   the raw triggers and the cast, so the first participant's placeholder goes up before
   anything touches the network. `_open_turn_feedback` registers the container that owns it
   *before* sending, so every exit from here on can tear it down.
6. **Normalise triggers** (`triggers.py`) into the round's user-side history: messages,
   reactions, replies, proactive kicks. This runs even when nobody will answer.
7. **Optionally generate one image** (`image_round.py`) *before* any participant speaks, so
   every turn in the round can see it.
8. **Rotate.** Each participant in turn: build its prompt, call its model, deliver. Each
   turn is `_run_seat_turn`, a frame of its own: what seats share goes through the `Round`
   it is handed, and its `finally` tears the seat's placeholder down on every exit. The
   next participant's placeholder goes up at the handoff, not at the top of its turn. A
   reply that names another seat by a wakeword — names included — gives it that next
   turn (`_hand_on`), and so does a message sent mid-round that calls one
   (`_user_called_seat`), so the order can change mid-round. In a sequential session a
   seat called either way, or at the round's start, keeps the place: `_turn_cast_to` turns
   the cast to start at it, so the rounds after go on from it as for a reply's seat.

### A turn is deleted whole

A turn is often several messages on one log entry: reply, overflow past 2000 characters,
citations, warnings, files. `TurnDeletionMixin` makes the turn the unit of deletion —
`/purge` counts visible turns, `/purge whole_channel` finishes any turn it clips, and a message deleted
by anyone takes the rest of its turn with it. While the channel is busy the deletion waits:
a turn gains messages during delivery, and deleting it early would strand the later ones.

Rolling synopses chain — each is written from the previous one plus the next chunk, and
only the latest is injected — so a deleted turn survives in the synopsis that folded it and
every one after. Those are dropped and their turns un-compacted for compaction to fold
again. New synopses record `covers_turn_ids`; older ones are found by position. Folded turns
stay hidden, and the synopsis is sent, only while the session's rolling synopsis is on
(`compaction_enabled`), so switching it off puts the whole transcript back in the prompt.
A profile with Always Read Synopsis off (`always_reads_synopsis`) is not sent it in the system
instruction; `build_history_for_participant` shows it the newest synopsis as a turn, where it was
written, only while its STM window still reaches it.

`/compact` and the session editor's Memory buttons run `manual_compaction`: fold every public turn
but the newest `keep` in passes of at most `COMPACT_PASS_MAX_CHARS`, each chained on the
last, reading a turn's linked page beside it (`_fold_text`); or unfold everything and drop
every synopsis. It claims `is_compacting`, which the worker waits on before a round
captures its positions, and switches the rolling synopsis on, since a fold made with it
off would be hidden from nobody and read by no one.

The rolling synopsis is due at a round's end once `threshold` turns are live, and sooner from
the eviction sweep: a session quiet for five minutes folds at `idle_threshold`, while the
prompt cache is cold anyway, and is evicted on a later tick. Either way `start_compaction`
writes it in the background (`runtime.fold_task`), holding nothing: rounds run meanwhile. The
finished one waits in `runtime.ready_fold` and goes into the log only between rounds
(`_land_fold`, at a round's end or once the channel is free), under `is_compacting`. It is
placed by the turns it read, not their positions, and dropped if any of them has been deleted,
edited, muted or folded since (`_place_fold`).

### Histories are derived, never maintained

There is exactly one `unified_log` per session. Each participant's view of the conversation
is computed from it by `session_history.build_history_for_participant`, which walks the
log's tail and, for each turn, assigns `role: 'model'` when `speaker_pid` matches this
participant and `role: 'user'` otherwise — so every profile sees its own past messages as
its own and everyone else's as input. The same pass filters private turns to their owner
(a `whisper` reaches only its `target_pid`, a `private_response` only its speaker), merges
consecutive same-role turns into one entry, and attaches per-profile context — URL
documents and grounding summaries — only if that profile has the corresponding tool
enabled. It also puts every turn on the reader's clock: a turn is stamped once, in its
speaker's zone, when it is stored, and `restamp_turn` rewrites the header's time from
`turn_posted_at` into the reader's `timezone`. A user's own local time is not sent.

A reply is the turn's `reply_to`, never text in its `content`: the replied-to turn's
`turn_id`, or — for a message outside the log — a snapshot of who, when and the start of
what it said (`reply_record`). `render_reply` draws it per reader, inside the replier's
block: every public turn that reader has in view is numbered `[#n]` in its header, counted
from the log's start (hidden and folded turns keep theirs), so every reader gives a turn the
same number, and the reply names the number, not quoting it again. A number moves only on
the log trim or a deleted round, so a reply rewrites no earlier turn and the cached prefix
survives it (compaction and memory capture tag only replied-to turns, `reply_tags`); one out of view is
quoted from the log, so deleting or muting it takes it out of every reply too. The replied-to message comes off the gateway payload
(`referenced_message`); a child bot's payload carries the same snapshot.

**Do not add per-participant history objects.** With a cast of up to 200, storing a
per-participant history is a multiplicative memory cost for data that is a pure function of
the log.

### A branch is a copy, not a pointer

Branch from Here opens a thread whose session starts with a copy of the original's log up
to one message (`SessionManager.branch_of`, `branch_log`), and so does Discord's own Create
Thread on a session's message (`on_thread_create`). Nothing records the parent: a
log pointing into another would make every reader of `unified_log` follow it, and a purge or
trim of the original would rewrite the branch's past. The copy is at most
`LOG_TRIM_HIGH_WATER` turns, and from then on the thread is an ordinary session. What forks is
the conversation, not the character: memories, `neuro_state` and bonds are the profile's,
shared with every channel it sits in.

---

## Providers

`APIService._instantiate_model` routes a raw model name to an adapter:

| Prefix | Adapter | Notes |
|---|---|---|
| `GOOGLE/` | `GoogleRESTModel` | Hand-rolled REST over `httpx` |
| `OPENROUTER/` | `OpenRouterModel` | OpenAI-compatible chat completions |
| `OPENROUTER/`, image slot | `OpenRouterImageModel` | `/api/v1/images`, chat completions for a Gemini model; built only with `image_config=`, streamed like Gemini's `inlineData` |
| `OLLAMA/` | `OllamaModel` | Host URL per profile; bot owner's configs only |
| *(bare)* | heuristic | A `/` in the name, or `grok`/`anthropic`, implies OpenRouter |

Prefixes are **case-sensitive**, because OpenRouter hosts models under lowercase creator
namespaces like `google/gemini-2.5-flash` and the two must not collide.

Every text request carries one output cap, `LIMIT_OUTPUT_TOKENS` (16,384): `max_tokens`
to OpenRouter, `maxOutputTokens` to Google, `num_predict` to Ollama. It counts thinking,
so a thinking budget is sent at no more than `THINKING_BUDGET_MAX`, which keeps room
for the reply. OpenRouter checks a request's cost against the cap before running it,
and without one it checks against the model's whole output ceiling. A model whose own
ceiling is lower may reject the cap with a 400. `services/api/output_cap.py` then retries
once without it and does not send it to that model again. Image requests are not
capped, since the picture is the output, and a speech line keeps its own, lower cap.

### Providers that train on what they are sent

Discord's Developer Policy forbids using message content to train AI models without
Discord's permission, and its Developer Terms let API Data go only to a Service Provider
that uses it for no purpose of its own. Two routes fail that: Google's free Gemini tier and
OpenRouter hosts whose policy allows training. Both are closed to a conversation until the
bot owner opts its server in, on the screen `/data` gives them (`cogs/utils/data_policy.py`,
stored sparse in the server's `index.json`); everyone else reads the policy there. The terms
bind the developer, not a server, so no server administrator can: `training_opt_in` ignores
a record anyone but the bot owner wrote. Only a self-hosted instance can open either route
(`SELF_HOSTED`, set by `on_ready` from `OFFICIAL_BOT_ID`); on the official one the button is
gone and a record on disk opens nothing.

- **Gemini:** `_get_api_key_for_guild` will not hand out a free-tier (or untiered) key for
  a server that has not opted in. It is the one resolver every server-billed Google call
  uses — text, speech, images, grounding, embeddings — so the gate lives there, and
  `gemini_blocked_for_guild` lets callers name the refusal instead of reporting a missing
  key. `/settings` will not save a free-tier key for anyone but the bot owner
  (`may_save_free_gemini_key`), since nobody else can open a server to one.
- **Global Chat** spends the host's personal key and is a conversation wherever its card is
  opened. Its builds pass `conversation=True`, which holds a free Gemini tier and OpenRouter's
  `data_collection` to the server the card was opened in (`policy_guild_id`), and keeps both
  closed with no server: a DM or group DM has none to open.
- **OpenRouter:** the factory sets `provider.data_collection: "deny"` for a server that has
  not opted in, applied after the advanced-parameter splice so no profile can reopen it.
  The pickers offer a model only when some host is known to serve it without training (see
  the catalogue below); the rest go to the bot owner alone (`may_pick_training_models`), and
  a typed id is held to the same rule.
- **OpenRouter images and speech:** neither the Image API nor the speech endpoint takes
  `data_collection`; both route by the privacy settings of whichever account's key pays. So
  for a server that has not opted in, the factory refuses an image or speech model unless its
  catalogue knows it has one host company and the bot owner's filtering listing kept it. Every
  image path builds through `MediaService.build_image_model` and every voice line through
  `MediaService.synthesise_speech`; both call the factory and resolve no key themselves.
- **The operator's key:** never sends one user's content. The content classifier runs on
  the profile owner's own key alone (`_classify_profile_content`); with none, the profile
  stays Pending.
- **Ollama:** a host receives every message a profile sees, so it must be the operator's
  own machine. The factory refuses `OLLAMA/` unless `config_owner_id` — which every call
  passes — is the bot owner.

A DM is a command centre with no conversation. What one sends a provider is its own user's
input under their own key, and is not gated — a Global Chat opened in one is still a
conversation, and is.

### The OpenRouter catalogue

`api/openrouter_catalogue.py` holds every text-output model OpenRouter lists, refreshed by
`pricing_sync_task` at boot and daily from documented endpoints: `/models`, sorted by
popularity, `/endpoints/zdr`, and `/models/user` read with the bot owner's key. It never
reads OpenRouter's website-internal endpoints: OpenRouter's Terms prohibit scraping the
Site. Parsing runs in a thread and keeps one slim record per model (~400 KB for ~440
models). The pricing table is answered from memory rather than re-read per turn. `/models`
matches text *among* a model's outputs, so a model that also makes images or audio keeps
its record — price, label — but no browse list shows it and a typed id for one is refused.

No documented endpoint says which hosts train, so the catalogue infers it. A zero-retention
host keeps nothing, and `/models/user` omits whatever the account's privacy settings
exclude — with providers that may train switched off, every model only they serve. A
listing that holds every model, is cut short or is missing leaves each model with what the
last usable one said, and a model never checked counts as training. The bot owner's data
policy screen shows how many models everyone else is offered, and when that was checked.

The pickers browse it four ways — Most Popular (this bot's own usage count, written every
few minutes rather than per call), Trending (rank climb against the oldest daily snapshot
in a week), Cheapest, and per author — paged the way the session audit pages turns.

`api/openrouter_image_catalogue.py` is its image counterpart, refreshed by the same sync:
`/images/models` for what each model accepts, `/models?output_modalities=image` for the
ranking, each model's `/images/models/{id}/endpoints` for its hosts and price, and
`/models/user?output_modalities=image` on the bot owner's key. It lists only models Discord
can show (raster output, no reference image required) with **exactly one host company** —
see the data policy above — and trusts the account listing only in a sync whose text
listing proved the settings filter. It fills the caps registry `image_model_caps` reads, so
the Image Output screens and the request offer and send only what the chosen model takes.
The picker's image category browses it through the same code, by Most Popular and author.

`api/openrouter_speech_catalogue.py` is the speech counterpart, from
`/models?output_modalities=speech` (names, ranking, and each model's `supported_voices`), each
model's `/models/{id}/endpoints` (hosts, price, whether it takes a voice sample) and
`/models/user?output_modalities=speech` on the bot owner's key, under the same one-host and
proof rules. The TTS category browses it, and the voice screen offers the chosen model's own
voices. Each speech adapter swaps a voice its model lacks for one it has — the Gemini
default, or an OpenRouter model's first — so a fallback on the other provider still speaks.
An OpenRouter model is sent the reply alone (the Director's Desk reaches Google only) and is asked
for PCM, wrapped as WAV from the rate and channels its Content-Type states, else MP3.
Gemini 3.8 reads its text verbatim, so it gets the reply with its actions as vocal tags
(`<sigh>`) and the Desk as one `speechMetadata.style` line; earlier models get the Desk itself.

A text model can be **pinned to one endpoint** — a host at a tier, e.g.
`google-vertex/global/priority` — from Models → Hosts (`OpenRouterHostView`, one screen: a line a
slot, then model, sort and host dropdowns, Zero-retention and Hide Flex filters, Find Best Hosts).
There is no profile-wide OpenRouter tier: a pin names its own, and an old `openrouter_service_tier`
left in a profile is read by nothing. Find Best Hosts pins each model to the first of `rank_endpoints`:
price of a typical turn with cache, speed and uptime, scored against the model's own listing, Flex
included, among endpoints a server's `data_collection: deny` accepts: zero-retention ones
(`catalogue.zdr_endpoints`, the only per-endpoint policy fact in the documented API) or hosts
that have answered that model under `deny` (`note_served` in `openrouter_served.py`, written by
`OpenRouterModel` on a successful reply and saved with the usage counts; OpenRouter only routes such a
request to a host its policy accepts, so the reply is the proof, at no cost). None, no pin, and the
reply says which models were left and which host was chosen and why (`why_best`). The listing is
fetched with the bot owner's key, the only way OpenRouter sends latency and tokens per second. A
model's hosts are sorted and filtered (`sort_endpoints`, `filter_endpoints`) into one dropdown, twenty
to a page, with the pinned host's provider from `/providers` (`catalogue.provider`). Bulk Manage stages the
same through `BulkOpenRouterHostView`, for slots with a model staged on them only, and apply
merges those pins into each profile's rather than replacing them (`_BulkSession.pins`).
Neither is offered on the Image or TTS tabs: only the chat adapter sends them. The endpoints come from `/models/{id}/endpoints`, asked on demand and kept ten
minutes (`APIService.openrouter_endpoints`), never in the daily sync. A pin is stored sparse in
`openrouter_endpoints`, keyed by model id because the factory never knows the slot, and pruned
when its model leaves the profile. On the wire it is `provider.order` with fallbacks allowed, so a
Flex host with no capacity routes on at standard rates; the served host is recorded as `meta["served_by"]`.

`/audit` prices a turn from OpenRouter's invoice (`meta["cost"]`) where there is one,
else from the rate table on `billable_output_tokens` — the reply plus Google's separately
counted thinking (`meta["thinking_tokens"]`); OpenRouter's completion count already holds its
reasoning. The simulator projects the next reply at the mean of the profile's last 20 on the
same model (`recent_output_tokens`), falling back to any model, then to 300.

A profile its owner can edit may carry up to three **voice samples** (`/profile
voice_sample`), one per slot: the audio sealed beside the profile's shards, and a sealed
record of its type, transcript and who vouched that the voice was theirs to use. Slot 1 is
the pre-slot file names. One slot is always selected (`voice_sample_slot` in config,
`VoiceSampleManager.voice_sample_slot`), and only it is sent; an empty one means the preset voice.
A borrow speaks with its source's recordings, resolved through `original_pid`; it keeps the
selection its config was copied with, and follows the source's while it has none. Nothing copies them — clone, convert and export
rebuild a profile from its config and prompts — and removing the profile's directory removes
them. The selected one is decrypted to a temp file per request, only for a model whose host
clones voices, and sent in place of a preset voice. A turn's speech retries one timeout and no more, across both of its models.

Gemini 3.8 clones only with a **consent recording** (the same speaker reading
`VOICE_REPLICATION_CONSENT`), sealed per slot beside the sample and dropped when the sample is
replaced without one. It is never sent per line: `MediaService.replicated_voice` mints a
stateless `voicekey_…` once per sample, key and model (`cog.voice_keys`, six days of a
seven-day key), and every line on that key speaks it. It is checked with Google on upload.
3.8 also speaks **Google voice ids** — Extended Voice Library, AI Studio or Design a Voice —
stored as `GOOGLE/<id>` so no OpenRouter voice is mistaken for one. A designed voice lives in
one Google project, so a key from another gets "no such voice": that key and voice are
remembered (`_TTS_MISSING_VOICES`) and speak the default from then on, without a second 400.

### Sign in with OpenRouter

`/start` and `/settings` → API Keys can fetch a user's OpenRouter key through OpenRouter's OAuth
(PKCE) instead of a paste (`KeyScopeMixin._sign_in_link`).
The callback is a Cloudflare Worker (`cloudflare/openrouter_signin.js`), not this process,
which serves no HTTP: it posts the code through a webhook into a private channel, and the
view that drew the link takes it off the gateway with `wait_for`, matched on the webhook id
and the link's `state`. The verifier stays in that wait, so a code seen in the channel is
useless. An instance without `OPENROUTER_SIGNIN_URL` and `OPENROUTER_RELAY_WEBHOOK_ID` keeps
the paste. `cogs/utils/openrouter_signin.py`.

### No vendor SDKs

`google-genai` was removed and replaced with the REST adapter. This dropped roughly 70 MB
of import baseline, plus the `websockets` / `requests` / `pydantic` the SDK pulled in for
Live API and Vertex paths the bot never touched. `HarmCategory` and `HarmBlockThreshold`
survive as plain attribute holders in `constants.py` wrapping the same bare strings the REST
API accepts, so existing call sites read unchanged.

If you are tempted to add an SDK for a new provider: write the adapter instead.

### Shared HTTP clients

`cogs/utils/http_client.get_shared_client()` returns a single process-wide
`httpx.AsyncClient`. Constructing one is expensive on the target — a fresh
`ssl.SSLContext`, the certifi CA bundle parsed into OpenSSL X509 objects, roughly 14 ms and
~0.8 MB of native allocation. Ten-odd call sites were each doing that per request, paying
for it twice: the transient buffers, and the heap fragmentation left behind by allocating
and freeing at that rate. It also discarded connection reuse.

Use the shared client. Do not construct `httpx.AsyncClient` in a request path.

Model calls to OpenRouter -- text, images, speech, embeddings -- go through a second one,
`get_openrouter_client()`, with httpx's default pool (100 connections, 20 kept alive).
It also carries `OPENROUTER_APP_HEADERS`, the referer and title that file every call
under MimicAI on OpenRouter, so no call site sets them. A model call holds its connection for the whole generation, so on the shared pool of 20
a busy spell had the next reply and the attachments a turn needed waiting for a slot.
How many model calls run at once is bounded by the generation gate
(`services/generation/gate.py`, `GENERATION_SLOTS`), not by the pool: every
`_generate_with_heartbeat` call takes a slot, in arrival order, and a reply past the
limit waits with `Waiting (n of m)` on its placeholder. The calls a turn makes around it
(recall, synopsis, Director, and the Critic's review after it) take none, so a turn holding a slot never waits on
a second.

---

## Memory and embeddings

Long-term memories and training examples are stored with their vectors inline, as
**base64 of `float16`** (`encode_embedding_b64`), decoded to `float32` for maths.

Vectors are **256-dimensional**, truncated from the embedding model's native output using
Matryoshka Representation Learning. The quality loss is small; the disk and RAM saving is
not.

**A memory lives in its server's file**, `ltm/<guild_id>.json.gz`, because it is only ever
recalled there: a turn reads one server's memories and nothing else, and `LIMIT_LTM` applies
to each server on its own, so a busy server never trims a quiet one. A `.mimic` still
carries one list (`read_ltm_dir` / `write_imported_ltm`), and only the exporter's own
(`portable_ltm`), each `who` sealed with the instance key (`who_sealed`).

**Retrieval reads the vector cache, not the file.** `_cached_vectors` holds, per file, the
unit rows and the few fields a recall shows (`_Vectors`), built from one read and stored
under the stamp taken before it, so rows can never be paired with a list they were not
built from. A hit is one `stat`. LTM and training share it, bounded at
`_VEC_CACHE_MAX_ROWS`, locked because several worker threads use it at once; help mode keeps
its own matrix. A row of the wrong width is skipped, not raised on.

Every vector is one model's -- Google's `gemini-embedding-001` unless `/mod` -> System Models
moves it -- asked for on a Gemini key or, failing that, through OpenRouter's `google/` copy on
an OpenRouter key (`StorageManager._embedding_routes`, then `services/api/embeddings.py`).
A model Google does not serve has the OpenRouter route alone. Every stored vector names its
model (`emb_model`, `embedding_model_key`); one without it was made by the instance's baseline,
the model configured on its first boot of v0.7.12 (`EMBEDDING_BASELINE_FILE`). Recall ranks
only vectors from the model in use, so after a `/mod` change old memories are not recalled
until re-saved, rather than recalled as noise; only the documentation re-embeds. One archive can hold both routes only because they are the same
vectors, so OpenRouter is sent `dimensions` and `input_type`, and a stored document goes to
Vertex alone -- AI Studio drops the task type. A server's OpenRouter route carries its
`data_collection`. A longer vector is cut to 256 and a shorter one refused, before either is stored.

Similarity is computed by decoding the whole candidate set into one stacked `(N, dims)`
matrix and issuing **a single BLAS call**:

```python
matrix = np.frombuffer(raw_bytes, dtype=np.float16).reshape(len(b64_embs), -1).astype(np.float32)
```

**Never loop cosine per item.** Retrieval also runs a vectorised MMR pass for diversity,
operating on the already-decoded matrix rather than re-decoding base64 per candidate.

### Writing a memory

Each seat keeps one bookmark, `ltm_read_through_id`: the newest turn its last memory read,
with that turn's moment `ltm_read_through` standing in once the turn is deleted, both saved
in the session blueprint. It is a turn rather than a time because a message sent mid-reply
is logged after the reply but stamped before it. Everything else is derived from the log
against it (`generation/ltm_capture.py`): a memory is due once the character has replied
`ltm_creation_interval` times since (or once the backlog fills the `LTM_EXCERPT_TURNS` window,
which a big cast does first), and it reads the public turns since — never whispers,
since a memory is recalled in every channel — up to the newest `LTM_EXCERPT_TURNS`, on the
character's clock, with the session synopsis as background. The summariser writes up to
`LTM_MAX_PER_CAPTURE` memories, one a line, each embedded and stored as its own entry, all
or none. A verdict (memories, nothing worth keeping, or near-duplicates of ones it already
has) moves the bookmark on; a failure leaves it and waits another interval. The duplicate
test is one product against the cached unit rows of the server's file, plus those stored
earlier in the same batch. The capture passes its session's owner to `_add_ltms`, which
decides whose copy of a borrowed character keeps the memory, and the `recall` function asks
the same question through `FunctionContext.channel_id`. Recall prefixes each memory with the date it was
made, on the character's calendar.

**Two triggers, one writer.** `ltm_creation_mode` is `flag` (absent) or `interval`. In `flag`
the character may end a reply with `<memory_flag/>` (`take_memory_flag`, always stripped),
which sets `_ltm_flag` on its seat and makes `_ltm_due` true `LTM_FLAG_MIN_REPLIES` replies in;
`ltm_creation_interval` stays as the ceiling, so the mode only ever brings a memory earlier.
A tag rather than a function -- a marker has nothing to answer, and a call would re-bill the
whole conversation -- and it carries no text: the summariser is the only thing that decides
what is kept, and a hint written beside a transcript that may hold a whisper is a leak. Its
brief is a static block (`memory_capture`) in the system instruction, and only in a session
round. What the character cannot see for itself -- that a memory was written -- is a per-turn
`memory_written` note (`memory_written_ago`, read off the `ltm_created` stamp), told for two replies
after one so it does not flag the same moment again. `/memorise` and `/end` both go through `memorise_seats`; `/end` runs it before
the log is deleted.

An entry is `id`, `created_ts`, `sum` (plain text: the shard is sealed whole),
`s_emb_b64`, `context_id`, and sparsely `modified_ts`, `usr` and `src`
(`auto`/`memorise`/`manual`). `_save_ltm_shard` rewrites older shapes to this one, so a
shard written before value-level encryption was retired stops paying a decrypt per entry
the first time it is saved.

### The Critic

Two halves (`session.config.critic`). Ahead of a reply, in Lexical and Full, a local scan for
repeated phrases (`ToolsService.scan_critic`) and one hint about a habit
(`helpers.variety_hint`): no model call. Once a reply is logged, in Full, a model reads it in
the background (`generation/critic.py`) against the recent public conversation and the
synopsis, and its notes go into that character's next prompt beside the scan's. A note about
the scene holds for one reply and one about a habit for Persistence more, during which nothing
is reviewed. Notes name the turn they read and what it said, so a reply regenerated, edited or
deleted since takes its notes with it. The review sees the character's persona only when the
character is the session owner's own and the prompt is the bot's: its answers are shown in
`/audit`, and it runs on that owner's hosts.

---

## Prompt assembly

Context reaches models as XML-ish tags: `<persona_profile>`, `<archive_context>`,
`<whisper_context>`, `<training_data>`, `<neuro_endocrine_engine>`, and others. The full
list is `SYSTEM_XML_TAGS` in `constants.py`.

`_scrub_response_text` strips these from model output, along with reasoning blocks,
identity headers, timestamps and generation metadata, using regexes compiled once at import
from that same list.

**A new tag must be registered in `SYSTEM_XML_TAGS`, or it leaks into user-visible
messages.** This is the most common way to ship a visible bug here.

### Where a block goes

Two destinations, and the choice is not stylistic.

`_construct_system_instructions` returns two of them: the system instruction and the
**turn context**.

| Where | Blocks | Why there |
|---|---|---|
| system instruction | `server_context` (session toggle), `scene_prompt`, `persona_profile`, `character_instructions`, `lorebook` (keyless entries), `training_data` (fixed examples), `follow_up_rules` (a session's Follow-ups switch, a round only), `memory_search`, `web_search`, `neuro_endocrine_engine` (what the levels mean), `bond_engine` (what the two scores mean), `session_rules`, then `session_synopsis`, `content_policy` | changes only when someone edits it; the synopsis (once per compaction pass) comes after the rules so it re-bills only what follows; the policy is last |
| turn context | `current_time` (first), `game_context`, `follow_ups` (the reminder of one due), `neuro_state`, `birthday_context`, `bonds` (the last five speakers' scores), `training_data` (training examples matched to the turn), `lorebook` (keyed entries a recent turn mentions), `archive_context`, `negative_constraints` | changes per turn |

Providers cache on a shared prefix — system instruction, then transcript — so **the first
block that changes invalidates every token after it**, the whole transcript included. With
`<current_time>` (formatted to the minute) or a per-turn memory in the system instruction,
every call re-billed the transcript uncached. A new block goes in `turn_parts` unless it
changes only when someone edits it. The clock is on trial there: a probe run had models
asked the time at 11 AM answer "midnight" more often from the turn context than from the
system instruction (`prod_tests/prompt_cache_live.py`). The transcript holds still
too: `build_history_for_participant` moves the window's start in steps of half the STM
rather than a turn at a time, which would change the first message on every call.
`cached_tokens` on a turn's meta is what the provider says its cache served. An edit still lands on the next call: nothing holds a
built instruction, so a change just starts a new cached prefix.

**The final user turn** carries what is true for *this* round. The turn context goes
first, straight after the conversation; then the round's own material — `whisper_context`
recaps, `external_context`, `document_context`, help context, media, image notes. Every
caller places the turn context itself; one that drops it sends a character with no clock,
memories or examples, and nothing fails (`tests/test_prompt_blocks.py` checks each binds it).
`prod_tests/prompt_cache_live.py` measures the cache hit, and whether the moved blocks
still work, against real models.

Recency is real. `<content_policy>` is last deliberately, and `<rewrite_request>` — the
in-character `/speak` directive — goes in the **final user turn, after the whole
transcript**, because every other block tells the model to continue the conversation as
itself. Moved anywhere earlier it loses, and the character answers the transcript instead
of re-voicing the author's line. No error, correct-looking output, wrong message.

### What goes *in* a block

State facts; do not give stage directions. A block is read by a character who already has
a persona, training examples, an emotional state and the whole transcript — so a sentence
telling it *how to behave* is competing with all of that, from the highest-attention
position in the prompt, and it wins by flattening the character.

`<image_context>` is the worked example. "You have just generated the following image
based on the prompt 'X'" is a fact the model cannot derive. The sentence that used to
follow it — "Present it with a comment." — could not be what causes a turn (the round is
already generating one); what it supplied was a *register*, and *present* and *comment*
are gallery-attendant words. Every profile answered its own image in the same obliging
voice, which is the assistant voice the rest of the stack exists to suppress.

Three sentences survive the test:

- **A fact the model cannot derive** — that it made the image, that a whisper is private,
  that training examples are not conversation history.
- **A protocol constraint** — word caps, "dialogue only, no XML tags", the
  `<neuro_update>` format spec. These are parser contracts, not personality; deleting one
  breaks something quietly.
- **A directive fighting a structural attractor** — `<rewrite_request>`, and "reply
  directly to this whisper" when the whisper competes with a whole public transcript.

Everything else is flab, and three shapes of it recur. A **menu** ("gloat, sulk,
congratulate, blame the deck") is worse than a bare directive: it anchors on its examples
however it is hedged afterwards. **Shouted compliance** (`You MUST`, `CRITICAL:`, `STRICT
ADHERENCE REQUIRED:`) pulls a persona toward assistant-compliance, and when six blocks are
critical none are. And **"in character"** only parses if the model conceives of itself as
an actor who could also *not* be in character — it posits the out-of-character default and
then asks politely for the other one.

When a directive still feels necessary, look for the missing fact instead.

This applies to the character-facing blocks. Utility prompts — the classifier, the
summariser, the critic, the grounding researchers — are talking to a model acting as a
tool, where there is no character to distort and the shouting is holding a parsed output
format in place.

---

## The optional native core

`mimic_core` (Rust/C) is probed at import for two functions:

- `count_tokens` — `helpers.py`
- `scan_repetition` — `helpers.py`

It is optional. Every call site is guarded by `_HAS_NATIVE_CORE` and `hasattr`, with a
NumPy or pure-Python fallback beside it. **Keep both paths working and behaviourally
identical** — most installs will not have the extension built.

### `mimic_media`: animated GIFs, WebPs and oversized pictures

A second native library, separate from `mimic_core`: a C library in `native/mimic_media`
(Rust) loaded with stdlib `ctypes` by `cogs/utils/mimic_media.py`, not a Python
extension. It decodes a GIF or an animated WebP and tiles up to 4 of its frames — the ones
that differ — into one PNG sheet of at most 512x512, because no provider reads an
animation: each reads a GIF's first frame alone. The GIF decoder is handwritten; a WebP's
frames are decoded by its one crate, `image-webp` (pure Rust, no `unsafe`), and composited
in `webp.rs`, each from the keyframe before it.

- **Picker GIFs:** Discord's preview is fetched by the bot (`triggers.gif_files`): Tenor's
  small GIF (`AAAAM`), Klipy's own animated WebP (Discord flattens its copy; its still is
  the fallback), anything else Discord's copy. A WebP that does not move stays as it is.

- **One step:** `triggers.animated_parts`, called by the participant loop (after
  `_round_media`), the image round (always the first frame: a sheet invites a grid) and a
  regeneration. It shares `triggers._GIF_STILLS` with Phase 1's picker stills: keyed by
  `(unsigned address, mode)`, a future per conversion in flight, held to a count and to
  `GIF_COPIES_MAX_BYTES`.
- **Off is today:** not built, unloadable, or an `mimic_abi_version()` mismatch, and every
  GIF or WebP goes as sent, read as its first frame (Gemini included).
- **Budget:** `LIMIT_GIF_FRAME_PIXELS` work pixels (a WebP pixel counts 3, `webp::WORK`);
  over it, evenly timed frames, then the first frame, then the file as sent. One conversion at a time, in a thread (`CDLL`
  releases the GIL), skipped when `low_memory()`.
- **Oversized pictures:** `attachment_limits.fit_upload` turns a generated PNG over the
  server's upload limit into a JPEG (`png_to_jpeg`, quality 95, `png` and `jpeg-encoder` with
  AVX2) before the character sees it. See-through pixels, over 24 million pixels, another
  format or no library: refused as before. The colour profile is kept, other metadata
  (C2PA included) is not. Measured 0.63 s for 5504x3072 on the e2-micro, unthrottled.
- Built by `setup.py` when `cargo` is installed (the first build fetches its crates from
  crates.io, pinned by `Cargo.lock`); the unit it writes rebuilds on start.
  Design, measurements and open questions: `DOCS/GIF_project.md`.

---

## The performance contract

Before adding anything to a per-message or per-turn path, ask:

**Does it allocate per call what could be allocated once?**
Client objects, SSL contexts, compiled regexes and parsed config belong in a cache, not the
hot path.

**Does it block the event loop?**
Anything over ~10 ms of pure CPU stalls Discord heartbeats. `asyncio.to_thread` helps only
for genuinely blocking syscalls, not for GIL-bound work.

**Is the growth bounded?**
Any dict keyed by channel, user or profile must be an `LRUCache` or have an eviction path.

### Do not reintroduce these

- **Unbounded plain dicts** for `channel_models` / `channel_model_last_profile_key`.
- **Per-participant history objects.** Derive from `unified_log`.
- **Inline media download-and-upload.** Go through `_resolve_media_uri` — a TTL'd, bounded
  cache with single-flight, so concurrent rounds share one upload.
- **Downloading a user's file before testing its size.** Test `over_attachment_limit` on the
  size Discord states, and read anything stating none through `_stream_to_tempfile` or
  `get_capped`, which stop at their limit: a buffered GET measured afterwards bounds nothing.
- **`gc.collect()` per participant per round.** That was ~11 ms of GIL-held CPU per
  participant. Refcounting frees image buffers when the last reference drops.
- **A module-level zstd compressor or decompressor.** See above — it is a data race, not a
  style preference.
- **Free/premium user tiering.** Removed 2026-08-19. Limits now use the former premium
  values as the baseline: 100 profiles, 100 borrowed, 5,000 LTM entries, 100 training
  examples.

---

## Conventions

- **`orjson` throughout**, not stdlib `json`. It returns `bytes` — open files in binary
  mode.
- **`utils/helpers.Timeout` uses `signal.alarm`** — main thread only, whole-second
  granularity. Never call it inside `asyncio.to_thread`.
- **Australian/British spelling** in user-facing strings and comments ("synchronised",
  "behaviour"). Match the surrounding file.
- **Avatars are read through `ProfileManager._get_user_appearance`**, never straight from a
  profile's config. A Discord attachment link expires a day after issue; that lookup hands
  Discord the link with no signature, which Discord re-signs itself. The config keeps the
  link as typed, and code that downloads the image calls `signed_attachment_url` first
  (`utils/discord_cdn.py`).
- **Long explanatory comments are the house style.** Where a decision looks strange, the
  reasoning is written down next to it. Preserve those comments when refactoring; they are
  the record of what was already tried.

---

## Provenance

The codebase was generated by AI under human direction; [README.md](README.md#built-by-ai)
says how, and what that history left in the structure. The notes above describe what is
there now, not what a clean-sheet design would have produced.
