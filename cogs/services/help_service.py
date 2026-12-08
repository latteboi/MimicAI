import hashlib
import os
import asyncio
from typing import Any, Dict, List, Optional

from ..utils.constants import defaultConfig, DOCS_DIR, DEFAULT_HELP_MODE_INJECTION
from ..utils.content import DEFAULT_HELP_DOCS
from ..utils.menu_map import build_menu_map
from ..utils.helpers import is_guide, system_model, system_settings
from ..managers.memory_manager import encode_embedding_b64, decode_embedding_b64
from .api_service import get_embedding_vector

# Written beside the shards. Maps each default shard to the SHA-256 of the text this
# build ships for it, which is what lets an upgrade tell "the operator rewrote this"
# apart from "this is last release's wording".
_MANIFEST_FILENAME = ".defaults_manifest.json"

# Bumping the embedding model or its dimensionality invalidates every cached vector.
# Stored in the cache so a corpus edit and a format change both force a rebuild.
_CACHE_FORMAT = "v2-256d"

#: Retrieval's shape, which the bot owner sets in `/mod` -> Docs -> Retrieval: stored sparse
#: under HELP_SETTINGS_KEY in the System Models file, so a value left alone follows the build.
#: `threshold` is high on purpose: below it, an ordinary roleplay line starts dragging
#: documentation into a turn that never asked for it. MimicGuide is only ever asked
#: questions, so it has its own (`guide_threshold`).
HELP_SETTINGS_KEY = "help_mode"
HELP_DEFAULTS = {"threshold": 0.60, "guide_threshold": 0.60, "top_docs": 5}
#: (low, high) each setting may take.
HELP_LIMITS = {"threshold": (0.0, 1.0), "guide_threshold": (0.0, 1.0), "top_docs": (1, 10)}


def help_settings(cog) -> Dict[str, Any]:
    """Retrieval's settings as they run: the bot owner's, else the shipped."""
    return {**HELP_DEFAULTS, **system_settings(cog, HELP_SETTINGS_KEY)}


def _unit_rows(embs: List[List[float]]):
    """The corpus as one pre-normalised (N, dims) float32 matrix, or None if it will not stack.

    Rows are stored unit length so a query is a bare dot product, built once per corpus
    rather than per query. A cache written at another dimensionality lands on None: better
    to disable help RAG with a warning than to raise inside a turn at query time.
    """
    import numpy as np

    try:
        matrix = np.array(embs, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(embs):
            raise ValueError(f"ragged document embeddings: {matrix.shape}")
    except Exception as e:
        print(f"Failed to build documentation matrix ({e}); help RAG disabled until reload.")
        return None
    norms = np.linalg.norm(matrix, axis=1)
    # A zero row stays zero and so scores 0.0.
    matrix /= np.where(norms == 0.0, 1.0, norms)[:, None]
    return matrix


def _digest(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


class HelpService:
    """Owns the Help Mode documentation corpus: writing the default shards to disk,
    embedding them, and answering a query with the closest ones.

    Holds a back-reference to the parent cog for shared instance caches and cross-manager lookups,
    per the transitional Dependency Injection pattern in CLAUDE.md.
    """

    def __init__(self, cog):
        self.cog = cog
        # One rebuild at a time. Two `/mod` saves in a row each start one, and the earlier,
        # finishing last, would install the corpus as it stood before the second.
        self._embed_lock = asyncio.Lock()

    def _ensure_docs_directory(self) -> bool:
        """Writes the bundled documentation shards to disk, and returns whether the
        on-disk corpus changed.

        The old version wrote a shard only when the file was absent, which meant a
        release could revise the documentation and no existing instance would ever see
        it -- the shards on disk stayed at whatever the first boot wrote, forever.
        Blindly overwriting instead is no better: operators edit these through
        `/mod` -> Docs and would lose that work on every upgrade.

        So each shard we write is recorded in a manifest by content hash. On boot a
        shard is rewritten only when the file still matches the hash we last wrote for
        it -- proof that nobody has touched it since. A shard the operator has edited
        no longer matches, and is left exactly as it is.
        """
        manifest_path = os.path.join(DOCS_DIR, _MANIFEST_FILENAME)

        manifest = {}
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "rb") as f:
                    import orjson
                    manifest = orjson.loads(f.read()) or {}
            except Exception as e:
                # A corrupt manifest must not cost the operator their edits, so treat
                # it as "everything is customised" and only fill in missing files.
                print(f"Documentation manifest unreadable ({e}); leaving existing shards untouched.")
                manifest = {}

        changed = False
        for rel_path, content in DEFAULT_HELP_DOCS.items():
            filepath = os.path.join(DOCS_DIR, rel_path)
            shipped = content.strip()
            shipped_digest = _digest(shipped)

            recorded = manifest.get(rel_path)

            if not os.path.exists(filepath):
                # Absent and previously written means the operator deleted it through
                # /mod -> Docs. Recreating it on the next boot would make that button
                # do nothing that survives a restart, so a known shard stays deleted;
                # only a genuinely new one is written.
                if recorded is not None:
                    continue
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(shipped)
                manifest[rel_path] = shipped_digest
                changed = True
                continue

            if recorded == shipped_digest:
                continue  # Already current.

            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    on_disk = f.read().strip()
            except Exception as e:
                print(f"Failed to read documentation shard {rel_path}: {e}")
                continue

            if recorded is not None and _digest(on_disk) != recorded:
                # Operator-edited since we wrote it. Their copy wins, and we stop
                # tracking it so we never reconsider overwriting it.
                continue

            if on_disk == shipped:
                manifest[rel_path] = shipped_digest
                continue

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(shipped)
            manifest[rel_path] = shipped_digest
            changed = True

        # A shard this build no longer ships is retired, or the page it replaced would keep
        # answering Help Mode forever. One the operator has edited is theirs: only forgotten.
        for rel_path in [p for p in manifest if p not in DEFAULT_HELP_DOCS]:
            filepath = os.path.join(DOCS_DIR, rel_path)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    untouched = _digest(f.read()) == manifest[rel_path]
                if untouched:
                    os.remove(filepath)
                    changed = True
            except FileNotFoundError:
                pass
            except OSError as e:
                print(f"Failed to retire documentation shard {rel_path}: {e}")
                continue
            del manifest[rel_path]

        try:
            import orjson
            os.makedirs(DOCS_DIR, exist_ok=True)
            with open(manifest_path, "wb") as f:
                f.write(orjson.dumps(manifest))
        except Exception as e:
            print(f"Failed to write the documentation manifest: {e}")

        return changed

    def _install(self, texts: List[str], embs: List[List[float]]):
        """Swaps in a whole corpus, texts and matrix together, between two awaits.

        Both used to be rebuilt in place: the list emptied at the start of a re-embed and
        refilled a shard at a time under the old matrix. A Help Mode turn in that window
        scored one corpus's rows against another's texts (an IndexError, or the wrong
        shard), and one arriving during a boot-time embed built a matrix that dropped the
        vectors the final build still needed -- Help Mode off until the next restart.
        """
        matrix = _unit_rows(embs) if embs else None
        self.cog.doc_vectors = [{"text": t} for t in texts] if matrix is not None else []
        self.cog.doc_matrix = matrix

    async def _load_and_embed_docs(self):
        """Reads all .txt shards, tags them semantically, and builds the vector database."""
        async with self._embed_lock:
            await self._embed_docs()

    async def _embed_docs(self):
        cache_path = os.path.join(DOCS_DIR, "embedded_docs_cache.json.gz")

        def _sync_walk_docs():
            chunks = []
            # Sorted so the corpus fingerprint depends on the documents rather than on
            # the order the filesystem happens to hand them back.
            for root, dirs, files in sorted(os.walk(DOCS_DIR)):
                dirs.sort()
                for file in sorted(files):
                    if file.endswith(".txt"):
                        filepath = os.path.join(root, file)
                        category = os.path.basename(root).replace("_", " ").title()
                        doc_name = file.replace(".txt", "").replace("_", " ").title()

                        try:
                            with open(filepath, "r", encoding="utf-8") as f:
                                content = f.read().strip()
                                if content:
                                    # Prepend semantic tags based on file architecture
                                    tagged_content = f"[Category: {category} - {doc_name}]\n{content}"
                                    chunks.append(tagged_content)
                        except Exception as e:
                            print(f"Failed to read documentation file {filepath}: {e}")
            return chunks

        def _sync_ensure_and_load_cache():
            self._ensure_docs_directory()

            chunks = _sync_walk_docs()

            # Fingerprint of the corpus as it now stands on disk. The cache was
            # previously reused whenever the file existed, so an edited shard -- or a
            # shard a new build revised -- kept answering from the vectors of the text
            # it replaced, with nothing to indicate the documentation had moved on. The
            # embedding model is in it for the same reason: vectors from a model `/mod`
            # has since replaced would be scored against queries from the new one.
            fingerprint = _digest(_CACHE_FORMAT + "\n" + system_model(self.cog, "embedding_model")
                                  + "\n" + "\n\x00\n".join(chunks))

            if os.path.exists(cache_path):
                try:
                    cached = self.cog.storage_manager._load_json_gzip(cache_path, encrypted=False)
                    if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
                        items = cached.get("docs") or []
                        for item in items:
                            item["emb"] = decode_embedding_b64(item["emb_b64"])
                        return items, chunks, fingerprint
                    # A bare list is a cache from before fingerprinting. It cannot be
                    # verified against the current corpus, so it is rebuilt once.
                    if isinstance(cached, dict):
                        print("Documentation has changed since the vector cache was written; re-embedding.")
                    else:
                        print("Documentation vector cache predates fingerprinting; re-embedding once.")
                except Exception as e:
                    print(f"Failed to load documentation vectors from cache: {e}")

            return None, chunks, fingerprint

        cached_data, chunks, fingerprint = await asyncio.to_thread(_sync_ensure_and_load_cache)
        if cached_data is not None:
            self._install([item["text"] for item in cached_data], [item["emb"] for item in cached_data])
            print(f"Loaded {len(self.cog.doc_vectors)} embedded documentation shards from local cache.")
            return

        routes = self.cog.storage_manager._embedding_routes(None, int(defaultConfig.DISCORD_OWNER_ID))
        if not routes:
            self._install([], [])
            print("Warning: The bot owner has no Google or OpenRouter API key. Skipping documentation vector generation.")
            return

        # Built aside, and installed whole below: until then turns read the corpus before.
        texts, embs, cache_to_save = [], [], []
        for chunk in chunks:
            try:
                emb = await get_embedding_vector(routes, chunk, task_type="RETRIEVAL_DOCUMENT", output_dimensionality=256, timeout=5.0)
                if emb is None:
                    continue
                b64_emb = encode_embedding_b64(emb)
                texts.append(chunk)
                embs.append(emb)
                cache_to_save.append({"text": chunk, "emb_b64": b64_emb})
            except Exception as e:
                print(f"Failed to embed documentation chunk: {e}")

        # Only fingerprint a complete corpus. If any shard failed to embed, the cache
        # would otherwise be stamped as current and the missing documents would never
        # be retried.
        if cache_to_save and len(cache_to_save) == len(chunks):
            try:
                payload = {"fingerprint": fingerprint, "docs": cache_to_save}
                await asyncio.to_thread(self.cog.storage_manager._atomic_json_save_gzip, payload, cache_path, encrypted=False)
            except Exception as e:
                print(f"Failed to save documentation embedding cache: {e}")
        elif cache_to_save:
            print(f"Embedded {len(cache_to_save)}/{len(chunks)} documentation shards; cache not written so the rest are retried next boot.")

        self._install(texts, embs)
        print(f"Loaded and embedded {len(self.cog.doc_vectors)} documentation shards.")

    def context_for_turn(self, query: str, guild_id: int, owner_id, profile_name: str,
                         p_settings: Dict[str, Any]):
        """A session seat's help block, as an awaitable, or None where the seat reads none:
        Help Mode on, or MimicGuide, which always does."""
        guide = is_guide(owner_id, profile_name)
        if guide or p_settings.get("help_mode_enabled", False):
            return self._get_relevant_help_context(query, guild_id, guide=guide)
        return None

    async def _get_relevant_help_context(self, query: str, guild_id: Optional[int], guide: bool = False,
                                         owner_id: Optional[int] = None) -> Optional[str]:
        """The Help Mode block for `query`, or None where nothing is close enough.

        `guide` is MimicGuide answering, which is only ever asked questions: it reads at
        its own threshold, and always gets the block, the dashboard map at least. The
        query is billed to `guild_id`'s key, else `owner_id`'s own (Ask MimicGuide).
        """
        if not getattr(self.cog, "doc_vectors", None):
            return self._render_injection("No relevant documentation found.") if guide else None

        emb = await self.cog.memory_manager._get_embedding(query, guild_id, "RETRIEVAL_QUERY", owner_id=owner_id)
        # Read after the await, and together: a rebuild may have swapped the corpus meanwhile.
        texts, doc_matrix = self.cog.doc_vectors, getattr(self.cog, "doc_matrix", None)
        if not emb or not texts or doc_matrix is None:
            return self._render_injection("No relevant documentation found.") if guide else None

        import numpy as np

        settings = help_settings(self.cog)
        threshold = settings["guide_threshold" if guide else "threshold"]

        prompt_vec = np.array(emb, dtype=np.float32)
        prompt_norm = np.linalg.norm(prompt_vec)
        prompt_unit = prompt_vec / (prompt_norm if prompt_norm != 0 else 1e-10)

        # Rows are already unit length, so cosine is a bare dot product.
        similarities = doc_matrix @ prompt_unit

        # Only the top few are ever used, so partition for them rather than sorting the
        # whole corpus -- this runs on the turn path for every Help Mode profile.
        wanted = min(int(settings["top_docs"]), similarities.shape[0])
        top_idx = np.argpartition(similarities, -wanted)[-wanted:]
        top_idx = top_idx[np.argsort(similarities[top_idx])[::-1]]

        top_chunks = [texts[i]["text"] for i in top_idx if similarities[i] >= threshold]

        if top_chunks:
            docs = "\n---\n".join(top_chunks)
        elif guide:
            docs = "No relevant documentation found."
        else:
            return None  # Let standard roleplay characters continue standard chat

        return self._render_injection(docs)

    def _render_injection(self, docs: str) -> str:
        """Fills the Help Mode template, which the operator may have overridden via /mod.

        Plain replacement rather than .format(), because documentation and personas
        routinely contain braces and a KeyError here would cost the turn. An override
        that omits a placeholder simply keeps whatever text it has in that position --
        an operator who deleted {menu_map} wanted it gone.
        """
        template = self.cog.global_prompts.get("HELP_MODE_INJECTION", DEFAULT_HELP_MODE_INJECTION)
        rendered = template.replace("{docs}", docs)
        if "{menu_map}" in rendered:
            rendered = rendered.replace("{menu_map}", build_menu_map())
        return rendered
