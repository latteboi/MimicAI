import os
import gzip
import zlib
import threading
import zstandard as zstd
import pathlib
import time
import datetime
import shutil
import asyncio
from collections import OrderedDict
from discord.ext import tasks
from typing import Any, Dict, List, Optional, Set
from cryptography.exceptions import InvalidTag
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
import base64
import orjson as json

from ..utils.constants import SERVERS_DIR, CLEANUP_STATE_FILE, SUBSCRIPTION_SLOT, defaultConfig
from ..utils.data_policy import is_paid_gemini_slot, openrouter_data_collection, training_opt_in
from ..services.api.embeddings import EmbeddingRoute, embedding_model_ids
from ..utils.helpers import system_model

# The member cache may legitimately shrink between runs -- people do leave servers --
# so the guard has to allow a real decline while refusing a collapse. A run that sees
# less than this fraction of the highest count ever recorded is treated as a cache
# problem, not as an exodus.
_CLEANUP_MEMBER_FLOOR_RATIO = 0.5

# zstandard's ZstdCompressor / ZstdDecompressor are NOT thread-safe: each owns a
# native ZSTD_CCtx / ZSTD_DCtx, and the C backend releases the GIL while working on
# it. Two threads sharing one instance therefore run libzstd on the same context
# concurrently and corrupt it.
#
# These used to be module-level singletons, and every IOManager read/write reaches
# them through asyncio.to_thread — so any two concurrent shard operations raced.
# In production that showed up two ways: bursts of "IOManager Read Error ...
# ZstdError" on valid files, and a hard SIGSEGV inside
# backend_c.cpython-311-x86_64-linux-gnu.so when the trampled context dereferenced
# an unmapped pointer.
#
# Thread-local rather than per-call: one context per worker thread, built once and
# reused, so the hot path keeps its allocation-free property on the e2-micro while
# no context is ever touched by two threads.
# --- Blob encryption -------------------------------------------------------------
#
# Files on disk are AES-256-GCM. Fernet is a *token* format: it base64s its output so
# the result can be a URL-safe string, and for a binary file that is 33% wasted bytes
# plus -- measured on a 9 KB payload -- more time than the AES and the HMAC together
# (17 us of 38, because urlsafe_b64encode is an encode pass and then a translate()
# pass). It also runs AES-CBC, which is serial by construction, followed by a separate
# HMAC pass; GCM authenticates in the same pass and parallelises. End to end, including
# the disk:
#
#     17 KB profile    read 1.8x   write 1.3x   file 25% smaller
#     250-turn log     read 2.1x   write 1.5x   file 25% smaller
#
# Both formats are read; only the new one is written, so a file converts the next time
# it is saved and there is no migration pass and no flag day. Telling them apart is
# exact, not heuristic: a Fernet token is base64 of a leading 0x80 version byte, so it
# always begins 'gAAAAA', and BLOB_MAGIC is not something base64 can emit.
BLOB_MAGIC = b"MAI1"

# GCM's one hard rule: a nonce must never repeat under a given key. 12 random bytes is
# what the mode wants, and os.urandom is the whole story at this scale -- the birthday
# bound on a 96-bit random nonce is ~2**32 writes per key, which a bot writing once a
# second reaches in 136 years. Nothing here may switch to a counter without also
# solving where the counter is persisted across restarts.
_NONCE_BYTES = 12


class MasterCipher:
    """The bot's key material, in both of the forms it gets used in.

    `cog.fernet` holds one of these rather than a bare Fernet. Every caller that
    reaches for `.encrypt` / `.decrypt` directly is a *text* site -- an API key or a
    bot token stored as a string inside JSON, an export payload that travels between
    installs -- where base64 is exactly what is wanted, so those keep Fernet
    behaviour byte for byte. `aead` is the binary-file path and nothing else uses it.

    Both come from the one ENCRYPTION_KEY, so no deployment changes: HKDF gives the
    AEAD its own independent key from the same 32 bytes rather than borrowing one of
    Fernet's two halves for a second purpose.

    `signing` is those 32 bytes, which `signatures` derives a key per server from. A new
    ENCRYPTION_KEY leaves every message already posted unreadable to the operator.
    """

    __slots__ = ("fernet", "aead", "signing")

    def __init__(self, key):
        if isinstance(key, str):
            key = key.encode()
        self.fernet = Fernet(key)
        self.signing = base64.urlsafe_b64decode(key)
        self.aead = AESGCM(HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"mimicai:blob:aes256gcm:v1",
        ).derive(self.signing))

    def encrypt(self, data: bytes) -> bytes:
        return self.fernet.encrypt(data)

    def decrypt(self, token: bytes) -> bytes:
        return self.fernet.decrypt(token)


def seal_blob(payload: bytes, cipher) -> bytes:
    """Encrypt one already-compressed blob for disk.

    A bare Fernet (tests, and any construction site not yet passing a MasterCipher)
    is still correct here -- it just writes the old format, which every reader
    handles. That fallback is deliberate: an unbound key can cost speed, never data.
    """
    aead = getattr(cipher, "aead", None)
    if aead is None:
        return cipher.encrypt(payload)
    nonce = os.urandom(_NONCE_BYTES)
    return BLOB_MAGIC + nonce + aead.encrypt(nonce, payload, None)


def unseal_blob(blob: bytes, cipher) -> bytes:
    """Decrypt one blob, in whichever of the two formats it was written.

    Raises InvalidToken for a failed GCM tag as well as a failed Fernet HMAC. The
    translation is what lets every existing `except InvalidToken` handler keep
    working -- a corrupt file has to read as None the same way it always did, and
    InvalidTag reaching those call sites would surface as an unhandled exception.
    """
    if blob.startswith(BLOB_MAGIC):
        aead = getattr(cipher, "aead", None)
        if aead is None:
            raise InvalidToken("AES-GCM blob, but the cipher has no AEAD key bound")
        body = memoryview(blob)[len(BLOB_MAGIC):]
        try:
            return aead.decrypt(bytes(body[:_NONCE_BYTES]), bytes(body[_NONCE_BYTES:]), None)
        except InvalidTag as e:
            raise InvalidToken("AES-GCM authentication failed") from e
    return cipher.decrypt(blob)


_ZSTD_LOCAL = threading.local()


def _get_compressor() -> "zstd.ZstdCompressor":
    compressor = getattr(_ZSTD_LOCAL, "compressor", None)
    if compressor is None:
        compressor = _ZSTD_LOCAL.compressor = zstd.ZstdCompressor(level=1)
    return compressor


def _get_decompressor() -> "zstd.ZstdDecompressor":
    decompressor = getattr(_ZSTD_LOCAL, "decompressor", None)
    if decompressor is None:
        decompressor = _ZSTD_LOCAL.decompressor = zstd.ZstdDecompressor()
    return decompressor


# --- Decrypted shard cache -----------------------------------------------------
#
# Reading a profile shard is 43 us for a 17 KB profile (79 us before the move off
# Fernet), and only 10 us of that is parsing. _get_profile_config has no cache of its
# own and a single turn reaches it several times, so the same file was decrypted from
# scratch over and over. Cheaper crypto shortens that read; it does not remove it.
#
# What is cached is the *plaintext bytes*, never the parsed object. Every caller
# still parses its own dict, which is the property that makes this safe to add:
# profile configs are handed out by reference and mutated in place (the
# update_profile_* methods edit the dict they are given, then save it), so caching the object would
# alias the cache into whatever the caller did to it next.
#
# The stat stamp is the entire invalidation story, and it is exact rather than
# probabilistic: write_json_gzip builds a temp file and os.replace()s it into
# position, so a changed file has a new inode, not merely a new mtime.
#
# Budgeted in bytes rather than entries because callers opt in per path -- this is
# for the small shards a turn re-reads, not for session logs.
#
# What must NOT opt in: one-shot passes over every profile on disk. The daily orphan
# sweep, the boot share scan and the content-rating reset each touch every shard once
# and never look again, so caching them would evict the working set the turn path
# depends on in order to hold data nobody will read again. Opting in is for a path
# that re-reads the same file; everything else is scan pollution.
#
# Size is handled separately, by the per-entry ceiling below, so no caller has to
# guess how big its shard will turn out to be.
_SHARD_CACHE_MAX_BYTES = 8 * 1024 * 1024

# No single file may take more than an eighth of the budget. Without this, one large
# shard is allowed to be the entire cache and evicts everything the turn path wants:
# a server's LTM file at LIMIT_LTM carries 2000 embeddings, a quarter of the budget on
# its own. With it, the common small shard is cached and the outlier
# is simply read from disk every time, which is what it would have done anyway. This
# is why opting a path in is a question about *frequency* only -- size answers itself.
_SHARD_CACHE_MAX_ENTRY_BYTES = _SHARD_CACHE_MAX_BYTES // 8
_shard_cache: "OrderedDict[str, tuple]" = OrderedDict()
_shard_cache_bytes = 0
_shard_cache_lock = threading.Lock()


def _shard_stamp(file_path: str):
    """(mtime_ns, size, inode), or None if the file is not there."""
    try:
        st = os.stat(file_path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _shard_cache_store(file_path: str, stamp, plaintext: bytes):
    global _shard_cache_bytes
    size = len(plaintext)
    if size > _SHARD_CACHE_MAX_ENTRY_BYTES:
        return
    with _shard_cache_lock:
        previous = _shard_cache.pop(file_path, None)
        if previous is not None:
            _shard_cache_bytes -= len(previous[1])
        _shard_cache[file_path] = (stamp, plaintext)
        _shard_cache_bytes += size
        while _shard_cache_bytes > _SHARD_CACHE_MAX_BYTES and _shard_cache:
            _, evicted = _shard_cache.popitem(last=False)
            _shard_cache_bytes -= len(evicted[1])


def _delete_file_shard(file_path: str):
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except OSError as e:
        print(f"Error deleting file shard {file_path}: {e}")


def _atomic_write(file_path: str, data: bytes) -> None:
    """Writes `data` to `file_path` whole or not at all: a temp file, then os.replace.

    The temp file is named for the writing thread. A fixed `path.tmp` was shared by two
    threads saving one path at once -- two to_thread saves of the same shard -- so one
    truncated the other's half-written file, and the loser's os.replace found nothing to
    move. A thread cannot overlap itself, so its own name is enough.
    """
    temp = f"{file_path}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(temp, 'wb') as f:
            f.write(data)
        os.replace(temp, file_path)
    except Exception as e:
        print(f"IOManager Write Error ({file_path}): {e}")
        try:
            os.remove(temp)
        except OSError:
            pass
        raise


# What a file whose *bytes* are bad raises on the way in: a failed tag, a frame neither
# zstd nor gzip will take (a truncated gzip is EOFError, a bad deflate stream
# zlib.error), or plaintext that is not JSON.
UNDECODABLE = (InvalidToken, zstd.ZstdError, gzip.BadGzipFile, EOFError, zlib.error,
               json.JSONDecodeError)


def quarantine(file_path: str, error: Exception) -> None:
    """Moves a file that will not decode to `<path>.corrupt`.

    Every caller reads None as "nothing there yet", and the next save then writes over
    the only copy: an LTM shard became the one memory being added, and keys.json.gz was
    deleted outright. Aside, it stays recoverable with decrypt_dump.py. One per path --
    a second failure replaces the first. A failed *open* never comes here: EMFILE or EIO
    says nothing about the bytes.
    """
    try:
        os.replace(file_path, file_path + ".corrupt")
        print(f"IOManager: {file_path} will not decode ({error!r}); moved aside to .corrupt")
    except OSError as e:
        print(f"IOManager: {file_path} will not decode ({error!r}) and could not be moved aside: {e}")


def _read_bytes(file_path: str) -> Optional[bytes]:
    """A file's bytes; None when it is absent or the read itself failed."""
    try:
        with open(file_path, 'rb') as f:
            return f.read()
    except FileNotFoundError:
        return None
    except OSError as e:
        print(f"IOManager Read Error ({file_path}): {e}")
        return None


def _decode(file_bytes: bytes, fernet, encrypted: bool) -> bytes:
    """A `.json.gz` file's JSON bytes: unsealed, then zstd, or gzip for a legacy file."""
    if encrypted and fernet:
        file_bytes = unseal_blob(file_bytes, fernet)
    try:
        return _get_decompressor().decompress(file_bytes)
    except zstd.ZstdError:
        return gzip.decompress(file_bytes)


class IOManager:
    """Centralised I/O Helper Block for MimicAI Data Ops."""

    @staticmethod
    def read_json(file_path: str) -> Optional[Any]:
        file_bytes = _read_bytes(file_path)
        if file_bytes is None:
            return None
        try:
            return json.loads(file_bytes)
        except json.JSONDecodeError as e:
            quarantine(file_path, e)
            return None

    @staticmethod
    def write_json(data: Any, file_path: str):
        _atomic_write(file_path, json.dumps(data))

    @staticmethod
    def read_json_gzip(file_path: str, fernet: Optional[Fernet] = None, encrypted: bool = True) -> Optional[Any]:
        file_bytes = _read_bytes(file_path)
        if file_bytes is None:
            return None
        try:
            return json.loads(_decode(file_bytes, fernet, encrypted))
        except UNDECODABLE as e:
            quarantine(file_path, e)
            return None

    @staticmethod
    def read_json_gzip_cached(file_path: str, fernet: Optional[Fernet] = None, encrypted: bool = True) -> Optional[Any]:
        """read_json_gzip with the decrypted plaintext cached per path.

        Opt-in: see the shard cache notes above for what belongs here and what does
        not. Returns a freshly parsed object every call, never a shared one.
        """
        stamp = _shard_stamp(file_path)
        if stamp is None:
            return None

        with _shard_cache_lock:
            entry = _shard_cache.get(file_path)
            if entry is not None and entry[0] == stamp:
                _shard_cache.move_to_end(file_path)
                plaintext = entry[1]
            else:
                plaintext = None

        if plaintext is None:
            file_bytes = _read_bytes(file_path)
            if file_bytes is None:
                return None
            try:
                plaintext = _decode(file_bytes, fernet, encrypted)
            except UNDECODABLE as e:
                quarantine(file_path, e)
                return None

            # Stamped from before the read on purpose. A write landing mid-read leaves
            # this entry carrying new bytes under the old stamp, so the next call stats
            # a different inode and misses -- the failure mode is one wasted read, and
            # never a stale hit.
            _shard_cache_store(file_path, stamp, plaintext)

        try:
            return json.loads(plaintext)
        except json.JSONDecodeError as e:
            quarantine(file_path, e)
            return None

    @staticmethod
    def write_json_gzip(data: Any, file_path: str, fernet: Optional[Fernet] = None, encrypted: bool = True):
        payload = _get_compressor().compress(json.dumps(data))
        if encrypted and fernet:
            payload = seal_blob(payload, fernet)
        _atomic_write(file_path, payload)

    @staticmethod
    def read_blob(file_path: str, fernet) -> Optional[bytes]:
        """A sealed binary file's plaintext, or None when it is absent or will not open.

        For what does not compress -- audio -- so there is no zstd pass either way.
        """
        file_bytes = _read_bytes(file_path)
        if file_bytes is None:
            return None
        try:
            return unseal_blob(file_bytes, fernet)
        except InvalidToken as e:
            quarantine(file_path, e)
            return None

    @staticmethod
    def write_blob(payload: bytes, file_path: str, fernet):
        """Seals `payload` to disk as it is, atomically."""
        _atomic_write(file_path, seal_blob(payload, fernet))

class StorageManager:
    """Owns key-derived encryption, atomic .json/.json.gz persistence primitives, generic entity
    shard IO, API key persistence, and legacy filesystem migration utilities.

    Holds a back-reference to the parent cog for shared instance caches and cross-manager lookups,
    per the transitional Dependency Injection pattern in CLAUDE.md.
    """

    def __init__(self, cog=None, fernet: Optional[Fernet] = None):
        self.cog = cog
        self.fernet = fernet if fernet is not None else (cog.fernet if cog is not None else None)

    def _encrypt_data(self, plaintext: str) -> str:
        # Value-level encryption is deprecated to prevent CPU overhead.
        # Files are already encrypted natively at the shard-level.
        return plaintext

    def _decrypt_data(self, encrypted_text: str) -> str:
        if not self.fernet or not encrypted_text:
            return encrypted_text
        # Fast prefix guard: Fernet tokens always begin with 'gAAAAA' in Base64
        if not isinstance(encrypted_text, str) or not encrypted_text.startswith("gAAAAA"):
            return encrypted_text
        try:
            return self.fernet.decrypt(encrypted_text.encode()).decode()
        except Exception:
            return encrypted_text

    def _atomic_json_save_gzip(self, data: Any, file_path: str, encrypted: bool = True):
        IOManager.write_json_gzip(data, file_path, self.fernet, encrypted)

    def _load_json_gzip(self, file_path: str, encrypted: bool = True) -> Optional[Any]:
        return IOManager.read_json_gzip(file_path, self.fernet, encrypted)

    def _profile_dir(self, entity_id: str, profile_name: Optional[str], strict: bool = False) -> Optional[str]:
        """`profiles/<pid>` for this owner's name, or None when it resolves to no PID.
        `strict` as in `_get_shard_path`, which says why a write must ask for it."""
        pm = self.cog.profile_manager
        pid = (pm._get_pid_from_name(int(entity_id), profile_name) if strict
               else pm._get_pid_from_name_any(int(entity_id), profile_name))
        return os.path.join(self.cog.USERS_DIR, str(entity_id), "profiles", pid) if pid else None

    def _get_shard_path(self, shard_type: str, entity_id: str, sub_key: Optional[str] = None,
                        strict: bool = False) -> Optional[str]:
        """Where a per-profile side shard lives, resolved through the owner's index.

        `strict` picks which resolver answers the name. The soft one substitutes the
        name itself on a miss, which is survivable for a read -- the file will not be
        there and the caller gets None -- but not for a write: write_json_gzip creates
        the directory, so a stale name mints `profiles/<Name>/ltm.json.gz`, a folder
        with no profile.json.gz in it. Nothing can ever find that again. Rebuilds skip
        directories without a shard, the consistency check does not count them, and the
        orphan sweeps require one, so it sits there holding a user's memories forever.

        Returns None under `strict` when the name resolves to no PID, and the write
        callers below turn that into a no-op rather than a phantom directory.

        Long-term memories are not here: they are a folder of one file per server
        (`MemoryManager._ltm_path`), resolved through `_profile_dir` the same way.
        """
        if shard_type in ["training", "bonds"]:
            p_dir = self._profile_dir(entity_id, sub_key, strict)
            return os.path.join(p_dir, f"{shard_type}.json.gz") if p_dir else None
        elif shard_type == "profile_shares":
            return os.path.join(self.cog.USERS_DIR, str(entity_id), "shares.json.gz")
        raise ValueError(f"Unknown shard type: {shard_type}")

    def _load_shard(self, shard_type: str, entity_id: str, sub_key: Optional[str] = None) -> Optional[Any]:
        # Cached: a shard is re-read by the screens that list it and by every
        # read-modify-write, which is the whole test for opting in; the per-entry
        # ceiling decides what actually gets kept. Retrieval reads past this, through
        # MemoryManager's vector cache, which holds the entries it needs beside the rows.
        path = self._get_shard_path(shard_type, entity_id, sub_key)
        return IOManager.read_json_gzip_cached(path, self.fernet) if path else None

    def _save_shard(self, shard_type: str, entity_id: str, data: Any, sub_key: Optional[str] = None):
        path = self._get_shard_path(shard_type, entity_id, sub_key, strict=True)
        if not path:
            print(f"Shard save skipped: '{sub_key}' resolves to no profile for {entity_id} ({shard_type}).")
            return
        IOManager.write_json_gzip(data, path, self.fernet)

    def _delete_shard(self, shard_type: str, entity_id: str, sub_key: Optional[str] = None):
        path = self._get_shard_path(shard_type, entity_id, sub_key)
        if path:
            _delete_file_shard(path)

    def _get_user_keys_data(self, user_id: int) -> Dict[str, Any]:
        path = os.path.join(self.cog.USERS_DIR, str(user_id), "keys.json.gz")
        if not os.path.exists(path):
            return {"slots": {}, "personal_assignments": {}}

        # Cached: every key resolution and every /settings screen lands here, several
        # times per interaction across the nine call sites, for a file measured in
        # hundreds of bytes.
        data = IOManager.read_json_gzip_cached(path, self.fernet, encrypted=True)

        # None is a failed read -- left in place -- or a file the read already moved
        # aside. Neither is a reason to delete: this deleted every user's keys on
        # any failure, a transient EMFILE included.
        if data is None:
            return {"slots": {}, "personal_assignments": {}}

        # A pre-slots file decodes but holds nothing this build reads.
        if not isinstance(data, dict) or "slots" not in data:
            try:
                os.remove(path)
            except OSError:
                pass
            return {"slots": {}, "personal_assignments": {}}

        return data

    def _save_user_keys_data(self, user_id: int, data: Dict[str, Any]):
        path = os.path.join(self.cog.USERS_DIR, str(user_id), "keys.json.gz")
        IOManager.write_json_gzip(data, path, self.fernet, encrypted=True)

        # Every key add, reassignment and deletion lands here, so this is where the
        # user index's has_personal_key flag is kept true -- and, with it, the stat
        # stamp _index_is_consistent verifies the flag against. Without the stamp
        # being refreshed alongside the file, the hourly self-repair would see a
        # changed key file, assume the index was stale and rebuild it from a full
        # directory scan. Deleting a key never updated the flag at all before this.
        try:
            pm = self.cog.profile_manager
            index = pm._get_user_index(user_id)
            pm._refresh_key_flag(str(user_id), index)
            pm._save_user_index(user_id, index)
        except Exception as e:
            print(f"Could not refresh key flag for user {user_id}: {e}")

    def _guild_key_pointer(self, guild_id: int, provider: str) -> Optional[tuple]:
        """(donor user_id, slot_id) of the key assigned to this guild, while the donor is still in it."""
        cache_key = (guild_id, provider)
        pointer = self.cog.server_key_pointers.get(cache_key)

        if not pointer:
            server_index = self.cog.server_manager._get_server_index(str(guild_id))
            assigned = server_index.get("assigned_keys", {}).get(provider)
            if assigned:
                pointer = (assigned["user_id"], assigned["slot"])
                self.cog.server_key_pointers[cache_key] = pointer

        if pointer:
            guild = self.cog.bot.get_guild(guild_id)
            if not guild or not guild.get_member(pointer[0]):
                self.cog.server_key_pointers.pop(cache_key, None)
                return None
        return pointer

    def _gemini_slot_allowed_in_guild(self, guild_id: int, user_id: int, slot_id: str) -> bool:
        """Whether this Gemini slot may carry the guild's messages -- see cogs/utils/data_policy."""
        slot = (self._get_user_keys_data(user_id).get("slots") or {}).get(slot_id)
        if is_paid_gemini_slot(slot):
            return True
        return training_opt_in(self.cog.server_manager._get_server_index(str(guild_id)), "gemini")

    def gemini_blocked_for_guild(self, guild_id: Optional[int]) -> bool:
        """True when the guild has a Gemini key that only its data policy is holding back.

        Lets a caller say *why* there is no key, rather than reporting a key that is
        sitting right there as "not configured".
        """
        if not guild_id or not self.fernet:
            return False
        pointer = self._guild_key_pointer(guild_id, "gemini")
        if not pointer:
            return False
        user_id, slot_id = pointer
        slot = (self._get_user_keys_data(user_id).get("slots") or {}).get(slot_id)
        return bool(slot and slot.get("key")) and not self._gemini_slot_allowed_in_guild(guild_id, user_id, slot_id)

    def usable_key_slot(self, user_id: int, guild_id: int) -> Optional[str]:
        """A slot of this user's that would carry this server's messages once assigned there,
        their Personal one first: any OpenRouter key, or a Gemini key the data policy lets in."""
        data = self._get_user_keys_data(user_id)
        personal = set(self.personal_slots(user_id).values())
        for slot_id, slot in sorted((data.get("slots") or {}).items(), key=lambda kv: kv[0] not in personal):
            if isinstance(slot, dict) and slot.get("key") and (
                    slot.get("provider") == "openrouter"
                    or (slot.get("provider") == "gemini"
                        and self._gemini_slot_allowed_in_guild(guild_id, user_id, slot_id))):
                return slot_id
        return SUBSCRIPTION_SLOT if self._key_in_slot(user_id, SUBSCRIPTION_SLOT) else None

    def admin_key_unassigned(self, guild, user_id: int) -> bool:
        """Whether this administrator of `guild` holds a key that would work there, only not
        assigned to it: the no-key messages then say so, rather than "add one"."""
        member = guild.get_member(user_id)
        return bool(member and member.guild_permissions.administrator
                    and self.usable_key_slot(user_id, guild.id))

    def guild_has_text_key(self, guild_id: Optional[int]) -> bool:
        """Whether a key a conversation here could run on reaches this server.

        Gemini as `_get_api_key_for_guild` allows it -- a free-tier key the data policy
        holds back is no key here -- or OpenRouter. The standalone child-bot path asked
        about Gemini alone, so a server with only an OpenRouter key was told it had none.
        Ollama is not a server key: whether it answers depends on whose profile speaks,
        so a caller that can seat one asks `may_use_ollama` beside this.
        """
        if not guild_id:
            return False
        return bool(self._get_api_key_for_guild(guild_id, "gemini")
                    or self._get_api_key_for_guild(guild_id, "openrouter"))

    def personal_gemini_is_paid(self, user_id: int) -> bool:
        """Whether the Gemini key on this user's Personal scope is billing-enabled."""
        user_data = self._get_user_keys_data(user_id)
        slot_id = self.personal_slots(user_id).get("gemini")
        slot = (user_data.get("slots") or {}).get(slot_id) if slot_id else None
        return is_paid_gemini_slot(slot)

    def personal_gemini_allowed_in_conversation(self, user_id: int, guild_id: Optional[int]) -> bool:
        """Whether a user's own Gemini key may carry a conversation opened in this guild.

        Only Global Chat reaches here: it runs on the host's personal key, and whoever the
        host unlocks it for can reply into it. A billing-enabled key always may. A free-tier
        one only in a server the bot owner opened to it -- so never with no server, in a DM
        or a group DM, where there is nothing to open.
        """
        if self.personal_gemini_is_paid(user_id):
            return True
        return bool(guild_id) and training_opt_in(
            self.cog.server_manager._get_server_index(str(guild_id)), "gemini")

    def _get_api_key_for_guild(self, guild_id: int, provider: str = "gemini") -> Optional[str]:
        # Which key, not whether a model may use it now: a rate-limit rest belongs to one
        # model on the key, and APIService._instantiate_model is where the model is known.
        if not self.fernet: return None

        pointer = self._guild_key_pointer(guild_id, provider)

        if pointer:
            user_id, slot_id = pointer

            # A free-tier Gemini key may train on what it is sent. Refused here, at the
            # one resolver every server-billed Google call goes through -- text, speech,
            # images, grounding and embeddings alike -- rather than at each of them.
            if provider == "gemini" and not self._gemini_slot_allowed_in_guild(guild_id, user_id, slot_id):
                return None
            # A scope runs on the subscription or on its own keys, never both.
            if provider == "gemini" and self.subscription_payer(guild_id, None):
                return None
            return self._key_in_slot(user_id, slot_id)

        return None

    def _get_api_key_for_user(self, user_id: int, provider: str = "gemini") -> Optional[str]:
        if not self.fernet: return None

        slot_id = self.personal_slots(user_id).get(provider)
        return self._key_in_slot(user_id, slot_id) if slot_id else None

    def personal_slots(self, user_id: int) -> Dict[str, str]:
        """provider -> the slot that pays for this user's own use: the one answer to "which key
        is Personal", which `personal_assignments` alone is not.

        There is always one while they hold a key: the slot chosen (Make Personal), else the
        first filled, so no key is saved and left paying for nothing. An active subscription
        takes the scope alone, Gemini included, unless an OpenRouter key was chosen over it;
        a lapsed one keeps it only where there is no key to fall back on, to say it lapsed.
        """
        data = self._get_user_keys_data(user_id)
        chosen = data.get("personal_assignments") or {}
        held: Dict[str, List[str]] = {}
        for slot_id, slot in sorted((data.get("slots") or {}).items()):
            if isinstance(slot, dict) and slot.get("key"):
                held.setdefault(slot.get("provider"), []).append(slot_id)
        if (chosen.get("openrouter") not in held.get("openrouter", ())
                and (self.cog.subscriptions.key_for(user_id)
                     or (not held and chosen.get("openrouter") == SUBSCRIPTION_SLOT))):
            return {"openrouter": SUBSCRIPTION_SLOT}
        return {provider: chosen[provider] if chosen.get(provider) in slots else slots[0]
                for provider, slots in held.items()}

    def own_apis(self, user_id: int) -> Set[str]:
        """The APIs this user can pay for, as the model pickers name them: a key in any slot,
        or an active subscription."""
        apis = {{"gemini": "google"}.get(slot.get("provider"), slot.get("provider"))
                for slot in (self._get_user_keys_data(user_id).get("slots") or {}).values()
                if isinstance(slot, dict) and slot.get("key")}
        return apis | ({"subscription"} if self.cog.subscriptions.key_for(user_id) else set())

    def server_apis(self, guild_id: Optional[int]) -> Set[str]:
        """The APIs this server's keys pay for, as `own_apis` names them."""
        if not guild_id:
            return set()
        apis = {"google"} if self._get_api_key_for_guild(guild_id, "gemini") else set()
        if self._get_api_key_for_guild(guild_id, "openrouter"):
            apis.add("subscription" if self.subscription_payer(guild_id, None) else "openrouter")
        return apis

    def _key_in_slot(self, user_id: int, slot_id: str,
                     user_data: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """The key a slot holds: the only place a slot becomes a key.

        SUBSCRIPTION_SLOT holds nothing in `keys.json.gz`; it is the user's subscription key
        while active (`SubscriptionStore.key_for`), read from memory and never cached here, so
        a lapse needs nothing cleared.
        """
        if slot_id == SUBSCRIPTION_SLOT:
            return self.cog.subscriptions.key_for(user_id)
        cached = self.cog.decrypted_key_cache.get((user_id, slot_id))
        if cached:
            return cached
        slot = ((user_data or self._get_user_keys_data(user_id)).get("slots") or {}).get(slot_id)
        if slot and slot.get("key"):
            self.cog.decrypted_key_cache[(user_id, slot_id)] = slot["key"]
            return slot["key"]
        return None

    def subscription_payer(self, guild_id: Optional[int], user_id: Optional[int]) -> bool:
        """Whether the OpenRouter key a call here bills is a MimicAI subscription: the
        server's key in a server, else `user_id`'s Personal one -- as `_instantiate_model`
        picks. Assigned is enough: a lapsed one pays for nothing, and says so."""
        if guild_id:
            pointer = self._guild_key_pointer(guild_id, "openrouter")
            return bool(pointer) and pointer[1] == SUBSCRIPTION_SLOT
        if not user_id:
            return False
        return self.personal_slots(user_id).get("openrouter") == SUBSCRIPTION_SLOT

    def _embedding_routes(self, guild_id: Optional[int], owner_id: Optional[int] = None) -> List[EmbeddingRoute]:
        """The keys an embedding may be billed to, in the order they are tried: the guild's,
        else the owner's own. Empty when there are none.

        `_get_api_key_for_guild` alone was the whole resolver, which made every
        embedding fail wherever there is no guild -- and `/profile` is not
        `guild_only`, so managing a profile's LTM or training examples from a DM
        passed guild_id=None, looked up a server index named "None", found nothing
        and reported it as "failed to generate embedding". In a server it failed the
        same way whenever no key was assigned there, or the key's donor had left.

        `owner_id` is opt-in, and only the profile-management paths pass it: turn-time
        retrieval stays guild-billed, because a server pays for its own conversations.
        There is deliberately no instance-owner fallback here, as there is none for the
        content classifier: this runs because a user asked for it, so "add a key" is an
        answerable error rather than a silent bill to whoever hosts the bot.

        Each payer offers its Gemini key, then its OpenRouter key (the same model -- see
        cogs/services/api/embeddings). A failed request moves on to the next route but
        never to the other payer: a server's key having a bad minute is no reason to
        bill the profile owner. The Gemini tier is gated in `_get_api_key_for_guild`;
        a guild's OpenRouter key carries that server's `data_collection`. An owner's own
        key carries only their own input -- what they typed into a management screen, or
        the bot owner's documentation -- which nothing gates.

        Only the providers that serve the embedding model are offered: a model OpenRouter
        alone carries has no Gemini route. See `embedding_model_ids`.
        """
        models = embedding_model_ids(system_model(self.cog, "embedding_model"))
        if guild_id:
            routes = []
            gemini = "gemini" in models and self._get_api_key_for_guild(guild_id)
            if gemini:
                routes.append(EmbeddingRoute("gemini", gemini, model=models["gemini"]))
            openrouter = "openrouter" in models and self._get_api_key_for_guild(guild_id, "openrouter")
            if openrouter:
                policy = openrouter_data_collection(
                    self.cog.server_manager._get_server_index(str(guild_id)))
                routes.append(EmbeddingRoute("openrouter", openrouter, policy, models["openrouter"]))
            if routes:
                return routes
        if owner_id:
            return [EmbeddingRoute(provider, key, model=models[provider])
                    for provider in ("gemini", "openrouter")
                    if provider in models and (key := self._get_api_key_for_user(owner_id, provider))]
        return []

    async def _perform_data_cleanup(self):
        # `Guild.chunked` is `member_count == len(members)`, and Discord's count can sit
        # off by a phantom for good -- one such guild skipped every run for all of them.
        # A member request that completes is the whole list whatever the count says.
        rechunked = set()
        for g in self.cog.bot.guilds:
            if g.unavailable or g.chunked:
                continue
            members = None
            # Twice: Discord answers a whole-guild request within 30 s of the last one for
            # that guild -- startup's own, at boot -- with RATE_LIMITED, which discord.py 2.7
            # ignores, so the first can only time out. The second is past the window.
            for attempt in (1, 2):
                # discord.py files a guild's chunk request under the guild id and drops it
                # only on completion or a fresh READY: one Discord never answered (a startup
                # chunk timing out) is what every later `chunk()` waits on, for good.
                g._state._chunk_requests.pop(g.id, None)
                try:
                    members = await asyncio.wait_for(g.chunk(), timeout=60)
                    break
                except Exception as e:
                    if attempt == 2 or not isinstance(e, TimeoutError):
                        print(f"[Cleanup] Guild {g.id} re-chunk failed: {e!r}")
                        break
            if members:
                rechunked.add(g.id)
        if await asyncio.to_thread(self._sync_perform_data_cleanup, rechunked):
            await self._drop_departed_sessions()

    async def _drop_departed_sessions(self):
        """Step 9, on the loop: a session goes only once its channel is known to be gone.

        Never "missing from guild.channels": that list holds no thread, so this deleted
        every session in one, live or archived, each night -- and every session in a
        guild in an outage. A server the bot has left is gone outright; a channel that
        is merely uncached is asked about, and only a 404 drops it.
        """
        sm = self.cog.session_manager
        guild_ids = {str(g.id) for g in self.cog.bot.guilds}
        left, uncached = [], []
        for channel_id in list(self.cog.multi_profile_channels):
            if self.cog.bot.get_channel(channel_id):
                continue
            (uncached if sm._session_server(channel_id) in guild_ids else left).append(channel_id)
        for channel_id in left:
            await sm.suspend_channel_session(channel_id)
        if left:
            sm._save_multi_profile_sessions()
        if uncached:
            await sm._drop_deleted_channel_sessions(uncached)

    def _sync_perform_data_cleanup(self, rechunked=frozenset()) -> bool:
        """Steps 1-8 and 10, off the loop. True when it ran, so step 9 may follow."""
        # A guild in an outage or still chunking has no members and no channels here, so
        # everyone who is only there reads as departed and loses their whole directory.
        # The high-water guard below catches a collapse, not one guild of 47 missing.
        not_ready = [g.id for g in self.cog.bot.guilds
                     if g.unavailable or not (g.chunked or g.id in rechunked)]
        if not_ready:
            print(f"[Cleanup] Skipped: {len(not_ready)} guild(s) unavailable or not fully "
                  f"chunked ({not_ready[:5]}). Their members would read as departed.")
            return False

        bot_guild_ids = {g.id for g in self.cog.bot.guilds}
        all_bot_member_ids = {str(m.id) for g in self.cog.bot.guilds for m in g.members}
        all_bot_channel_ids = {c.id for g in self.cog.bot.guilds for c in g.channels}

        # `all_bot_member_ids` decides four irreversible things below: deleting a
        # user's whole directory (profiles, LTM, training, keys), deleting their
        # session directories, dropping their profile shares, and dropping server
        # key assignments. It is derived from discord.py's member cache, which is
        # only populated if the members intent is on AND guild chunking actually
        # completed. If chunking was disabled, failed, or is still in flight when
        # the daily task fires, this set is empty or badly short -- and an empty
        # set means "nobody is a member of anything", which deletes everything.
        #
        # A cache miss and a genuinely empty server are indistinguishable here, so
        # refuse to run rather than guess. Nothing is lost by skipping a day.
        if self.cog.bot.guilds and not all_bot_member_ids:
            print(
                "[Cleanup] Aborted: the member cache is empty across "
                f"{len(self.cog.bot.guilds)} guild(s). This is a cache problem, not "
                "an empty server -- refusing to treat every user as departed. Check "
                "that the members intent is enabled and guild chunking completed."
            )
            return False

        # An empty cache is the obvious failure and the check above catches it. The
        # dangerous one is a cache that is merely *short* -- chunking still in flight,
        # a partial reconnect, or member caching turned down -- because then this set
        # is non-empty, every check below passes, and every user who happens to be
        # missing from it has their entire directory deleted: profiles, LTM, training
        # and keys. Nothing above can tell that apart from a genuine departure.
        #
        # So compare against the largest count ever recorded rather than against zero.
        # A collapse skips the run and leaves the high-water mark intact, so a bot that
        # comes up under-chunked never cleans until it is properly populated again.
        member_count = len(all_bot_member_ids)
        cleanup_state = IOManager.read_json(CLEANUP_STATE_FILE) or {}
        high_water = int(cleanup_state.get("member_high_water", 0))
        if high_water and member_count < high_water * _CLEANUP_MEMBER_FLOOR_RATIO:
            print(
                f"[Cleanup] Aborted: member cache holds {member_count} across "
                f"{len(self.cog.bot.guilds)} guild(s), against a high-water mark of "
                f"{high_water}. Too steep a drop to be departures -- refusing to treat "
                "the difference as departed users. Check that guild chunking completed."
            )
            return False

        if member_count > high_water:
            try:
                IOManager.write_json({"member_high_water": member_count}, CLEANUP_STATE_FILE)
            except Exception as e:
                print(f"[Cleanup] Could not record member high-water mark: {e}")

        # --- 2. Stale/Broken Profile Shares ---
        # A share waits only for someone registered and still here, from a sharer still
        # here whose profile still exists -- found by PID, so renaming it withdraws
        # nothing. A queue for anyone unregistered predates the rule that shares go only
        # to those who ran /start, and was the one way to get a directory without it.
        cleaned_shares = 0
        pm = self.cog.profile_manager
        for recipient_id_str, shares in list(self.cog.profile_shares.items()):
            if (recipient_id_str not in all_bot_member_ids
                    or not self.cog.user_settings.is_registered(int(recipient_id_str))):
                cleaned_shares += len(self.cog.profile_shares.pop(recipient_id_str, []))
                self.cog.sharing._save_profile_share_shard(recipient_id_str, None)
                continue

            valid_shares = []
            for share in shares:
                sharer_id_str = str(share.get("sharer_id"))
                if sharer_id_str not in all_bot_member_ids:
                    continue
                personal = pm._get_user_index(int(sharer_id_str)).get("personal") or {}
                pid = share.get("original_pid")
                if (pid in personal.values() if pid and isinstance(personal, dict)
                        else share.get("profile_name") in personal):
                    valid_shares.append(share)

            if len(valid_shares) < len(shares):
                cleaned_shares += len(shares) - len(valid_shares)
                if valid_shares:
                    self.cog.profile_shares[recipient_id_str] = valid_shares
                else:
                    self.cog.profile_shares.pop(recipient_id_str, None)
                self.cog.sharing._save_profile_share_shard(recipient_id_str, valid_shares)

        # --- 3. Orphaned Server Pointers ---
        cleaned_pointers = 0
        for g in self.cog.bot.guilds:
            idx = self.cog.server_manager._get_server_index(str(g.id))
            changed = False
            for prov in list(idx.get("assigned_keys", {}).keys()):
                uid = idx["assigned_keys"][prov].get("user_id")
                if uid and str(uid) not in all_bot_member_ids:
                    del idx["assigned_keys"][prov]
                    self.cog.server_key_pointers.pop((g.id, prov), None)
                    changed = True
                    cleaned_pointers += 1
            if changed:
                self.cog.server_manager._save_server_index(str(g.id), idx)

        # --- 4. Orphaned Channel Webhooks ---
        cleaned_webhooks = 0
        for ch_id in list(self.cog.channel_webhooks.keys()):
            if ch_id not in all_bot_channel_ids:
                del self.cog.channel_webhooks[ch_id]
                cleaned_webhooks += 1
        if cleaned_webhooks > 0:
            self.cog.server_manager._save_channel_webhooks()

        # --- 5. Orphaned Server-Level Files ---
        cleaned_server_files = 0
        servers_path = pathlib.Path(SERVERS_DIR)
        if servers_path.is_dir():
            for server_dir in list(servers_path.iterdir()):
                try:
                    if server_dir.is_dir() and int(server_dir.name) not in bot_guild_ids:
                        shutil.rmtree(server_dir, ignore_errors=True)
                        cleaned_server_files += 1
                except ValueError:
                    continue

        # --- 6. Full User Data Cleanup (Ghost Directories & Missing Users) ---
        cleaned_users_count = 0
        if os.path.isdir(self.cog.USERS_DIR):
            for user_id_str in os.listdir(self.cog.USERS_DIR):
                if not user_id_str.isdigit(): continue
                
                user_dir = os.path.join(self.cog.USERS_DIR, user_id_str)
                # The bot owner's tree holds every System profile, whether or not they
                # share a server with the bot.
                is_missing = (user_id_str not in all_bot_member_ids
                              and user_id_str != str(defaultConfig.DISCORD_OWNER_ID))

                # A ghost holds nothing the user chose: no profiles, keys, shares or tickets
                # (a report needs no account), and no About Me or Override Defaults -- which live in index.json alone, so a
                # user who set a provider or timezone in /start before adding a key is not
                # one. This is also what clears a directory minted before reads stopped
                # minting them (`_get_user_index`).
                is_ghost = False
                try:
                    uid = int(user_id_str)
                    index = self.cog.profile_manager._get_user_index(uid)
                    has_personal = bool(index.get("personal"))
                    has_borrowed = bool(index.get("borrowed"))
                    has_system = bool(index.get("system"))
                    has_keys = os.path.exists(os.path.join(user_dir, "keys.json.gz"))
                    has_shares = os.path.exists(os.path.join(user_dir, "shares.json.gz"))
                    has_settings = bool(index.get("about") or index.get("defaults"))
                    has_tickets = bool(self.cog.tickets.rows(uid))

                    if not (has_personal or has_borrowed or has_system or has_keys or has_shares
                            or has_settings or has_tickets):
                        is_ghost = True
                except Exception:
                    pass

                # Someone paying for the subscription is a customer, in a server or not.
                if (is_missing or is_ghost) and not self.cog.subscriptions.active(int(user_id_str)):
                    shutil.rmtree(user_dir, ignore_errors=True)
                    self.cog.user_appearances.pop(user_id_str, None)
                    self.cog.profile_shares.pop(user_id_str, None)
                    self.cog.user_indices.pop(user_id_str, None)
                    # Their index.json went with the tree, so the reconcile hooked
                    # into _save_user_index can never fire for them again.
                    self.cog.borrows._borrow_index_drop_user(int(user_id_str))
                    # Their ticket files went with it too; the ticket index names them.
                    self.cog.tickets.drop_user(int(user_id_str))
                    # And their subscription record; its key goes on the next sweep.
                    self.cog.subscriptions.drop_user(int(user_id_str))
                    # And their memory files, which the who-said-what index points at.
                    self.cog.memory_manager.drop_owner_from_people(int(user_id_str))
                    self.cog.content_rating.drop_owner_refusals(int(user_id_str))
                    # And their seats in a server's saved setup.
                    self.cog.session_manager.drop_owner_from_setups(int(user_id_str))
                    cleaned_users_count += 1
        

        # --- 7. Detailed Per-User & Per-Server Integrity Check ---
        cleaned_borrows = 0
        cleaned_session_files, cleaned_child_bots = 0, 0
        
        users_path = pathlib.Path(self.cog.USERS_DIR)
        user_dirs = [d.name for d in users_path.iterdir() if d.is_dir() and d.name.isdigit()] if users_path.exists() else []
        
        for user_id_str in user_dirs:
            uid = int(user_id_str)
            index = self.cog.profile_manager._get_user_index(uid)
            if not index: continue

            user_profiles = set(index.get("personal", []))
            borrowed_profiles = set(index.get("borrowed", []))
            all_valid_profiles = user_profiles | borrowed_profiles
            data_changed = False

            # Borrowed profile cleanup.
            #
            # By source PID, not source name. Keyed by name, an owner renaming a
            # profile deleted every borrow of it on the next run -- the borrow stores
            # the name it was taken under, and that snapshot goes stale the moment the
            # owner edits it. The PID never moves.
            #
            # Read off the borrow index, which already holds borrow PID -> "<owner>:<source
            # PID>", not out of each borrow's shard: that decrypted every borrow daily,
            # through the shard cache, evicting the turn path's working set. The shard is
            # read, uncached, only for a borrow the index cannot place -- above all one
            # whose owner step 6 just removed, which `_borrow_index_drop_user` forgets as
            # a source along with every borrower of it.
            #
            # "system" is checked alongside "personal" because System profiles are
            # shareable (see _get_name_from_pid), so a borrow of one was validated
            # against a map it could never appear in and was deleted daily.
            sources = self.cog.borrow_index_inverse.get(user_id_str) or {}
            borrowed_map = index["borrowed"] if isinstance(index.get("borrowed"), dict) else {}
            for borrowed_name, borrow_pid in list(borrowed_map.items()):
                key = sources.get(borrow_pid)
                if not key:
                    shard = users_path / user_id_str / "profiles" / borrow_pid / "profile.json.gz"
                    config = (IOManager.read_json_gzip(str(shard), self.fernet) or {}).get("config") or {}
                    key = self.cog.borrows._borrow_key_for_config(config) or ""
                owner_id, _, source_pid = key.partition(":")
                if not (owner_id and source_pid):
                    continue

                owner_index = self.cog.profile_manager._get_user_index(int(owner_id))
                live_pids = set()
                for category in ("personal", "system"):
                    mapping = owner_index.get(category)
                    if isinstance(mapping, dict):
                        live_pids.update(mapping.values())

                if source_pid not in live_pids:
                    borrowed_map.pop(borrowed_name)
                    shutil.rmtree(str(users_path / user_id_str / "profiles" / borrow_pid), ignore_errors=True)
                    self.cog.sharing._note_ended(index, [(borrowed_name, owner_id)], "deleted")
                    cleaned_borrows += 1
                    data_changed = True
            
            # Session file cleanup
            global_session_dir = pathlib.Path(self.cog.SESSIONS_GLOBAL_DIR) / user_id_str
            if global_session_dir.is_dir():
                for session_file in global_session_dir.iterdir():
                    if session_file.name.endswith(".json.gz"):
                        profile_name = session_file.name[:-len(".json.gz")]
                        if profile_name not in all_valid_profiles:
                            _delete_file_shard(str(session_file))
                            cleaned_session_files += 1
            
            if data_changed: self.cog.profile_manager._save_user_index(uid, index)

        # Child Bot cleanup
        child_bots_changed = False
        for user_id_str in user_dirs:
            profiles_dir = os.path.join(self.cog.USERS_DIR, user_id_str, "profiles")
            if not os.path.isdir(profiles_dir): continue
            index = self.cog.profile_manager._get_user_index(int(user_id_str))
            
            # Every class, not just "personal". A System profile's X-prefixed PID is
            # never in the personal map, so the owner's System profiles all looked
            # orphaned here and had their child bot silently unconfigured on every
            # daily run. Borrowed is included for the same reason.
            valid_pids = set()
            for category in ("personal", "borrowed", "system"):
                entry = index.get(category, {})
                if isinstance(entry, dict):
                    valid_pids.update(entry.values())
                else:
                    valid_pids.update(entry)
            
            for pid_folder in os.listdir(profiles_dir):
                profile_file = os.path.join(profiles_dir, pid_folder, "profile.json.gz")
                if os.path.exists(profile_file) and pid_folder not in valid_pids:
                    profile_data = IOManager.read_json_gzip(profile_file, self.fernet)
                    if profile_data and profile_data.get("child_bot"):
                        profile_data["child_bot"] = None
                        IOManager.write_json_gzip(profile_data, profile_file, self.fernet)
                        cleaned_child_bots += 1
                        child_bots_changed = True
                    
        if child_bots_changed: self.cog.child_bot_manager._load_child_bots()


        # --- 8. Channel & User Session Directory Cleanup ---
        cleaned_channel_dirs, cleaned_user_session_dirs = 0, 0
        sessions = set(self.cog.multi_profile_channels)
        servers_path = pathlib.Path(SERVERS_DIR)
        if servers_path.is_dir():
            for server_dir in list(servers_path.iterdir()):
                if not server_dir.is_dir(): continue
                try:
                    server_id_int = int(server_dir.name)
                    guild = self.cog.bot.get_guild(server_id_int)
                    
                    sessions_dir = server_dir / "sessions"
                    if not sessions_dir.is_dir(): continue
                    
                    for channel_dir in list(sessions_dir.iterdir()):
                        if not channel_dir.is_dir(): continue
                        try:
                            channel_id = int(channel_dir.name)
                            # Remove if channel is gone or if directory is empty of actual data.
                            # A live session's log is never "gone" here -- step 9 decides
                            # that, by asking Discord -- and a thread is in get_channel's
                            # cache but never in guild.channels.
                            is_deleted = (guild and channel_id not in sessions
                                          and not self.cog.bot.get_channel(channel_id))
                            has_files = any(f.is_file() for f in channel_dir.rglob('*') if not f.name.startswith('.'))
                            
                            if is_deleted or not has_files:
                                shutil.rmtree(channel_dir, ignore_errors=True)
                                cleaned_channel_dirs += 1
                                continue
                            
                            # Deep check for orphaned user subdirectories in single-profile sessions
                            single_user_path = channel_dir / "single"
                            if single_user_path.is_dir():
                                current_member_ids = {str(m.id) for m in guild.members} if guild else set()
                                for user_dir in list(single_user_path.iterdir()):
                                    if not user_dir.is_dir(): continue
                                    is_orphaned = guild and user_dir.name not in current_member_ids
                                    is_empty = not any(user_dir.iterdir())
                                    if is_orphaned or is_empty:
                                        shutil.rmtree(user_dir, ignore_errors=True)
                                        cleaned_user_session_dirs += 1
                        except (ValueError, OSError): continue
                    
                    # Remove server dir if empty
                    if not any(server_dir.iterdir()):
                        server_dir.rmdir()
                except (ValueError, OSError): continue
        

        # --- 9. Sessions whose channel is gone: `_drop_departed_sessions`, on the loop ---

        # --- 10. Inactive Session File Cleanup (30-Day TTL) ---
        cleaned_session_files_ttl = 0
        thirty_days_ago = time.time() - (30 * 86400)
        
        # Check Server Sessions
        if servers_path.is_dir():
            for server_dir in list(servers_path.iterdir()):
                if not server_dir.is_dir(): continue
                sessions_dir = server_dir / "sessions"
                if not sessions_dir.is_dir(): continue
                for channel_dir in list(sessions_dir.iterdir()):
                    if not channel_dir.is_dir(): continue
                    for session_type in ["multi", "freewill"]:
                        type_dir = channel_dir / session_type
                        log_file = type_dir / "session_log.json.gz"
                        hot_file = type_dir / "session_log.hot.json.gz"
                        if not log_file.exists():
                            continue

                        # Both halves, and the newer of the two mtimes.
                        #
                        # A live session appends only to the tail and reseals into the
                        # cold segment once every SESSION_HOT_TAIL_MAX turns, so the
                        # cold file's mtime says nothing about whether the session is
                        # in use -- a quiet channel could pass thirty days between
                        # reseals and have its sealed history deleted underneath it.
                        #
                        # And deleting the cold file alone stranded the tail: the
                        # loader returns early when the cold path is missing, so it was
                        # never read and never deleted, and its presence kept the whole
                        # channel directory alive past the emptiness check above.
                        last_touched = log_file.stat().st_mtime
                        if hot_file.exists():
                            last_touched = max(last_touched, hot_file.stat().st_mtime)

                        if last_touched < thirty_days_ago:
                            _delete_file_shard(str(log_file))
                            if hot_file.exists():
                                _delete_file_shard(str(hot_file))
                            cleaned_session_files_ttl += 1
        
        # Check Global Sessions
        if users_path.is_dir():
            for user_dir in list(users_path.iterdir()):
                if not user_dir.is_dir() or not user_dir.name.isdigit(): continue
                profiles_dir = user_dir / "profiles"
                if not profiles_dir.is_dir(): continue
                for pid_dir in list(profiles_dir.iterdir()):
                    if not pid_dir.is_dir(): continue
                    gc_file = pid_dir / "global_chat.json.gz"
                    if gc_file.exists() and gc_file.stat().st_mtime < thirty_days_ago:
                        _delete_file_shard(str(gc_file))
                        cleaned_session_files_ttl += 1

        # Support tickets closed past their retention (Privacy Policy 5): read off the
        # ticket index alone, no directory walked.
        self.cog.tickets.purge_expired()
        return True

    @tasks.loop(time=datetime.time(hour=17, minute=0, tzinfo=datetime.timezone.utc)) # 17:00 UTC = 3:00 AM AEST
    async def daily_cleanup_task(self):
        if self.cog.has_lock:
            await self._perform_data_cleanup()

    async def _has_api_key_access(self, user_id: int, guild_id: Optional[int] = None) -> bool:
        def _sync_check():
            if self.personal_slots(user_id):
                return True

            if guild_id:
                idx = self.cog.server_manager._get_server_index(str(guild_id))
                if idx.get("assigned_keys"):
                    return True

            return False

        return await asyncio.to_thread(_sync_check)

