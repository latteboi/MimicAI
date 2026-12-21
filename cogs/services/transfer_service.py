"""Moving a user's data in and out: .mimic export and import, the privacy export, and account
deletion."""

import os
import io
import shutil
import base64
import zlib
import zstandard as zstd
import datetime
import asyncio
import tempfile
import uuid
import zipfile
import discord
from typing import Dict, List, Set, Any, Optional, Tuple
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from .api.google_rest import delete_designed_voice
from ..utils.constants import (
    USERS_DIR, defaultConfig, CONTENT_RATING_UNRATED, CONTENT_RATING_GENERAL, CONTENT_RATING_ADULT, CONTENT_RATING_REFUSED, PERSONA_TEXT_INPUT_MAX_LENGTH,
    LIBRARY_INTRO_MAX_CHARS, EXAMPLE_SAID_MAX_CHARS, EXAMPLE_REPLY_MAX_CHARS, GOOGLE_VOICE_PREFIX)
from ..utils.helpers import suppress_link_previews, clean_imported_text
from ..utils import fixed_examples, lorebook
from ..managers.storage_manager import IOManager, _get_compressor, _get_decompressor
from ..managers.memory_manager import (
    exported_ltm, portable_ltm, read_ltm_dir, write_imported_ltm, _SHARD_WRITE_LOCK)
from ..gui.base_components import text_embed
from .api.stripe import StripeError
try:
    import orjson as json
except ImportError:
    import json
from ..managers.profile_manager import _carried_hold, _held_for_rating

#: The most a .mimic payload may inflate to. A real export is at most one Discord
#: upload -- 10 MiB, a few times that inflated -- and every inflated byte costs several
#: more once parsed, on a 1 GB box.
_IMPORT_MAX_INFLATED_BYTES = 64 * 1024 * 1024
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_GZIP_MAGIC = b"\x1f\x8b"

#: A borrow's pointer at its source. Written only by a borrow being made, so an import --
#: always a personal profile -- that carries one is carrying a claim on someone else's
#: profile, which the borrow index would read. The retired keys are stripped with them.
#: What a memory or training example is searched by: numbers nobody reads, and most of the
#: privacy export's size.
_VECTOR_KEYS = ("s_emb_b64", "s_emb", "u_emb_b64", "u_emb")

_BORROW_POINTER_KEYS = ("original_owner_id", "original_pid", "original_profile_id",
                        "original_profile_name", "pointer")


def _clean_imported_prompts(value: Any) -> Any:
    """A .mimic profile's prompts as a person could have typed them: every string through
    `clean_imported_text` at the editor's cap, and the lorebook and fixed examples
    normalised. A passphrase file is anyone's to write."""
    if isinstance(value, str):
        return clean_imported_text(value, PERSONA_TEXT_INPUT_MAX_LENGTH)
    if isinstance(value, list):
        return [_clean_imported_prompts(v) for v in value]
    if isinstance(value, dict):
        return {k: lorebook.normalise(v) if k == "lorebook"
                else fixed_examples.normalise(v) if k == "fixed_examples"
                else _clean_imported_prompts(v) for k, v in value.items()}
    return value


#: Config text a person writes, with its editor's cap. A display name is a webhook's username
#: and the Library card's title, the intro the card's text, the error message is posted under
#: the character's name: none of them reach `_clean_imported_prompts`.
_IMPORTED_CONFIG_TEXT = {"custom_display_name": 32, "library_intro": LIBRARY_INTRO_MAX_CHARS,
                         "error_response": PERSONA_TEXT_INPUT_MAX_LENGTH}


def _clean_imported_config_text(config: Dict[str, Any]) -> None:
    """`config`'s free text as its editors would take it, in place: cleaned and capped, and
    dropped when empty or, for a display name, when the Appearance editor refuses it."""
    for key, cap in _IMPORTED_CONFIG_TEXT.items():
        if key not in config:
            continue
        text = clean_imported_text(config[key], cap).strip()
        if not text or (key == "custom_display_name"
                        and any(r in text.lower() for r in ("clyde", "@everyone", "@here"))):
            config.pop(key)
        else:
            config[key] = text


def _clean_imported_training(training: Any) -> List[Dict[str, Any]]:
    """A .mimic profile's training examples as the training editor would take them: both
    halves cleaned at its caps, one missing either dropped, and no key of the file's own."""
    out = []
    for item in training if isinstance(training, list) else ():
        if not isinstance(item, dict):
            continue
        said = clean_imported_text(item.get("u_in"), EXAMPLE_SAID_MAX_CHARS).strip()
        reply = clean_imported_text(item.get("b_out"), EXAMPLE_REPLY_MAX_CHARS).strip()
        if not said or not reply:
            continue
        entry = {k: item[k] for k in ("created_ts", "modified_ts", "u_emb_b64", "emb_model")
                 if isinstance(item.get(k), str)}
        held_id = item.get("id")
        entry["id"] = held_id if isinstance(held_id, str) and 0 < len(held_id) <= 16 else str(uuid.uuid4())[:8]
        out.append({**entry, "u_in": said, "b_out": reply})
    return out


def _passphrase_fernet(passphrase: str, salt: bytes) -> Fernet:
    """The key an Export for Self-Hosted is sealed with. Seconds of CPU on an e2-micro:
    call it off the loop (it releases the GIL, so a thread is enough)."""
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=480000)
    return Fernet(base64.urlsafe_b64encode(kdf.derive(passphrase.encode('utf-8'))))


def _inflate_export(blob: bytes) -> bytes:
    """A decrypted .mimic payload inflated: zstd, gzip, or neither, as each build wrote it.

    Bounded, because a passphrase file is anyone's to write. A zstd frame states its own
    size and `decompress` allocates that on trust -- 6 KB of zeros declares 200 MB --
    so the declared size is refused before anything is allocated.
    """
    damaged = ValueError("The export is damaged, or inflates past the "
                         f"{_IMPORT_MAX_INFLATED_BYTES // (1024 * 1024)} MB an import may hold.")
    if blob[:4] == _ZSTD_MAGIC:
        try:
            # -1 when the frame does not say; max_output_size then caps it.
            if zstd.frame_content_size(blob) <= _IMPORT_MAX_INFLATED_BYTES:
                return _get_decompressor().decompress(blob, max_output_size=_IMPORT_MAX_INFLATED_BYTES)
        except zstd.ZstdError:
            pass
        raise damaged
    if blob[:2] == _GZIP_MAGIC:
        try:
            out = zlib.decompressobj(zlib.MAX_WBITS | 16).decompress(blob, _IMPORT_MAX_INFLATED_BYTES + 1)
        except zlib.error:
            raise damaged
        if len(out) > _IMPORT_MAX_INFLATED_BYTES:
            raise damaged
        return out
    return blob


class TransferService:
    """Moving a user's data in and out: .mimic export and import, the privacy export, and
    account deletion. Reached as `cog.transfer`."""

    def __init__(self, cog):
        self.cog = cog

    async def _execute_export(self, interaction: discord.Interaction, profile_names: List[str], filters: Set[str], passphrase: Optional[str] = None):
        user_id = interaction.user.id
        # Names resolve here, on the loop, against the cog's index; the shard reads, the
        # seal and the passphrase's key derivation all run off it.
        pids = {name: self.cog.profile_manager._get_pid_from_name(user_id, name) for name in profile_names}
        file_data, left_out = await asyncio.to_thread(self._build_export, user_id, pids, filters, passphrase)

        # Discord's default upload: what every channel takes, a DM or an unboosted server.
        limit = discord.utils.DEFAULT_FILE_SIZE_LIMIT_BYTES
        if len(file_data) > limit:
            await interaction.followup.send(
                embed=text_embed(f"❌ That export comes to {len(file_data) / (1024 * 1024):.1f} MB, over the "
                f"{limit // (1024 * 1024)} MB Discord lets me send. Export fewer profiles at a "
                "time, or leave out Long-Term Memories."), ephemeral=True)
            return

        filename = f"mimic_export_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.mimic"
        discord_file = discord.File(io.BytesIO(file_data), filename=filename)

        msg = "✅ Export complete."
        if passphrase:
            msg += " Your data has been securely encrypted with your passphrase for self-hosted migration."
        else:
            msg += " Your data is encrypted with this instance's master key, so only this instance can import it."

        if left_out:
            msg += (f"\n-# {left_out} {'memory was' if left_out == 1 else 'memories were'} left out. An export "
                    "takes only memories written from your messages alone, and ones typed by hand.")

        await interaction.followup.send(embed=text_embed(msg), file=discord_file, ephemeral=True)

    def _build_export(self, user_id: int, pids: Dict[str, Optional[str]], filters: Set[str],
                      passphrase: Optional[str]) -> Tuple[bytes, int]:
        """The .mimic file for `pids` (name -> PID), and how many memories it left out
        (`portable_ltm`). Blocking: run it in a thread."""
        user_dir = os.path.join(USERS_DIR, str(user_id), "profiles")
        decrypt = self.cog.storage_manager._decrypt_data

        def unseal(value):
            # Values sealed one at a time, before shards were encrypted whole, open only
            # with this instance's key -- which the file's reader need not hold.
            if isinstance(value, str):
                return decrypt(value)
            if isinstance(value, list):
                return [unseal(v) for v in value]
            if isinstance(value, dict):
                # `who_sealed` is meant to stay shut (`exported_ltm`).
                return {k: v if k == "who_sealed" else unseal(v) for k, v in value.items()}
            return value

        profiles, left_out = {}, 0
        for name, pid in pids.items():
            p_dir = os.path.join(user_dir, pid) if pid else None
            if not p_dir or not os.path.isdir(p_dir):
                continue
            p_data = self.cog.profile_manager._get_profile_by_pid(user_id, pid) or {}
            config = dict(p_data.get("config") or {})
            # Retired: older shards still carry it, and a PID is the folder, never config.
            config.pop("profile_id", None)
            entry = {"pid": pid, "config": config, "prompts": p_data.get("prompts") or {},
                     "ltm": [], "training": []}
            if "ltm" in filters:
                # One list, every server, as a .mimic has always carried it: the per-server
                # files are this instance's layout, and any version reads a list.
                entry["ltm"], left = portable_ltm(read_ltm_dir(p_dir, self.cog.fernet), user_id, self.cog.fernet)
                left_out += left
            if "training" in filters:
                entry["training"] = IOManager.read_json_gzip(
                    os.path.join(p_dir, "training.json.gz"), self.cog.fernet) or []
            profiles[name] = unseal(entry)

        raw = json.dumps({"exported_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          "profiles": profiles})
        # Fernet, deliberately, where every file on disk is AES-GCM: the payload below
        # is stored as a *string* inside a plaintext JSON container that travels between
        # installs, so base64 is the point rather than the overhead it is on disk, and
        # any build that can import a .mimic must keep being able to import this one.
        compressed = _get_compressor().compress(raw)
        container = {"mimic_version": "3.0"}
        if passphrase:
            salt = os.urandom(16)
            container["auth_mode"] = "passphrase"
            container["salt"] = base64.b64encode(salt).decode('utf-8')
            container["payload"] = _passphrase_fernet(passphrase, salt).encrypt(compressed).decode('utf-8')
        else:
            container["auth_mode"] = "master"
            container["payload"] = self.cog.fernet.encrypt(compressed).decode('utf-8')
        return json.dumps(container, option=json.OPT_INDENT_2), left_out

    def _open_export(self, file_bytes: bytes, passphrase: Optional[str]) -> Dict[str, Any]:
        """A .mimic file decrypted, inflated and parsed. Blocking: run it in a thread.

        Raises ValueError carrying the message the user is shown.
        """
        try:
            container = json.loads(file_bytes)
        except json.JSONDecodeError:
            raise ValueError("The provided file is not a valid MimicAI 3.0 export container (Invalid JSON).")
        if (not isinstance(container, dict) or container.get("mimic_version") != "3.0"
                or not isinstance(container.get("payload"), str)):
            raise ValueError("Plaintext and legacy v2.0 exports cannot be imported. "
                             "Please use a valid v3.0 encrypted `.mimic` file.")

        payload = container["payload"].encode('utf-8')
        if container.get("auth_mode") == "passphrase":
            if not passphrase:
                raise ValueError("This file is encrypted with a passphrase. Please use the import command properly to enter it.")
            salt_b64 = container.get("salt")
            if not salt_b64:
                raise ValueError("Corrupted passphrase export: missing cryptographic salt.")
            try:
                decrypted = _passphrase_fernet(passphrase, base64.b64decode(salt_b64)).decrypt(payload)
            except InvalidToken:
                raise ValueError("Decryption failed. The passphrase provided is incorrect.")
        else:
            try:
                decrypted = self.cog.fernet.decrypt(payload)
            except InvalidToken:
                raise ValueError("Master key decryption failed. This file belongs to a different MimicAI instance and cannot be imported here without a passphrase migration export.")

        data = json.loads(_inflate_export(decrypted))
        if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
            raise ValueError("Decrypted payload is missing the profiles object.")
        # Here, off the loop: cleaning is a scrub over every string the file holds.
        for p_data in data["profiles"].values():
            if not isinstance(p_data, dict):
                continue
            if isinstance(p_data.get("config"), dict):
                for key in _BORROW_POINTER_KEYS:
                    p_data["config"].pop(key, None)
                _clean_imported_config_text(p_data["config"])
            if isinstance(p_data.get("prompts"), dict):
                p_data["prompts"] = _clean_imported_prompts(p_data["prompts"])
            p_data["training"] = _clean_imported_training(p_data.get("training"))
        return data

    async def _execute_import(self, interaction: discord.Interaction, file_bytes: bytes, passphrase: Optional[str] = None):
        try:
            data = await asyncio.to_thread(self._open_export, file_bytes, passphrase)

            user_id = interaction.user.id
            index = self.cog.profile_manager._get_user_index(user_id)
            personal = index.setdefault("personal", {})
            profiles = data["profiles"]
            room = defaultConfig.LIMIT_PROFILES - len(personal)
            if len(profiles) > room:
                raise ValueError(f"This file holds {len(profiles)} profiles and you have room for "
                                 f"{max(room, 0)} more (the limit is {defaultConfig.LIMIT_PROFILES}). "
                                 "Delete some first, or export fewer.")

            # Planned on the loop, with no await between the limit check and the last
            # name reserved; the shards are written after, off it, and the index saved last.
            jobs, skipped, unrated, declared = [], [], [], []
            for name, p_data in profiles.items():
                local_name = self._generate_unique_local_name(user_id, name)
                valid, reason = self.cog.profile_manager._is_valid_profile_name(local_name)
                if not valid or not isinstance(p_data, dict):
                    skipped.append(f"- `{name[:40]}`: {reason or 'unreadable entry'}")
                    continue

                config = p_data.get("config") if isinstance(p_data.get("config"), dict) else {}
                prompts = p_data.get("prompts") if isinstance(p_data.get("prompts"), dict) else {}
                new_pid = self.cog.profile_manager._mint_pid(user_id, "A")
                config["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                # Not Allowed and Refused alone cross: dropping either would let the profile
                # run where it may not, and an export-import round trip must not launder a
                # refusal. Refused crosses as written, since claiming it gains nothing. Not
                # Allowed -- or a record one left behind (`was`) -- crosses as a hold for
                # rating: a passphrase file is anyone's to write, so it runs nowhere until
                # rated here. Any other verdict was made about another copy, perhaps on another
                # instance. Unrated runs the same and waits to be submitted before sharing. A
                # provider's hold crosses with whatever it rode on, for the same reason.
                rating = config.pop("content_rating", None)
                verdict = rating.get("verdict") if isinstance(rating, dict) else None
                hold = _carried_hold(rating) if isinstance(rating, dict) else {}
                if verdict == CONTENT_RATING_REFUSED:
                    config["content_rating"] = rating
                elif verdict == CONTENT_RATING_ADULT or (
                        isinstance(rating, dict) and rating.get("was") == CONTENT_RATING_ADULT):
                    config["content_rating"] = {**_held_for_rating(), **hold}
                    declared.append(local_name)
                elif hold:
                    config["content_rating"] = {"verdict": CONTENT_RATING_UNRATED, **hold}
                elif verdict == CONTENT_RATING_GENERAL:
                    unrated.append(local_name)

                ltm = p_data.get("ltm") if isinstance(p_data.get("ltm"), list) else []
                training = p_data.get("training") if isinstance(p_data.get("training"), list) else []
                # Newest last in both, as they are written. Memories are bounded per server
                # as they are filed (write_imported_ltm).
                jobs.append((new_pid, {"name": local_name, "config": config, "prompts": prompts, "child_bot": None},
                             ltm, training[-defaultConfig.LIMIT_TRAINING:]))
                personal[local_name] = new_pid

            try:
                # Under the lock: an erase running alongside would drop the index
                # entries this adds.
                async with _SHARD_WRITE_LOCK:
                    await asyncio.to_thread(self._write_imported_profiles, user_id, jobs)
            except BaseException:
                for _, profile, _, _ in jobs:
                    personal.pop(profile["name"], None)
                raise
            if jobs:
                self.cog.profile_manager._save_user_index(user_id, index)

            if jobs:
                lines = ["### 📥 Import Successful\nThe following profiles have been securely decrypted and added to your vault:"]
                lines += [f"- `{profile['name']}`" for _, profile, _, _ in jobs]
            else:
                lines = ["Nothing was imported."]
            if unrated:
                lines.append(f"-# Content ratings do not carry over: submit "
                             f"{', '.join(f'`{n}`' for n in unrated)} again before sharing.")
            if declared:
                lines.append(f"-# {', '.join(f'`{n}`' for n in declared)} came in rated Not Allowed, "
                             "so it runs only once it is rated again here.")
            if skipped:
                lines.append("**Not imported:**")
                lines += skipped
            await interaction.followup.send(embed=text_embed("\n".join(lines)), ephemeral=True)

        except ValueError as ve:
            await interaction.followup.send(embed=text_embed(f"❌ **Import Rejected:** {ve}"), ephemeral=True)
        except Exception as e:
            await interaction.followup.send(embed=text_embed(f"❌ **Import Failed:** An unexpected error occurred: {suppress_link_previews(str(e))}"), ephemeral=True)

    def _write_imported_profiles(self, user_id: int, jobs: List[Tuple[str, Dict[str, Any], list, list]]):
        """Writes each (pid, profile, ltm, training). Blocking: run it in a thread.

        All or nothing: a failure removes what this call wrote, which a rebuild would
        otherwise adopt as profiles nobody asked for.
        """
        written, memory_files = [], {}
        try:
            for pid, profile, ltm, training in jobs:
                p_dir = os.path.join(USERS_DIR, str(user_id), "profiles", pid)
                written.append(p_dir)
                self.cog.profile_manager._save_profile_by_pid(user_id, pid, profile)
                if ltm:
                    memory_files.update(write_imported_ltm(p_dir, ltm, self.cog.fernet))
                if training:
                    IOManager.write_json_gzip(training, os.path.join(p_dir, "training.json.gz"), self.cog.fernet)
            if memory_files:   # shards first, index second
                self.cog.memory_manager.index_files(memory_files)
        except BaseException:
            for p_dir in written:
                shutil.rmtree(p_dir, ignore_errors=True)
            raise

    async def _execute_privacy_export(self, user_id: int, interaction: discord.Interaction):
        user_id_str = str(user_id)
        user_dir = os.path.join(self.cog.USERS_DIR, user_id_str)
        
        if not os.path.exists(user_dir):
            await interaction.followup.send(embed=text_embed("No data found for your account."), ephemeral=True)
            return

        def decrypt_payload(data):
            if isinstance(data, dict):
                return {k: decrypt_payload(v) for k, v in data.items() if k not in _VECTOR_KEYS}
            elif isinstance(data, list):
                return[decrypt_payload(i) for i in data]
            elif isinstance(data, str):
                if data.startswith("gAAAAA"):
                    return self.cog.storage_manager._decrypt_data(data)
                return data
            else:
                return data

        def make_zips(temp_d) -> List[str]:
            """Zips of everything, each within one upload and each opening on its own."""
            limit = discord.utils.DEFAULT_FILE_SIZE_LIMIT_BYTES
            paths, archive, used = [], None, 0

            def add(name: str, payload: bytes):
                nonlocal archive, used
                # Its size compressed, and its two headers.
                cost = len(zlib.compress(payload)) + 2 * len(name.encode()) + 128
                # shortcut: a single file over the limit fails to send; none comes near it
                if archive is None or used + cost > limit:
                    if archive:
                        archive.close()
                    paths.append(os.path.join(temp_d, f"{len(paths) + 1}.zip"))
                    archive, used = zipfile.ZipFile(paths[-1], "w", zipfile.ZIP_DEFLATED), 0
                archive.writestr(name, payload)
                used += cost

            for root, _dirs, files in os.walk(user_dir):
                for file in files:
                    src_file = os.path.join(root, file)
                    name = os.path.relpath(src_file, user_dir)

                    if file.endswith('.json.gz'):
                        is_encrypted = file != 'child_bot.json.gz'
                        data = self.cog.storage_manager._load_json_gzip(src_file, encrypted=is_encrypted)
                        if data is not None:
                            decrypted_data = decrypt_payload(data)
                            if os.path.basename(root) == "ltm":
                                decrypted_data = exported_ltm(decrypted_data)
                            add(name[:-3], json.dumps(decrypted_data, option=json.OPT_INDENT_2))

                    elif file.endswith('.json') or file.endswith('.txt'):
                        with open(src_file, 'rb') as f:
                            payload = f.read()
                        # The index keeps its catalogue sealed inside plaintext JSON.
                        if file == 'index.json':
                            index = IOManager.read_json(src_file)
                            if isinstance(index, dict) and "catalogue" in index:
                                index["catalogue"] = self.cog.profile_manager._open_catalogue(index["catalogue"])
                                payload = json.dumps(index, option=json.OPT_INDENT_2)
                        add(name, payload)

                    elif file.endswith('.bin'):
                        # Voice recordings and spoken consent, sealed audio. Exported as the
                        # plain file under its own name; the record beside it gives the type.
                        audio = IOManager.read_blob(src_file, self.cog.fernet)
                        if audio is not None:
                            add(name, audio)

            # Kept outside their folder, so added here: never the key or its hash.
            subscription = self.cog.subscriptions.export_row(user_id)
            if subscription:
                add("subscription.json", json.dumps(subscription, option=json.OPT_INDENT_2))

            if archive:
                archive.close()
            return paths

        # Everything in it is decrypted, so it goes however this ends.
        with tempfile.TemporaryDirectory() as temp_d:
            try:
                paths = await asyncio.to_thread(make_zips, temp_d)
            except Exception as e:
                print(f"Privacy export for {user_id} failed: {e!r}")
                await interaction.followup.send(embed=text_embed(
                    "❌ Your data couldn't be exported. Try again later."), ephemeral=True)
                return
            if not paths:
                await interaction.followup.send(embed=text_embed("No data found for your account."), ephemeral=True)
                return
            try:
                total = len(paths)
                for number, path in enumerate(paths, start=1):
                    part = "" if total == 1 else f"_{number}of{total}"
                    if number == 1:
                        text = ("Here is your complete data export. This archive contains your profiles, API keys and memory data in unencrypted, uncompressed JSON format, and your voice recordings as plain audio (`.bin`). The numbers memories and training examples are searched by are left out. Keep it safe: your API keys are in it unencrypted.")
                        if total > 1:
                            text += f"\n-# It is split into {total} zips, each of which opens on its own."
                    else:
                        text = f"Part {number} of {total}."
                    file = discord.File(path, filename=f"privacy_export_{user_id_str}{part}.zip")
                    await interaction.followup.send(embed=text_embed(text), file=file, ephemeral=True)
            except Exception as e:
                await interaction.followup.send(embed=text_embed(f"Failed to send export file: {suppress_link_previews(str(e))}"), ephemeral=True)

    async def _delete_designed_voices(self, user_id: int) -> bool:
        """Deletes the designed voices set on this account's own profiles from Google, with
        their own keys, while both still exist. False when one may be left there.

        shortcut: only the voice a profile holds now, and only under the name it was designed
        as, so a redesigned or renamed one stays; record ids at design time if that matters.
        """
        def _gather():
            index = self.cog.profile_manager._get_user_index(user_id)
            voices = {}
            for category in ("personal", "system"):
                for name in index.get(category) or {}:
                    config = self.cog.profile_manager._get_profile_config(user_id, name, False) or {}
                    voice = str(config.get("speech_voice") or "").removeprefix(GOOGLE_VOICE_PREFIX)
                    if voice.startswith("voice_"):   # a designed one (`voice_id_of`)
                        voices.setdefault(voice, name[:100])
            data = self.cog.storage_manager._get_user_keys_data(user_id)
            keys = [self.cog.storage_manager._key_in_slot(user_id, slot_id, data)
                    for slot_id, slot in (data.get("slots") or {}).items() if slot.get("provider") == "gemini"]
            return voices, [k for k in keys if k]

        try:
            voices, keys = await asyncio.to_thread(_gather)
        except Exception as e:
            print(f"Account deletion for {user_id}: designed voices not read ({e!r})")
            return False
        gone = True
        for voice_id, name in voices.items():
            outcome = "absent"
            for key in keys:
                try:
                    outcome = await asyncio.wait_for(delete_designed_voice(key, voice_id, name), 20)
                except Exception as e:
                    print(f"Account deletion for {user_id}: a designed voice not deleted ({e!r})")
                if outcome != "absent":
                    break
            gone = gone and outcome != "absent"
        return gone

    async def _execute_account_deletion(self, user_id: int, interaction: discord.Interaction):
        user_id_str = str(user_id)

        # 0. Stop the billing first: once the record is gone, nothing here could find it.
        try:
            await self.cog.subscriptions.cancel_payments(user_id)
        except StripeError as e:
            print(f"Account deletion: could not cancel {user_id}'s subscription: {e}")
            await interaction.followup.send(embed=text_embed(
                "❌ Your MimicAI subscription couldn't be cancelled, so nothing was deleted. "
                "Try again later, or cancel it first: `/settings` → API Keys → MimicAI "
                "Subscription → **Manage**."), ephemeral=True)
            return

        # 1. Shutdown Child Bots
        child_bots_to_kill = [bot_id for bot_id, data in self.cog.child_bots.items() if str(data.get("owner_id")) == user_id_str]
        for bot_id in child_bots_to_kill:
            await self.cog.manager_queue.put({"action": "shutdown_bot", "bot_id": bot_id})
            bot = self.cog.child_bots.pop(bot_id, None) or {}
            self.cog.child_bots_by_owner_profile.pop((user_id, bot.get("profile_name")), None)

        # Screens opened before now are refused from here on (`BlockedGuard`): one press on an
        # old /settings screen wrote the account's folder back.
        self.cog.deleted_accounts[user_id] = discord.utils.utcnow()

        # Before the profiles naming them and the keys that reach them go.
        voices_gone = await self._delete_designed_voices(user_id)

        guild_ids = [g.id for g in self.cog.bot.guilds]
        failed: List[str] = []

        def _scrub():  # Every step writes a file, one of them a whole tree.
            def step(what: str, work):
                # One failing must not cost the rest: the billing is already cancelled.
                try:
                    work()
                except Exception as e:
                    print(f"Account deletion for {user_id}: {what} not removed ({e!r})")
                    if what not in failed:
                        failed.append(what)

            def unpublish():
                pids = [d["id"] for d in self.cog.library._iter_public_entries(user_id, include_orphaned=True)]
                for pid in pids:
                    self.cog.public_profiles.pop(pid, None)
                if pids:
                    self.cog.library._save_public_index()

            def unassign_keys(gid: int):
                idx = self.cog.server_manager._get_server_index(str(gid))
                changed = False
                for prov in list(idx.get("assigned_keys", {}).keys()):
                    if idx["assigned_keys"][prov].get("user_id") == user_id:
                        del idx["assigned_keys"][prov]
                        self.cog.server_key_pointers.pop((gid, prov), None)
                        changed = True
                # And the old record of which profile they had active in each channel.
                if (idx.get("user_active_profiles") or {}).pop(user_id_str, None) is not None:
                    changed = True
                if changed:
                    self.cog.server_manager._save_server_index(str(gid), idx)

            # Each borrow named to its borrower, while the borrow index still knows who
            # holds them: forget it first and only the daily sweep could find them.
            ended: list = []

            def end_borrows():
                index = self.cog.profile_manager._get_user_index(user_id)
                for category in ("personal", "system"):
                    for pid in (index.get(category) or {}).values():
                        ended.extend(self.cog.sharing._end_borrows(user_id, pid, "deleted"))

            def delete_folder():
                user_dir = os.path.join(self.cog.USERS_DIR, user_id_str)
                if os.path.exists(user_dir):
                    shutil.rmtree(user_dir, ignore_errors=True)
                    if os.path.exists(user_dir):
                        raise OSError("files left behind")

            def withdraw_shares():   # offers of theirs waiting in other people's folders
                for recipient in list(self.cog.profile_shares):
                    self.cog.sharing._drop_pending_shares(
                        int(recipient), lambda s: s.get("sharer_id") == user_id)

            step("your Public Library listings", unpublish)
            for gid in guild_ids:
                step("your server records", lambda: unassign_keys(gid))
            step("borrows of your profiles", end_borrows)
            step("some of your files", delete_folder)
            # The rmtree never writes their index.json, so the reconcile in
            # _save_user_index cannot fire: both directions would survive.
            step("your borrow records", lambda: self.cog.borrows._borrow_index_drop_user(user_id))
            # Their ticket files went with the tree.
            step("your ticket records", lambda: self.cog.tickets.drop_user(user_id))
            # Outside the tree. Its key, which nothing names any more, goes on the next sweep.
            step("your subscription record", lambda: self.cog.subscriptions.drop_user(user_id))
            # Their memory files, which the who-said-what index points at.
            step("your memory records", lambda: self.cog.memory_manager.drop_owner_from_people(user_id))
            step("your review list entries", lambda: self.cog.content_rating.drop_owner_refusals(user_id))
            step("your seats in saved setups", lambda: self.cog.session_manager.drop_owner_from_setups(user_id))
            step("profiles you offered to others", withdraw_shares)
            return ended
        ended = await asyncio.to_thread(_scrub)

        # Deliberately not touched: data/mod/blacklist.json. An enforcement record is
        # about the account, not owned by it, and a ban that a user can lift by deleting
        # and re-creating their profiles is not a ban. Privacy Policy 5 says so.

        # 5. Remove from In-Memory Dicts
        self.cog.user_indices.pop(user_id_str, None)
        self.cog.user_appearances.pop(user_id_str, None)
        self.cog.profile_shares.pop(user_id_str, None)
        
        keys_to_del_cache = [k for k in self.cog.decrypted_key_cache.keys() if k[0] == user_id]
        for k in keys_to_del_cache:
            self.cog.decrypted_key_cache.pop(k, None)
        
        # 6. Cancel/Delete active global chat sessions
        keys_to_del = [k for k in self.cog.global_chat_sessions.keys() if isinstance(k, tuple) and len(k) == 3 and k[0] == 'global' and k[1] == user_id]
        for k in keys_to_del:
            self.cog.global_chat_sessions.pop(k, None)
            self.cog.session_last_accessed.pop(k, None)

        # 7. Their seats and their borrowers' seats, now: their index is gone from memory
        # above, so every one of their profiles reads as missing.
        try:
            await self.cog.session_manager.drop_missing_seats({user_id} | {borrower for borrower, _ in ended})
        except Exception as e:   # the next message in each channel drops them
            print(f"Account deletion for {user_id}: seats not dropped ({e!r})")

        if failed:
            text = (f"⚠️ Your account was only partly deleted. Not removed: {', '.join(failed)}. Press "
                    "**Delete My Account** again, and tell the instance owner if this comes back.")
        else:
            text = "Account Deleted. All your profiles, memories, and settings have been permanently erased from this instance."
        if not voices_gone:
            text += (" A voice you designed may still be in your Google project: Google removes it after "
                     "a year unused.")
        await interaction.followup.send(embed=text_embed(text), ephemeral=True)

    def _generate_unique_local_name(self, user_id: int, original_name: str) -> str:
        """The source's own name, else the first free `name-2`, `name-3`..., cut to
        `_is_valid_profile_name`'s 20 characters."""
        index = self.cog.profile_manager._get_user_index(user_id)
        taken = set(index.get("personal", [])) | set(index.get("borrowed", []))
        base = original_name.lower().strip()[:20]
        name, counter = base, 1
        while name in taken:
            counter += 1
            suffix = f"-{counter}"
            name = base[:20 - len(suffix)] + suffix
        return name
