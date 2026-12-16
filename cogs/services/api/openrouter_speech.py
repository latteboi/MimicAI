"""The OpenRouter speech adapter.

`POST /api/v1/audio/speech` answers with the audio itself rather than JSON, so the body is
written to a file as it arrives and the caller gets a path, as on every other media path. PCM
is asked for, and wrapped as a WAV at the rate and channel count the answer's Content-Type
states (`audio/pcm;rate=24000;channels=1`). Neither is ever guessed: a model that refuses
PCM, or does not label it, is asked again for MP3. A host may ignore the request, so any
other file is named for the type it is labelled with.

What is sent differs from the Google adapter in three ways. The reply goes alone, without the
Director's Desk, and without audio tags (bar `_AUDIO_TAG_MODELS`) or stand-alone actions: most
of these models read `input` aloud word for word, headings and all. The
voice has to be one the model lists, which differs per model -- see `_voice_for`. And a model
whose host clones voices is sent the profile's voice sample in place of a preset voice,
spliced into the body as it streams like every other file this bot sends a provider.

`data_collection` is the server's data policy and goes out as `provider.data_collection`.
`APIService._instantiate_model` also refuses a model with no host known to avoid training.
"""

import asyncio
import os
import tempfile
from typing import Awaitable, Callable, Optional, Sequence

import httpx
import orjson as json

from ...utils.constants import (
    ERR_REASON_NO_AUDIO, ERR_REASON_NOTHING_TO_SPEAK, ERR_REASON_SPEECH_TIMED_OUT,
    GOOGLE_VOICE_PREFIX, OPENROUTER_DATA_POLICY_BLOCKED,
)
from ...utils.helpers import speakable_text
from ...utils.http_client import get_openrouter_client
from .google_rest import _pcm_file_to_wav
from .streaming import (
    _DOWNLOAD_CHUNK_BYTES, _FILE_BLOB_TOKEN, _aiter_streamed_body, _close_body_segments,
    _plan_streamed_body,
)

_SPEECH_URL = "https://openrouter.ai/api/v1/audio/speech"

#: Two minutes without a byte, as the Google client allows. synthesise_speech retries one
#: timeout per turn, and two of these have to fit inside the delivery watchdog.
_TIMEOUT = httpx.Timeout(120.0, connect=10.0)

#: The file suffix for each audio type a host may label its answer with. An answer labelled
#: anything else is taken to be the MP3 that was asked for.
_AUDIO_SUFFIXES = {
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav",
    "audio/wave": ".wav", "audio/ogg": ".ogg", "audio/opus": ".ogg", "audio/flac": ".flac",
    "audio/aac": ".aac", "audio/mp4": ".m4a", "audio/webm": ".webm",
}

#: A voice sample's type as the `format` its reference part names, where there is one.
_SAMPLE_FORMATS = {
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3",
    "audio/mp3": "mp3", "audio/ogg": "ogg", "audio/flac": "flac", "audio/mp4": "m4a",
    "audio/webm": "webm",
}

#: The longest transcript OpenRouter takes beside a voice sample.
_TRANSCRIPT_MAX = 10_000

#: The models that take audio tags in the text itself, so theirs are left in: Fish Audio S2
#: reads any description, Qwen Audio 3.0 a list of its own. Grok and MiniMax take tags too,
#: but spelt differently, and a tag in the wrong spelling is read out like any other.
_AUDIO_TAG_MODELS = ("fish-audio/s2", "qwen/qwen-audio-3")


def _voice_for(requested: Optional[str], offered: Optional[Sequence[str]]) -> Optional[str]:
    """The voice to send: the one asked for if the model lists it, else the model's first.

    A profile keeps one voice across models, so the one it stores is often another model's
    -- a Gemini voice on a Voxtral fallback. `offered` is None for a model the catalogue does
    not know, which is sent the voice as asked, there being nothing to check it against. A
    model that lists no voices is sent none, and no model a Google voice id: it names a
    voice only Google holds.
    """
    if (requested or "").startswith(GOOGLE_VOICE_PREFIX):
        requested = None
    if offered is None:
        return requested or None
    if not offered:
        return None
    if requested in offered:
        return requested
    by_lower = {voice.lower(): voice for voice in offered}
    return by_lower.get((requested or "").lower(), offered[0])


class _NoPCM(Exception):
    """No PCM that can be played from this model; MP3 is asked for instead."""


def _pcm_format(content_type: str) -> Optional[tuple]:
    """(rate, channels) as a PCM Content-Type states them, or None where it does not."""
    params = dict(part.strip().split("=", 1) for part in content_type.lower().split(";")[1:]
                  if "=" in part)
    rate, channels = params.get("rate", ""), params.get("channels", "")
    if not (rate.isdecimal() and channels in ("1", "2") and 8000 <= int(rate) <= 192000):
        return None
    return int(rate), int(channels)


def _remove(path: Optional[str]) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


class OpenRouterSpeechModel:
    def __init__(self, model_name: str, api_key: str, voices: Optional[Sequence[str]] = None,
                 clones: bool = False, data_collection: Optional[str] = None):
        self.model_name = model_name.replace("OPENROUTER/", "")
        self.api_key = api_key
        #: The voices the speech catalogue lists for this model, or None when it does not
        #: list the model.
        self.voices = tuple(voices) if voices is not None else None
        #: Whether the catalogue lists a host of this model that takes a voice sample.
        self.clones = clones
        self.data_collection = data_collection

    async def synthesise(self, transcript: str, directed_prompt: Optional[str] = None,
                         voice_name: Optional[str] = None, temperature: float = 1.0,
                         voice_sample: Optional[Callable[[], Awaitable[Optional[dict]]]] = None,
                         max_bytes: Optional[int] = None, speed: Optional[float] = None,
                         language_code: Optional[str] = None, style: Optional[str] = None) -> str:
        """The path of an audio file of `transcript` spoken; the caller owns the file.

        `voice_sample` decrypts the profile's sample to a temp file. It is called only for a
        model that clones, and the file is removed here once the request is done. `speed` is
        sent as given, and a host that does not support it ignores it.
        `directed_prompt`, `style`, `temperature`, `max_bytes` and `language_code` are the
        Google adapter's and go unused: the speech endpoint takes no such fields.
        """
        text = speakable_text(transcript, keep_tags=self.model_name.lower().startswith(_AUDIO_TAG_MODELS))
        if not text:
            # Raised before a request exists, and not retried: a fallback would be handed
            # the same empty reply.
            error = Exception("OpenRouter speech: the reply has nothing to say aloud")
            error.formatted_reason = ERR_REASON_NOTHING_TO_SPEAK
            error.retryable = False
            raise error

        sample = await voice_sample() if (voice_sample and self.clones) else None
        try:
            try:
                return await self._request(text, voice_name, sample, speed, "pcm")
            except _NoPCM as e:
                print(f"OpenRouter speech: {self.model_name} gave no usable PCM ({e}); asking for MP3.")
                return await self._request(text, voice_name, sample, speed, "mp3")
        finally:
            if sample:
                _remove(sample.get("path"))

    async def _request(self, text: str, voice_name: Optional[str], sample: Optional[dict],
                       speed: Optional[float], response_format: str) -> str:
        payload = {"model": self.model_name, "input": text, "response_format": response_format}
        if speed:
            payload["speed"] = speed
        if self.data_collection:
            payload["provider"] = {"data_collection": self.data_collection}
        if sample:
            # A cloned voice takes the place of a preset one rather than competing with it.
            audio = {"data": f"data:{sample['mime_type']};base64,{_FILE_BLOB_TOKEN.format(0)}"}
            if _SAMPLE_FORMATS.get(sample["mime_type"]):
                audio["format"] = _SAMPLE_FORMATS[sample["mime_type"]]
            references = [{"type": "input_audio", "input_audio": audio}]
            if sample.get("transcript"):
                references.append({"type": "text", "text": sample["transcript"][:_TRANSCRIPT_MAX]})
            payload["input_references"] = references
        else:
            voice = _voice_for(voice_name, self.voices)
            if voice:
                payload["voice"] = voice
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        segments = None
        if sample:
            # Explicit Content-Length keeps httpx off chunked encoding, as in OpenRouterModel.
            segments, content_length = _plan_streamed_body(payload, [sample["path"]])
            body = _aiter_streamed_body(segments)
            headers["Content-Length"] = str(content_length)
        else:
            body = json.dumps(payload)
        payload.clear()

        path = None
        written = 0
        try:
            async with get_openrouter_client().stream(
                    "POST", _SPEECH_URL, content=body, headers=headers, timeout=_TIMEOUT) as response:
                labelled = response.headers.get("content-type", "")
                content_type = labelled.split(";", 1)[0].strip().lower()
                # A refusal is a small JSON body, sometimes under a 200. Anything else under
                # a 200 is the audio, whatever type its host labels it.
                if response.status_code != 200 or content_type == "application/json":
                    detail = (await response.aread()).decode("utf-8", "replace")
                    error = Exception(f"OpenRouter API Error {response.status_code}: {detail}")
                    # Said plainly, and carried whole: _format_api_error cuts at 80 characters.
                    if "data policy" in detail.lower():
                        error.formatted_reason = OPENROUTER_DATA_POLICY_BLOCKED
                    # shortcut: any 400 is taken for a refused format, as hosts word it
                    # differently; narrow this once their refusals have been seen.
                    elif response_format == "pcm" and (
                            response.status_code == 400 or "response_format" in detail):
                        raise _NoPCM(detail[:200])
                    raise error
                pcm = None
                if content_type == "audio/pcm":
                    pcm = _pcm_format(labelled)
                    if pcm is None:
                        raise _NoPCM(f"labelled {labelled!r}")
                fd, path = tempfile.mkstemp(
                    suffix=".pcm" if pcm else _AUDIO_SUFFIXES.get(content_type, ".mp3"))
                with os.fdopen(fd, "wb") as out:
                    async for chunk in response.aiter_bytes(_DOWNLOAD_CHUNK_BYTES):
                        out.write(chunk)
                        written += len(chunk)
        except (httpx.ReadTimeout, httpx.WriteTimeout) as e:
            # Not retried here: the audio may already have been generated and billed.
            # synthesise_speech allows a turn one retry after a timeout, across both models.
            _remove(path)
            error = Exception(f"OpenRouter speech: {self.model_name} timed out")
            error.formatted_reason = ERR_REASON_SPEECH_TIMED_OUT
            error.timed_out = True
            raise error from e
        except httpx.RequestError as e:
            _remove(path)
            raise Exception(f"OpenRouter Network Error: {str(e) or type(e).__name__}")
        except BaseException:
            # CancelledError included, which is exactly when a half-written file would
            # otherwise be left behind.
            _remove(path)
            raise
        finally:
            if segments is not None:
                # A request refused before its body was read never exhausts the generator
                # that would otherwise close the sample's handle.
                _close_body_segments(segments)

        if not written:
            _remove(path)
            error = Exception(f"OpenRouter speech: {self.model_name} returned no audio.")
            error.formatted_reason = ERR_REASON_NO_AUDIO
            raise error
        if pcm:
            return await asyncio.to_thread(_pcm_file_to_wav, path, *pcm)
        return path
