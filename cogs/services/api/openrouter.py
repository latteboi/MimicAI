"""The OpenRouter adapter.

Images are referenced, never interpolated: a local file becomes a `_FILE_BLOB_TOKEN`
that `_plan_streamed_body` splices in as the request body streams.
"""

import asyncio
import base64
import hashlib
import os
import time
from typing import Any, Dict, List

import httpx
import orjson

from ...utils.constants import (
    DOCUMENT_MIME_TYPES, OPENROUTER_AUDIO_FORMATS, OPENROUTER_CALL_SECONDS,
    OPENROUTER_DATA_POLICY_BLOCKED, THINKING_BUDGET_MAX,
)
from ...utils.helpers import (
    refuse_unreadable_modality, resolve_openrouter_image_detail,
)
from ...utils.http_client import get_openrouter_client, get_shared_client
from .function_calls import (as_openai_tools, calls_forbidden, from_openrouter_message,
                             has_function_parts, openai_messages)
from .openrouter_endpoints import note_served
from .output_cap import output_cap, refused_output_cap
from .rest_view import _BlobRef, _RestView
from .streaming import (
    _FILE_BLOB_TOKEN, _aiter_streamed_body, _close_body_segments, _discard_staged,
    _plan_streamed_body, _stream_to_tempfile,
)


#: Models that answered a `top_p` with a 400 ("top_p is controlled by reasoning_effort for
#: this model", Mistral 5 Nano): not sent one again. Bounded as `output_cap._REFUSED` is.
_NO_TOP_P: set = set()


def _refused_top_p(model: str, status: int, detail: str) -> bool:
    """Whether a 400 is `model` refusing `top_p`; records it when so. The caller redoes the
    call once, and a recorded model is sent none -- so a retry cannot refuse it again."""
    if status != 400 or "top_p" not in (detail or ""):
        return False
    if model not in _NO_TOP_P and len(_NO_TOP_P) < 64:
        _NO_TOP_P.add(model)
    return model in _NO_TOP_P


#: Models that answered effort "none" with a 400 (reasoning is mandatory): sent "minimal".
_MUST_REASON: set = set()


def _refused_no_reasoning(model: str, status: int, detail: str) -> bool:
    """Whether a 400 is `model` refusing to have reasoning off; records it when so."""
    detail = (detail or "").lower()
    if status != 400 or "reasoning" not in detail or not (
            "mandatory" in detail or "cannot be disabled" in detail):
        return False
    if len(_MUST_REASON) < 64:
        _MUST_REASON.add(model)
    return model in _MUST_REASON


def _grounding_metadata(annotations):
    """A server tool's `url_citation` annotations in the shape of Google's
    groundingMetadata, so the Sources footer, `response_sources` and `grounding_sources`
    read them without learning which provider answered. None when nothing was cited.

    Chunks only, no supports: a supported segment becomes an inline **[n]** marker, and
    some hosts already write their citations into the text as links.
    """
    cited = [a.get("url_citation") for a in annotations or ()
             if isinstance(a, dict) and a.get("type") == "url_citation"]
    chunks = [{"web": {"uri": c["url"], "title": c.get("title")}}
              for c in cited if isinstance(c, dict) and c.get("url")]
    return {"grounding_chunks": chunks} if chunks else None


async def _read_events(response: httpx.Response, on_delta, started: float) -> dict:
    """A `stream: true` reply, assembled into the body the same call without it returns.

    `on_delta(text)` is called for every chunk that carries something the model made:
    its text, or "" for reasoning or a call. A role-only first chunk is not one, so a
    host that opens the stream and then sits on it still reads as stalled (`latency`).
    It returning true stops the reply there, as finished (a loop, `collapse_start`).

    Read to `[DONE]`: usage comes after the last content chunk, in a chunk of its own.
    A stream that ends without it was cut off, and fails as the dropped call it is.
    """
    text, reasoning, annotations, calls = [], [], [], {}
    body, choice = {}, {}
    stopped = False
    async for line in response.aiter_lines():
        # `: OPENROUTER PROCESSING` keepalives, blank separators.
        if not line.startswith("data:"):
            continue
        event = line[5:].strip()
        if event == "[DONE]":
            break
        chunk = orjson.loads(event)
        # An error after the 200 has nowhere else to go. Phrased as the body's own is.
        if chunk.get("error"):
            raise Exception(f"OpenRouter API Error: {chunk['error']}")
        for key in ("usage", "service_tier", "provider"):
            if chunk.get(key) is not None:
                body[key] = chunk[key]
        for c in (chunk.get("choices") or ())[:1]:
            for key in ("finish_reason", "native_finish_reason"):
                if c.get(key):
                    choice[key] = c[key]
            delta = c.get("delta") or {}
            annotations.extend(delta.get("annotations") or ())
            for part in delta.get("tool_calls") or ():
                # Fragments: the first names the call, the rest add to its arguments.
                slot = calls.setdefault(part.get("index", len(calls)),
                                        {"id": "", "function": {"name": "", "arguments": ""}})
                slot["id"] = part.get("id") or slot["id"]
                fn = part.get("function") or {}
                slot["function"]["name"] = fn.get("name") or slot["function"]["name"]
                args = fn.get("arguments")
                if isinstance(args, str):
                    slot["function"]["arguments"] += args
                elif args:
                    slot["function"]["arguments"] = args
            said, thought = delta.get("content") or "", delta.get("reasoning") or ""
            text.append(said)
            reasoning.append(thought)
            if said or thought or delta.get("tool_calls"):
                stopped = bool(on_delta(said))
        if stopped:
            break  # finish_reason reads as STOP when the host never sent one
    else:
        raise Exception(f"OpenRouter Network Error: the stream stopped after "
                        f"{time.monotonic() - started:.0f}s")
    choice["message"] = {"content": "".join(text), "reasoning": "".join(reasoning),
                         "tool_calls": [calls[i] for i in sorted(calls)],
                         "annotations": annotations}
    body["choices"] = [choice]
    return body


def _mark_cache_breakpoints(messages: List[dict]) -> None:
    """Claude caches only up to a block marked `cache_control`; the other models OpenRouter
    serves cache by themselves. Two marks: the system instruction, which survives a step of
    the history window, and the last message before the final one. Not the final one: it
    carries the turn context, so a prefix ending there is never sent twice. A request reads
    back up to ~20 blocks for a prefix an earlier mark wrote, so the last call's mark is the hit.
    OpenRouter's top-level `cache_control` marks the last block, which is the never-repeated one."""
    marks = [0] if messages and messages[0]["role"] == "system" else []
    marks += [i for i in range(len(messages) - 2, 0, -1)
              if messages[i]["role"] in ("user", "assistant") and messages[i].get("content")][:1]
    for i in marks:
        body = messages[i]["content"]
        if isinstance(body, str):
            messages[i]["content"] = [{"type": "text", "text": body, "cache_control": {"type": "ephemeral"}}]
        elif texts := [p for p in body if p.get("type") == "text"]:
            texts[-1]["cache_control"] = {"type": "ephemeral"}


def _session_id(system_instruction: str) -> str:
    """The conversation, for OpenRouter's sticky routing. Left to itself it pins a host only
    after it has seen a cache hit, and tells conversations apart by the system message plus
    the first message after it -- which every step of the history window replaces, so the
    calls after a step could each land on a host holding nothing. Named, it pins from the
    first reply. The name is the instruction ahead of the synopsis: who is speaking and
    where, the part a step and a compaction pass both leave alone. A digest of it, so no
    prompt text travels as an id."""
    head = system_instruction.partition("<session_synopsis>")[0]
    return hashlib.sha256(head.encode()).hexdigest()[:32]


class OpenRouterThoughtResponse:
    """One reply, in the attribute surface GoogleRESTResponse presents.

    Module-level, and holding no reference to itself: a class built inside the call, or
    `self.raw = self`, leaves each reply (and the parsed body it closed over) to the cyclic
    collector instead of freeing it when the last reader lets go.
    """

    def __init__(self, content, reasoning, finish_reason, input_toks, output_toks,
                 billed_cost=None, served_tier=None, served_by=None,
                 function_calls=None, cached_toks=0, native_finish_reason=None,
                 annotations=None):
        self.text = content
        #: Normalised the same way GoogleRESTResponse normalises its own,
        #: so a dispatcher never branches on which provider answered.
        self.function_calls = function_calls or []
        self.thought = reasoning or ""
        self.input_tokens = input_toks
        self.output_tokens = output_toks
        #: The part of `input_tokens` the host served from its prefix cache.
        self.cached_tokens = cached_toks
        self.reasoning_tokens = int(len(self.thought) / 3.8) if self.thought else 0
        #: What OpenRouter says it charged, and which tier served it. The
        #: gateway returns both unasked. Kept as None when absent rather
        #: than defaulted to 0.0, because a turn that reported no cost and
        #: a turn that genuinely cost nothing are different facts and
        #: `/audit` labels them differently.
        self.billed_cost = billed_cost
        self.service_tier = served_tier
        #: The host OpenRouter says served it ("Google AI Studio"), which
        #: is the only evidence a pin was honoured rather than fallen past.
        self.served_by = served_by

        # One _RestView in place of four throwaway classes per response:
        # it presents the same candidates[0].content.parts[].text surface
        # and gives finish_reason its .name through _EnumStr.
        self.candidates = [_RestView({
            'content': {'parts': [{'text': content}]},
            'finish_reason': finish_reason,
            # The host's own, which `finish_reason` normalises away: Google's
            # PROHIBITED_CONTENT reads as a bare "content_filter" without it.
            'native_finish_reason': native_finish_reason,
            'grounding_metadata': _grounding_metadata(annotations),
        })]

    @property
    def raw(self):
        """GoogleRESTResponse keeps its candidates under `.raw` as well, and that is
        where every reader of citations looks."""
        return self

    def __bool__(self): return True


class OpenRouterModel:
    def __init__(self, model_name, api_key, system_instruction=None, thinking_params=None,
                 image_detail=None, media_resolution=None, data_collection=None, endpoint=None,
                 tools=None, server_tools=None, **kwargs):
        self.model_name = model_name.replace("OPENROUTER/", "").replace("GOOGLE/", "")
        self.api_key = api_key
        self.system_instruction = system_instruction
        self.thinking_params = thinking_params or {} # [NEW]
        #: What a non-Gemini model is sent for the media-resolution setting: the OpenAI-compatible
        #: per-part `detail` hint, "low" or "high". None means send nothing and let the route
        #: decide. A Gemini model is sent `media_resolution` instead (below), in Google's enum.
        self.image_detail = image_detail
        self.media_resolution = media_resolution
        #: An endpoint tag this model is pinned to (`google-vertex/global/priority`), or
        #: None. Resolved per model by `_instantiate_model` -- see
        #: resolve_openrouter_endpoint.
        self.endpoint = endpoint
        #: "deny" keeps the request off hosts that may train on prompts; None sends no
        #: preference. Decided by the model factory from the data policy the request
        #: answers to -- a server's, or a Global Chat's -- see cogs/utils/data_policy.
        self.data_collection = data_collection
        #: Function declarations in the neutral spelling, or None. Google's native tools
        #: never reach here as functions -- no host implements one named "google_search",
        #: and every host would try to call it.
        self.tools = tools
        #: OpenRouter's own tools (`openrouter:web_search`, `openrouter:web_fetch`), sent
        #: as they are and run on OpenRouter's side: the model gets the result, and we
        #: get the reply and its citations. See OPENROUTER_SERVER_TOOLS.
        self.server_tools = server_tools or []

    @property
    def _is_gemini(self) -> bool:
        return self.model_name.startswith("google/gemini")

    async def generate_content_async(self, contents, generation_config=None, safety_settings=None, stream_state=None):
        messages = []
        # Local files referenced by the payload. Their base64 is spliced in while
        # the body streams (see _plan_streamed_body) rather than interpolated into
        # it here: OpenRouter needs the bytes inline, but nothing needs five copies
        # of them in the heap at once.
        blob_files: List[str] = []
        # The subset of `blob_files` this call downloaded, and so owns. A local path the
        # caller handed in -- a generated image the round still needs -- is not ours to
        # delete. Mirrors the same pair in the Ollama adapter.
        staged_files: List[str] = []
        if self.system_instruction:
            messages.append({"role": "system", "content": self.system_instruction})

        try:
            await self._collect_parts(contents, messages, blob_files, staged_files)
        except BaseException:
            _discard_staged(staged_files)
            raise

        if self.image_detail and not (self._is_gemini and self.media_resolution):
            for message in messages:
                body = message.get("content")
                if not isinstance(body, list):
                    continue
                for part in body:
                    if part.get("type") == "image_url":
                        part["image_url"]["detail"] = self.image_detail

        if self.model_name.startswith("anthropic/"):
            _mark_cache_breakpoints(messages)

        return await self._dispatch(contents, messages, blob_files, staged_files,
                                    generation_config, safety_settings, stream_state)

    async def _collect_parts(self, contents, messages, blob_files: List[str],
                             staged_files: List[str]) -> None:
        """Turns `contents` into OpenAI-shaped messages, appended to `messages`.

        Split out of `generate_content_async` so that a part this adapter cannot send --
        an ogg, a video -- can raise from inside the loop and still have its predecessors'
        staged files cleaned up by the caller.
        """
        for content in contents:
            if isinstance(content, str):
                content = {'role': 'user', 'parts': [content]}

            role = "assistant" if content.get('role', 'user') == "model" else "user"

            # A tool loop's bookkeeping does not fit the content-part shape: OpenAI
            # carries a call on the assistant *message* and each result as a message of
            # its own, so this turn becomes one or more whole messages rather than a
            # list of parts. Handled before the parts loop so the two cannot interleave.
            raw_parts = content.get('parts', [])
            if has_function_parts(raw_parts):
                spoken = "".join(p for p in raw_parts if isinstance(p, str))
                messages.extend(openai_messages(raw_parts, spoken))
                continue

            message_parts = []

            for p in content.get('parts', []):
                if isinstance(p, str) and p.strip():
                    message_parts.append({"type": "text", "text": p})
                elif isinstance(p, dict) and 'mime_type' in p and 'data' in p:
                    mime_type = p['mime_type']
                    if mime_type.startswith("image/"):
                        try:
                            b64_data = base64.b64encode(p['data']).decode('utf-8')
                            data_uri = f"data:{mime_type};base64,{b64_data}"
                            message_parts.append({"type": "image_url", "image_url": {"url": data_uri}})
                        except Exception as e:
                            print(f"Error encoding image for OpenRouter: {e}")
                elif hasattr(p, 'inline_data') and p.inline_data:
                    mime_type = p.inline_data.mime_type
                    if mime_type.startswith("image/"):
                        try:
                            value = p.inline_data.data
                            if isinstance(value, _BlobRef):
                                token = _FILE_BLOB_TOKEN.format(len(blob_files))
                                blob_files.append(value.path)
                                message_parts.append({"type": "image_url", "image_url": {
                                    "url": f"data:{mime_type};base64,{token}"}})
                            else:
                                b64_data = base64.b64encode(value).decode('utf-8')
                                data_uri = f"data:{mime_type};base64,{b64_data}"
                                message_parts.append({"type": "image_url", "image_url": {"url": data_uri}})
                        except Exception as e:
                            print(f"Error encoding legacy image for OpenRouter: {e}")
                elif isinstance(p, dict) and 'url' in p:
                    mime_type = p.get('mime_type', 'image/png')
                    url = p['url']
                    if mime_type.startswith("image/"):
                        if url.startswith(('http://', 'https://')) or url.startswith('data:'):
                            message_parts.append({"type": "image_url", "image_url": {"url": url}})
                        elif os.path.exists(url):
                            try:
                                token = _FILE_BLOB_TOKEN.format(len(blob_files))
                                blob_files.append(url)
                                message_parts.append({"type": "image_url", "image_url": {
                                    "url": f"data:{mime_type};base64,{token}"}})
                            except Exception as e:
                                print(f"Error referencing local image for OpenRouter: {e}")
                    elif mime_type.startswith("audio/"):
                        # `input_audio` carries the bytes themselves -- there is no URL
                        # form of it, which is why audio alone is staged to disk here
                        # while a remote image is handed over as a link. An unsendable
                        # format raises rather than being dropped -- see
                        # helpers.refuse_unreadable_modality for why that is the fix.
                        audio_format = OPENROUTER_AUDIO_FORMATS.get(mime_type)
                        if not audio_format:
                            refuse_unreadable_modality(mime_type)
                        path = await self._stage_blob(url, staged_files)
                        blob_files.append(path)
                        message_parts.append({"type": "input_audio", "input_audio": {
                            "data": _FILE_BLOB_TOKEN.format(len(blob_files) - 1),
                            "format": audio_format}})
                    elif mime_type in DOCUMENT_MIME_TYPES:
                        path = await self._stage_blob(url, staged_files)
                        blob_files.append(path)
                        message_parts.append({"type": "file", "file": {
                            "filename": os.path.basename(url.split("?", 1)[0]) or "document.pdf",
                            "file_data": f"data:{mime_type};base64,{_FILE_BLOB_TOKEN.format(len(blob_files) - 1)}"}})
                    else:
                        # Video, and anything else that reached a media part. OpenRouter
                        # has no content part for it on any model, so there is nothing to
                        # send and nothing for the gateway to refuse -- this has to be the
                        # refusal, or the turn goes out with the file silently missing and
                        # the character answers as if it had read one.
                        refuse_unreadable_modality(mime_type)

            if message_parts:
                if len(message_parts) == 1 and message_parts[0]["type"] == "text":
                    messages.append({"role": role, "content": message_parts[0]["text"]})
                else:
                    messages.append({"role": role, "content": message_parts})

    async def _stage_blob(self, url: str, staged_files: List[str]) -> str:
        """A local path for `url`, downloading it first when it is remote.

        A path this call created is recorded in `staged_files` so the caller unlinks it;
        one that was already local is not, because the round still owns it.
        """
        if url.startswith(('http://', 'https://')):
            path = await _stream_to_tempfile(url, get_shared_client())
            staged_files.append(path)
            return path
        if os.path.exists(url):
            return url
        raise Exception(f"OpenRouter could not read the attachment at {url}")

    async def _dispatch(self, contents, messages, blob_files: List[str], staged_files: List[str],
                        generation_config=None, safety_settings=None, stream_state=None):
        """Builds the request body around `messages` and makes the call.

        Given `stream_state`, a callable, the reply streams and each piece is handed to
        it (`_read_events`); the response returned is the same either way."""
        # Unset is not sent, as on Google: the model's own default, and Claude takes neither.
        temp = None
        top_p = None
        advanced = {}
        requested_cap = None
        include_thoughts = self.thinking_params.get("thinking_summary_visible") == "on"

        if isinstance(generation_config, dict):
            temp = generation_config.get("temperature")
            top_p = generation_config.get("top_p")
            advanced = generation_config.get("_advanced_params", {})
            requested_cap = generation_config.get("max_output_tokens")
            if generation_config.get("thinking_config"):
                include_thoughts = generation_config["thinking_config"].get("include_thoughts", include_thoughts)
        elif generation_config:
            temp = getattr(generation_config, 'temperature', None)
            top_p = getattr(generation_config, 'top_p', None)
            if hasattr(generation_config, '_advanced_params') and generation_config._advanced_params:
                advanced = generation_config._advanced_params
            if hasattr(generation_config, 'thinking_config') and generation_config.thinking_config:
                include_thoughts = generation_config.thinking_config.include_thoughts

        payload = {"model": self.model_name, "messages": messages}
        # Request-level, and validated against Google's enum on a Gemini route only: another
        # model ignores it, so it is not sent there.
        if self.media_resolution and self._is_gemini:
            payload["media_resolution"] = self.media_resolution
        # Ahead of the advanced splice, like the tier: an operator's own id wins.
        if self.system_instruction:
            payload["session_id"] = _session_id(self.system_instruction)
        if temp is not None:
            payload["temperature"] = temp
        if top_p is not None and self.model_name not in _NO_TOP_P:
            payload["top_p"] = top_p
        # See output_cap. Without one, OpenRouter checks the request's affordability
        # against the model's whole output ceiling rather than anything it will produce.
        # A caller's tighter cap (`max_output_tokens`) only ever lowers it.
        cap = output_cap(self.model_name)
        if cap:
            payload["max_tokens"] = min(cap, requested_cap) if requested_cap else cap

        declared = as_openai_tools(self.tools)
        if declared or self.server_tools:
            payload["tools"] = (declared or []) + self.server_tools
        # Only where functions are declared, as on Google: a server tool is not a call
        # the loop has to answer.
        if declared and calls_forbidden(generation_config):
            payload["tool_choice"] = "none"

        budget = int(self.thinking_params.get("thinking_budget", -1))
        level = self.thinking_params.get("thinking_level", "high").lower()

        if level == "none" and self.model_name in _MUST_REASON:
            level = "minimal"

        if budget > 0:
            payload["reasoning"] = {"exclude": not include_thoughts,
                                    "max_tokens": min(budget, THINKING_BUDGET_MAX)}
        elif level == "none":
            # Sent, not omitted: an absent field is the model's own default, and
            # DeepSeek V4.1 Flash thinks at high on it (measured 2026-11-20).
            payload["reasoning"] = {"effort": "none"}
        else:
            payload["reasoning"] = {"exclude": not include_thoughts, "effort": level}

        # A pin's tag names its tier. Fallbacks stay allowed: a pinned flex endpoint that
        # reports no capacity routes on at standard rates instead of failing the turn.
        # Set before the advanced splice, so an operator's own `provider` still wins.
        # Best is a callable, asked per request: this instance outlives one pick.
        endpoint, precisions = self.endpoint() if callable(self.endpoint) else (self.endpoint, None)
        if endpoint:
            payload["provider"] = {"order": [endpoint], "allow_fallbacks": True}
            if precisions:  # or a fallback could land on a 4-bit host
                payload["provider"]["quantizations"] = list(precisions)

        if advanced:
            payload.update(advanced)
        if self.model_name in _NO_TOP_P:
            payload.pop("top_p", None)
        sent_top_p = "top_p" in payload
        sent_no_reasoning = (payload.get("reasoning") or {}).get("effort") == "none"

        # After the advanced splice, and merged into whatever `provider` object that
        # carried, so no profile setting can reopen hosts the server's policy closed.
        if self.data_collection:
            provider = payload.get("provider")
            provider = dict(provider) if isinstance(provider, dict) else {}
            provider["data_collection"] = self.data_collection
            payload["provider"] = provider

        # After the splice too: the reply is read as events, so nothing may turn them off.
        if stream_state is not None:
            payload["stream"] = True

        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = "https://openrouter.ai/api/v1/chat/completions"

        # Named on every network error: a reply dropped within a second is a dead pooled
        # connection, one dropped after minutes a long generation cut off.
        started = time.monotonic()
        try:
            client = get_openrouter_client()
            segments = None
            sent: Dict[str, Any]
            if blob_files:
                # Explicit Content-Length keeps httpx off chunked encoding, so the
                # request on the wire matches the buffered one this replaces.
                segments, content_length = _plan_streamed_body(payload, blob_files)
                payload.clear()
                sent = dict(content=_aiter_streamed_body(segments),
                            headers={**headers, "Content-Type": "application/json",
                                     "Content-Length": str(content_length)},
                            timeout=120.0)
            else:
                sent = dict(json=payload, headers=headers, timeout=120.0)

            async def request():
                """The response, and the body read off its events when it streamed."""
                if stream_state is None:
                    return await client.post(url, **sent), None
                async with client.stream("POST", url, **sent) as streamed:
                    if streamed.status_code != 200:
                        await streamed.aread()
                        return streamed, None
                    return streamed, await _read_events(streamed, stream_state, started)

            try:
                # The whole call, not each read: see OPENROUTER_CALL_SECONDS.
                response, data = await asyncio.wait_for(request(), OPENROUTER_CALL_SECONDS)
            except asyncio.TimeoutError:
                # A reply that never came, phrased as the dropped one it is treated as.
                raise Exception(f"OpenRouter Network Error: no reply after "
                                f"{time.monotonic() - started:.0f}s") from None
            finally:
                if segments is not None:
                    # The body closes its handles only once httpx starts reading it: a
                    # connect error or a cancel before that would leave them open.
                    _close_body_segments(segments)
            if response.status_code != 200:
                if cap and refused_output_cap(self.model_name, response.status_code, response.text):
                    # Rebuilt from `contents`: the streamed-body planner consumed the payload.
                    return await self.generate_content_async(
                        contents, generation_config, safety_settings, stream_state)
                if sent_top_p and _refused_top_p(self.model_name, response.status_code, response.text):
                    return await self.generate_content_async(
                        contents, generation_config, safety_settings, stream_state)
                # Not one already recorded: an advanced "none" would be refused forever.
                if (sent_no_reasoning and self.model_name not in _MUST_REASON
                        and _refused_no_reasoning(self.model_name, response.status_code, response.text)):
                    return await self.generate_content_async(
                        contents, generation_config, safety_settings, stream_state)
                err = Exception(f"OpenRouter API Error {response.status_code}: {response.text}")
                # OpenRouter answers a request whose data policy no host can meet with
                # "No endpoints found matching your data policy". Said plainly instead,
                # and carried whole: _format_api_error would cut it at 80 characters.
                if self.data_collection == "deny" and "data policy" in response.text.lower():
                    err.formatted_reason = OPENROUTER_DATA_POLICY_BLOCKED
                if response.status_code == 403:
                    # A moderated model's flag names its categories, which the content
                    # rating reads (`_ask_classifier`).
                    try:
                        reasons = ((response.json().get("error") or {}).get("metadata") or {}).get("reasons")
                    except (ValueError, AttributeError):
                        reasons = None
                    err.moderation_reasons = reasons if isinstance(reasons, list) else []
                raise err

            try:
                data = data if data is not None else response.json()
            except ValueError:
                # OpenRouter holds a slow reply open with whitespace. That and nothing else is
                # a reply that never came: phrased as a dropped one, it is treated as one.
                raise Exception(f"OpenRouter Network Error: no reply in the body after "
                                f"{time.monotonic() - started:.0f}s") from None
            if 'error' in data:
                 raise Exception(f"OpenRouter API Error: {data['error']}")

            choice = data['choices'][0]
            msg_obj = choice['message']
            usage_obj = data.get('usage', {})

            response = OpenRouterThoughtResponse(
                # A reply with no text (all reasoning, or a refusal) is `"content": null`,
                # which a .get default does not catch -- and every caller strips `.text`.
                msg_obj.get('content') or '',
                msg_obj.get('reasoning', ''),
                (choice.get('finish_reason') or 'STOP').upper(),
                usage_obj.get('prompt_tokens', 0),
                usage_obj.get('completion_tokens', 0),
                usage_obj.get('cost'),
                data.get('service_tier'),
                data.get('provider') if isinstance(data.get('provider'), str) else None,
                function_calls=from_openrouter_message(msg_obj),
                cached_toks=(usage_obj.get('prompt_tokens_details') or {}).get('cached_tokens') or 0,
                native_finish_reason=choice.get('native_finish_reason'),
                annotations=msg_obj.get('annotations'),
            )
            if self.data_collection == "deny":
                note_served(self.model_name, response.served_by)
            return response
        except httpx.RequestError as e:
            # httpx's ReadError and its kin carry no message: name the class instead.
            raise Exception(f"OpenRouter Network Error: {str(e) or type(e).__name__} "
                            f"after {time.monotonic() - started:.0f}s")
        except asyncio.CancelledError:
            raise
        finally:
            _discard_staged(staged_files)
