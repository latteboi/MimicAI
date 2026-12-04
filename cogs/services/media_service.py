import os
import io
import time
import uuid
import asyncio
import traceback
import discord
import httpx
from typing import List, Any, Optional

from ..utils.constants import (
    PLACEHOLDER_EMOJI, WARN_IMAGE_GEN_FAILED, ERR_GENERAL_ERROR, ERR_SAFETY_BLOCK,
    WARN_MAIN_MODEL_FAILED, ERR_REASON_EMPTY_RESPONSE,
    defaultConfig, IMAGE_QUEUE_PRIORITY,
    DEFAULT_IMAGE_PRESENT, DEFAULT_IMAGE_FAILED, DEFAULT_IMAGE_APPEARANCE, DEFAULT_IMAGE_GROUNDING,
    DEFAULT_IMAGE_MODEL, DEFAULT_SPEECH_MODEL, DEFAULT_SPEECH_VOICE,
    IMAGE_COMMAND_PREFIXES, IMAGE_OUTPUT_KEYS, IMAGE_SAMPLING_KEYS, STATUS_IMAGINING_IMAGE,
    TEXT_ATTACHMENT_EXTENSIONS, GOOGLE_VOICE_PREFIX, VOICE_KEY_REUSE_SECONDS, ERR_REASON_LOW_MEMORY,
    VOICE_SAMPLE_GEMINI_ACCEPTED, VOICE_SAMPLE_GEMINI_REFUSED, VOICE_SAMPLE_GEMINI_UNCHECKED,
)
from ..utils.constants import IMAGE_CONTENT_POLICY, IMAGE_REF_ATTACHED, IMAGE_REF_REPLIED, SAFETY_SETTINGS
from ..managers.ignored_users import IGNORED
from ..managers.session_history import build_history_for_participant, compaction_enabled, timestamps_shown
from ..utils.helpers import _add_inline_citations, _format_api_error, _format_citation_subtext, _scrub_response_text, generated_image_attachment, image_command_prefix, image_command_prompt, image_rag_enabled, image_suffix_for_mime, is_gateway_shutdown, resolve_image_output_params, resolve_typing_cursor, speaks_verbatim, tighten_line_spacing
from ..utils.attachment_limits import over_attachment_limit, refuse_oversized_upload, skipped_attachment_note
from .api.google_rest import GoogleSpeechModel
from .generation import tool_loop
from .generation.reply import _merge_sources
from ..utils.http_client import get_capped
from ..utils.memory_tuning import low_memory, maybe_trim_malloc


class LowMemory(RuntimeError):
    """Raised in place of generated media while the host is nearly out of memory: an image or
    a voice line is the largest transfer a round makes, and the reply's text goes out without it."""
    formatted_reason = ERR_REASON_LOW_MEMORY
    retryable = False  # the fallback model would be refused the same way


class MediaService:
    """Owns TTS audio generation/stitching and the image generation worker pipeline.

    Holds a back-reference to the parent cog for state/logic not yet migrated
    (queues, caches, the generation engine, and Discord message dispatch),
    per the transitional Dependency Injection pattern in CLAUDE.md.
    """

    def __init__(self, cog):
        self.cog = cog

    @staticmethod
    def resolve_image_output_params(image_config, raw_name: str) -> dict:
        """See helpers.resolve_image_output_params -- kept here as the name the image
        paths and their tests already reach for."""
        return resolve_image_output_params(image_config, raw_name)

    def build_image_model(self, raw_name: str, guild_id, user_id, system_instruction,
                          safety_settings, image_config=None, *, config_owner_id):
        """One image-model constructor for the three places that build one.

        A thin call into `APIService._instantiate_model`, which keys the model for
        whichever provider `raw_name` routes to and applies the data policy to it: the
        free-tier Gemini refusal, and -- for an OpenRouter image model, which cannot carry
        `data_collection` -- the check that its one host does not train. The call sites
        used to resolve a Gemini key themselves and hand it in, which the data policy could
        not see and no OpenRouter model could use.

        `image_config` is the profile's raw IMAGE_OUTPUT_KEYS and IMAGE_SAMPLING_KEYS, not
        a validated payload: validation depends on `raw_name`, and the factory is the one
        place that knows both.

        Every image is drawn under IMAGE_CONTENT_POLICY, put ahead of the profile's own
        style here, where all three image paths pass.
        """
        if low_memory():
            raise LowMemory(ERR_REASON_LOW_MEMORY)
        system_instruction = "\n\n".join(p for p in (IMAGE_CONTENT_POLICY, system_instruction) if p)
        return self.cog.api_service._instantiate_model(
            raw_name, guild_id, user_id, system_instruction=system_instruction,
            safety_settings=safety_settings, image_config=image_config or {},
            config_owner_id=config_owner_id,
            google_key_error="Server API key not configured.",
            openrouter_key_error="Server OpenRouter key not configured.")

    async def synthesise_speech(self, transcript: str, guild_id: int, *, user_id: int, config_owner_id: int,
                                directed_prompt: Optional[str] = None, style: Optional[str] = None,
                                voice_sample_of: Optional[tuple] = None,
                                model_id: str = DEFAULT_SPEECH_MODEL, voice_name: str = DEFAULT_SPEECH_VOICE,
                                temperature: float = 1.0, fallback_model_id: Optional[str] = None,
                                max_bytes: Optional[int] = None, speed: Optional[float] = None,
                                language_code: Optional[str] = None) -> str:
        """Returns the path of an audio file of `transcript` spoken, and hands the file to the caller.

        `directed_prompt` is the Director's Desk wrapped around the transcript, and `style` the
        same direction as one line, for a model that would read the Desk aloud. Each adapter
        takes what its model can use -- a Gemini model before 3.8 the directed prompt, 3.8 the
        transcript and style, an OpenRouter model the transcript alone -- and resolves the
        voice to one its model carries, so a fallback on the other provider still gets both
        right. `voice_sample_of` is the (owner id, profile name) whose voice sample a model
        that clones voices speaks with; it is decrypted only for such a model. `max_bytes` is the largest file the channel can
        upload, which a Gemini model's audio is capped to. `speed` reaches an OpenRouter
        model and `language_code` a Gemini one; each adapter ignores the other's.

        One choke point for every TTS call in the bot, which is why the retry lives here
        rather than at each caller: a preview speech model going 404 or 503 mid-session
        otherwise silences the whole round with nothing tried in its place.

        A timeout is retried once per turn, across the whole chain. The audio may already have
        been generated and billed, so a second timeout ends the turn's speech rather than
        paying for it again -- on the fallback included.

        Raises when there is no audio, and what it raises is the reason. This used to return
        None for every failure, which reached the channel as "API Error or Unknown" whether
        the quota was spent, the text was refused or the server had no key. Each attempt
        builds through the model factory, so the data policy's key gate and the rate-limit
        cooldown reach speech as they reach every other slot.
        """
        if low_memory():
            raise LowMemory(ERR_REASON_LOW_MEMORY)
        timeout_retries = 1

        async def load_voice_sample():
            return await self.cog.voice_samples.materialise_voice_sample(*voice_sample_of)

        async def _attempt(name, _is_fallback):
            nonlocal timeout_retries
            model = self.cog.api_service._instantiate_model(
                name, guild_id, user_id, config_owner_id=config_owner_id, speech=True,
                google_key_error="No Google key is assigned to this server.",
                openrouter_key_error="No OpenRouter key is assigned to this server.")
            voice = voice_name
            if voice_sample_of and isinstance(model, GoogleSpeechModel) and model.verbatim:
                try:
                    voice = await self.replicated_voice(model, *voice_sample_of) or voice_name
                except Exception as e:
                    # The preset voice speaks rather than nothing. Reported the once: the
                    # refusal is remembered, and the lines after it do not ask again.
                    print(f"Text-to-speech: Google would not clone the voice sample of "
                          f"'{voice_sample_of[1]}' ({_format_api_error(e)}); using the preset voice.")
            while True:
                try:
                    return await model.synthesise(
                        transcript, directed_prompt=directed_prompt, style=style, voice_name=voice,
                        temperature=temperature,
                        voice_sample=load_voice_sample if voice_sample_of else None,
                        max_bytes=max_bytes, speed=speed, language_code=language_code)
                except Exception as e:
                    if not getattr(e, "timed_out", False):
                        raise
                    if not timeout_retries:
                        # The turn's one retry is spent, and the fallback is not tried either.
                        e.retryable = False
                        raise
                    timeout_retries -= 1
                    print(f"Text-to-speech: {name} timed out; retrying once for this turn.")

        model_id, fallbacks = self.cog.api_service.model_chain(
            {"speech_model": model_id, "speech_fallback_model": fallback_model_id},
            "speech_model", config_owner_id)
        path, _used, _was_fallback = await self.cog.api_service.run_with_fallback(
            model_id, fallbacks, _attempt, label="Text-to-speech")
        return path

    async def replicated_voice(self, model: GoogleSpeechModel, owner_id: int,
                               profile_name: str) -> Optional[str]:
        """The voice (GOOGLE_VOICE_PREFIX + `voicekey_...`) a profile's selected voice sample
        speaks as on `model`, or None when the sample has no consent recording.

        Minted once per sample, key and model, and reused for VOICE_KEY_REUSE_SECONDS: a
        mint sends both recordings, and Google keeps the key a week. A refusal -- a consent
        that does not match, audio it cannot read -- is kept for as long, so the lines after
        it speak with the preset voice without asking again, and raised this once.
        """
        manager = self.cog.voice_samples
        record = await manager.voice_sample_record(owner_id, profile_name)
        if not (record and record.get("consent_mime_type")):
            return None
        cache_key = (owner_id, profile_name, manager.voice_sample_slot(owner_id, profile_name),
                     record.get("consented_at"), model.key_id, model.model_name)
        cached = self.cog.voice_keys.get(cache_key)
        if cached and time.monotonic() - cached[1] < VOICE_KEY_REUSE_SECONDS:
            return cached[0]
        sample = await manager.materialise_voice_sample(owner_id, profile_name, with_consent=True)
        if not sample:
            return None
        try:
            voice = GOOGLE_VOICE_PREFIX + await model.replicate(sample)
        except Exception as e:
            if getattr(e, "status", 0) // 100 == 4:
                self.cog.voice_keys[cache_key] = (None, time.monotonic())
            raise
        finally:
            for path in (sample["path"], sample["consent_path"]):
                try:
                    os.remove(path)
                except OSError:
                    pass
        self.cog.voice_keys[cache_key] = (voice, time.monotonic())
        return voice

    async def check_cloned_voice(self, guild_id: Optional[int], user_id: int, profile_name: str) -> str:
        """Has Google take a profile's newly saved sample and consent recording now, rather than
        on its first line, and says how that went. On the key and speech model the profile's
        lines here would use: its own model when that is Gemini 3.8, else the shipped one.
        What Google accepts is kept for those lines."""
        config = self.cog.profile_manager._get_profile_config(user_id, profile_name) or {}
        model_id = config.get("speech_model") or DEFAULT_SPEECH_MODEL
        if model_id.startswith(("OPENROUTER/", "OLLAMA/")) or not speaks_verbatim(model_id):
            model_id = DEFAULT_SPEECH_MODEL
        try:
            model = self.cog.api_service._instantiate_model(
                model_id, guild_id, user_id, config_owner_id=user_id, speech=True,
                google_key_error="no Google key here")
            await self.replicated_voice(model, user_id, profile_name)
        except Exception as e:
            reason = _format_api_error(e)
            if getattr(e, "status", 0) // 100 == 4:
                return VOICE_SAMPLE_GEMINI_REFUSED.format(reason=reason)
            return VOICE_SAMPLE_GEMINI_UNCHECKED.format(reason=reason)
        return VOICE_SAMPLE_GEMINI_ACCEPTED

    def _stitch_wav_segments(self, segments):
        """Concatenates multiple WAV Byte streams into a single Master stream without re-encoding."""
        import wave
        output = io.BytesIO()
        if not segments: return output

        with wave.open(output, 'wb') as master:
            # Initialise master parameters from the first segment
            segments[0].seek(0)
            with wave.open(segments[0], 'rb') as first:
                master.setparams(first.getparams())

            for seg in segments:
                seg.seek(0)
                try:
                    with wave.open(seg, 'rb') as reader:
                        master.writeframes(reader.readframes(reader.getnframes()))
                except Exception as e:
                    print(f"Skipping corrupted audio segment: {e}")

        output.seek(0)
        return output

    async def _image_finisher_worker(self):
        """Consumes generated images, generates text, and sends the final message."""
        while True:
            try:
                # [FIXED] Unpack Priority Tuple
                item = await self.cog.text_request_queue.get()
                if item is None: break

                priority, _, package = item

                async with self.cog.image_gen_semaphore:
                    placeholder_message = package.get("placeholder_message")
                    final_response_text = "An error occurred."
                    image_file_to_send = None
                    sources_text_list = []

                    is_child_bot = package.get("is_child_bot", False)
                    channel = self.cog.bot.get_channel(package['channel_id'])
                    if not channel: self.cog.text_request_queue.task_done(); continue

                    # If this was a queued request, it won't have a placeholder yet. Create one now.
                    if not placeholder_message and not is_child_bot:
                        placeholders = await self.cog.generation_service._send_channel_message(
                            channel, f"{PLACEHOLDER_EMOJI}",
                            profile_owner_id_for_appearance=package['effective_profile_owner_id'],
                            profile_name_for_appearance=package['effective_profile_name']
                        )
                        placeholder_message = placeholders[0] if placeholders else None
                    elif is_child_bot and not package.get("reference_image_urls"):
                         p_index = self.cog.profile_manager._get_user_index(package['effective_profile_owner_id'])
                         p_is_b = package['effective_profile_name'] in p_index.get("borrowed", [])
                         p_settings = self.cog.profile_manager._get_profile_config(package['effective_profile_owner_id'], package['effective_profile_name'], p_is_b) or {}

                         custom_emoji = p_settings.get("placeholder_emoji") or PLACEHOLDER_EMOJI
                         msg_id = await self.cog.generation_service._send_child_bot_placeholder(package['bot_id'], channel.id, custom_emoji)
                         if msg_id:
                             try: placeholder_message = await channel.fetch_message(msg_id)
                             except: pass
                         # After the post, which ended any typing already running.
                         await self.cog.child_bot_manager.execute_typing(package['bot_id'], {"channel_id": channel.id})

                    try:
                        # --- Just-in-Time Generation for Reference Images ---
                        if package.get("reference_image_urls"):
                            image_data, image_mime, failure_reason, response = None, None, None, None
                            # response is reset per request, not merely on the error path:
                            # these workers loop inside one frame, so a generation that
                            # raises before rebinding it would otherwise leave the
                            # *previous* request's response to be closed here.
                            try:
                                img_model_raw, img_fallbacks = self.cog.api_service.model_chain(
                                    package, "image_generation_model",
                                    package['effective_profile_owner_id'])
                                # Built per attempt by the model factory, which keys it for the
                                # provider the attempt names -- so a primary that cannot run here
                                # still hands over to its fallback. Named by id until then.
                                image_model = img_model_raw
                                parts = [package['prompt_text']]
                                for ref in package.get("reference_image_urls", []):
                                    parts.append({"url": ref["url"], "mime_type": ref.get("mime_type", "image/png"),
                                                  "reference": ref.get("reference")})

                                status = "api_error"
                                response = None
                                try:
                                    msg_a_id = placeholder_message.id if placeholder_message else None
                                    app_name = package.get("bot_display_name", "Bot")
                                    app_avatar = package.get("avatar_url")

                                    state_container = {
                                        'msg_a_id': msg_a_id,
                                        'msg_b_id': None,
                                        'app_name': app_name,
                                        'app_avatar': app_avatar,
                                        'message_type': "embed" if is_child_bot else "text",
                                        'custom_emoji': package.get("placeholder_emoji") or PLACEHOLDER_EMOJI
                                    }

                                    participant = {"method": "child_bot", "bot_id": package.get("bot_id")} if is_child_bot else None

                                    async def _attempt(raw_name, _is_fallback):
                                        nonlocal image_model
                                        image_model = self.build_image_model(
                                            raw_name, package['guild_id'], package['author_id'],
                                            package['system_instruction'], package['safety_settings'],
                                            package.get('image_output'),
                                            config_owner_id=package['effective_profile_owner_id'])
                                        # The state container is mutated in place, so a retry
                                        # re-uses the placeholder the first attempt created
                                        # rather than stacking a second one beside it.
                                        return await self.cog.generation_service._generate_with_heartbeat(
                                            image_model, [{'role': 'user', 'parts': parts}], None, channel, participant, msg_a_id, is_fallback=False, app_name=app_name, app_avatar=app_avatar, existing_state=state_container, message_type=state_container['message_type'],
                                            status_label=STATUS_IMAGINING_IMAGE,
                                        )

                                    result, _used, _was_fallback = await self.cog.api_service.run_with_fallback(
                                        img_model_raw, img_fallbacks, _attempt, label="Image generation")
                                    response, state_container = result
                                    status = "blocked_by_safety" if not response.candidates else "success"
                                except Exception as e:
                                    failure_reason = _format_api_error(e)
                                    status = "api_error"
                                finally:
                                    self.cog._log_api_call(user_id=package['author_id'], guild_id=package['guild_id'], context="image_generation_jit", model_used=image_model, status=status)

                                del parts

                                if response:
                                    if not response.candidates:
                                        reason = "Safety Filter";
                                        if response.prompt_feedback and response.prompt_feedback.block_reason: reason = response.prompt_feedback.block_reason.name.replace('_', ' ').title()
                                        failure_reason = f"the safety filter ({reason})"
                                    else:
                                        candidate = response.candidates[0]
                                        if candidate.finish_reason.name != 'STOP': failure_reason = f"the process being stopped for reason: **{candidate.finish_reason.name.replace('_', ' ').title()}**"
                                        else:
                                            image_part = next((part.inline_data for part in candidate.content.parts if getattr(part, 'inline_data', None) and part.inline_data.mime_type.startswith('image/')), None)
                                            if image_part:
                                                image_data, image_mime = image_part.data, image_part.mime_type
                                            image_part = None
                                            if not image_data: failure_reason = "an unknown issue (the model returned no image data)"
                            except Exception as e:
                                if not failure_reason: failure_reason = f"an unexpected error: `{e}`"

                            if image_data:
                                # The image streamed straight to a file on the way
                                # off the socket (cogs/utils/blob_stream), so this
                                # takes ownership of that file rather than writing
                                # one. A small enough image is still bytes and is
                                # written here, as it always was. The suffix carries
                                # the type: an OpenRouter model may answer in JPEG.
                                package['generated_image_path'] = await self.cog.api_service.materialise_inline_data(
                                    response, image_data, image_suffix_for_mime(image_mime))
                                image_data = None
                                failure_reason = refuse_oversized_upload(
                                    package['generated_image_path'], getattr(channel, 'guild', None))
                                if failure_reason:
                                    package['generated_image_path'] = None
                            if response is not None:
                                # Unlinks any blob the package did not take -- what a
                                # safety block or a fallback attempt leaves behind.
                                try:
                                    response.close()
                                except Exception:
                                    pass
                                response = None
                            if package.get('generated_image_path'):
                                # Returns the freed pages to the OS rather than
                                # leaving them at the top of a glibc arena for the
                                # text generation that follows to sit on top of.
                                maybe_trim_malloc()

                            package['failure_reason'] = failure_reason

                        # --- Text Generation ---
                        owner_id = package['effective_profile_owner_id']
                        profile_name = package['effective_profile_name']

                        p_index = self.cog.profile_manager._get_user_index(owner_id)
                        is_borrowed = profile_name in p_index.get("borrowed", [])
                        profile_settings = self.cog.profile_manager._get_profile_config(owner_id, profile_name, is_borrowed) or {}

                        turn_warnings = []
                        if package.get('failure_reason'):
                            turn_warnings.append(WARN_IMAGE_GEN_FAILED.format(reason=package['failure_reason']))

                        text_model, _, temp, top_p, top_k, _, _, turn_context = await self.cog.api_service._get_or_create_model_for_channel(package['channel_id'], package['author_id'], package['guild_id'], profile_owner_override=package['effective_profile_owner_id'], profile_name_override=package['effective_profile_name'])

                        # Derived from the channel's unified_log. This previously read
                        # cog.chat_sessions, a cache that only this worker ever wrote to, so
                        # the image-presentation turn saw prior image-generation turns and
                        # nothing else of the conversation it was replying to.
                        img_session = self.cog.multi_profile_channels.get(package['channel_id'])
                        img_bot_pid = self.cog.profile_manager._get_pid_from_name_any(
                            package['effective_profile_owner_id'], package['effective_profile_name']
                        )
                        contents_for_api_call = build_history_for_participant(
                            img_session.unified_log if img_session else [], img_bot_pid, profile_settings,
                            hide_folded=compaction_enabled(img_session), timestamps=timestamps_shown(img_session),
                        )

                        turn_id = str(uuid.uuid4())

                        if package.get('generated_image_path') and not package.get('failure_reason'):
                            present_template = self.cog.global_prompts.get("IMAGE_PRESENT", DEFAULT_IMAGE_PRESENT)
                            system_note = present_template.format(prompt=package['prompt_text'])

                            final_user_parts = [
                                system_note,
                                {"mime_type": generated_image_attachment(package['generated_image_path'])[1],
                                 "url": package['generated_image_path']}
                            ]

                            user_turn = {'role': 'user', 'parts': final_user_parts}
                        else:
                            if package.get('failure_reason'):
                                failed_template = self.cog.global_prompts.get("IMAGE_FAILED", DEFAULT_IMAGE_FAILED)
                                system_note = failed_template.format(prompt=package['prompt_text'], reason=package['failure_reason'])
                                user_turn = {'role': 'user', 'parts': [system_note]}
                            else:
                                user_turn = {'role': 'user', 'parts': [package['prompt_text']]}
                        if turn_context:
                            user_turn['parts'].insert(0, turn_context)

                        contents_for_api_call.append(user_turn)
                        gen_config = {"temperature": temp, "top_p": top_p, "top_k": top_k}

                        msg_a_id = placeholder_message.id if placeholder_message else None
                        app_name = package.get("bot_display_name", "Bot")
                        app_avatar = package.get("avatar_url")

                        participant = {"method": "child_bot", "bot_id": package.get("bot_id")} if is_child_bot else None

                        state_container = {
                            'msg_a_id': msg_a_id,
                            'msg_b_id': state_container.get('msg_b_id') if 'state_container' in locals() and state_container else None,
                            'app_name': app_name,
                            'app_avatar': app_avatar,
                            'message_type': "embed" if is_child_bot else "text",
                            'custom_emoji': package.get("placeholder_emoji") or PLACEHOLDER_EMOJI
                        }

                        text_failure_reason = None
                        looped = None
                        fn_ctx = tool_loop.FunctionContext(
                            owner_id=owner_id, profile_name=profile_name, author_dn=app_name,
                            guild_id=package['guild_id'], triggering_user_id=package['author_id'],
                            safety_settings=SAFETY_SETTINGS,
                            channel_id=getattr(channel, "id", None))

                        async def send(turn, cfg, _model=text_model, _state=state_container,
                                       _participant=participant, _msg_a_id=msg_a_id,
                                       _app_name=app_name, _app_avatar=app_avatar):
                            reply, _ = await self.cog.generation_service._generate_with_heartbeat(
                                _model, turn, cfg, channel, _participant, _msg_a_id, is_fallback=False,
                                app_name=_app_name, app_avatar=_app_avatar, existing_state=_state,
                                message_type=_state['message_type'])
                            return reply

                        try:
                            looped = await tool_loop.run(self.cog, text_model, contents_for_api_call,
                                                         gen_config, fn_ctx, send)
                            text_response = looped.response
                        except Exception as e:
                            if 'state_container' in locals() and state_container and state_container.get('sending_task'):
                                state_container['sending_task'].cancel()
                            text_response = None
                            text_failure_reason = _format_api_error(e)

                        response_text = "Here is the image you requested."
                        was_blocked = False
                        if not text_response or not text_response.candidates:
                            reason = "Unknown Error"
                            if text_response and text_response.prompt_feedback and text_response.prompt_feedback.block_reason:
                                reason = text_response.prompt_feedback.block_reason.name.replace('_', ' ').title()
                            elif text_failure_reason:
                                reason = text_failure_reason

                            custom_main = profile_settings.get("error_response", ERR_GENERAL_ERROR)
                            response_text = custom_main
                            turn_warnings.append(ERR_SAFETY_BLOCK.format(reason=reason) if "Safety" in reason else WARN_MAIN_MODEL_FAILED.format(reason=reason))
                            was_blocked = True
                        elif text_response.candidates[0].finish_reason.name == 'STOP':
                            raw_text = getattr(text_response, 'text', "")
                            if hasattr(text_response, 'raw') and text_response.raw.candidates and hasattr(text_response.raw.candidates[0], 'grounding_metadata'):
                                raw_text = _add_inline_citations(raw_text, text_response.raw.candidates[0].grounding_metadata)

                            raw_text, _ = self.cog.generation_service._extract_and_apply_neuro_state(raw_text, package['effective_profile_owner_id'], package['effective_profile_name'])

                            response_text = tighten_line_spacing(
                                _scrub_response_text(raw_text.strip(), participant_names=[package['bot_display_name']]),
                                self.cog.profile_manager.author_config(owner_id, profile_name))

                            if not response_text:
                                custom_main = profile_settings.get("error_response", ERR_GENERAL_ERROR)
                                response_text = custom_main
                                turn_warnings.append(ERR_SAFETY_BLOCK.format(reason=ERR_REASON_EMPTY_RESPONSE))
                                was_blocked = True
                            else:
                                grounding_sources = package.get("grounding_sources") or []
                                if hasattr(text_response, 'raw') and text_response.raw.candidates:
                                    if hasattr(text_response.raw.candidates[0], 'grounding_metadata'):
                                        metadata = text_response.raw.candidates[0].grounding_metadata
                                        if hasattr(metadata, 'grounding_chunks') and metadata.grounding_chunks is not None:
                                            for chunk in metadata.grounding_chunks:
                                                if hasattr(chunk, 'web'):
                                                    grounding_sources.append({'uri': chunk.web.uri, 'title': chunk.web.title})

                                    if hasattr(text_response.raw.candidates[0], 'url_context_metadata'):
                                        url_metadata = text_response.raw.candidates[0].url_context_metadata
                                        if hasattr(url_metadata, 'url_metadata') and url_metadata.url_metadata is not None:
                                            for u in url_metadata.url_metadata:
                                                if hasattr(u, 'retrieved_url') and u.retrieved_url:
                                                    grounding_sources.append({'uri': u.retrieved_url, 'title': 'URL Context'})

                                # What the character looked up itself, cited like the rest.
                                if looped is not None:
                                    grounding_sources = _merge_sources(grounding_sources, looped.sources)

                                sources_text_list = _format_citation_subtext(grounding_sources)

                        model_turn = {'role': 'model', 'parts': [response_text]}

                        # --- Update Placeholder ---
                        if not was_blocked and not is_child_bot and placeholder_message:
                            try: await placeholder_message.edit(content="-# Sending... (Uploading Media)")
                            except: pass

                        # --- Final Message Sending ---
                        if package.get('generated_image_path') and not package.get('failure_reason'):
                            image_file_to_send = discord.File(
                                package['generated_image_path'],
                                filename=generated_image_attachment(
                                    package['generated_image_path'], package.get('bot_display_name', ''),
                                    package.get('image_prompt', ''))[0])

                        final_response_text = response_text
                        is_realistic_typing = profile_settings.get("realistic_typing_enabled", False)
                        typing_cursor_mode, typing_cursor_emoji = resolve_typing_cursor(
                            profile_settings, PLACEHOLDER_EMOJI)

                    except Exception as e:
                        final_response_text = f"An unexpected error occurred in the finalization stage: {e}"; print(f"Error in finisher stage: {e}"); traceback.print_exc()

                    if is_child_bot:
                        if placeholder_message and hasattr(placeholder_message, 'id'):
                            try:
                                msg_to_del = await channel.fetch_message(placeholder_message.id)
                                await msg_to_del.delete()
                            except Exception: pass

                        correlation_id = str(uuid.uuid4())
                        self.cog.pending_child_confirmations[correlation_id] = {
                            "type": "single_profile", "user_turn": user_turn, "model_turn": model_turn,
                            "bot_id": package['bot_id'], "channel_id": channel.id, "turn_id": turn_id
                        }

                        # [UPDATED] Resolve Response Mode for Image Delivery
                        rmode = profile_settings.get("response_mode", "regular")

                        delivery_text = final_response_text
                        anchor_id = package.get("original_message_id")

                        # Handle text-based mention for child bots
                        if anchor_id and rmode == "mention":
                            try:
                                anchor_msg = await channel.fetch_message(anchor_id)
                                delivery_text = f"{anchor_msg.author.mention} {delivery_text}"
                            except: pass

                        reply_id = anchor_id if (anchor_id and rmode in ["reply", "mention_reply"]) else None
                        should_ping = (rmode == "mention_reply")

                        payload = {
                            "action": "send_message", "channel_id": channel.id, "content": delivery_text,
                            "correlation_id": correlation_id, "realistic_typing": is_realistic_typing,
                            "typing_cps": profile_settings.get("typing_cps", 30.0),
                            "typing_max_delay": profile_settings.get("typing_max_delay", 2.5),
                            "typing_mode": profile_settings.get("typing_mode", "sentence"),
                            "typing_cursor": typing_cursor_mode,
                            "typing_cursor_emoji": typing_cursor_emoji,
                            "reply_to_id": reply_id, "ping": should_ping,
                            "signer": (package['effective_profile_owner_id'], package['effective_profile_name'])
                        }
                        if image_file_to_send:
                            # Hand over the path; execute_send opens it. Encoding a
                            # multi-megabyte PNG to base64 to move it across an
                            # in-process asyncio.Queue cost ~4x its size in live
                            # copies and bought nothing.
                            payload["attachment"] = {
                                "filename": generated_image_attachment(
                                    package['generated_image_path'], package.get('bot_display_name', ''),
                                    package.get('image_prompt', ''))[0],
                                "path": package['generated_image_path'],
                            }
                        await self.cog.manager_queue.put({"action": "send_to_child", "bot_id": package['bot_id'], "payload": payload})
                    else:
                        # [UPDATED] Fix undefined 'i' by resolving anchor_message from package
                        anchor_msg = None
                        anchor_id = package.get("original_message_id")
                        if anchor_id:
                            try: anchor_msg = await channel.fetch_message(anchor_id)
                            except: pass

                        sent_messages = await self.cog.generation_service._send_channel_message(
                            channel, final_response_text, target_message_to_edit=placeholder_message,
                            profile_owner_id_for_appearance=package['effective_profile_owner_id'],
                            profile_name_for_appearance=package['effective_profile_name'],
                            file=image_file_to_send, reply_to=anchor_msg
                        )

                    for source_msg in sources_text_list:
                        if is_child_bot:
                            source_payload = {
                                "action": "send_message", "channel_id": channel.id,
                                "content": source_msg, "realistic_typing": False,
                                "reply_to_id": None, "ping": False,
                                "signer": (package['effective_profile_owner_id'], package['effective_profile_name'])
                            }
                            await self.cog.manager_queue.put({"action": "send_to_child", "bot_id": package['bot_id'], "payload": source_payload})
                        else:
                            await self.cog.generation_service._send_channel_message(
                                channel, source_msg, target_message_to_edit=None, bypass_typing=True,
                                profile_owner_id_for_appearance=package['effective_profile_owner_id'],
                                profile_name_for_appearance=package['effective_profile_name']
                            )

                    await self.cog.generation_service._dispatch_warnings(channel, 'child_bot' if is_child_bot else 'webhook', package.get('bot_id'), turn_warnings, package['effective_profile_owner_id'], package['effective_profile_name'])

                # --- Aggressive Memory Cleanup ---
                if image_file_to_send:
                    image_file_to_send.close()
                    del image_file_to_send

                if package.get('generated_image_path') and os.path.exists(package['generated_image_path']):
                    os.remove(package['generated_image_path'])

                # Delete the dictionary itself
                del package

                self.cog.text_request_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                if is_gateway_shutdown(e):
                    break
                print(f"Error in image finisher worker: {e}"); traceback.print_exc()
                # Ensure typing is stopped on error for child bots
                if 'package' in locals() and package and package.get("is_child_bot"):
                    try:
                        await self.cog.manager_queue.put({
                            "action": "send_to_child", "bot_id": package['bot_id'],
                            "payload": {"action": "stop_typing", "channel_id": package['channel_id']}
                        })
                    except Exception as e_stop:
                        print(f"Failed to send stop_typing on error: {e_stop}")
                if 'placeholder_message' in locals() and placeholder_message:
                    try:
                        await placeholder_message.delete()
                    except: pass
                if 'state_container' in locals() and state_container and state_container.get('sending_task'):
                    state_container['sending_task'].cancel()

    async def _image_gen_worker(self, worker_id: int):
        """Pre-fetches image generation for text-only prompts."""
        while True:
            try:
                # [FIXED] Unpack Priority Tuple
                item = await self.cog.image_request_queue.get()
                if item is None: break

                priority, _, request_data = item

                # If a reference image is present, this request bypasses pre-fetching.
                if request_data.get("reference_image_urls"):
                    await self.cog.text_request_queue.put((priority, time.time(), request_data))
                    self.cog.image_request_queue.task_done()
                    continue

                # --- Pre-fetch Logic ---
                image_data, image_mime, failure_reason, response = None, None, None, None
                # response is reset per request, not merely on the error path:
                # these workers loop inside one frame, so a generation that
                # raises before rebinding it would otherwise leave the
                # *previous* request's response to be closed here.
                try:
                    img_model_raw, img_fallbacks = self.cog.api_service.model_chain(
                        request_data, "image_generation_model",
                        request_data['effective_profile_owner_id'])
                    # Built per attempt by the model factory, which keys it for the provider
                    # the attempt names -- so a primary that cannot run here still hands
                    # over to its fallback. Named by id until then, for the log.
                    image_model = img_model_raw

                    status = "api_error"
                    try:
                        async def _attempt(raw_name, _is_fallback):
                            nonlocal image_model
                            image_model = self.build_image_model(
                                raw_name, request_data['guild_id'], request_data['author_id'],
                                request_data['system_instruction'], request_data['safety_settings'],
                                request_data.get('image_output'),
                                config_owner_id=request_data['effective_profile_owner_id'])
                            return await image_model.generate_content_async([{'role': 'user', 'parts': [request_data['prompt_text']]}])

                        # The request's placeholder, made when it was queued, is the only
                        # thing in the channel while this runs, and nothing else ticks it.
                        generation = self.cog.api_service.run_with_fallback(
                            img_model_raw, img_fallbacks, _attempt, label="Image generation")
                        status_channel = self.cog.bot.get_channel(request_data['channel_id'])
                        if status_channel:
                            placeholder = request_data.get("placeholder_message")
                            response, _used, _was_fallback = await self.cog.generation_service._await_with_status(
                                generation, STATUS_IMAGINING_IMAGE, status_channel,
                                ({"method": "child_bot", "bot_id": request_data.get("bot_id")}
                                 if request_data.get("is_child_bot") else None),
                                {"msg_a_id": placeholder.id if placeholder else None,
                                 "custom_emoji": request_data.get("placeholder_emoji") or PLACEHOLDER_EMOJI})
                        else:
                            response, _used, _was_fallback = await generation
                        status = "blocked_by_safety" if not response.candidates else "success"
                    finally:
                        self.cog._log_api_call(user_id=request_data['author_id'], guild_id=request_data['guild_id'], context="image_generation_prefetch", model_used=image_model, status=status)

                    if not response.candidates:
                        reason = "Safety Filter";
                        if response.prompt_feedback and response.prompt_feedback.block_reason: reason = response.prompt_feedback.block_reason.name.replace('_', ' ').title()
                        failure_reason = f"the safety filter ({reason})"
                    else:
                        candidate = response.candidates[0]
                        if candidate.finish_reason.name != 'STOP':
                            failure_reason = f"the process being stopped for reason: **{candidate.finish_reason.name.replace('_', ' ').title()}**"
                        else:
                            image_part = next((part.inline_data for part in candidate.content.parts if getattr(part, 'inline_data', None) and part.inline_data.mime_type.startswith('image/')), None)
                            if image_part:
                                image_data, image_mime = image_part.data, image_part.mime_type
                            image_part = None
                            if not image_data: failure_reason = "an unknown issue (the model returned no image data)"
                except Exception as e:
                    # A refusal already phrased for the user -- the data policy's -- keeps its words.
                    failure_reason = getattr(e, "formatted_reason", None) or f"an unexpected error: `{e}`"

                if image_data:
                    # Takes ownership of the file blob_stream already wrote; only a
                    # sub-threshold image is still bytes needing a write here. The suffix
                    # carries the type: an OpenRouter model may answer in JPEG.
                    request_data['generated_image_path'] = await self.cog.api_service.materialise_inline_data(
                        response, image_data, image_suffix_for_mime(image_mime))
                    failure_reason = refuse_oversized_upload(
                        request_data['generated_image_path'],
                        getattr(self.cog.bot.get_channel(request_data['channel_id']), 'guild', None))
                    if failure_reason:
                        request_data['generated_image_path'] = None
                # image_data and response are only rebound when the *next* request
                # arrives, and this worker spends most of its life blocked on the
                # queue below -- so without dropping them here, whatever the last
                # generation returned stays resident for the whole idle period. The
                # close() also unlinks a blob no request took.
                image_data = None
                if response is not None:
                    try:
                        response.close()
                    except Exception:
                        pass
                    response = None
                if request_data.get('generated_image_path'):
                    maybe_trim_malloc()

                request_data['failure_reason'] = failure_reason

                # Pass priority to next stage
                await self.cog.text_request_queue.put((priority, time.time(), request_data))
                self.cog.image_request_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                if is_gateway_shutdown(e):
                    break
                print(f"Error in image generation worker #{worker_id}: {e}"); traceback.print_exc()

    #: Bytes of a text attachment worth reading: the 40,000 characters it is cut to below, at
    #: UTF-8's four bytes a character at most, and one character more so a file just past
    #: the cut still says it was cut.
    _TEXT_ATTACHMENT_READ_BYTES = 40001 * 4

    async def _process_text_attachments(self, attachments: List[Any], client: httpx.AsyncClient) -> str:
        text_blocks = []

        count = 0
        for att in attachments:
            if count >= 2: break
            
            if isinstance(att, dict):
                url = att.get('url')
                filename = att.get('filename', 'attachment.txt')
                content_type = (att.get('content_type') or '').lower()
            else:
                url = att.url
                filename = att.filename
                content_type = (att.content_type or '').lower()
                
            is_text = content_type.startswith("text/") or filename.lower().endswith(TEXT_ATTACHMENT_EXTENSIONS)
            if not is_text or not url:
                continue
                
            if over_attachment_limit(att):
                text_blocks.append(skipped_attachment_note(att))
                continue

            try:
                # Read in chunks and cut at what the character cut below keeps. This was a
                # buffered GET cut to 5 MB afterwards, which bounded nothing: the whole
                # upload was in memory by then.
                body = await get_capped(client, url, self._TEXT_ATTACHMENT_READ_BYTES,
                                        timeout=10.0, truncate=True)
                if body.content is None:
                    raise ValueError(f"HTTP {body.status_code}")
                raw_bytes = body.content
                    
                decoded = raw_bytes.decode('utf-8', errors='replace')
                
                if '\x00' in decoded[:1000]:
                    continue
                    
                clean_text = decoded.strip()
                if not clean_text:
                    continue
                    
                if len(clean_text) > 40000:
                    clean_text = clean_text[:40000] + "\n[Content truncated at 40,000 characters]"
                    
                text_blocks.append(f"<text_attachment filename='{filename}'>\n{clean_text}\n</text_attachment>")
                count += 1
            except Exception as e:
                print(f"Failed to fetch or process text attachment {filename}: {e}")
                
        return "\n\n".join(text_blocks)

    def _get_image_gen_system_instruction(self, owner_id: int, profile_name: str) -> Optional[str]:
        effective_owner_id, effective_profile_name = \
            self.cog.profile_manager._resolve_effective_profile(owner_id, profile_name)

        source_prompts = self.cog.profile_manager._get_profile_prompts(effective_owner_id, effective_profile_name)

        if not source_prompts:
            return None

        # Get the general image style prompt
        encrypted_style_prompt = source_prompts.get("image_generation_prompt")
        style_prompt = self.cog.storage_manager._decrypt_data(encrypted_style_prompt) if encrypted_style_prompt else ""
        
        return style_prompt.strip() or None

    async def _handle_image_generation_request(self, message: discord.Message, prompt_content: str):
        try:
            effective_profile_owner_id = message.author.id
            effective_profile_name = self.cog.session_manager._get_active_user_profile_name_for_channel(effective_profile_owner_id, message.channel.id)

            index = self.cog.profile_manager._get_user_index(effective_profile_owner_id)
            is_borrowed = effective_profile_name in index.get("borrowed", [])
            profile_data = self.cog.profile_manager._get_profile_config(effective_profile_owner_id, effective_profile_name, is_borrowed) or {}

            if not profile_data.get("image_generation_enabled", False):
                return

            if self.cog.image_request_queue.full():
                await message.reply("The image generation backlog is currently full. Please try again in a moment.", delete_after=10)
                return

            placeholder_message = None
            # Check if the finisher is busy. If it is, we are queued.
            if self.cog.image_gen_semaphore.locked():
                # Both queues: generated images wait in the second for the finisher.
                qsize = self.cog.image_request_queue.qsize() + self.cog.text_request_queue.qsize()
                await message.reply(f"Your image generation request has been queued. You are #{qsize + 1} in line.", delete_after=10)
            
            used_prefix = image_command_prefix(prompt_content) or IMAGE_COMMAND_PREFIXES[0]
            prompt_text = image_command_prompt(prompt_content)
            if not prompt_text:
                await message.reply(f"Please provide a prompt after `{used_prefix}`.", delete_after=10)
                return

            effective_profile_owner_id = message.author.id
            effective_profile_name = self.cog.session_manager._get_active_user_profile_name_for_channel(effective_profile_owner_id, message.channel.id)

            # If the finisher is NOT busy and the queue is currently empty, we are first in line.
            # Send the placeholder immediately.
            if not self.cog.image_gen_semaphore.locked() and self.cog.image_request_queue.empty():
                 placeholders = await self.cog.generation_service._send_channel_message(
                    message.channel, f"{PLACEHOLDER_EMOJI}",
                    profile_owner_id_for_appearance=effective_profile_owner_id,
                    profile_name_for_appearance=effective_profile_name
                )
                 placeholder_message = placeholders[0] if placeholders else None

            index = self.cog.profile_manager._get_user_index(effective_profile_owner_id)
            is_borrowed = effective_profile_name in index.get("borrowed", [])
            profile_data = self.cog.profile_manager._get_profile_config(effective_profile_owner_id, effective_profile_name, is_borrowed) or {}
            dynamic_safety_settings = SAFETY_SETTINGS

            # Get appearance text
            source_owner_id, source_profile_name = self.cog.profile_manager._resolve_effective_profile(
                effective_profile_owner_id, effective_profile_name)

            source_prompts = self.cog.profile_manager._get_profile_prompts(source_owner_id, source_profile_name) or {}
            persona = source_prompts.get("persona", {})
            appearance_lines_encrypted = persona.get("appearance", [])
            appearance_text = "\n".join([self.cog.storage_manager._decrypt_data(line) for line in appearance_lines_encrypted])

            # The profile's own name and face, set or not -- never the bot's.
            bot_display_name, avatar_url = self.cog.generation_service._resolve_appearance_data(
                effective_profile_owner_id, effective_profile_name)

            final_prompt_text = prompt_text
            if appearance_text.strip():
                prompt_lower = prompt_text.lower()
                second_person_pronouns = ["you", "your", "yourself", "u", "ur"]
                # Check for pronouns or the profile's names
                if any(pronoun in prompt_lower.split() for pronoun in second_person_pronouns) or \
                   bot_display_name.lower() in prompt_lower or \
                   effective_profile_name.lower() in prompt_lower:
                    appearance_template = self.cog.global_prompts.get("IMAGE_APPEARANCE", DEFAULT_IMAGE_APPEARANCE)
                    final_prompt_text = appearance_template.format(appearance=appearance_text.strip(), prompt=prompt_text)

            system_instruction = self._get_image_gen_system_instruction(effective_profile_owner_id, effective_profile_name)

            reference_image_urls = []
            if message.reference and message.reference.message_id:
                ref_msg = message.reference.resolved
                if not ref_msg or not isinstance(ref_msg, discord.Message):
                    try:
                        ref_msg = await message.channel.fetch_message(message.reference.message_id)
                    except Exception: pass
                
                if ref_msg and isinstance(ref_msg, discord.Message) and ref_msg.author.id not in IGNORED:
                    for attachment in ref_msg.attachments:
                        if (attachment.content_type and attachment.content_type.startswith("image/")
                                and not over_attachment_limit(attachment)):
                            reference_image_urls.append({"url": attachment.url, "mime_type": attachment.content_type,
                                                         "reference": IMAGE_REF_REPLIED})
                            if len(reference_image_urls) >= 2: break
            
            if len(reference_image_urls) < 10 and message.attachments:
                for attachment in message.attachments:
                    if (attachment.content_type and attachment.content_type.startswith("image/")
                            and not over_attachment_limit(attachment)):
                        reference_image_urls.append({"url": attachment.url, "mime_type": attachment.content_type,
                                                     "reference": IMAGE_REF_ATTACHED})
                        if len(reference_image_urls) >= 10: break

            # Define local variables required for grounding logic
            guild_id = message.guild.id
            channel_id = message.channel.id
            owner_id = effective_profile_owner_id
            profile_name = effective_profile_name

            grounding_sources = []

            # The image's own search setting, never the profile's chat grounding_mode.
            if image_rag_enabled(profile_data):
                img_session = self.cog.multi_profile_channels.get(channel_id)

                stm_len = int(profile_data.get("stm_length", defaultConfig.CHATBOT_MEMORY_LENGTH))
                grounding_stm = min(10, stm_len)
                history_for_grounding = []
                if grounding_stm > 0:
                    g_bot_pid = self.cog.profile_manager._get_pid_from_name_any(owner_id, profile_name)
                    history_for_grounding = build_history_for_participant(
                        img_session.unified_log if img_session else [], g_bot_pid, profile_data,
                        hide_folded=compaction_enabled(img_session), timestamps=timestamps_shown(img_session),
                    )[-grounding_stm:]

                grounding_result = await self.cog.tools_service._get_hybrid_grounding_context(prompt_text, guild_id, history_for_grounding, profile_data, owner_id, safety_settings=dynamic_safety_settings, is_for_image=True, warning_channel=message.channel)
                if grounding_result:
                    grounding_context, sources, *_ = grounding_result
                    if grounding_context:
                        grounding_template = self.cog.global_prompts.get("IMAGE_GROUNDING", DEFAULT_IMAGE_GROUNDING)
                        final_prompt_text = grounding_template.format(prompt=prompt_text, grounding=grounding_context)
                        grounding_sources = sources

            request_data = {
                "is_child_bot": False, "author_id": message.author.id, "channel_id": message.channel.id, "guild_id": message.guild.id,
                "original_message_id": message.id, "original_content": message.content, "prompt_text": final_prompt_text, 
                # The prompt as asked, before appearance or grounding: what the file is named after.
                "image_prompt": prompt_text,
                "effective_profile_owner_id": effective_profile_owner_id, "effective_profile_name": effective_profile_name, 
                "bot_display_name": bot_display_name, "avatar_url": avatar_url, "safety_settings": dynamic_safety_settings,
                "system_instruction": system_instruction, "reference_image_urls": reference_image_urls, "placeholder_message": placeholder_message,
                "grounding_sources": grounding_sources,
                "image_generation_model": profile_data.get("image_generation_model", DEFAULT_IMAGE_MODEL),
                "image_generation_fallback_model": profile_data.get("image_generation_fallback_model"),
                # Carried rather than re-read off the profile in the worker: the request
                # may sit in the queue behind others while its owner edits the profile,
                # and the image should come back the shape it was asked for.
                "image_output": {k: profile_data.get(k)
                                 for k in IMAGE_OUTPUT_KEYS + IMAGE_SAMPLING_KEYS},
            }
            
            await self.cog.image_request_queue.put((IMAGE_QUEUE_PRIORITY, time.time(), request_data))

        except Exception as e:
            await message.reply(f"An error occurred while queueing your request: {e}", delete_after=10)
            traceback.print_exc()

    def _purge_channel_image_requests(self, channel_id: int):
        """Purges any pending image generation requests for a given channel from queues."""
        items = []
        while not self.cog.image_request_queue.empty():
            try:
                item = self.cog.image_request_queue.get_nowait()
                _, _, req_data = item
                if req_data.get('channel_id') != channel_id:
                    items.append(item)
                else:
                    self.cog.image_request_queue.task_done()
            except (asyncio.QueueEmpty, ValueError):
                break
        for item in items:
            self.cog.image_request_queue.put_nowait(item)

        text_items = []
        while not self.cog.text_request_queue.empty():
            try:
                item = self.cog.text_request_queue.get_nowait()
                _, _, req_data = item
                if req_data.get('channel_id') != channel_id:
                    text_items.append(item)
                else:
                    self.cog.text_request_queue.task_done()
            except (asyncio.QueueEmpty, ValueError):
                break
        for item in text_items:
            self.cog.text_request_queue.put_nowait(item)
