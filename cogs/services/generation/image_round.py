from ...utils.constants import PLACEHOLDER_EMOJI, DEFAULT_IMAGE_APPEARANCE, STATUS_IMAGINING_IMAGE
from ...utils.constants import SAFETY_SETTINGS
from ...utils.helpers import (_format_api_error, image_suffix_for_mime,
                             resolve_url_mode)
from ...utils.attachment_limits import refuse_oversized_upload
from ...utils.memory_tuning import maybe_trim_malloc
from ...utils import mem_probe
from .triggers import animated_parts


class ImageRoundMixin:
    """The single image generation a multi-profile round may run before its
    participants speak, so the generated image is available to every turn.
    """

    async def _run_image_generation_round(
        self, session, channel, generator_profile_key, image_gen_prompt,
        generator_display_name, first_participant, feedback_state, new_round_turn_data,
        generated_image_path_for_round=None, image_gen_placeholder_id=None, image_gen_error_msg=None,
    ):
        """Runs the round's one image generation and returns
        (generated_image_path_for_round, image_gen_placeholder_id, image_gen_error_msg).

        Lifted out of _multi_profile_worker rather than left inline: the response body
        carries the base64 payload and its memoised decode, and while this ran in the
        worker frame every one of those buffers stayed reachable for the whole
        participant loop below it. The explicit teardown in the finally block is kept,
        but returning from a frame of its own is what actually bounds their lifetime.

        The three values are passed in and returned so a profile with image generation
        disabled leaves the caller's state exactly as it found it.

        `feedback_state` is the first participant's state container, opened and
        registered by the worker's feedback step. The image heartbeat ticks that same
        container, so a placeholder it spawns is owned by the round from the moment it
        exists -- a cancel during a thirty-second image call used to strand it.
        """
        gen_owner_id, gen_profile_name = generator_profile_key
        gen_idx = self.cog.profile_manager._get_user_index(gen_owner_id)
        gen_is_b = gen_profile_name in gen_idx.get("borrowed", [])
        gen_cfg = self.cog.profile_manager._get_profile_config(gen_owner_id, gen_profile_name, gen_is_b) or {}

        if not gen_cfg.get("image_generation_enabled", False):
            return generated_image_path_for_round, image_gen_placeholder_id, image_gen_error_msg

        # Hoisted out of the try so the finally below can still read them when
        # generation raises: _generate_with_heartbeat mutates the container it
        # is handed, so a placeholder it created is recorded there even on the
        # error path, and the response owns any blob file that has to be unlinked.
        image_state_container = None
        response = None
        try:
            img_model_raw, img_fallbacks = self.cog.api_service.model_chain(
                gen_cfg, "image_generation_model", gen_owner_id)

            system_instruction = self.cog.media_service._get_image_gen_system_instruction(gen_owner_id, gen_profile_name)

            # Combine prompt with appearance if needed
            appearance_text = ""
            source_prompts = self.cog.profile_manager._get_profile_prompts(gen_owner_id, gen_profile_name) or {}
            if source_prompts:
                appearance_lines = source_prompts.get("persona", {}).get("appearance", [])
                appearance_text = "\n".join([self.cog.storage_manager._decrypt_data(line) for line in appearance_lines])

            final_prompt_text = image_gen_prompt
            if appearance_text.strip():
                prompt_lower = image_gen_prompt.lower()
                second_person_pronouns = ["you", "your", "yourself", "u", "ur"]
                if any(pronoun in prompt_lower.split() for pronoun in second_person_pronouns) or \
                   generator_display_name.lower() in prompt_lower or \
                   gen_profile_name.lower() in prompt_lower:
                    appearance_template = self.cog.global_prompts.get("IMAGE_APPEARANCE", DEFAULT_IMAGE_APPEARANCE)
                    final_prompt_text = appearance_template.format(appearance=appearance_text.strip(), prompt=image_gen_prompt)

            ref_images = []
            # A linked image is the generator's to draw from only with its URL Context on.
            links = resolve_url_mode(gen_cfg) != "off"
            for _, _, turn_media in new_round_turn_data:
                for media in turn_media:
                    if (media.get("mime_type", "").startswith("image/")
                            and (links or not media.get("from_link"))):
                        ref_images.append(media)
            # A GIF as its first frame, whatever the session shows the cast: a sheet of
            # frames handed to an image model invites it to draw a grid.
            ref_images = await animated_parts(ref_images[:10], "first")

            parts = [final_prompt_text]
            for ref in ref_images[:10]:
                # Numbered only: the round's turn data does not say who posted which.
                parts.append({"url": ref["url"], "mime_type": ref.get("mime_type", "image/png"),
                              "reference": None})

            # Determine safety
            dynamic_safety_settings = SAFETY_SETTINGS

            # Built per attempt by the model factory, which keys it for whichever provider
            # the attempt names -- so a primary that cannot run here still hands over to its
            # fallback. Named by id until then, so the `finally` that logs the call always
            # has something to name.
            image_model = img_model_raw

            status = "api_error"

            # Image generation is the slowest call in the system (tens of
            # seconds) and was the one path with no heartbeat: the placeholder
            # created above just sat as a static emoji until the image landed.
            # Resolve the placeholder id first so _generate_with_heartbeat has
            # something to edit. _await_turn_feedback only waits: the participant
            # loop waits on the same send later and finds it already recorded.
            gen_app_name, gen_app_avatar = self._resolve_appearance_data(gen_owner_id, gen_profile_name)
            if feedback_state is not None:
                await self._await_turn_feedback(feedback_state)
                image_state_container = feedback_state
            else:
                image_state_container = {
                    'msg_a_id': None,
                    'msg_b_id': None,
                    'app_name': gen_app_name,
                    'app_avatar': gen_app_avatar,
                    'message_type': "text",
                    'custom_emoji': gen_cfg.get("placeholder_emoji") or PLACEHOLDER_EMOJI,
                }
            img_msg_a_id = image_state_container.get('msg_a_id')

            async def _attempt(raw_name, _is_fallback):
                nonlocal image_model
                image_model = self.cog.media_service.build_image_model(
                    raw_name, channel.guild.id, gen_owner_id, system_instruction,
                    dynamic_safety_settings, gen_cfg, config_owner_id=gen_owner_id)
                # image_state_container is mutated in place by the heartbeat, so a retry
                # edits the placeholder the first attempt made rather than adding one.
                return await self._generate_with_heartbeat(
                    image_model,
                    [{'role': 'user', 'parts': parts}],
                    None,
                    channel,
                    first_participant,
                    img_msg_a_id,
                    app_name=gen_app_name,
                    app_avatar=gen_app_avatar,
                    existing_state=image_state_container,
                    status_label=STATUS_IMAGINING_IMAGE,
                )

            with mem_probe.probe("  image gen: API call", peak=False):
                result, _used, _was_fallback = await self.cog.api_service.run_with_fallback(
                    img_model_raw, img_fallbacks, _attempt, label="Image generation")
            response, image_state_container = result
            status = "blocked_by_safety" if not response.candidates else "success"

            if not response.candidates:
                reason = "Safety Filter"
                if response.prompt_feedback and response.prompt_feedback.block_reason: 
                    reason = response.prompt_feedback.block_reason.name.replace('_', ' ').title()
                image_gen_error_msg = f"the safety filter ({reason})"
            else:
                candidate = response.candidates[0]
                if candidate.finish_reason.name != 'STOP':
                    image_gen_error_msg = f"process stopped: {candidate.finish_reason.name.replace('_', ' ').title()}"
                else:
                    image_part = next((part.inline_data for part in candidate.content.parts if getattr(part, 'inline_data', None) and part.inline_data.mime_type.startswith('image/')), None)
                    img_data = image_part.data if image_part else None
                    if img_data:
                        # Already on disk: the response streamed it there rather
                        # than through the heap (cogs/utils/blob_stream), so this
                        # is a rename. A small enough image is still bytes and
                        # gets written here, exactly as it always was. The suffix
                        # carries the type: an OpenRouter model may answer in JPEG.
                        with mem_probe.probe("  image gen: to file"):
                            generated_image_path_for_round = await self.cog.api_service.materialise_inline_data(
                                response, img_data, image_suffix_for_mime(image_part.mime_type))
                        img_data = None
                        image_gen_error_msg = refuse_oversized_upload(generated_image_path_for_round, channel.guild)
                        if image_gen_error_msg:
                            generated_image_path_for_round = None
                    else:
                        image_gen_error_msg = "no image data returned"
                    image_part = None

            self.cog._log_api_call(user_id=session.config.owner_id or 0, guild_id=channel.guild.id, context="image_generation_multi", model_used=image_model, status=status)

        except Exception as e:
            # The channel is told it (`fail_reason`), so the journal is not.
            image_gen_error_msg = _format_api_error(e)
        finally:
            # The heartbeat spawns its own placeholder when the generator is a
            # child bot that sends none of its own — in that case feedback_task
            # is None, so this id exists nowhere else and the participant loop
            # below would never delete it, leaving a stranded "Still
            # generating..." message in the channel.
            if image_state_container:
                image_gen_placeholder_id = image_state_container.get('msg_a_id')

            # The response no longer carries the image -- blob_stream diverted it
            # to a file on the way off the socket -- so this is now about the file
            # rather than the bytes: close() unlinks any blob the round did not
            # take, which is what a safety block or a fallback retry leaves behind.
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            response = None
            candidate = None
            image_state_container = None

            # Kept, smaller in scope than it was. The multi-megabyte frees this
            # used to answer for are gone with the buffered read, but the round
            # still churns the allocator through the skeleton parse and the File
            # API upload of the generated image, and an arena that is never
            # trimmed is how the resident set ratchets. Rate-limited, so a round
            # that also moves media through the File API trims once, not twice.
            maybe_trim_malloc()

        return generated_image_path_for_round, image_gen_placeholder_id, image_gen_error_msg
