import time
import uuid
import asyncio
import discord
from typing import Optional, List, Tuple

from ...utils.constants import (PLACEHOLDER_EMOJI, PROFILE_MESSAGE_MAX_LENGTH, STATUS_THINKING, TYPING_EDIT_SECONDS,
                               WEBHOOK_TYPING_EDIT_SECONDS)
from ...utils.helpers import (_yield_message_chunks, default_profile_avatar_url, expand_server_emojis,
                              tighten_line_spacing, upload_too_large)
from ._shared import _strip_neuro_update_and_scrub
from .typing_pacer import Pace, TypingPacer, TypingSource, typing_pace


class DeliveryMixin:
    """Discord message delivery: webhook/appearance resolution, Realistic Typing
    (`typing_pacer`), chunked sending, and turn-warning dispatch (to a channel or a child bot).
    """

    def _webhook_identity(self, owner_id: int, profile_name: str) -> Tuple[str, str]:
        """The name and avatar a profile posts under through the channel's webhook. A profile
        with no appearance still speaks as itself: its own name, and one of Discord's default
        avatars rather than the bot's face."""
        _, effective_profile_name = self.cog.profile_manager._resolve_effective_profile(owner_id, profile_name)
        # The speaker, not its source: a borrow's mood avatar follows the borrow's levels.
        appearance = self.cog.profile_manager._get_user_appearance(owner_id, profile_name) or {}
        if appearance.get("custom_display_name") or appearance.get("custom_avatar_url"):
            return (appearance.get("custom_display_name") or profile_name,
                    appearance.get("custom_avatar_url") or default_profile_avatar_url(effective_profile_name))
        return profile_name, default_profile_avatar_url(profile_name)

    def _webhook_transport(self, channel, username: str, avatar_url: str, signer,
                           embeds: Optional[List[discord.Embed]] = None):
        """`TypingPacer`'s post, edit and delete through the channel's webhook. `embeds`
        ride the first message."""
        run = self.cog.server_manager.run_webhook

        async def post(text: str, files: Optional[list], first: bool):
            kwargs = {"content": text, "username": username, "avatar_url": avatar_url, "wait": True,
                      "embeds": embeds if first and embeds else []}
            if files:
                kwargs["files"] = files
            message = await run(channel, "send", signer=signer, **kwargs)
            if message is None:
                raise ValueError("The channel's webhook went away mid-reply.")
            return message

        async def edit(target, text: str, files: Optional[list]):
            kwargs = {"content": text}
            if files:
                kwargs["attachments"] = [*getattr(target, "attachments", ()), *files]
            return await run(channel, "edit_message", getattr(target, "id", target), signer=signer, **kwargs)

        async def delete(target):
            await run(channel, "delete_message", getattr(target, "id", target))

        return post, edit, delete

    def _typing_source(self, owner_id: int, profile_name: str, participant_names, guild,
                       lead: str = "") -> TypingSource:
        """A reply as it streams, shown as its finished text will be: scrubbed, spaced and
        with its emojis expanded."""
        author_config = self.cog.profile_manager.author_config(owner_id, profile_name)

        def scrub(raw: str) -> str:
            return _strip_neuro_update_and_scrub(raw, participant_names)

        def dress(text: str) -> str:
            text = tighten_line_spacing(text, author_config)
            return expand_server_emojis(text, guild) if guild is not None else text
        return TypingSource(scrub, lead, dress)

    async def _start_seat_typing(self, channel, participant, state_container, p_config, *,
                                 owner_id: int, profile_name: str, participant_names, guild,
                                 lead: str = "", reply_to_id: Optional[int] = None, ping: bool = False,
                                 files=None, preview: bool = False) -> TypingPacer:
        """Realistic Typing for a seat's turn, started before its reply is asked for, so the
        reply shows as it streams (`_attempt_reply`'s `typing_source`). Its task is the
        container's `typing_task`; the caller hands it the final text (`TypingSource.finish`).

        The turn's placeholder comes down as the reply's first message is posted (`take`):
        edited into the reply, it sat above whatever was said while the round settled and
        generated, the messages it answers. The first message becomes the placeholder when
        a round that called a function takes its text back (`give_back`) -- with the status
        line, until the next round writes.

        `preview`, the Live Preview with typing off: the reply streams into the
        placeholder's status writes (`state_container['preview']`, signed as the seat), and
        is written whole into it once final (`at_once`) -- posted afresh, the text would
        vanish and come back. A child bot's still comes down: an edit leaves "typing...".
        """
        bot_id = participant.get('bot_id') if participant.get('method') == 'child_bot' else None
        signer = (owner_id, profile_name)
        if bot_id:
            post, edit, delete = self.cog.child_bot_manager.typing_transport(
                bot_id, channel.id, signer, reply_to_id=reply_to_id, ping=ping)
            pace = Pace() if preview else await self.cog.child_bot_manager.child_pace(
                bot_id, {"pace": typing_pace(p_config, PLACEHOLDER_EMOJI)})
        else:
            post, edit, delete = self._webhook_transport(
                channel, *self._webhook_identity(owner_id, profile_name), signer)
            pace = Pace() if preview else typing_pace(p_config, PLACEHOLDER_EMOJI)
        lock = self._placeholder_lock(state_container)

        async def take():
            async with lock:
                state_container['typing_owns'] = True
            await self._await_turn_feedback(state_container)
            msg_id, state_container['msg_a_id'] = state_container.get('msg_a_id'), None
            if msg_id and preview and not bot_id:
                return msg_id
            if msg_id:
                # Alongside the first post, not ahead of it: where the reply lands does
                # not depend on when the placeholder goes.
                task = asyncio.ensure_future(self._safe_delete_placeholder(channel, msg_id, bot_id=bot_id))
                self.cog.background_tasks.add(task)
                task.add_done_callback(self.cog.background_tasks.discard)
            return None

        async def give_back(message):
            async with lock:
                state_container['msg_a_id'] = message.id
                state_container['typing_owns'] = False
                started = state_container.get('started', time.monotonic())
                await self._write_placeholder_status(
                    channel, participant, state_container,
                    self._status_line(STATUS_THINKING, time.monotonic() - started))

        pacer = TypingPacer(self._typing_source(owner_id, profile_name, participant_names, guild, lead), pace, post, edit, delete,
                            take=take, give_back=give_back, files=files, at_once=preview,
                            edit_seconds=TYPING_EDIT_SECONDS if bot_id else WEBHOOK_TYPING_EDIT_SECONDS)
        if preview:
            state_container['preview'] = (pacer.source, signer)
        # For the speech status under the reply once it is typed (`_edit_placeholder_status`).
        state_container['pacer'] = pacer
        state_container['typing_task'] = asyncio.create_task(pacer.run())
        return pacer

    @staticmethod
    async def _typed_messages(pacer: TypingPacer, state_container) -> Optional[List[discord.Message]]:
        """The typed reply's messages once all of it is shown (`TypingSource.finish` first),
        or None when typing failed before anything posted, for the caller's own send."""
        task = state_container.get('typing_task')
        if task is None:
            return pacer.messages or None
        try:
            return await task
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"Realistic typing failed: {e}")
            return pacer.messages or None

    async def _send_channel_message(self,
                                   channel: discord.abc.Messageable,
                                   content: str,
                                   embeds: Optional[List[discord.Embed]] = None,
                                   reply_to: Optional[discord.Message] = None,
                                   mention_user: bool = False,
                                   store_prompt_for_id: Optional[str] = None,
                                   target_message_to_edit: Optional[discord.Message] = None,
                                   profile_owner_id_for_appearance: Optional[int] = None,
                                   profile_name_for_appearance: Optional[str] = None,
                                   file: Optional[discord.File] = None,
                                   bypass_typing: bool = False,
                                   signer: Optional[Tuple[int, str]] = None
                                   ) -> List[discord.Message]:
        """Sends `content` as the profile, and sends it again without `file` if Discord
        refuses the file as too large.

        The file only ever rides the first message, so a refusal means nothing has posted
        and the second send duplicates nothing. Without it the refusal escaped and took the
        text with it: a voice line past the server's upload limit lost the reply it read.

        Every message is signed as `signer`, (owner ID, profile name), which defaults to
        the appearance profile: a caller showing a borrow's source names the borrow here.
        """
        if signer is None and profile_owner_id_for_appearance is not None and profile_name_for_appearance:
            signer = (profile_owner_id_for_appearance, profile_name_for_appearance)
        kwargs = dict(embeds=embeds, reply_to=reply_to, mention_user=mention_user,
                      store_prompt_for_id=store_prompt_for_id,
                      target_message_to_edit=target_message_to_edit,
                      profile_owner_id_for_appearance=profile_owner_id_for_appearance,
                      profile_name_for_appearance=profile_name_for_appearance,
                      bypass_typing=bypass_typing, signer=signer)
        # Only a character's own line counts: a plain notice the bot is barred from says
        # nothing about the webhook its characters speak through.
        refusal_key = (None, channel.id) if profile_name_for_appearance else None
        try:
            sent = await self._send_channel_message_once(channel, content, file=file, **kwargs)
        except discord.HTTPException as e:
            if refusal_key and isinstance(e, discord.Forbidden):
                self.cog.refused_sends[refusal_key] = time.monotonic()
            if file is None or not upload_too_large(e):
                raise
            print(f"Discord refused {file.filename} as too large; sending the message without it.")
            if not content.strip() and not embeds:
                return []
            sent = await self._send_channel_message_once(channel, content, **kwargs)
        if refusal_key and sent:
            self.cog.refused_sends.pop(refusal_key, None)
        return sent

    async def _send_channel_message_once(self,
                                         channel: discord.abc.Messageable,
                                         content: str,
                                         embeds: Optional[List[discord.Embed]] = None,
                                         reply_to: Optional[discord.Message] = None,
                                         mention_user: bool = False,
                                         store_prompt_for_id: Optional[str] = None,
                                         target_message_to_edit: Optional[discord.Message] = None,
                                         profile_owner_id_for_appearance: Optional[int] = None,
                                         profile_name_for_appearance: Optional[str] = None,
                                         file: Optional[discord.File] = None,
                                         bypass_typing: bool = False, # [NEW] Flag to skip delays
                                         signer: Optional[Tuple[int, str]] = None
                                         ) -> List[discord.Message]:

        if not content.strip() and target_message_to_edit:
            try:
                await target_message_to_edit.delete()
            except (discord.NotFound, discord.Forbidden):
                pass
            return []

        is_placeholder = (content == f"{PLACEHOLDER_EMOJI}")
        if is_placeholder:
            signer = None   # nothing of the character's: the reply that replaces it is signed

        # Seeded before the appearance block, which is the only place they were bound.
        # A caller that passes no profile -- a refusal notice in _multi_profile_worker
        # is the one such call site -- skipped that block
        # entirely and then hit `if is_realistic_typing` and `if use_webhook`, raising
        # UnboundLocalError while trying to deliver the very message explaining the
        # refusal. Defaults describe a plain bot-authored message with no typing
        # simulation, which is what a system notice should be.
        use_webhook = False
        is_realistic_typing = False
        profile_data_to_use = {}
        custom_display_name_to_use = None
        custom_avatar_url_to_use = None

        if profile_owner_id_for_appearance is not None and profile_name_for_appearance:
            index = self.cog.profile_manager._get_user_index(profile_owner_id_for_appearance)
            is_borrowed = profile_name_for_appearance in index.get("borrowed", [])
            profile_data_to_use = self.cog.profile_manager._get_profile_config(profile_owner_id_for_appearance, profile_name_for_appearance, is_borrowed) or {}
            
            custom_emoji = profile_data_to_use.get("placeholder_emoji")
            if is_placeholder and custom_emoji:
                content = custom_emoji

            is_realistic_typing = profile_data_to_use.get("realistic_typing_enabled", False)
            use_webhook = True
            custom_display_name_to_use, custom_avatar_url_to_use = self._webhook_identity(
                profile_owner_id_for_appearance, profile_name_for_appearance)

        # [FIX] Never execute realistic typing on placeholder dispatches or when bypassed
        if is_placeholder or bypass_typing:
            is_realistic_typing = False
            if is_placeholder:
                content = self._placeholder(content)

        if target_message_to_edit and use_webhook and not is_placeholder:
            try:
                if isinstance(channel, (discord.TextChannel, discord.Thread)):
                    try:
                        await self.cog.server_manager.run_webhook(
                            channel, "delete_message", target_message_to_edit.id)
                    except discord.NotFound:
                        pass
                    except discord.HTTPException:
                        await target_message_to_edit.delete()
                else:
                    await target_message_to_edit.delete()
            except discord.NotFound:
                pass
            except Exception as e:
                print(f"Failed to delete placeholder message {target_message_to_edit.id}: {e}")
            target_message_to_edit = None

        sent_messages_list: List[discord.Message] = []

        if file and not is_realistic_typing:
            if not content.endswith("\n​"):
                content += "\n​"

        if reply_to and not is_placeholder and profile_data_to_use.get(
                "response_mode", "regular") in ("mention", "mention_reply"):
            content = f"{reply_to.author.mention} {content}"

        if is_realistic_typing and isinstance(channel, (discord.TextChannel, discord.Thread)):
            post, edit, delete = self._webhook_transport(
                channel, custom_display_name_to_use, custom_avatar_url_to_use, signer, embeds=embeds)
            pacer = TypingPacer(TypingSource.whole(content), typing_pace(profile_data_to_use, PLACEHOLDER_EMOJI),
                                post, edit, delete, files=(lambda: [file]) if file else None,
                                edit_seconds=WEBHOOK_TYPING_EDIT_SECONDS)
            try:
                sent_messages_list = await pacer.run()
            except asyncio.CancelledError:
                # Shown whole on its way out (`TypingPacer.run`), and kept: the caller records it.
                return pacer.messages
            except Exception as e:
                if pacer.messages:
                    print(f"Realistic typing stopped part way: {e}")
                    return pacer.messages
                if file and upload_too_large(e):
                    # Straight to _send_channel_message, which drops the file: the standard
                    # send below would only upload it again for the same answer.
                    raise
                print(f"Realistic typing failed, falling back to standard send. Error: {e}")
            else:
                if sent_messages_list and store_prompt_for_id:
                    self.cog.message_id_to_original_prompt[sent_messages_list[0].id] = store_prompt_for_id
                return sent_messages_list

        is_first_chunk = True

        # Short of 2000 on purpose: any message a profile sends can be edited, and the
        # edit adds a line (PROFILE_MESSAGE_MAX_LENGTH).
        for chunk in _yield_message_chunks(content, PROFILE_MESSAGE_MAX_LENGTH):
            if not is_first_chunk:
                # Between chunks only: after the last, it held up everything the turn does next.
                await asyncio.sleep(0.5)
            current_target_to_edit = target_message_to_edit if is_first_chunk else None
            current_reply_to = reply_to if is_first_chunk else None
            current_store_prompt = store_prompt_for_id if is_first_chunk else None
            current_embeds_for_api = embeds if is_first_chunk and embeds else []
            current_file_for_api = file if is_first_chunk and file else None

            if current_file_for_api and current_target_to_edit:
                try:
                    await current_target_to_edit.delete()
                except (discord.NotFound, discord.Forbidden):
                    pass
                current_target_to_edit = None

            final_content_for_send = chunk

            sent_message_part: Optional[discord.Message] = None

            if use_webhook and isinstance(channel, (discord.TextChannel, discord.Thread)):
                try:
                    send_kwargs = {
                        "content": final_content_for_send,
                        "username": custom_display_name_to_use,
                        "avatar_url": custom_avatar_url_to_use,
                        "embeds": current_embeds_for_api,
                        "wait": True
                    }
                    if current_file_for_api: send_kwargs["file"] = current_file_for_api

                    # run_webhook, not a bare send: a webhook deleted in the server used to
                    # send every profile here permanently, under the bot's own name.
                    sent_message_part = await self.cog.server_manager.run_webhook(
                        channel, "send", signer=signer, **send_kwargs)
                except RuntimeError as e:
                    if "Session is closed" in str(e): return sent_messages_list
                    print(f"Webhook send failed, falling back to regular message. Error: {e}")
                    sent_message_part = None
                except Exception as e:
                    if current_file_for_api and upload_too_large(e):
                        # The file was refused, not the webhook: channel.send would upload
                        # it again for the same answer. _send_channel_message drops it.
                        raise
                    print(f"Webhook send failed, falling back to regular message. Error: {e}")
                    sent_message_part = None

            if not sent_message_part:
                # Signed here too: run_webhook signs only what it sends.
                final_content_for_send = self.cog.profile_manager.signed(channel, signer, final_content_for_send)
                try:
                    if current_target_to_edit:
                        try:
                            sent_message_part = await current_target_to_edit.edit(content=final_content_for_send, embeds=current_embeds_for_api)
                        except discord.HTTPException:
                            sent_message_part = await channel.send(final_content_for_send, embeds=current_embeds_for_api, file=current_file_for_api)
                    else:
                        sent_message_part = await channel.send(final_content_for_send, embeds=current_embeds_for_api, file=current_file_for_api)
                except RuntimeError as e:
                    if "Session is closed" in str(e): return sent_messages_list
                    raise

            if sent_message_part:
                sent_messages_list.append(sent_message_part)
                if current_store_prompt:
                    self.cog.message_id_to_original_prompt[sent_message_part.id] = store_prompt_for_id

            is_first_chunk = False

        return sent_messages_list

    async def _dispatch_warnings(self, channel, participant_method, bot_id, warnings, owner_id, profile_name, session=None, turn_object=None):
        if not warnings: return
        warning_text = "\n".join([f"-# {i+1}. {w}" for i, w in enumerate(warnings)])
        try:
            if participant_method == 'child_bot' and bot_id:
                corr_id = str(uuid.uuid4())
                if turn_object and session:
                    self.cog.pending_child_confirmations[corr_id] = {
                        "event": asyncio.Event(), "type": "multi_profile", "participant": {"bot_id": bot_id},
                        "channel_id": channel.id, "turn_id": turn_object["turn_id"]
                    }
                await self.cog.manager_queue.put({
                    "action": "send_to_child", "bot_id": bot_id,
                    "payload": {
                        "action": "send_message", "channel_id": channel.id,
                        "content": warning_text, "realistic_typing": False,
                        "reply_to_id": None, "ping": False, "signer": (owner_id, profile_name),
                        "correlation_id": corr_id if (turn_object and session) else None
                    }
                })
            else:
                sent_msgs = await self._send_channel_message(
                    channel, warning_text,
                    profile_owner_id_for_appearance=owner_id,
                    profile_name_for_appearance=profile_name,
                    bypass_typing=True
                )
                if sent_msgs and turn_object and session:
                    turn_object.setdefault("message_ids", []).extend([m.id for m in sent_msgs])
                    await self.cog.session_manager.flush_session((channel.id, None, None), session.config.type)
        except Exception as e:
            print(f"Failed to dispatch warnings: {e}")
