
import time
import asyncio
import discord
from typing import Optional

from ...utils.constants import (PLACEHOLDER_EMOJI, DELIVERY_HARD_TIMEOUT_SECONDS, STATUS_QUEUED,
                                STATUS_THINKING, HEARTBEAT_SECONDS, PROFILE_MESSAGE_MAX_LENGTH,
                                STATUS_SPEAKING, TYPING_EDIT_SECONDS)
from ...utils.loop_probe import note_reply
from ...utils.helpers import COLLAPSE_WINDOW, collapse_start
from . import latency
from .gate import generation_gate
from .typing_pacer import preview


class HeartbeatMixin:
    """Placeholder message lifecycle and the heartbeat-driven generation call
    that keeps a live status update in Discord while the model responds.
    """

    async def _safe_delete_placeholder(self, channel, message_id, bot_id=None):
        if not message_id: return

        if bot_id:
            try:
                await self.cog.manager_queue.put({
                    "action": "send_to_child", "bot_id": bot_id,
                    "payload": {
                        "action": "delete_message",
                        "channel_id": channel.id,
                        "message_id": message_id
                    }
                })
            except Exception:
                pass

        max_retries = 3
        backoff = 1.0

        for attempt in range(max_retries):
            try:
                # Acquired first because delete_message returns None either way, so its
                # result cannot say whether the channel simply has no webhook. A message
                # owned by a child bot raises NotFound (10008) here and falls through to
                # the client delete below, which is what the outer try is for.
                if await self.cog.server_manager._get_or_create_webhook(channel):
                    await self.cog.server_manager.run_webhook(
                        channel, "delete_message", message_id)
                    return
            except Exception:
                # If the message was sent by a Child Bot, the webhook will throw an error (usually NotFound).
                # We must pass here to ensure we fall through to the standard client deletion below.
                pass

            try:
                msg = await channel.fetch_message(message_id)
                await msg.delete()
                return
            except discord.NotFound:
                return # The message genuinely no longer exists in the channel
            except discord.Forbidden:
                # The server's permissions: no retry changes that, and every 403 counts
                # toward Discord's invalid-request ban.
                return
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"Failed to delete placeholder {message_id} after {max_retries} attempts: {e}")
                    return

            await asyncio.sleep(backoff)
            backoff *= 2.0

    async def _send_child_bot_placeholder(self, bot_id: str, channel_id: int, custom_emoji: str,
                                          text: Optional[str] = None) -> Optional[int]:
        """Posts a placeholder as `bot_id`, in the only emoji that child can render.

        The emoji and the status line are separate arguments so that every placeholder a
        child bot sends is composed here, after resolution. Composing first and resolving
        the finished string would mean parsing markup back out of it, and skipping
        resolution is how the parent's placeholder GIF reached a channel as literal
        `<a:name:id>` text.
        """
        custom_emoji = await self.cog.child_bot_manager.resolve_emoji_for_child(bot_id, custom_emoji)
        sent = await self.cog.child_bot_manager.execute_send(bot_id, {
            "channel_id": channel_id,
            "content": self._placeholder(custom_emoji, text),
            "realistic_typing": False, "signer": None,
        })
        if sent:
            return sent[-1].id
        return None

    async def _open_turn_feedback(self, session, channel, participant, p_settings=None):
        """Puts a turn's placeholder or typing indicator up, owned from the first instant.

        Returns the turn's state container, already registered in `in_flight`, and the
        order is the point. The round's teardown only sweeps registered containers, and
        the worker used to send the placeholder first and register its container several
        awaits later -- grounding, image generation, LTM recall, the critic -- so a
        cancel or an error anywhere in that gap left the placeholder in the channel for
        good. Registering early costs /cancel nothing: is_delivering only counts a live
        `sending_task`.

        The send runs as its own task and records `msg_a_id` itself when it lands, the
        same arrangement as `maybe_spawn`: cancelling whoever waits on it must not lose
        the id of a message Discord has already posted. `_await_turn_feedback` is how
        anything that needs the id waits, and `_stop_sending_heartbeat` -- so every
        teardown -- waits the same way.
        """
        owner_id, profile_name = participant['owner_id'], participant['profile_name']
        if p_settings is None:
            index = self.cog.profile_manager._get_user_index(owner_id)
            is_borrowed = profile_name in index.get("borrowed", [])
            p_settings = self.cog.profile_manager._get_profile_config(
                owner_id, profile_name, is_borrowed) or {}

        app_name, app_avatar = self._resolve_appearance_data(owner_id, profile_name)
        state_container = {
            'msg_a_id': None,
            'msg_b_id': None,
            'app_name': app_name,
            'app_avatar': app_avatar,
            'message_type': "text",
            'custom_emoji': p_settings.get("placeholder_emoji") or PLACEHOLDER_EMOJI,
            # Carried on the container so the round teardown can delete a child bot's
            # placeholder without the participant dict, which it no longer has by the
            # time it sweeps.
            'bot_id': participant.get('bot_id'),
            'placeholder_owned': True,
            # The turn's clock: every status line on this placeholder counts from here,
            # so it reads 0:00 when posted and never restarts between steps.
            'started': time.monotonic(),
        }
        self.cog.session_manager.register_in_flight(session, state_container)

        is_child = participant.get('method') == 'child_bot'

        async def _post():
            if is_child:
                msg_id = await self._send_child_bot_placeholder(
                    participant['bot_id'], channel.id, state_container['custom_emoji'])
            else:
                sent = await self._send_channel_message(
                    channel, f"{PLACEHOLDER_EMOJI}",
                    profile_owner_id_for_appearance=owner_id,
                    profile_name_for_appearance=profile_name,
                    bypass_typing=True)
                msg_id = sent[0].id if sent else None
            if msg_id:
                state_container['msg_a_id'] = msg_id
            # Recorded first: the id is the only thing that can take the placeholder down.
            await self._keep_typing(participant, channel.id, state_container)
            return msg_id

        state_container['feedback_task'] = asyncio.create_task(_post())
        # One yield, so the send is actually on its way before the caller carries on.
        # create_task only schedules it, and the trigger intake that follows the first
        # call can run a long way without suspending when a message has nothing to fetch.
        await asyncio.sleep(0)
        return state_container

    async def _await_turn_feedback(self, state_container):
        """Waits for the placeholder `_open_turn_feedback` sent, without ever cancelling it.

        asyncio.wait rather than an await on the task: a cancelled caller must leave the
        send running, because the message may already be posted and the task is the only
        thing that will learn its id. A send that failed is a turn without a placeholder,
        not a failed turn, so its exception is reported and goes no further.
        """
        task = state_container.get('feedback_task') if state_container else None
        if task is None:
            return
        await asyncio.wait((task,))
        state_container['feedback_task'] = None
        if not task.cancelled() and task.exception() is not None:
            print(f"Feedback task error: {task.exception()}")

    async def _keep_typing(self, participant, channel_id, state_container):
        """A child bot types beside its placeholder, from the moment it posts to the reply.

        After the post, never before it: a child bot's send ends its own typing, and
        Discord clears the indicator on any message. Called again on every tick, which
        restarts it if a send in between (a warning) ended it, and costs nothing while it
        runs. Direct rather than through manager_queue: a start queued on the last tick
        could run after the reply's send, which is direct, and type on beneath the answer.

        Only a new message ends the indicator, so not where none is coming: once the reply
        is posted and being typed (`typing_owns`), or on a regeneration, which only edits.
        """
        if state_container.get('typing_owns') or not state_container.get('placeholder_owned', True):
            return
        if participant and participant.get('method') == 'child_bot' and participant.get('bot_id'):
            await self.cog.child_bot_manager.execute_typing(
                participant['bot_id'], {"channel_id": channel_id})

    @staticmethod
    def _status_line(label: str, elapsed: float) -> str:
        """`-# Searching the web... (0:20)`: the line a heartbeat writes under the emoji."""
        return f"-# {label}... ({int(elapsed) // 60}:{int(elapsed) % 60:02d})"

    @classmethod
    def _placeholder(cls, emoji: str, line: Optional[str] = None) -> str:
        """Every placeholder's whole content: `# <emoji>` over its status line, one message.

        The heading keeps the emoji large once text sits beside it (an emoji alone is
        drawn large anyway; with text it shrinks). No line is the turn's first, at 0:00.
        """
        return f"# {emoji}\n{line or cls._status_line(STATUS_THINKING, 0)}"

    @staticmethod
    def _placeholder_lock(state_container) -> asyncio.Lock:
        """Held by every status write to a turn's placeholder and by Realistic Typing taking
        it over (`typing_owns`), so a status edit already on its way never lands on typed
        text. A child bot's edits are queued in order (`_queue_edit`), so they are queued
        under it too."""
        return state_container.setdefault('edit_lock', asyncio.Lock())

    async def _edit_placeholder_status(self, channel, participant, state_container, text):
        """Writes `text` under the emoji of a placeholder that already exists.

        Creates nothing: whoever opened the turn owns its placeholder, and a message made
        here would be one no teardown knows about. Covers the four shapes a placeholder
        takes -- a child bot's own message, a Global Chat card (drawn whole by its `draw`),
        an embed, a webhook message. Writes nothing while the reply is being typed into it.

        Once the typed reply is all shown, speech is the one step left to say: its line goes
        under the reply (`TypingPacer.footnote`), and the audio's arrival takes it off.
        """
        async with self._placeholder_lock(state_container):
            if not state_container.get('typing_owns'):
                await self._write_placeholder_status(channel, participant, state_container, text)
            elif state_container.get('phase_label') == STATUS_SPEAKING:
                task, pacer = state_container.get('typing_task'), state_container.get('pacer')
                if pacer is not None and task is not None and task.done():
                    await pacer.footnote(text)

    @staticmethod
    def _with_preview(state_container, content: str):
        """`content` with the Live Preview under it (`_start_seat_typing`), and who signs it:
        the seat once it holds the character's words, else no one. Marks what it showed,
        for `_preview_due`."""
        source, signer = state_container.get('preview') or (None, None)
        if source is None:
            return content, None
        state_container['preview_mark'] = (source.epoch, len(source.raw), time.monotonic())
        block = preview(source.said(), PROFILE_MESSAGE_MAX_LENGTH - len(content) - 1)
        return (f"{content}\n{block}", signer) if block else (content, None)

    @staticmethod
    def _preview_due(state_container) -> bool:
        """The Live Preview has text it has not shown, and last wrote `TYPING_EDIT_SECONDS`
        ago: a status write between heartbeats, at typing's rate (a seat does one or the
        other, never both)."""
        source = ((state_container or {}).get('preview') or (None,))[0]
        if source is None:
            return False
        epoch, length, at = state_container.get('preview_mark', (None, None, 0.0))
        return ((source.epoch, len(source.raw)) != (epoch, length)
                and time.monotonic() - at >= TYPING_EDIT_SECONDS)

    async def _write_placeholder_status(self, channel, participant, state_container, text):
        msg_a_id = state_container.get('msg_a_id')
        custom_emoji = state_container.get('custom_emoji', PLACEHOLDER_EMOJI)
        if participant and participant.get('method') == 'child_bot':
            if msg_a_id:
                bot_id = participant.get('bot_id')
                child_emoji = await self.cog.child_bot_manager.resolve_emoji_for_child(
                    bot_id, custom_emoji)
                content, signer = self._with_preview(state_container, self._placeholder(child_emoji, text))
                self.cog.child_bot_manager._queue_edit(str(bot_id), {
                    "action": "regenerate_message", "channel_id": channel.id,
                    "message_id": msg_a_id, "content": content, "signer": signer
                })
        elif state_container.get('draw'):
            try:
                await state_container['draw'](self._placeholder(custom_emoji, text))
            except Exception: pass
        elif state_container.get('message_type') == "embed" and state_container.get('placeholder_msg'):
            try:
                msg_obj = state_container['placeholder_msg']
                if msg_obj and msg_obj.embeds:
                    embed = msg_obj.embeds[0]
                    embed.description = self._placeholder(custom_emoji, text)
                    await msg_obj.edit(embed=embed)
            except Exception: pass
        elif msg_a_id:
            content, signer = self._with_preview(state_container, self._placeholder(custom_emoji, text))
            await self.cog.server_manager.run_webhook(
                channel, "edit_message", msg_a_id, content=content, signer=signer)

    async def _await_with_status(self, awaitable, label, channel, participant, state_container):
        """Awaits `awaitable`, naming the step on the turn's placeholder at the next heartbeat.

        For a step that is not the model writing; the labels are in constants.py beside
        STATUS_SEARCHING_WEB, and a step the character is not doing passes STATUS_THINKING,
        which keeps the clock moving and names nothing. The time shown is the turn's
        (`started`), so a step that ends before the next mark never shows.
        """
        task = asyncio.ensure_future(awaitable)
        if not state_container:
            return await task

        start = state_container.setdefault('started', time.monotonic())
        last_interval = int((time.monotonic() - start) // HEARTBEAT_SECONDS)
        try:
            while not task.done():
                # A wait rather than a sleep, so the step's result is not held up to a
                # second after it lands.
                await asyncio.wait((task,), timeout=1.0)
                if task.done():
                    break
                elapsed = time.monotonic() - start

                interval = int(elapsed // HEARTBEAT_SECONDS)
                # A Live Preview taken back by a function call clears now, not at the mark.
                if interval > last_interval or self._preview_due(state_container):
                    last_interval = interval
                    try:
                        await self._keep_typing(participant, channel.id, state_container)
                        await self._edit_placeholder_status(
                            channel, participant, state_container, self._status_line(label, elapsed))
                    except Exception:
                        pass
            return task.result()
        except asyncio.CancelledError:
            task.cancel()
            try:
                await task
            except (Exception, asyncio.CancelledError):
                pass
            raise

    async def _generate_with_heartbeat(self, model, contents, gen_config, channel, participant, msg_a_id, is_fallback=False, app_name='Bot', app_avatar=None, existing_state=None, message_type="text", status_label=None, slow_after=None, on_slow=None, on_piece=None):
        """Runs one generation, writing a running timer onto its placeholder every heartbeat.

        `on_piece(text)` is handed each piece a streaming adapter sends (Realistic Typing's
        `TypingSource`).

        `status_label` names what is being made when it is not a reply
        (STATUS_IMAGINING_IMAGE), and holds through a fallback attempt, which is the same
        step.

        The call waits for a slot in the generation gate first, and the placeholder says
        so. The hard timeout runs from the slot, not from the start: time in the queue is
        the bot being busy, not the model hanging. A call still queued after the same
        span gives up instead, as a timeout, so a jammed gate cannot hold a turn forever.

        `on_slow()` is called once, when the call has held its slot for `slow_after`
        seconds without answering or, streamed, without sending anything; the call
        carries on. A primary that is being raced by
        its fallback (`state_container['fallback_racing']`) stops writing the placeholder,
        which is the fallback's to tick from then on.
        """
        # Hard Limits: 4 minutes for Main, 3 minutes for Fallback
        hard_timeout = 180.0 if is_fallback else 240.0

        state_container = existing_state or {}
        state_container.setdefault('msg_a_id', msg_a_id)
        state_container.setdefault('msg_b_id', None)
        state_container.setdefault('app_name', app_name)
        state_container.setdefault('app_avatar', app_avatar)
        state_container.setdefault('message_type', message_type)
        state_container.setdefault('custom_emoji', PLACEHOLDER_EMOJI)
        # What the placeholder shows, and when it ticks: the turn's clock, not this call's.
        # `start_time` below is this call's, for its timeouts.
        turn_start = state_container.setdefault('started', time.monotonic())

        # A fallback's turn has already waited once, so it goes to the front.
        ticket = generation_gate().ticket(front=is_fallback)
        # When a streaming adapter's first piece arrived: the call is alive from then on.
        first_piece = None
        tail = ""

        def piece(text: str) -> bool:
            """True stops the stream: the reply is stuck in a loop (`collapse_start`)."""
            nonlocal first_piece, tail
            if first_piece is None:
                first_piece = time.time()
            tail = (tail + text)[-COLLAPSE_WINDOW:]
            if collapse_start(tail) is not None:
                return True
            if on_piece is not None:
                on_piece(text)
            return False

        async def _gated_call():
            async with ticket:
                response = await model.generate_content_async(
                    contents, generation_config=gen_config, stream_state=piece)
                if ticket.admitted_at is not None:
                    latency.record(getattr(model, 'model_name', None),
                                   (first_piece or time.time()) - ticket.admitted_at)
            note_reply()
            # Here, not in the stream: a reply that did not stream loops all the same.
            # `collapsed` is what `_reply_text` warns on, and what fails an emptied reply.
            text = getattr(response, 'text', None)
            cut = collapse_start(text) if isinstance(text, str) else None
            if cut is not None:
                response.text, response.collapsed = text[:cut], True
            return response

        gen_task = asyncio.create_task(_gated_call())
        start_time = time.time()
        last_interval = int((time.monotonic() - turn_start) // HEARTBEAT_SECONDS)

        try:
            # The Absolute Watchdog Loop
            while not gen_task.done():
                elapsed = time.time() - start_time
                queued = ticket.position

                if queued:
                    timed_out = elapsed >= hard_timeout
                    timeout_reason = f"No free generation slot after {hard_timeout:.0f} seconds"
                else:
                    held = time.time() - (ticket.admitted_at or start_time)
                    timed_out = held >= hard_timeout
                    timeout_reason = f"Generation timed out after {hard_timeout:.0f} seconds"
                    if (on_slow is not None and slow_after is not None and held >= slow_after
                            and first_piece is None):
                        on_slow, _slow = None, on_slow
                        _slow()

                if timed_out:
                    gen_task.cancel()
                    try:
                        await gen_task
                    except (Exception, asyncio.CancelledError):
                        pass # Ignore exceptions from the forcibly killed task
                    err = TimeoutError(timeout_reason)
                    # Said as it happened: the generic phrasing claims two minutes, and
                    # this is four for a primary and three for a fallback.
                    err.formatted_reason = timeout_reason.replace("Generation timed out after", "No reply after")
                    err.state_container = state_container
                    raise err

                if not is_fallback and state_container.get('fallback_racing'):
                    await asyncio.wait((gen_task,), timeout=1)
                    continue

                # On every heartbeat of the turn, update or create the placeholder message,
                # and between them as a Live Preview's text arrives.
                shown = time.monotonic() - turn_start
                current_interval = int(shown // HEARTBEAT_SECONDS)
                if current_interval > last_interval or self._preview_due(state_container):
                    last_interval = current_interval

                    if queued:
                        base_text = STATUS_QUEUED.format(position=queued, waiting=ticket.waiting)
                    else:
                        # A fallback reads as the primary did: which model answers is the
                        # bot's business, and the reply's fallback indicator says it.
                        base_text = status_label or STATUS_THINKING
                    text = self._status_line(base_text, shown)

                    msg_a_id = state_container.get('msg_a_id')
                    custom_emoji = state_container.get('custom_emoji', PLACEHOLDER_EMOJI)

                    try:
                        if state_container.get('typing_owns'):
                            pass  # the reply is being typed into the placeholder
                        elif participant and participant.get('method') == 'child_bot' and not msg_a_id:
                            bot_id = participant.get('bot_id')
                            # Only spawn a placeholder if generation is actively still running
                            if not gen_task.done():
                                new_msg_id = await self._send_child_bot_placeholder(bot_id, channel.id, custom_emoji, text)
                                if new_msg_id:
                                    if gen_task.done() or state_container.get('typing_owns'):
                                        # If generation completed (or the reply began typing) while awaiting placeholder creation, delete immediately
                                        await self._safe_delete_placeholder(channel, new_msg_id, bot_id=bot_id)
                                    else:
                                        state_container['msg_a_id'] = new_msg_id
                                        msg_a_id = new_msg_id
                        else:
                            await self._edit_placeholder_status(channel, participant, state_container, text)
                        await self._keep_typing(participant, channel.id, state_container)
                    except Exception:
                        pass

                # A tick a second, cut short by the reply: a bare sleep(1) held every
                # reply up to a second (half on average) after the model had answered.
                await asyncio.wait((gen_task,), timeout=1)

            return gen_task.result(), state_container

        except asyncio.CancelledError:
            gen_task.cancel()
            try:
                await gen_task
            except Exception:
                pass
            raise

    async def _update_sending_placeholder(self, channel, participant_method, bot_id, state_container,
                                          start_time_mono, spawn_after=None):
        """Keeps the placeholder ticking through everything that happens after generation.

        `state_container['phase_label']` names the phase and may be changed while this is
        running, so speech synthesis reads as itself rather than as a "Sending..." that
        sits there for half a minute.

        `spawn_after` is the number of seconds after which this will create a placeholder
        that does not exist yet, and is only passed by paths that can be slow here. The
        original rule was never to spawn one during sending, which was right when sending
        meant one upload: a placeholder created and deleted inside the same second is a
        flicker and nothing else. TTS broke the premise rather than the rule -- synthesis
        runs ten to thirty seconds -- so the rule now carries the threshold it always
        implied. Left None, the behaviour is exactly as before.
        """
        if not state_container: return

        has_target = bool(state_container.get('msg_a_id') or state_container.get('draw')) or bool(
            state_container.get('message_type') == 'embed' and state_container.get('placeholder_msg'))
        if not has_target and spawn_after is None:
            return

        sending_started = time.monotonic()
        # The turn's clock where it has one, so this phase carries on the time the
        # placeholder was already showing.
        start_time_mono = state_container.get('started', start_time_mono)
        # The watchdog below cancels this task if delivery never finishes. register_in_flight
        # stamps the same thing, but global chat has no in-flight entry to stamp it from, so
        # claim it here for anything that reaches this without one.
        state_container.setdefault('owner_task', asyncio.current_task())

        async def heartbeat_loop():
            try:
                # A second first: every profile in a channel shares one webhook, and an
                # edit sent now takes a turn from the rate limit the reply's post needs.
                await asyncio.sleep(1.0)
                elapsed = time.monotonic() - start_time_mono
                label = state_container.get('phase_label') or "Sending"
                sending_text = self._status_line(label, elapsed)

                # The child bot's emoji is resolved per edit: the container is shared with a
                # round that may still deliver through the parent, and the two are two identities.
                who = ({'method': 'child_bot', 'bot_id': bot_id}
                       if participant_method == 'child_bot' and bot_id else None)

                async def do_update(text):
                    try:
                        await self._edit_placeholder_status(channel, who, state_container, text)
                    except Exception:
                        pass

                await do_update(sending_text)

                # On the turn clock's heartbeats, as generation ticks
                while True:
                    delay = HEARTBEAT_SECONDS - (time.monotonic() - start_time_mono) % HEARTBEAT_SECONDS
                    typing_task = state_container.get('typing_task')
                    if typing_task is not None and not typing_task.done():
                        # Typed out, the step still running (speech) says so at once.
                        await asyncio.wait((typing_task,), timeout=delay)
                    else:
                        await asyncio.sleep(delay)

                    elapsed = time.monotonic() - start_time_mono
                    label = state_container.get('phase_label') or "Sending"
                    sending_text = self._status_line(label, elapsed)

                    if spawn_after is not None and elapsed >= spawn_after:
                        await maybe_spawn(sending_text)

                    await do_update(sending_text)

                    # Watchdog. Generation has its own hard timeout; delivery had none,
                    # so an upload or a TTS round trip that never returns left this loop
                    # ticking a placeholder for the life of the process with the round
                    # parked behind it. Cancelling the owning round is what runs the
                    # teardown -- see _abandon_state_container -- and the worker is
                    # respawned by the next trigger.
                    if time.monotonic() - sending_started >= DELIVERY_HARD_TIMEOUT_SECONDS:
                        owner = state_container.get('owner_task')
                        print(f"Delivery watchdog: no progress in {DELIVERY_HARD_TIMEOUT_SECONDS:.0f}s, "
                              f"cancelling the round in channel {channel.id}")
                        if owner and not owner.done():
                            owner.cancel()
                        return

            except asyncio.CancelledError:
                pass

        async def maybe_spawn(text):
            """Creates the placeholder this phase is trying to edit, if there is none.

            Only child bots reach this: a webhook turn always has one by now, and
            spawning a webhook message here would need the appearance data that only the
            caller holds.

            The send runs as its own shielded task, recorded in the state container. A
            round can end while this is in flight, and by then the child bot has already
            posted the message -- so cancelling the heartbeat must not take the id down
            with it, or that message stays in the channel with nothing able to address
            it. `_stop_sending_heartbeat` collects the id from the task instead.
            """
            if state_container.get('msg_a_id') or participant_method != 'child_bot' or not bot_id:
                return
            if state_container.get('spawn_task') or state_container.get('typing_owns'):
                return
            task = asyncio.create_task(self._send_child_bot_placeholder(
                bot_id, channel.id, state_container.get('custom_emoji', PLACEHOLDER_EMOJI), text))
            state_container['spawn_task'] = task
            try:
                new_id = await asyncio.shield(task)
            except Exception:
                return
            if new_id:
                state_container['msg_a_id'] = new_id

        # When the sending phase began, not when the turn did. is_delivering opens its
        # refusal once this is old enough, so it has to measure the phase /cancel is
        # actually being refused for.
        state_container['sending_started'] = sending_started
        state_container['sending_task'] = asyncio.create_task(heartbeat_loop())

    async def _stop_sending_heartbeat(self, state_container):
        """Cancels the post-generation heartbeat and waits for it to actually stop.

        The wait is what makes `maybe_spawn` safe: cancel() only schedules the
        CancelledError, so a caller that cancelled and immediately read `msg_a_id` could
        read it before a placeholder created microseconds earlier was recorded, and
        leave that message stranded in the channel.
        """
        if not state_container:
            return

        # The turn's own placeholder may still be on its way. It records its id when it
        # lands, and every caller of this reads msg_a_id next to delete it.
        await self._await_turn_feedback(state_container)

        task = state_container.get('sending_task')
        if task:
            task.cancel()
            try:
                await task
            except (Exception, asyncio.CancelledError):
                pass
            state_container['sending_task'] = None

        # Shielded, so cancelling the loop above left it running. Collect what it
        # produced: the message is already in the channel either way, and the id is the
        # only thing that can delete it.
        spawn_task = state_container.get('spawn_task')
        if spawn_task:
            try:
                new_id = await spawn_task
                if new_id and not state_container.get('msg_a_id'):
                    state_container['msg_a_id'] = new_id
            except (Exception, asyncio.CancelledError):
                pass
            state_container['spawn_task'] = None

    async def _abandon_state_container(self, channel, state_container, session=None, bot_id=None):
        """Tears a turn's placeholder state down on any exit that is not the happy path.

        The happy path clears these one at a time as it goes. Every other exit -- a
        cancellation, an exception anywhere in delivery, a round that breaks out of the
        loop -- used to leave whichever step it had reached still standing: a heartbeat
        editing a placeholder every ten seconds for the life of the process, the
        placeholder itself, and an `in_flight` entry that made is_delivering answer True
        for ever after, so /cancel refused the channel permanently.

        Cleanup written per exception site cannot cover the exits nobody thought of.
        This is the one teardown; call it from every abnormal exit.

        `placeholder_owned` is False for a regeneration, whose msg_a_id is the turn's own
        message and not a placeholder. Deleting that is the one thing this must never do
        -- regeneration puts the original text back instead.
        """
        if not state_container:
            return

        # Released first and synchronously. is_delivering reads this list, and a /cancel
        # arriving while the deletes below are still in flight has to see a turn that has
        # finished rather than one it must refuse.
        if session is not None:
            self.cog.session_manager.release_in_flight(session, state_container)

        if bot_id is None:
            bot_id = state_container.get('bot_id')

        async def _teardown():
            # A reply being typed stops where it got to, cursor taken off (`TypingPacer.run`);
            # the messages it posted are the reply's, not the placeholder's.
            typing = state_container.pop('typing_task', None)
            if typing is not None:
                typing.cancel()
                await asyncio.gather(typing, return_exceptions=True)
            await self._stop_sending_heartbeat(state_container)
            if channel is None:
                # The channel is gone (deleted, or the bot was removed). Nothing to
                # delete from, and _safe_delete_placeholder would spend its retry
                # backoff finding that out once per placeholder.
                return
            if bot_id:
                # Its typing runs beside the placeholder and only a send ends it. A turn
                # that ends with no reply sends nothing, and would type on for minutes.
                await self.cog.child_bot_manager.stop_typing(bot_id, channel.id)
            keys = ['msg_b_id']
            if state_container.get('placeholder_owned', True):
                keys.insert(0, 'msg_a_id')
            for key in keys:
                msg_id = state_container.get(key)
                if not msg_id:
                    continue
                # Cleared before the await, not after: a second caller reaching this
                # container must not queue the same delete again.
                state_container[key] = None
                try:
                    await self._safe_delete_placeholder(channel, msg_id, bot_id=bot_id)
                except Exception:
                    pass

        # Detached, then shielded. Most callers are already unwinding a CancelledError,
        # and a second cancel is ordinary -- /cancel allows two in ten seconds, and
        # /end and /purge reach the same task. An unshielded await here would be
        # interrupted part-way through the deletes and strand the placeholder it was
        # removing. The task runs to completion either way; the shield only decides
        # whether this caller waits for it.
        task = asyncio.ensure_future(_teardown())
        self.cog.background_tasks.add(task)
        task.add_done_callback(self.cog.background_tasks.discard)
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
