"""The Critic's notes: Full mode reads a reply once it is logged, while the round goes on, and
what comes back is for that character's next one. Nothing waits on it.

The free half, the repeated-phrase scan and the variety hint, still runs ahead of each reply
(`ToolsService.scan_critic`, `helpers.variety_hint`).
"""
import asyncio
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ...managers.session_state import Session
from ...utils.constants import CRITIC_AUDIT_TEXT_MAX, CRITIC_PERSONA_CHARS, CRITIC_SCENE_CHARS
from ...utils.helpers import split_turn, strip_history_envelope

#: Lines kept from one review.
_MAX_NOTES = 8
#: Set around an answer or a label by a model that formats: bullets, numbering, emphasis.
_DRESSING = " \t*-•_`#>\"'.)0123456789"
#: The answer for nothing to say, on a line of its own or opening one. Matched by line: looked
#: for anywhere, "do not mention the passage again" was thrown away as a pass.
_PASS = re.compile(r"(?:[A-Za-z]{1,12}\s?:\s?)?PASS(?:$|\s?[:.,(–—-])", re.IGNORECASE)
#: What a note is about: the scene as it stood, true of the next message alone, or a habit.
_LABEL = re.compile(r"(SCENE|REPEAT)[*_]{0,2}\s?:[*_\s]{0,4}", re.IGNORECASE)


@dataclass(slots=True)
class CriticNotes:
    """One review's notes, for the character whose `turn` it read."""
    turn: Dict[str, Any]
    #: What the turn said when it was read: regenerated or edited since, the notes are void.
    said: str
    #: For the next reply alone. Kept longer, "answer Sam's question" has it answered twice.
    scene: str
    repeat: str
    #: Replies left that they hold for.
    rounds: int


def read_notes(text: Optional[str]) -> Optional[Tuple[str, str]]:
    """(scene, repeat) from a review's answer, or None when it passed the reply.

    A PASS beside notes is a model of two minds, and counts as one. Unlabelled lines, which
    are what a session's own instructions get, are habits; once any line is labelled the
    others are the model talking.
    """
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines or any(_PASS.match(line.strip(_DRESSING)) for line in lines):
        return None
    found = []
    for line in lines:
        bare = line.lstrip(_DRESSING)
        label = _LABEL.match(bare)
        found.append((label.group(1).upper(), bare[label.end():].strip()) if label else (None, line))
    if any(kind for kind, _ in found):
        found = [(kind, note) for kind, note in found if kind and note]
    kept, room = {"SCENE": [], "REPEAT": []}, CRITIC_AUDIT_TEXT_MAX
    for kind, note in found[:_MAX_NOTES]:
        if room <= 0:
            break
        note = note[:room]
        room -= len(note) + 1
        kept[kind or "REPEAT"].append(note)
    scene, repeat = "\n".join(kept["SCENE"]), "\n".join(kept["REPEAT"])
    return (scene, repeat) if scene or repeat else None


def take_notes(session: Session, key) -> Optional[str]:
    """The notes in force for the reply `key` is about to write, one reply of theirs spent.

    A review still being written is dropped: it is of a reply that is about to be the one
    before last.
    """
    runtime = session.runtime
    if task := runtime.critic_tasks.pop(key, None):
        task.cancel()
    notes = runtime.critic_notes.get(key)
    if not notes:
        return None
    if (notes.turn.get("content") != notes.said or notes.turn.get("is_hidden")
            or not any(turn is notes.turn for turn in reversed(session.unified_log))):
        del runtime.critic_notes[key]
        return None
    text = "\n".join(part for part in (notes.scene, notes.repeat) if part)
    notes.scene, notes.rounds = "", notes.rounds - 1
    if notes.rounds <= 0 or not notes.repeat:
        del runtime.critic_notes[key]
    return text


def _speaker(turn: Dict[str, Any]) -> str:
    parts = split_turn(turn.get("content") or "")
    return parts[0][1:].partition("> [ID: ")[0] if parts and parts[0].startswith("<") else ""


def recent_names(log: List[Dict[str, Any]], count: int = 30) -> Set[str]:
    """Who has spoken lately, for `variety_hint`'s check on opening with a name."""
    return {name for turn in log[-count:] if not turn.get("type") and (name := _speaker(turn))}


def scene_lines(log: List[Dict[str, Any]], skip: Iterable[str], lookback: int, hide_folded: bool) -> List[str]:
    """The public conversation a review reads, oldest first, as `Name: what was said`: back to
    the `lookback`th character reply or CRITIC_SCENE_CHARS, the newest turn whole whatever its
    length. No whisper, and nobody left out of the Critic (`skip`), as the scan has it."""
    lines: List[str] = []
    replies, room = 0, CRITIC_SCENE_CHARS
    for turn in reversed(log):
        if (turn.get("type") or turn.get("is_hidden") or (hide_folded and turn.get("compacted"))
                or turn.get("speaker_pid") in skip):
            continue
        text = strip_history_envelope(turn.get("content") or "")
        if not text:
            continue
        line = f"{_speaker(turn) or 'Someone'}: {text}"
        room -= len(line)
        if lines and room < 0:
            break
        lines.append(line)
        replies += not turn.get("is_user")
        if replies >= lookback:
            break
    return lines[::-1]


class CriticMixin:
    """Starts Full mode's reviews."""

    def _start_critic_review(self, session: Session, participant: Dict[str, Any], key, name: str,
                             turn: Dict[str, Any], settings: Dict[str, Any], guild_id: int,
                             hide_folded: bool) -> bool:
        """Has `turn`, just logged, read in the background. True if it is.

        Not while earlier notes are still in force: Persistence buys rounds with no call, as
        it always has.
        """
        runtime = session.runtime
        if settings["mode"] != "full" or key in runtime.critic_notes:
            return False
        # Read now: the next seat may be in the log by the time the task first runs.
        lines = scene_lines(session.unified_log, settings["skip"], settings["lookback"], hide_folded)
        if len(lines) < 3:
            return False
        said = turn["content"]
        synopsis = self._latest_synopsis(session.unified_log) if hide_folded else None

        async def review():
            try:
                persona = await asyncio.to_thread(self._own_persona, session, participant)
                found = read_notes(await self.cog.tools_service.review_reply(
                    review_text(name, lines, persona, synopsis, settings["scope"]), name, guild_id, session))
                if found:
                    runtime.critic_notes[key] = CriticNotes(turn, said, *found, rounds=1 + settings["persistence"])
            except Exception as e:
                print(f"Critic error: {e}")
            finally:
                if runtime.critic_tasks.get(key) is asyncio.current_task():
                    del runtime.critic_tasks[key]

        runtime.critic_tasks[key] = task = asyncio.create_task(review())
        self.cog.background_tasks.add(task)
        task.add_done_callback(self.cog.background_tasks.discard)
        return True

    def _own_persona(self, session: Session, participant: Dict[str, Any]) -> str:
        """The character's persona and instructions, for the review to judge it by, or "".

        Only for the session owner's own profile under the bot's prompt. The review runs on
        that owner's hosts and data policy, not another profile owner's, and its notes are
        shown in /audit: a session's own instructions could ask for a member's or a borrow's
        persona word for word. Reads disk, so never on the event loop.
        """
        profiles = self.cog.profile_manager
        owner, name = participant["owner_id"], participant["profile_name"]
        if (owner != session.config.owner_id or (session.config.critic or {}).get("instructions")
                or name not in profiles._get_user_index(owner).get("personal", [])):
            return ""
        prompts = profiles.effective_prompts(owner, name)
        persona, instructions = prompts.get("persona") or {}, prompts.get("ai_instructions") or ""
        stored = [line for section in self.cog.persona_modal_sections_order for line in persona.get(section, [])]
        stored += instructions if isinstance(instructions, list) else [instructions]
        plain = (self.cog.storage_manager._decrypt_data(line).strip() for line in stored if line)
        return "\n".join(line for line in plain if line)[:CRITIC_PERSONA_CHARS]


def review_text(name: str, lines: List[str], persona: str, synopsis: Optional[str], scope: str) -> str:
    """What the model is handed: the message to review last, after what it is judged by."""
    whose = f"{name}'s own earlier messages" if scope == "self" else "any character's earlier messages"
    return "\n\n".join(part for part in (
        f"Character sheet of {name}:\n{persona}" if persona else "",
        f"Story so far:\n{synopsis}" if synopsis else "",
        "Transcript:\n" + "\n---\n".join(lines[:-1]),
        f"Message to review:\n{lines[-1]}",
        f"Repetition is judged against {whose}.") if part)
