from itertools import pairwise
from typing import Any

from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam

from comfy_api.latest import io

from .logs import get_logger
from .iotypes import INSTRUCTIONS_ROLES, ParamHistory, HistoryPayload, check_history, check_input


logger = get_logger(__name__)

# Bounds of the Trim History widgets (-1: see the tooltips)
_MAX_VALUE = 10000

# Input values already warned about (capped or ignored Keep values): one
# warning per combination, not one per run of a looping workflow
_warned_inputs: set[tuple[int, int, int, int]] = set()


def _split_turns(messages: list[ChatCompletionMessageParam]
                 ) -> tuple[list[ChatCompletionMessageParam], list[ChatCompletionMessageParam], list[int]]:
    """The leading system/developer message (if any, as a list), the other
    messages and the index in them of every user message (turn start)."""
    head: list[ChatCompletionMessageParam] = []
    rest = messages
    if rest and rest[0].get("role") in INSTRUCTIONS_ROLES:
        head = [rest[0]]
        rest = rest[1:]
    return head, rest, [i for i, msg in enumerate(rest) if msg.get("role") == "user"]


def trim_messages(messages: list[ChatCompletionMessageParam], max_turns: int) -> list[ChatCompletionMessageParam]:
    """Keep the leading system/developer message (if any) and the last
    max_turns turns (0: none). A turn starts at a user message and includes
    every message following it until the next user message, so an exchange is
    never split and the first kept non instructions message is always a user
    one. Returns a new list, the input one is not modified."""
    head, rest, turn_starts = _split_turns(messages)
    if not turn_starts or max_turns <= 0:
        # No complete turn (drop the orphan replies) or no turn to keep
        return head
    start = turn_starts[-max_turns] if len(turn_starts) > max_turns else turn_starts[0]
    return head + list(rest[start:])


# Text of the part that replaces the content of a message left empty by
# the removal of its images: an empty message could be rejected by the
# server and dropping it would break the user/assistant alternation
IMAGE_REMOVED_TEXT = "[image removed]"


def _is_image_part(part: Any) -> bool:
    # Chat Completion sends its images as image_url parts (PNG data URLs)
    return isinstance(part, dict) and part.get("type") == "image_url"


def count_images(messages: list[ChatCompletionMessageParam]) -> int:
    return sum(
        1
        for msg in messages
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if _is_image_part(part)
    )


def keep_last_images(messages: list[ChatCompletionMessageParam], keep: int) -> list[ChatCompletionMessageParam]:
    """Remove the oldest images so that at most keep remain. Only the image
    parts are removed: every message and every other part is kept, in order.
    A message left without any part gets an IMAGE_REMOVED_TEXT text part.
    Returns a new list. The input messages are not modified: a changed
    message is a new dict with a new content list, the others are shared."""
    to_remove = count_images(messages) - keep
    trimmed: list[ChatCompletionMessageParam] = []
    for msg in messages:
        content = msg.get("content")
        if to_remove <= 0 or not isinstance(content, list):
            trimmed.append(msg)
            continue
        kept = []
        for part in content:
            if to_remove > 0 and _is_image_part(part):
                to_remove -= 1
            else:
                kept.append(part)
        if len(kept) == len(content):
            trimmed.append(msg)
            continue
        # Kept as a list of parts, like the multi modal messages of Chat
        # Completion: valid for every role
        trimmed.append({**msg, "content": kept or [{"type": "text", "text": IMAGE_REMOVED_TEXT}]})
    return trimmed


def effective_keep(max_turns: int, max_images: int, keep_turns: int, keep_images: int) -> tuple[int, int, list[str]]:
    """The Keep values actually used by a cut, and why they differ from the
    inputs. -1 means the Max value. A Keep value above its Max value is capped
    at it, and Keep Images is ignored without an image limit (Max Images -1):
    the Keep inputs are advanced (often hidden) inputs and the node runs in
    unattended loops, so these are not errors."""
    notes = []
    turns = max_turns if keep_turns == -1 else keep_turns
    if turns > max_turns:
        notes.append(f"Keep Turns ({keep_turns}) is greater than Max Turns ({max_turns}): capped at {max_turns}")
        turns = max_turns
    images = max_images if keep_images == -1 else keep_images
    if max_images == -1:
        if keep_images != -1:
            notes.append(f"Keep Images ({keep_images}) is ignored: Max Images is -1 (no image limit)")
        images = -1
    elif images > max_images:
        notes.append(f"Keep Images ({keep_images}) is greater than Max Images ({max_images}): capped at {max_images}")
        images = max_images
    return turns, images, notes


def trim_history(messages: list[ChatCompletionMessageParam], max_turns: int, max_images: int = -1,
                 keep_turns: int = -1, keep_images: int = -1) -> list[ChatCompletionMessageParam]:
    """The cuts of Trim History, each limit on its own. Above max_turns turns,
    the oldest turns are dropped so that keep_turns remain. Then, above
    max_images images in the kept turns (never when max_images is -1), the
    oldest images are removed so that keep_images remain. Within a limit,
    nothing is cut on that axis. The Keep values are the node inputs (-1,
    above their Max value...), made effective here (effective_keep). Either
    way, the leading system/developer message is kept and the orphan replies
    before the first user message are dropped.
    Returns a new list, the input messages are not modified."""
    head, rest, turn_starts = _split_turns(messages)
    if not turn_starts:
        return head  # no turn: only orphan replies after the instructions
    keep_turns, keep_images, _ = effective_keep(max_turns, max_images, keep_turns, keep_images)
    if len(turn_starts) > max_turns:
        kept = trim_messages(messages, keep_turns)
    else:
        # The orphan replies before the first user message are always dropped
        kept = head + rest[turn_starts[0]:]
    # Counted in the kept turns: the images of the dropped turns are gone.
    # keep_images is -1 (no image cut) exactly when max_images is -1
    if 0 <= max_images < count_images(kept):
        return keep_last_images(kept, keep_images)
    return kept


# Bounds of the console report: turns listed on each side (dropped, kept) and
# characters of their prompt
_REPORT_MAX_TURNS = 10
_REPORT_MAX_CHARS = 80


def _turns(messages: list[ChatCompletionMessageParam]) -> list[list[ChatCompletionMessageParam]]:
    """The messages of each turn, its user message first."""
    _, rest, turn_starts = _split_turns(messages)
    return [rest[start:end] for start, end in pairwise([*turn_starts, len(rest)])]


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _excerpt(message: ChatCompletionMessageParam) -> str:
    """The start of the text of a message, on one line. Only its text parts:
    never the image data. Any other content has no text."""
    content: Any = message.get("content")
    parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
    texts = [p.get("text") for p in parts if isinstance(p, dict) and p.get("type") == "text"]
    text = " ".join(" ".join(t for t in texts if isinstance(t, str)).split())
    if not text:
        return "(no text)"
    return f'"{text[:_REPORT_MAX_CHARS]}{"..." if len(text) > _REPORT_MAX_CHARS else ""}"'


def _report_turns(title: str, turns: list[tuple[int, str, int, int]]) -> list[str]:
    """The lines of one side of the report. A turn is its number in the input
    history, the excerpt of its prompt, its images and the removed ones."""
    if not turns:
        return []
    # Too many turns: the ones losing images first, then the most recent ones
    listed = sorted(sorted(turns, key=lambda t: (t[3] == 0, -t[0]))[:_REPORT_MAX_TURNS])
    lines = [f"  {title} ({len(turns)}):"]
    for number, excerpt, images, removed in listed:
        details = f" [{_count(images, 'image')}{f', {removed} removed' if removed else ''}]" if images else ""
        lines.append(f"    #{number} {excerpt}{details}")
    if len(turns) > len(listed):
        lines.append(f"    ... {len(turns) - len(listed)} more")
    return lines


def trim_report(messages: list[ChatCompletionMessageParam], trimmed: list[ChatCompletionMessageParam],
                max_turns: int, max_images: int = -1, keep_turns: int = -1, keep_images: int = -1) -> str:
    """What trim_history (same limits) did to messages, for the console: one
    line when nothing was cut, else the counts before and after, then the
    dropped turns and the kept ones."""
    keep_turns, keep_images, _ = effective_keep(max_turns, max_images, keep_turns, keep_images)
    turns, turns_after = _turns(messages), _turns(trimmed)
    images, images_after = count_images(messages), count_images(trimmed)
    # The replies before the first user message, always dropped
    _, rest, turn_starts = _split_turns(messages)
    orphans = turn_starts[0] if turn_starts else len(rest)
    max_images_text = "no limit" if max_images == -1 else f"max {max_images}"
    if len(trimmed) == len(messages) and images_after == images:
        return (f"nothing cut, the history has {_count(len(turns), 'turn')} (max {max_turns}) "
                f"and {_count(images, 'image')} ({max_images_text})")

    dropped = len(turns) - len(turns_after)
    if max_images != -1:
        max_images_text += f", keep {keep_images}"
    lines = [f"history cut, turns: {len(turns)} -> {len(turns_after)} (max {max_turns}, keep {keep_turns}), "
             f"images: {images} -> {images_after} ({max_images_text})"]
    if orphans:
        lines.append(f"  dropped {_count(orphans, 'message')} before the first user message")
    described = []
    for i, turn in enumerate(turns):
        turn_images = count_images(turn)
        # The kept turns are the last ones, in the same order
        removed = turn_images - count_images(turns_after[i - dropped]) if i >= dropped else 0
        described.append((i + 1, _excerpt(turn[0]), turn_images, removed))
    lines += _report_turns("dropped turns", described[:dropped])
    lines += _report_turns("kept turns", described[dropped:])
    return "\n".join(lines)


def check_trim_inputs(max_turns: int, max_images: int, keep_turns: int, keep_images: int) -> str | None:
    """Only the impossible values: the Keep values above the Max ones are
    capped (effective_keep), not rejected."""
    if max_turns < 1:
        return f"Max Turns ({max_turns}) must be at least 1"
    for name, value in (("Max Images", max_images), ("Keep Turns", keep_turns), ("Keep Images", keep_images)):
        if value < -1:
            return f"{name} ({value}) must be -1 or at least 0"
    return None


DESCRIPTION = (
    "Limits a conversation history to its last turns and, optionally, its last images, each with its own "
    "limit. Above Max Turns turns, the oldest turns are dropped down to Keep Turns; above Max Images images, "
    "the oldest images are removed down to Keep Images (their text stays). Every cut changes the start of the "
    "conversation, so the server loses its prompt cache and reprocesses everything, images included: the Keep "
    "values (advanced inputs) leave a margin so cuts happen less often (e.g. Max Images 7, Keep Images 3, "
    "1 image per run: one cut every 5 runs). "
    "Place it right after Load Memory (Load Memory -> Trim History -> Chat Completion -> Save Memory) and "
    "size it so that what it keeps plus what one run adds fits the server. The leading system message is "
    "kept, an exchange is never split, and a message emptied of its images gets the text [image removed]."
)
MAX_TURNS_TOOLTIP = (
    "Maximum number of turns (a user message and its answers) in the history: up to this number, nothing is "
    "cut. Above it, the oldest turns are dropped so that Keep Turns remain. Only the turns already in the "
    "history are counted, not the ones the next Chat Completion nodes add in this run: to send at most 10 turns "
    "with 1 new turn per run, set 9."
)
MAX_IMAGES_TOOLTIP = (
    "Maximum number of images in the history. -1: no image limit. 0: keep no image (e.g. only the text of the "
    "image analyses). Up to this number, nothing is cut; above it, a cut keeps the Keep Images most recent "
    "images (the text stays). Only the images already in the history are counted, not the ones the next Chat "
    "Completion adds in this run: for a server limited to 8 images and 1 new image per run, set 7."
)
KEEP_TURNS_TOOLTIP = (
    "Number of turns kept when the history holds more than Max Turns turns. -1: same as Max Turns. Lower than "
    "Max Turns, it leaves a margin: the history grows "
    "again for several runs before the next cut, so the server loses its prompt cache less often, at the cost "
    "of a shorter history right after a cut. 0 keeps no turn. Capped at Max Turns."
)
KEEP_IMAGES_TOOLTIP = (
    "Number of images kept when the history holds more than Max Images images, the most recent ones. -1: "
    "same as Max Images. Lower than Max Images, it "
    "leaves a margin so that cuts happen less often: e.g. Max Images 7 and Keep Images 3 with 1 new image per "
    "run cut once every 5 runs instead of every run. Capped at Max Images, ignored when Max Images is -1."
)


class TrimHistory(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OAIAPI_TrimHistory",
            display_name="OpenAI API - Trim History",
            category="OpenAI API",
            description=DESCRIPTION,
            inputs=[
                ParamHistory.Input(
                    id="history",
                    display_name="History",
                    tooltip="The conversation history to trim. Nothing (None) is passed through as is.",
                ),
                io.Int.Input(
                    id="max_turns",
                    display_name="Max Turns",
                    tooltip=MAX_TURNS_TOOLTIP,
                    default=10,
                    min=1,
                    max=_MAX_VALUE,
                    display_mode=io.NumberDisplay.number,
                ),
                # Optional: the workflows saved with Trim History 3.1.0 (API
                # format) only hold max_turns. Appended after it: the UI
                # format stores the widget values by position.
                io.Int.Input(
                    id="max_images",
                    display_name="Max Images",
                    optional=True,
                    tooltip=MAX_IMAGES_TOOLTIP,
                    default=-1,
                    min=-1,
                    max=_MAX_VALUE,
                    display_mode=io.NumberDisplay.number,
                ),
                io.Int.Input(
                    id="keep_turns",
                    display_name="Keep Turns",
                    optional=True,
                    advanced=True,
                    tooltip=KEEP_TURNS_TOOLTIP,
                    default=-1,
                    min=-1,
                    max=_MAX_VALUE,
                    display_mode=io.NumberDisplay.number,
                ),
                io.Int.Input(
                    id="keep_images",
                    display_name="Keep Images",
                    optional=True,
                    advanced=True,
                    tooltip=KEEP_IMAGES_TOOLTIP,
                    default=-1,
                    min=-1,
                    max=_MAX_VALUE,
                    display_mode=io.NumberDisplay.number,
                ),
            ],
            outputs=[
                ParamHistory.Output(
                    id="trimmed_history",
                    display_name="History",
                    tooltip="The trimmed conversation history",
                ),
            ],
        )

    @classmethod
    def validate_inputs(cls, max_turns: int | None, max_images: int | None = -1,
                        keep_turns: int | None = -1, keep_images: int | None = -1) -> bool | str:
        values = (max_turns, max_images, keep_turns, keep_images)
        # None when coming from another node: checked at execution
        if None in values:
            return True
        # Listing an input here disables the ComfyUI min/max check of its
        # widget value: done here instead
        if max(values) > _MAX_VALUE:
            return f"Max Turns, Max Images, Keep Turns and Keep Images must not be greater than {_MAX_VALUE}"
        return check_trim_inputs(*values) or True

    @classmethod
    def execute(cls, history: HistoryPayload | None, max_turns: int, max_images: int = -1,
                keep_turns: int = -1, keep_images: int = -1) -> io.NodeOutput:
        for value, name in ((max_turns, "Max Turns"), (max_images, "Max Images"),
                            (keep_turns, "Keep Turns"), (keep_images, "Keep Images")):
            check_input(value, int, name, "a whole number", "Trim History", optional=False)
        error = check_trim_inputs(max_turns, max_images, keep_turns, keep_images)
        if error is not None:
            raise ValueError(f"Trim History: {error}")
        _, _, notes = effective_keep(max_turns, max_images, keep_turns, keep_images)
        values = (max_turns, max_images, keep_turns, keep_images)
        if notes and values not in _warned_inputs:
            _warned_inputs.add(values)
            logger.warning("Trim History: %s", "; ".join(notes))
        # A Load Memory node returns None on the first run of a loop: keep it
        # as "no history" instead of failing
        if history is None:
            logger.info("Trim History: no history yet, nothing to cut")
            return io.NodeOutput(None)
        check_history(history, "Trim History")
        messages = history.history or []
        # trim_history returns a new list and never modifies its input
        trimmed = trim_history(messages, *values)
        logger.info("Trim History: %s", trim_report(messages, trimmed, *values))
        return io.NodeOutput(HistoryPayload(trimmed))
