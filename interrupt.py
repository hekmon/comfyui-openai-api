import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import comfy.model_management

T = TypeVar("T")

# How often a running request checks for a ComfyUI interrupt, in seconds
_POLL_INTERVAL = 0.1


def _own_run_check() -> Callable[[], bool] | None:
    """A function telling whether the prompt running the current node was
    interrupted or is over, None when this ComfyUI does not track it.

    Since ComfyUI runs several prompts on one event loop, each one has its own
    interrupt state. While a prompt only waits for async nodes (the usual case
    here), an interrupt is recorded in that state and the global flag is left
    alone: it belongs to the prompt currently executing a node, maybe another
    one. No public API gives this state: it is reached through the executor
    ComfyUI routes its interrupts to, and only read. Anything missing on the
    way is an older (or newer) ComfyUI: None, the caller uses the flag."""
    try:
        # Imported here: missing pieces must not prevent the pack from loading
        from comfy_execution.utils import get_executing_context
        from server import PromptServer

        context = get_executing_context()
        executor = PromptServer.instance.prompt_queue.interrupt_prompt.__self__
        # Same prompt for the whole life of the node: looked up once
        run = next(r for r in executor.runs if r.prompt_id == context.prompt_id)
        _ = run.interrupted  # checked now, read at every poll
    except (ImportError, AttributeError, TypeError, StopIteration):
        return None
    # A run leaves the list when its prompt ends, e.g. after another node
    # failed: nobody waits for this node anymore, but nothing cancels it
    return lambda: run.interrupted or not any(r is run for r in list(executor.runs))


async def run_interruptible(awaitable: Awaitable[T]) -> T:
    """Await a long operation (an HTTP request) while watching for a ComfyUI
    interrupt, sent by the Cancel button and POST /interrupt.

    ComfyUI never cancels a running async node: it only records the interrupt
    and checks it before starting the next node, so a request would keep
    running until it ends (or times out). This cancels it as soon as the
    interrupt is seen and raises the ComfyUI interrupt exception, which ends
    the prompt the same way as an interrupted sampler.

    The awaitable can be a coroutine (run on the current loop) or a future
    from aioloop.submit (cancelling it cancels the request on its loop)."""
    task: asyncio.Future[Any] = asyncio.ensure_future(awaitable)
    try:
        own_run_stopped = _own_run_check()
        stopped = own_run_stopped or comfy.model_management.processing_interrupted
        while True:
            done, _ = await asyncio.wait({task}, timeout=_POLL_INTERVAL)
            if done:
                return task.result()
            if stopped():
                task.cancel()
                # Let the request clean up (close its connection). This does
                # not raise the task exception, only our own cancellation. A
                # request running on the API client loop (aioloop.submit)
                # cleans up there: this returns at once.
                await asyncio.wait({task})
                if own_run_stopped is None:
                    # Clears the flag and raises, like the ComfyUI samplers do.
                    # Another node running in parallel may have cleared it
                    # first: raise anyway, this node was interrupted too. Not
                    # with a state per prompt, where the flag can be the one
                    # of another prompt.
                    comfy.model_management.throw_exception_if_processing_interrupted()
                raise comfy.model_management.InterruptProcessingException()
    finally:
        # Also covers our own cancellation (e.g. the end of the prompt event
        # loop after another node failed): never leave the request running
        if not task.done():
            task.cancel()
