from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from ibot.messages import Message

log = logging.getLogger(__name__)

M = TypeVar("M", bound=Message)
Handler = Callable[[Any], Awaitable[None] | None]


@dataclass(eq=False)
class _Subscription:
    msg_type: type[Message]
    handler: Handler
    name: str
    queue: asyncio.Queue[Message] = field(default_factory=asyncio.Queue)
    task: asyncio.Task[None] | None = None


class Bus:
    def __init__(self) -> None:
        self._subs: list[_Subscription] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def subscribe(
        self,
        msg_type: type[M],
        handler: Callable[[M], Awaitable[None] | None],
        *,
        name: str | None = None,
    ) -> Callable[[], None]:
        loop = self._bind_loop()
        sub = _Subscription(msg_type, handler, name or _describe(handler))
        sub.task = loop.create_task(self._worker(sub), name=f"bus:{sub.name}")
        self._subs.append(sub)

        def unsubscribe() -> None:
            if sub in self._subs:
                self._subs.remove(sub)
                if sub.task:
                    sub.task.cancel()

        return unsubscribe

    def publish(self, msg: Message) -> None:
        if self._closed:
            log.debug("bus closed; dropped %r", msg)
            return
        for sub in self._subs:
            if isinstance(msg, sub.msg_type):
                sub.queue.put_nowait(msg)

    def publish_threadsafe(self, msg: Message) -> None:
        if self._loop is None:
            raise RuntimeError("bus has no event loop yet; subscribe something first")
        self._loop.call_soon_threadsafe(self.publish, msg)

    def expect(
        self, msg_type: type[M], predicate: Callable[[M], bool] | None = None
    ) -> asyncio.Future[M]:
        fut: asyncio.Future[M] = asyncio.get_running_loop().create_future()

        def handler(msg: M) -> None:
            if not fut.done() and (predicate is None or predicate(msg)):
                fut.set_result(msg)

        unsubscribe = self.subscribe(msg_type, handler, name=f"expect:{msg_type.__name__}")
        fut.add_done_callback(lambda _: unsubscribe())
        return fut

    async def drain(self) -> None:
        while True:
            await asyncio.gather(*(s.queue.join() for s in list(self._subs)))
            await asyncio.sleep(0)
            if all(s.queue.empty() for s in self._subs):
                return

    async def close(self) -> None:
        self._closed = True
        tasks = [s.task for s in self._subs if s.task]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._subs.clear()

    def _bind_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("bus is bound to a different event loop")
        return loop

    @staticmethod
    async def _worker(sub: _Subscription) -> None:
        while True:
            msg = await sub.queue.get()
            try:
                result = sub.handler(msg)
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("handler %s failed on %r", sub.name, msg)
            finally:
                sub.queue.task_done()


def _describe(handler: Handler) -> str:
    owner = getattr(handler, "__self__", None)
    fn = getattr(handler, "__name__", repr(handler))
    return f"{type(owner).__name__}.{fn}" if owner is not None else fn
