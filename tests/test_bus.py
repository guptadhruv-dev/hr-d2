import asyncio
import threading
import unittest
from dataclasses import dataclass

from ibot.bus import Bus
from ibot.messages import Command, Event, Message


@dataclass(frozen=True, slots=True)
class Ping(Event):
    n: int


@dataclass(frozen=True, slots=True)
class Do(Command):
    n: int


class BusTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.bus = Bus()

    async def asyncTearDown(self) -> None:
        await self.bus.close()

    async def test_delivers_in_publish_order(self) -> None:
        got: list[int] = []
        self.bus.subscribe(Ping, lambda m: got.append(m.n))
        for i in range(50):
            self.bus.publish(Ping(i))
        await self.bus.drain()
        self.assertEqual(got, list(range(50)))

    async def test_matches_by_isinstance(self) -> None:
        events: list[Message] = []
        everything: list[Message] = []
        self.bus.subscribe(Event, events.append)
        self.bus.subscribe(Message, everything.append)
        self.bus.publish(Ping(1))
        self.bus.publish(Do(2))
        await self.bus.drain()
        self.assertEqual(events, [Ping(1)])
        self.assertEqual(everything, [Ping(1), Do(2)])

    async def test_failing_handler_is_isolated(self) -> None:
        got: list[int] = []

        def boom(m: Ping) -> None:
            raise RuntimeError("bug")

        self.bus.subscribe(Ping, boom)
        self.bus.subscribe(Ping, lambda m: got.append(m.n))
        with self.assertLogs("ibot.bus", level="ERROR"):
            self.bus.publish(Ping(1))
            self.bus.publish(Ping(2))
            await self.bus.drain()
        self.assertEqual(got, [1, 2])

    async def test_slow_subscriber_does_not_block_others(self) -> None:
        release = asyncio.Event()
        fast: list[int] = []

        async def slow(_: Ping) -> None:
            await release.wait()

        self.bus.subscribe(Ping, slow)
        self.bus.subscribe(Ping, lambda m: fast.append(m.n))
        self.bus.publish(Ping(1))
        await asyncio.sleep(0.01)
        self.assertEqual(fast, [1])
        release.set()

    async def test_expect_and_unsubscribe(self) -> None:
        fut = self.bus.expect(Ping, lambda m: m.n == 3)
        for i in range(5):
            self.bus.publish(Ping(i))
        self.assertEqual((await asyncio.wait_for(fut, 1)).n, 3)

    async def test_publish_threadsafe(self) -> None:
        fut = self.bus.expect(Ping)
        threading.Thread(target=self.bus.publish_threadsafe, args=(Ping(7),)).start()
        self.assertEqual((await asyncio.wait_for(fut, 1)).n, 7)


if __name__ == "__main__":
    unittest.main()
