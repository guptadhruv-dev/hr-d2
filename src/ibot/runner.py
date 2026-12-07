from __future__ import annotations

import asyncio
import logging
import signal
import sys
import threading
from collections.abc import Mapping
from typing import Any

from ibot.config import Config
from ibot.models import CandidateProfile
from ibot.robot import Robot

log = logging.getLogger(__name__)


async def _main(
    robot: Robot,
    *,
    auto_start: bool,
    ready: threading.Event,
    holder: dict[str, Any],
) -> None:
    holder["loop"] = asyncio.get_running_loop()
    try:
        try:
            await robot.start()
        except BaseException as e:
            holder["error"] = e
            raise
        finally:
            ready.set()
        log.info("HR-D2 ready")
        if auto_start:
            robot.start_session()
        await robot.stopped.wait()
    finally:
        await robot.close()


def run_robot(
    config: Config,
    *,
    auto_start: bool = False,
    settings: Mapping[str, Any] | None = None,
    profile: CandidateProfile | None = None,
    microphone: Any = None,
) -> int:
    robot = Robot(config, microphone=microphone, default_settings=settings, default_profile=profile)
    holder: dict[str, Any] = {}
    ready = threading.Event()
    done = threading.Event()

    def stop(*_: object) -> None:
        loop = holder.get("loop")
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(robot.stopped.set)
        done.set()

    def loop_thread() -> None:
        try:
            asyncio.run(_main(robot, auto_start=auto_start, ready=ready, holder=holder))
        except BaseException:
            log.exception("robot stopped with an error")
            holder.setdefault("error", RuntimeError("robot failed"))
        finally:
            ready.set()
            done.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    thread = threading.Thread(target=loop_thread, name="asyncio", daemon=True)
    thread.start()
    ready.wait()
    if "error" in holder:
        thread.join()
        print(f"startup failed: {holder['error']}", file=sys.stderr)
        return 1
    if config.robot.face == "pygame" and robot.face is not None:
        from ibot.face.render import FaceWindow

        window = FaceWindow(robot.face, fullscreen=config.robot.fullscreen)
        loop = holder["loop"]
        try:
            window.run(lambda key: loop.call_soon_threadsafe(robot.key, key), done)
        finally:
            stop()
    else:
        done.wait()
    thread.join(timeout=20)
    return 1 if "error" in holder else 0
