from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from ibot.bus import Bus
from ibot.config import VisionConfig
from ibot.messages import PersonSeen

log = logging.getLogger(__name__)

Box = tuple[float, float, float, float]
Target = tuple[float, float, float]
STICKY = 0.35


def pick_target(
    faces: Sequence[Box], width: int, height: int, last: Target | None, min_px: int
) -> Target | None:
    found = [
        (float((x + w / 2) / width * 2 - 1), float((y + h / 2) / height * 2 - 1), float(w))
        for x, y, w, h in faces
        if w >= min_px
    ]
    if not found:
        return None
    if last is not None:
        near = min(found, key=lambda t: abs(t[0] - last[0]) + abs(t[1] - last[1]))
        if abs(near[0] - last[0]) + abs(near[1] - last[1]) <= STICKY:
            return near
    return max(found, key=lambda t: t[2])


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def claim(guard: Path, boot: str | None = None) -> bool:
    boot = boot_id() if boot is None else boot
    if guard.exists():
        try:
            crashed_here = guard.read_text(encoding="utf-8").split("\n", 1)[0] == boot
        except OSError:
            crashed_here = True
        guard.unlink(missing_ok=True)
        if crashed_here:
            return False
    guard.parent.mkdir(parents=True, exist_ok=True)
    with open(guard, "w", encoding="utf-8") as f:
        f.write(f"{boot}\n{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.flush()
        os.fsync(f.fileno())
    return True


class Watcher:
    def __init__(self, bus: Bus, cfg: VisionConfig, guard: Path) -> None:
        self._bus = bus
        self._cfg = cfg
        self._guard = guard
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        if not claim(self._guard):
            log.warning(
                "camera off for this run: the app crashed last time with the camera on; "
                "it will try the camera again on the next start",
            )
            return False
        self._thread = threading.Thread(target=self._run, name="vision", daemon=True)
        self._thread.start()
        return True

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                log.error("camera thread did not stop; keeping %s", self._guard)
                return
        self._guard.unlink(missing_ok=True)

    def _run(self) -> None:
        try:
            import cv2
        except ImportError:
            log.warning("camera off: OpenCV is not installed (opencv-python-headless)")
            return
        cfg = self._cfg
        cv2.setNumThreads(1)
        cam = cv2.VideoCapture(cfg.device, cv2.CAP_V4L2)
        try:
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
            cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cam.read() if cam.isOpened() else (False, None)
            if not ok:
                log.warning("camera off: camera %s gave no picture", cfg.device)
                return
            h, w = frame.shape[:2]
            detector = cv2.FaceDetectorYN.create(str(cfg.model), "", (w, h), cfg.min_score)
            log.info("camera %s: %dx%d at %.0f fps, looking for faces", cfg.device, w, h, cfg.fps)
            self._track(cam, detector, w, h)
        except Exception:
            log.exception("camera stopped")
        finally:
            cam.release()

    def _track(self, cam, detector, w: int, h: int) -> None:
        cfg = self._cfg
        period = 1.0 / cfg.fps
        last: Target | None = None
        last_seen = -1e9
        while not self._stop.is_set():
            tick = time.monotonic()
            ok, frame = cam.read()
            if ok:
                _, faces = detector.detect(frame)
                boxes = [] if faces is None else [tuple(f[:4]) for f in faces]
                recent = last if tick - last_seen < cfg.lost_after_s else None
                target = pick_target(boxes, w, h, recent, cfg.min_face_px)
                if target is not None:
                    last, last_seen = target, tick
                    x = -target[0] if cfg.mirror else target[0]
                    self._bus.publish_threadsafe(PersonSeen(x, target[1], target[2] / w))
            self._stop.wait(max(0.0, period - (time.monotonic() - tick)))
