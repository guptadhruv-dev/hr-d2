from __future__ import annotations

import argparse
import os
import sys
import time

from ibot.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Find faces with the camera for a few seconds; frames stay in memory"
    )
    parser.add_argument("--seconds", type=float, default=15.0)
    args = parser.parse_args()
    import cv2

    cfg = load_config().vision
    cv2.setNumThreads(1)
    cam = cv2.VideoCapture(cfg.device, cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cam.isOpened():
        print(f"could not open camera {cfg.device}", file=sys.stderr)
        return 1
    ok, frame = cam.read()
    if not ok:
        print("camera opened but returned no frame", file=sys.stderr)
        return 1
    h, w = frame.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(cfg.model), "", (w, h), cfg.min_score)
    print(f"camera {cfg.device}: {w}x{h}; detecting for {args.seconds:.0f}s, sit in front of it…")
    cpu0, wall0 = os.times(), time.monotonic()
    frames = seen = 0
    detect_s = 0.0
    last_print = 0.0
    period = 1.0 / cfg.fps
    while time.monotonic() - wall0 < args.seconds:
        tick = time.monotonic()
        ok, frame = cam.read()
        if not ok:
            continue
        started = time.monotonic()
        _, faces = detector.detect(frame)
        detect_s += time.monotonic() - started
        frames += 1
        if faces is not None and len(faces):
            seen += 1
            x, _, fw, _ = max(faces, key=lambda f: f[2] * f[3])[:4]
            offset = (x + fw / 2) / w * 2 - 1
            if time.monotonic() - last_print > 1.0:
                side = "left" if offset < -0.15 else "right" if offset > 0.15 else "center"
                each = ", ".join(
                    f"{(f[0] + f[2] / 2) / w * 2 - 1:+.2f}/{f[2]:.0f}px/{f[14]:.2f}" for f in faces
                )
                print(f"  nearest {offset:+.2f} ({side}); all (offset/width/score): {each}")
                last_print = time.monotonic()
        time.sleep(max(0.0, period - (time.monotonic() - tick)))
    cam.release()
    cpu1, wall = os.times(), time.monotonic() - wall0
    cpu = (cpu1.user - cpu0.user + cpu1.system - cpu0.system) / wall * 100
    print(
        f"{frames} frames in {wall:.1f}s ({frames / wall:.1f} fps), face in {seen}, "
        f"detector {detect_s / max(frames, 1) * 1000:.1f} ms/frame, CPU {cpu:.0f}% of one core"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
