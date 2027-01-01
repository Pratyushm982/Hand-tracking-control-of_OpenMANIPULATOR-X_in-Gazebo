"""Webcam check: open a camera, try common resolutions, report the real resolution and FPS.

Usage (from the repo root, Windows):
    .venv-win\\Scripts\\python tools\\cam_check.py [--camera 0] [--frames 150]
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

RESOLUTIONS = [(1280, 720), (640, 480)]


# On this laptop (Phase 1, 2026-12-22) DirectShow capped at 20 FPS under auto-exposure while
# Media Foundation (MSMF) delivered 30 FPS at the same brightness, so MSMF is tried first.
BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)] if sys.platform == "win32" else [("ANY", cv2.CAP_ANY)]


def open_camera(index: int, backend: int) -> cv2.VideoCapture:
    return cv2.VideoCapture(index, backend)


def measure(cap: cv2.VideoCapture, width: int, height: int, frames: int) -> tuple[int, int, float, int]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(10):  # warm-up: exposure settles, first frames are slow
        cap.read()
    got = 0
    actual_w = actual_h = 0
    t0 = time.perf_counter()
    for _ in range(frames):
        ok, frame = cap.read()
        if ok:
            got += 1
            actual_h, actual_w = frame.shape[:2]
    elapsed = time.perf_counter() - t0
    fps = got / elapsed if elapsed > 0 else 0.0
    return actual_w, actual_h, fps, frames - got


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=150)
    args = parser.parse_args()

    print(f"camera {args.camera}  opencv={cv2.__version__}")
    best = (0.0, "", 0, 0)
    for name, backend in BACKENDS:
        cap = open_camera(args.camera, backend)
        if not cap.isOpened():
            print(f"{name:5s}: did not open (camera in use by another app?)")
            continue
        for w, h in RESOLUTIONS:
            aw, ah, fps, dropped = measure(cap, w, h, args.frames)
            print(f"{name:5s}: requested {w}x{h} -> got {aw}x{ah}  {fps:5.1f} FPS  ({dropped} failed reads of {args.frames})")
            if fps > best[0]:
                best = (fps, name, aw, ah)
        cap.release()

    fps, name, aw, ah = best
    ok = fps >= 25.0
    print(("PASS" if ok else "FAIL") + f": best {fps:.1f} FPS at {aw}x{ah} with {name or 'no backend'} (need >= 25)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
