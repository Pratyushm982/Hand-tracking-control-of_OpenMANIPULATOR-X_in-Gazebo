"""Webcam capture thread: always hands out the newest frame, stamped at capture.

The thread reads as fast as the camera delivers; `latest()` returns only a frame newer than the
last one taken, so a slow consumer skips frames instead of falling behind (no queue build-up).
Timestamps are time.time_ns() right after the driver returns the frame (the HandFrame clock).
Media Foundation first on Windows: on this laptop it gives 30 FPS where DirectShow gave 20 (D18).
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)] if sys.platform == "win32" \
    else [("ANY", cv2.CAP_ANY)]


@dataclass
class Frame:
    frame_id: int
    t_capture_ns: int
    image: np.ndarray  # BGR, un-mirrored


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
        self.cap = None
        self.backend = ""
        for name, be in BACKENDS:
            cap = cv2.VideoCapture(index, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                ok, img = cap.read()
                if ok:
                    self.cap, self.backend = cap, name
                    self.size = (img.shape[1], img.shape[0])
                    break
            cap.release()
        if self.cap is None:
            raise RuntimeError(f"camera {index} did not open (in use by another app?)")
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._taken = -1
        self._next_id = 0
        self._stop = False
        self.read_fps = 0.0
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        n, t0 = 0, time.perf_counter()
        while not self._stop:
            ok, img = self.cap.read()
            t = time.time_ns()
            if not ok:
                time.sleep(0.005)
                continue
            with self._cond:
                self._frame = Frame(self._next_id, t, img)
                self._next_id += 1
                self._cond.notify_all()
            n += 1
            dt = time.perf_counter() - t0
            if dt >= 1.0:
                self.read_fps, n, t0 = n / dt, 0, time.perf_counter()

    def latest(self, timeout: float = 1.0) -> Frame | None:
        """The newest frame not yet returned (waits up to `timeout` s for one)."""
        end = time.monotonic() + timeout
        with self._cond:
            while self._frame is None or self._frame.frame_id == self._taken:
                left = end - time.monotonic()
                if left <= 0 or self._stop:
                    return None
                self._cond.wait(left)
            self._taken = self._frame.frame_id
            return self._frame

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)
        self.cap.release()
