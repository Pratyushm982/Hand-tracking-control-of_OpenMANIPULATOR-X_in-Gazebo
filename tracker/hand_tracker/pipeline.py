"""Run the landmark model in parallel worker threads, one model instance per worker.

MediaPipe releases the GIL while it runs (measured 2026-12-26: two Pose-lite instances together
47 frames/s vs 28 for one), so with two workers a free worker picks up each new camera frame
almost as soon as it arrives. That raises the frame rate to the camera's and cuts the time a
frame waits before inference. Each worker owns its own model (VIDEO mode needs increasing
timestamps per instance and keeps its own tracking state).

Results come out in frame order; a result older than one already handed out is dropped.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass


from .camera import Camera, Frame
from .features import Landmarks


@dataclass
class Result:
    frame: Frame
    landmarks: Landmarks
    t_start_ns: int
    t_landmarks_ns: int
    crop: tuple | None
    worker: int


class Pipeline:
    def __init__(self, make_backend, cam: Camera, workers: int = 2):
        self.cam = cam
        self.backends = [make_backend() for _ in range(max(1, workers))]
        self.name = self.backends[0].name + (f" x{len(self.backends)}" if len(self.backends) > 1 else "")
        self._q: queue.Queue[Result] = queue.Queue(maxsize=8)
        self._stop = False
        self._last_id = -1
        self._threads = [threading.Thread(target=self._work, args=(i, b), name=f"model{i}", daemon=True)
                         for i, b in enumerate(self.backends)]
        for t in self._threads:
            t.start()

    def _work(self, i: int, backend) -> None:
        while not self._stop:
            fr = self.cam.latest(timeout=0.5)
            if fr is None:
                continue
            t0 = time.time_ns()
            lm = backend(fr.image, fr.t_capture_ns)
            t1 = time.time_ns()
            res = Result(fr, lm, t0, t1, getattr(backend, "last_crop", None), i)
            try:
                self._q.put(res, timeout=0.5)
            except queue.Full:
                pass

    def get(self, timeout: float = 2.0) -> Result | None:
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return None
            try:
                r = self._q.get(timeout=left)
            except queue.Empty:
                return None
            if r.frame.frame_id > self._last_id:
                self._last_id = r.frame.frame_id
                return r

    def close(self) -> None:
        self._stop = True
        for t in self._threads:
            t.join(timeout=3.0)
        for b in self.backends:
            b.close()
